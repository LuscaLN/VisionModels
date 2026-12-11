"""Cache de embeddings de texto POR CLASSE do wrapper YOLO-World/YOLOE (sem GPU,
sem `ultralytics`: modelos falsos que imitam a API `get_text_pe`/`set_classes`),
caminho frio do benchmark de latência e checkpoint/--resume."""
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from visionmodels.eval.iqa import summarize_iqa  # noqa: E402
from visionmodels.models.base import Prediction  # noqa: E402
from visionmodels.models.ultralytics_ov import UltralyticsOVModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    modname = f"_txtcache_{name}"
    spec = importlib.util.spec_from_file_location(modname, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


lat = _load_script("run_latency_benchmark")

D = 16


def _row(name: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    v = torch.randn(D, generator=g)
    return v / v.norm()


# --------------------------------------------------------------------------
# Fakes que imitam ultralytics (WorldModel / YOLOEModel + wrappers Model)
# --------------------------------------------------------------------------
class _Head:
    nc = 80


class _FakeInner:
    """Text encoder por linha (como CLIP/MobileCLIP: tokenização de contexto fixo)."""

    def __init__(self, yoloe: bool):
        self.yoloe = yoloe
        self.calls = []  # listas de nomes passadas ao encoder
        self.model = [_Head()]
        self.names = None
        if not yoloe:
            self.txt_feats = torch.randn(1, 80, D)

    def get_text_pe(self, text, batch=80, cache_clip_model=False):
        self.calls.append(list(text))
        feats = torch.stack([_row(t) for t in text], 0)  # (k, D) L2-normalizado
        if self.yoloe:  # "reprta" + normalize, também por linha
            feats = torch.nn.functional.normalize(feats * 2.0 + 0.1, dim=-1, p=2)
        return feats.reshape(-1, len(text), D)

    # referência = WorldModel.set_classes original
    def set_classes(self, text, batch=80, cache_clip_model=True):
        self.txt_feats = self.get_text_pe(text, batch=batch, cache_clip_model=cache_clip_model)
        self.model[-1].nc = len(text)


class _FakeWorld:
    predictor = None

    def __init__(self):
        self.model = _FakeInner(yoloe=False)

    def set_classes(self, classes):
        self.model.set_classes(classes)
        self.model.names = classes


class _FakeYOLOE:
    predictor = None

    def __init__(self):
        self.model = _FakeInner(yoloe=True)
        self.pe = None

    def get_text_pe(self, texts):
        return self.model.get_text_pe(texts)

    def set_classes(self, classes, embeddings=None):
        if embeddings is None:
            embeddings = self.get_text_pe(classes)
        assert embeddings.ndim == 3
        self.pe = embeddings
        self.model.model[-1].nc = len(classes)
        self.model.names = classes


def _wrapper(kind: str, tmp_path) -> UltralyticsOVModel:
    src = "yoloe-11s-seg.pt" if kind == "yoloe" else "yolov8s-worldv2.pt"
    m = UltralyticsOVModel(source=src, device="cpu")
    # estado equivalente ao fim de load(), sem baixar pesos
    m.model = _FakeYOLOE() if kind == "yoloe" else _FakeWorld()
    m._torch = torch
    m._wdir = str(tmp_path)
    m.device_id = "cpu"
    m._classes = None
    m._txt_cache = {}
    m.text_encoder_calls = 0
    m.text_encoded_names = 0
    m._loaded = True
    return m


def _active_feats(m):
    return m.model.pe if m.is_yoloe else m.model.model.txt_feats


LISTS = [
    ["cat", "dog", "zebra"],
    ["dog", "apple", "cat"],          # só "apple" é nova
    ["zebra", "apple", "dog", "cat"],  # nenhuma nova
]


@pytest.mark.parametrize("kind", ["world", "yoloe"])
def test_encoder_runs_once_per_class_name(kind, tmp_path):
    m = _wrapper(kind, tmp_path)
    inner = m.model.model
    m.encode_text(LISTS[0])
    assert inner.calls == [["cat", "dog", "zebra"]]
    m.encode_text(LISTS[1])
    assert inner.calls[-1] == ["apple"]           # só a classe inédita
    m.encode_text(LISTS[2])
    assert len(inner.calls) == 2                  # nenhuma chamada nova
    assert m.text_encoded_names == 4 and m.text_encoder_calls == 2
    # repetir a mesma lista também não chama o encoder
    m.encode_text(LISTS[2])
    assert len(inner.calls) == 2


@pytest.mark.parametrize("kind", ["world", "yoloe"])
def test_cached_feats_equal_original_set_classes(kind, tmp_path):
    m = _wrapper(kind, tmp_path)
    ref_model = _FakeYOLOE() if kind == "yoloe" else _FakeWorld()
    for classes in LISTS:
        m.encode_text(classes)
        ref_model.set_classes(list(classes))      # caminho original (re-codifica tudo)
        ref = ref_model.pe if kind == "yoloe" else ref_model.model.txt_feats
        got = _active_feats(m)
        assert got.shape == ref.shape == (1, len(classes), D)
        assert got.dtype == ref.dtype and got.device == ref.device
        assert torch.equal(got, ref)
        assert m.model.model.model[-1].nc == len(classes)
        assert list(m.model.model.names) == classes


@pytest.mark.parametrize("kind", ["world", "yoloe"])
def test_force_reencode_and_clear_cache(kind, tmp_path):
    m = _wrapper(kind, tmp_path)
    inner = m.model.model
    m.encode_text(LISTS[0])
    m.encode_text(LISTS[0], force_reencode=True)
    assert len(inner.calls) == 2 and inner.calls[-1] == LISTS[0]
    m.clear_text_cache()
    assert m._classes is None
    m.encode_text(LISTS[0])
    assert len(inner.calls) == 3


def test_yoloe_keeps_text_encoder_in_memory(tmp_path):
    m = _wrapper("yoloe", tmp_path)
    seen = {}
    orig = m.model.model.get_text_pe

    def spy(text, batch=80, cache_clip_model=False):
        seen["cache_clip_model"] = cache_clip_model
        return orig(text, batch=batch, cache_clip_model=cache_clip_model)

    m.model.model.get_text_pe = spy
    m.encode_text(["cat"])
    assert seen["cache_clip_model"] is True  # não recarrega o MobileCLIP a cada chamada


# --------------------------------------------------------------------------
# Benchmark de latência: caminho FRIO re-codifica de verdade
# --------------------------------------------------------------------------
class _BenchWrapper(UltralyticsOVModel):
    def load(self):  # já "carregado" pelo _wrapper
        pass

    def predict(self, image_rgb, prompts, conf_threshold=0.01):
        if self._classes != list(prompts):
            self.encode_text(prompts)
        return Prediction(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))


@pytest.mark.parametrize("kind", ["world", "yoloe"])
def test_latency_cold_path_really_reencodes(kind, tmp_path):
    base = _wrapper(kind, tmp_path)
    m = _BenchWrapper.__new__(_BenchWrapper)
    m.__dict__.update(base.__dict__)
    inner = m.model.model
    imgs = [np.zeros((4, 4, 3), np.uint8)]
    n = 7
    lat.measure_model(m, imgs, ["a", "b", "c"], n=n, warmup=2)
    # process-cold (1) + 1 por execução fria (n); warm-up/quente usam o cache
    assert len(inner.calls) == 1 + n
    assert all(c == ["a", "b", "c"] for c in inner.calls)


# --------------------------------------------------------------------------
# Checkpoint incremental + --resume
# --------------------------------------------------------------------------
class _Dummy:
    def __init__(self):
        self.n_encode = 0

    def load(self):
        pass

    def encode_text(self, prompts):
        self.n_encode += 1

    def predict(self, img, prompts, conf_threshold=0.01):
        return Prediction(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))


def test_latency_incremental_checkpoint_and_resume(tmp_path):
    out = tmp_path / "lat.json"
    imgs = [np.zeros((4, 4, 3), np.uint8)]
    snapshots = []

    def factory1(key, dev):
        if out.exists():
            snapshots.append(sorted(json.loads(out.read_text(encoding="utf-8"))["models"]))
        if key == "m2":
            raise RuntimeError("preempted-ish")
        return _Dummy()

    lat.run(["m1", "m2", "m3"], imgs, ["x"], n=2, warmup=0, device="cpu",
            model_factory=factory1, out_path=out)
    # gravado após CADA modelo (antes de construir m2 já havia m1 no disco)
    assert snapshots == [["m1"], ["m1", "m2"]]
    first = json.loads(out.read_text(encoding="utf-8"))
    assert first["models"]["m2"]["status"] == "failed"
    assert not (tmp_path / "lat.json.tmp").exists()

    built = []

    def factory2(key, dev):
        built.append(key)
        return _Dummy()

    res = lat.run(["m1", "m2", "m3"], imgs, ["x"], n=2, warmup=0, device="cpu",
                  model_factory=factory2, out_path=out, resume=True)
    assert built == ["m2"]                      # ok pulados; falha re-tentada
    assert res["models"]["m1"]["resumed"] is True
    assert res["models"]["m1"]["cold"] == first["models"]["m1"]["cold"]
    assert all(res["models"][k]["status"] == "ok" for k in ("m1", "m2", "m3"))
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(res))


def test_latency_resume_without_file_runs_all(tmp_path):
    built = []
    lat.run(["a", "b"], [np.zeros((4, 4, 3), np.uint8)], ["x"], n=1, warmup=0, device="cpu",
            model_factory=lambda k, d: built.append(k) or _Dummy(),
            out_path=tmp_path / "none.json", resume=True)
    assert built == ["a", "b"]


# --------------------------------------------------------------------------
# IQA: PSNR = inf fora da média de resumo
# --------------------------------------------------------------------------
def test_summarize_iqa_ignores_inf_psnr():
    r = summarize_iqa([30.0, float("inf"), 20.0], [0.9, 1.0, 0.8])
    assert r["psnr"] == pytest.approx(25.0)
    assert r["psnr_inf_count"] == 1 and r["n"] == 3
    assert r["ssim"] == pytest.approx(0.9)
    json.dumps(r, allow_nan=False)  # JSON estrito


def test_summarize_iqa_all_inf():
    r = summarize_iqa([float("inf")] * 2, [1.0, 1.0])
    assert r["psnr"] is None and r["psnr_inf_count"] == 2 and r["ssim"] == 1.0
    json.dumps(r, allow_nan=False)
