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


class _FakeInner(torch.nn.Module):
    """WorldModel/YOLOEModel (nn.Module). Text encoder por linha (como CLIP/MobileCLIP)."""

    def __init__(self, yoloe: bool):
        super().__init__()
        self.yoloe = yoloe
        self.w = torch.nn.Parameter(torch.zeros(1))  # define device/dtype do módulo
        self.calls = []  # listas de nomes passadas ao encoder
        self.model = [_Head()]
        self.names = None
        if not yoloe:
            self.txt_feats = torch.randn(1, 80, D)
        else:
            self.pe = torch.zeros(1, 80, D)

    def get_text_pe(self, text, batch=80, cache_clip_model=False):
        self.calls.append(list(text))
        feats = torch.stack([_row(t) for t in text], 0)  # (k, D) L2-normalizado
        if self.yoloe:  # "reprta" + normalize, também por linha
            feats = torch.nn.functional.normalize(feats * 2.0 + 0.1, dim=-1, p=2)
        return feats.reshape(-1, len(text), D)

    def set_classes(self, text, embeddings=None, batch=80, cache_clip_model=True):
        if self.yoloe:  # referência = YOLOEModel.set_classes(names, embeddings): sem encoder
            assert embeddings is not None and embeddings.ndim == 3
            self.names = list(text)
            self.pe = embeddings
        else:  # referência = WorldModel.set_classes original
            self.txt_feats = self.get_text_pe(text, batch=batch, cache_clip_model=cache_clip_model)
        self.model[-1].nc = len(text)

    def forward_scores(self):
        """Imita o head: nº de canais de classe vem de nc (World) / pe (YOLOE)."""
        feats = self.pe if self.yoloe else self.txt_feats
        nc = self.model[-1].nc
        assert feats.shape[1] == nc, f"txt/pe com {feats.shape[1]} classes mas head nc={nc}"
        return torch.eye(nc)  # 1 caixa por canal de classe -> cls cobre 0..nc-1


class _FakePyTorchBackend:
    """`ultralytics.nn.backends.pytorch.PyTorchBackend`: guarda o nn.Module em `.model`."""

    def __init__(self, model, dtype):
        self.model = model.to(dtype)
        nm = getattr(model, "names", None) or {}
        self.names = dict(enumerate(nm)) if isinstance(nm, list) else dict(nm)


class _FakeAutoBackend(torch.nn.Module):
    """`AutoBackend`: `__getattr__` delega para `self.backend` (como no 8.4.230)."""

    def __init__(self, model, dtype):
        super().__init__()
        self.backend = _FakePyTorchBackend(model, dtype)

    def __getattr__(self, name):
        if "backend" in self.__dict__ and hasattr(self.backend, name):
            return getattr(self.backend, name)
        return super().__getattr__(name)


class _FakePredictor:
    def __init__(self, model, dtype):
        import copy

        self.model = _FakeAutoBackend(copy.deepcopy(model), dtype)  # setup_model: deepcopy + AutoBackend


class _FakeModelMixin:
    """`ultralytics.engine.model.Model.predict`: cria o predictor só se não existir."""

    predictor = None
    setup_calls = 0
    predictor_dtype = torch.float32

    def predict(self, source, **kw):
        from types import SimpleNamespace

        if not self.predictor:
            self.predictor = _FakePredictor(self.model, self.predictor_dtype)
            self.setup_calls += 1
        ab = self.predictor.model
        net = ab.backend.model
        scores = net.forward_scores()
        cls = scores.argmax(1)
        assert int(cls.max()) < len(ab.names), "cls fora de predictor.model.names"
        n = len(cls)
        boxes = SimpleNamespace(xyxy=torch.zeros(n, 4), conf=torch.ones(n), cls=cls.float())
        return [SimpleNamespace(boxes=boxes, masks=None)]


class _FakeWorld(_FakeModelMixin):
    def __init__(self):
        self.model = _FakeInner(yoloe=False)

    def set_classes(self, classes):
        self.model.set_classes(classes)
        self.model.names = list(classes)
        self.predictor = None


class _FakeYOLOE(_FakeModelMixin):
    def __init__(self):
        self.model = _FakeInner(yoloe=True)

    def get_text_pe(self, texts):
        return self.model.get_text_pe(texts)

    def set_classes(self, classes, embeddings=None):  # como YOLOE.set_classes: zera o predictor
        if embeddings is None:
            embeddings = self.get_text_pe(classes)
        self.model.set_classes(classes, embeddings)
        self.predictor = None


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
    return m.model.model.pe if m.is_yoloe else m.model.model.txt_feats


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
        ref = ref_model.model.pe if kind == "yoloe" else ref_model.model.txt_feats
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


# --------------------------------------------------------------------------
# Predictor reusado (deepcopy + AutoBackend congelado) com vocabulário variável
# --------------------------------------------------------------------------
SIZES = [15, 8, 22, 5]


def _vocab(n, off):
    return [f"c{off}_{i}" for i in range(n)]


@pytest.mark.parametrize("kind", ["world", "yoloe"])
@pytest.mark.parametrize("pred_dtype", [torch.float32, torch.float64])
def test_predictor_copy_tracks_vocab_changes(kind, pred_dtype, tmp_path):
    m = _wrapper(kind, tmp_path)
    m.model.predictor_dtype = pred_dtype  # cópia do predictor em outro dtype (ex.: FP16 na GPU)
    img = np.zeros((4, 4, 3), np.uint8)
    first_predictor = None
    for k, n in enumerate(SIZES):
        classes = _vocab(n, k)
        pred = m.predict(img, classes)
        if first_predictor is None:
            first_predictor = m.model.predictor
        ab = m.model.predictor.model
        net = ab.backend.model
        assert net is not m.model.model                 # é mesmo a cópia congelada
        feats = net.pe if kind == "yoloe" else net.txt_feats
        assert feats.shape == (1, n, D)
        if k:  # após o sync: no device/dtype dos parâmetros da cópia (1ª cópia: forward faz type_as)
            assert feats.dtype == pred_dtype and feats.device == net.w.device
        assert torch.allclose(feats.to(torch.float32), _active_feats(m).to(torch.float32))
        assert net.model[-1].nc == n
        assert ab.names == ab.backend.names == {i: c for i, c in enumerate(classes)}
        assert UltralyticsOVModel._names_dict(list(net.names.values()) if isinstance(net.names, dict) else net.names) == ab.names
        # cls nunca excede o vocabulário da imagem (inclusive quando encolhe 22 -> 5)
        assert pred.category_ids.max() == n - 1 and (pred.category_ids < len(classes)).all()
        assert sorted(pred.category_ids.tolist()) == list(range(n))
    # predictor criado UMA vez e reusado: sem deepcopy/fuse/warmup por imagem
    assert m.model.setup_calls == 1
    assert m.model.predictor is first_predictor


def test_world_names_drop_background_class(tmp_path):
    m = _wrapper("world", tmp_path)
    img = np.zeros((4, 4, 3), np.uint8)
    m.predict(img, ["a", "b"])
    m.encode_text(["x", "y", "z", " "])  # " " = canal de fundo (nc conta, names não)
    ab = m.model.predictor.model
    assert ab.backend.model.model[-1].nc == 4
    assert ab.names == {0: "x", 1: "y", 2: "z"}


def test_no_predictor_yet_only_touches_original(tmp_path):
    m = _wrapper("yoloe", tmp_path)
    m.encode_text(["a", "b", "c"])          # antes da 1ª predict: nada a sincronizar
    assert m.model.predictor is None
    m.predict(np.zeros((4, 4, 3), np.uint8), ["a", "b", "c"])
    assert m.model.predictor.model.backend.model.pe.shape == (1, 3, D)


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
