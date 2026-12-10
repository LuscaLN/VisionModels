"""Etapa B1 — registry dos 9 modelos do núcleo + adapters restantes (sem pesos).

Cobre: resolução de todas as chaves sem importar torch/transformers/ultralytics,
redirecionamento do cache do ultralytics para HF_HOME (fora do cwd), MM-G-DINO
herdando o contrato do G-DINO (text=[labels], text_threshold>=0.25), pipeline
Grounded-SAM2 com detector/segmentador mockados e diagnóstico do APE.
"""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from visionmodels.models import available, build, get_spec, resolve_class
from visionmodels.models.base import BaseOVModel, Prediction, mask_to_rle

ROOT = Path(__file__).resolve().parents[1]
CORE = [
    "sam3", "owlv2_base", "owlv2_large", "grounding_dino_base", "mm_grounding_dino",
    "omdet_turbo", "yolo_world_l", "yolo_world_s", "yoloe_l", "yoloe_s", "ape", "grounded_sam2",
]


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
def test_registry_covers_catalog():
    cfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    assert set(cfg["models"]) == set(available()) == set(CORE)


@pytest.mark.parametrize("key", CORE)
def test_every_model_resolves_without_weights(key):
    cls = resolve_class(key)
    assert issubclass(cls, BaseOVModel)
    m = build(key, device="cpu")
    assert m.key == key and m.is_loaded is False and m.source == get_spec(key)[2]


def test_mask_flags_of_new_models():
    assert build("mm_grounding_dino").produces_masks is False
    assert build("grounded_sam2").produces_masks is True
    assert build("ape").produces_masks is True
    assert build("yoloe_s").produces_masks is True
    assert build("yolo_world_s").produces_masks is False


def test_registry_import_is_light():
    """Importar e instanciar o registry não pode puxar torch/transformers/ultralytics."""
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "from visionmodels.models import available, build;"
        "[build(k, device='cpu') for k in available()];"
        "heavy=[m for m in ('torch','transformers','ultralytics','detectron2') if m in sys.modules];"
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_sources_are_hf_native():
    assert get_spec("mm_grounding_dino")[2].startswith("openmmlab-community/mm_grounding_dino_")
    assert get_spec("grounded_sam2")[2] == "facebook/sam2.1-hiera-large"


# --------------------------------------------------------------------------
# ultralytics: cache em HF_HOME, nunca no cwd
# --------------------------------------------------------------------------
def test_ultralytics_cache_redirected_out_of_cwd(tmp_path, monkeypatch):
    from visionmodels.models import ultralytics_ov as uo

    hf = tmp_path / "hf"
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    monkeypatch.setenv("HF_HOME", str(hf))
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)

    wdir = uo.configure_cache()
    assert Path(wdir) == (hf / "ultralytics").resolve()
    assert Path(os.environ["YOLO_CONFIG_DIR"]).resolve() == (hf / "ultralytics" / "config").resolve()
    for name in ("yolov8l-worldv2.pt", "yolov8s-worldv2.pt", "yoloe-11l-seg.pt", "yoloe-11s-seg.pt"):
        p = Path(uo.weight_path(name))
        assert p.is_absolute() and p.parent == Path(wdir)
        assert proj not in p.parents
    assert list(proj.iterdir()) == []  # nada criado no "projeto"


def test_ultralytics_load_uses_absolute_path_and_restores_cwd(tmp_path, monkeypatch):
    """Mocka `ultralytics`/`torch`: YOLO deve receber caminho absoluto em HF_HOME,
    e downloads relativos (mobileclip_blt.ts) caem em HF_HOME/ultralytics."""
    from visionmodels.models import ultralytics_ov as uo

    hf = tmp_path / "hf"
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    monkeypatch.setenv("HF_HOME", str(hf))
    seen = {}

    class FakeYOLO:
        def __init__(self, path):
            seen["path"] = path
            seen["cwd"] = os.getcwd()
            Path("mobileclip_blt.ts").write_bytes(b"x")  # download relativo simulado

        def get_text_pe(self, names):
            return ("pe", tuple(names))

        def set_classes(self, names, pe=None):
            seen["classes"] = (list(names), pe)
            seen["set_cwd"] = os.getcwd()

    fake_ul = types.ModuleType("ultralytics")
    fake_ul.YOLO = FakeYOLO
    fake_ul.settings = {}
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ul)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    m = build("yoloe_s", device="cpu")
    m.load()
    wdir = (hf / "ultralytics").resolve()
    assert Path(seen["path"]) == wdir / "yoloe-11s-seg.pt"
    assert Path(seen["cwd"]).resolve() == wdir
    assert Path(os.getcwd()).resolve() == proj.resolve()  # cwd restaurado
    assert (wdir / "mobileclip_blt.ts").exists() and not (proj / "mobileclip_blt.ts").exists()

    m.encode_text(["dog", "cat"])
    assert seen["classes"] == (["dog", "cat"], ("pe", ("dog", "cat")))  # YOLOE usa get_text_pe
    assert Path(seen["set_cwd"]).resolve() == wdir


# --------------------------------------------------------------------------
# MM-Grounding-DINO (mock do processor/modelo)
# --------------------------------------------------------------------------
class _Inputs(dict):
    def to(self, device):
        return self


def test_mm_gdino_uses_list_of_labels_and_text_threshold():
    torch = pytest.importorskip("torch")
    from visionmodels.models.mm_grounding_dino import MMGroundingDinoModel

    calls = {}

    class Proc:
        def __call__(self, images=None, text=None, return_tensors=None):
            calls["text"] = text
            return _Inputs(input_ids=torch.zeros(1, 4, dtype=torch.long))

        def post_process_grounded_object_detection(self, outputs, input_ids, threshold, text_threshold, target_sizes):
            calls["text_threshold"] = text_threshold
            return [{
                "boxes": torch.tensor([[1.0, 2.0, 10.0, 20.0], [0.0, 0.0, 5.0, 5.0]], dtype=torch.bfloat16),
                "scores": torch.tensor([0.9, 0.4]),
                "text_labels": ["dog", "unknown"],
            }]

    m = MMGroundingDinoModel(device="cpu")
    m._torch, m._dtype, m.processor = torch, torch.float32, Proc()
    m.model = lambda **kw: object()
    m._loaded = True
    pred = m.predict(np.zeros((32, 32, 3), np.uint8), ["Cat", "Dog"], conf_threshold=0.05)
    assert calls["text"] == [["cat", "dog"]]
    assert calls["text_threshold"] == 0.25
    assert len(pred) == 1 and pred.category_ids.tolist() == [1]
    assert pred.boxes_xyxy.dtype == np.float32


# --------------------------------------------------------------------------
# Grounded-SAM2 (detector e SAM 2 mockados)
# --------------------------------------------------------------------------
class _FakeDetector:
    def __init__(self, pred):
        self.pred = pred

    def predict(self, image_rgb, prompts, conf_threshold=0.01):
        return self.pred


def _gsam(det_pred, h=40, w=50):
    from visionmodels.models.grounded_sam2 import GroundedSam2Model

    m = GroundedSam2Model(device="cpu")
    m.detector = _FakeDetector(det_pred)
    m.detector_used = "fake-det"
    m._loaded = True

    def fake_segment(img, boxes):
        masks = np.zeros((len(boxes), h, w), bool)
        for i, (x0, y0, x1, y1) in enumerate(boxes.astype(int)):
            masks[i, y0 + 1 : y1, x0 + 1 : x1] = True  # máscara 1px mais apertada
        return masks, np.full(len(boxes), 0.8, np.float32)

    m._segment = fake_segment
    return m


def test_grounded_sam2_pipeline_boxes_and_masks():
    det = Prediction(
        boxes_xyxy=[[5, 5, 20, 25], [10, 0, 40, 30]], scores=[0.9, 0.3], category_ids=[0, 1]
    )
    m = _gsam(det)
    pred = m.predict(np.zeros((40, 50, 3), np.uint8), ["a", "b"])
    assert len(pred) == 2 and len(pred.masks_rle) == 2
    np.testing.assert_allclose(pred.boxes_xyxy, det.boxes_xyxy)  # caixa nativa do detector
    np.testing.assert_allclose(pred.scores, det.scores)
    bfm = pred.boxes_from_mask_xyxy
    np.testing.assert_allclose(bfm[0], [6, 6, 20, 25])  # caixa derivada da máscara difere
    assert pred.meta["detector"] == "fake-det" and pred.meta["sam_iou"] == pytest.approx([0.8, 0.8])
    assert pred.masks_rle[0]["size"] == [40, 50] and isinstance(pred.masks_rle[0]["counts"], str)


def test_grounded_sam2_empty_and_cap():
    empty = Prediction(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    pred = _gsam(empty).predict(np.zeros((40, 50, 3), np.uint8), ["a"])
    assert len(pred) == 0 and pred.masks_rle == []

    n = 7
    det = Prediction(
        boxes_xyxy=np.tile([[1, 1, 10, 10]], (n, 1)), scores=np.linspace(0.1, 0.7, n), category_ids=np.zeros(n)
    )
    m = _gsam(det)
    m.max_boxes = 3
    pred = m.predict(np.zeros((40, 50, 3), np.uint8), ["a"])
    assert len(pred) == 3 and pred.meta["capped_to"] == 3
    assert pred.scores.min() >= 0.5 - 1e-6  # mantém os maiores scores


def test_grounded_sam2_detector_fallback(monkeypatch):
    from visionmodels.models import grounded_sam2 as gs
    from visionmodels.models import grounding_dino, mm_grounding_dino

    def boom(self):
        raise OSError("checkpoint MM indisponível")

    monkeypatch.setattr(mm_grounding_dino.MMGroundingDinoModel, "load", boom)
    monkeypatch.setattr(grounding_dino.GroundingDinoModel, "load", lambda self: setattr(self, "_loaded", True))
    m = gs.GroundedSam2Model(device="cpu")
    m._load_detector()
    assert m.detector_used == gs.GDINO_FALLBACK
    assert type(m.detector) is grounding_dino.GroundingDinoModel


# --------------------------------------------------------------------------
# APE defensivo
# --------------------------------------------------------------------------
def test_ape_missing_deps_raises_diagnostic(monkeypatch):
    from visionmodels.models import ape

    monkeypatch.setattr(ape, "missing_dependencies", lambda: ["detectron2", "ape"])
    m = build("ape", device="cpu")
    with pytest.raises(ape.ApeUnavailableError, match="detectron2"):
        m.load()
    assert m.is_loaded is False


def test_mask_to_rle_roundtrip():
    from pycocotools import mask as mu

    mk = np.zeros((6, 7), bool)
    mk[1:4, 2:5] = True
    rle = mask_to_rle(mk)
    assert rle["size"] == [6, 7]
    dec = mu.decode({"size": rle["size"], "counts": rle["counts"].encode()})
    assert (dec.astype(bool) == mk).all()
