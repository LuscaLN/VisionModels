"""Ganchos `occlusion:<tier>` e `resolution_native:<sev>` no runner (Fase 3).

Regra de GT pré-registrada (PREREGISTRATION §5.1):
  - oclusão sintética: caixa contra a caixa AMODAL; máscara contra M_vis = M_orig \\ ∪ oclusores;
  - resolution_native: imagem reduzida entregue ao modelo; GT (caixas/máscaras) reescalado.
Usa um modelo-oráculo (prediz exatamente o GT esperado) para provar que o protocolo
de avaliação dá AP = 1 quando — e só quando — o modelo acerta o GT correto.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
from visionmodels.data import load_dataset  # noqa: E402
from visionmodels.degradation import track_a  # noqa: E402
from visionmodels.models.base import Prediction  # noqa: E402

_spec = importlib.util.spec_from_file_location("_rb_occ", ROOT / "scripts" / "run_benchmark.py")
rb = importlib.util.module_from_spec(_spec)
sys.modules["_rb_occ"] = rb
_spec.loader.exec_module(rb)

H, W = 96, 128
# (category_id, xyxy) — ambos >= 32x32 px (elegíveis para oclusor)
OBJS = [(1, (8, 8, 72, 88)), (2, (80, 20, 124, 64))]


def _poly(b):
    x0, y0, x1, y1 = b
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


@pytest.fixture()
def coco(tmp_path):
    import cv2

    imgs = tmp_path / "coco" / "val2017"
    imgs.mkdir(parents=True)
    rng = np.random.default_rng(5)
    arr = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    cv2.imwrite(str(imgs / "000000000001.png"), arr)
    anns = [{"id": i + 1, "image_id": 1, "category_id": c, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
             "area": float((b[2] - b[0]) * (b[3] - b[1])), "iscrowd": 0, "segmentation": _poly(b)}
            for i, (c, b) in enumerate(OBJS)]
    data = {"images": [{"id": 1, "file_name": "000000000001.png", "height": H, "width": W}],
            "annotations": anns,
            "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}]}
    jp = tmp_path / "coco" / "annotations" / "instances_val2017.json"
    jp.parent.mkdir(parents=True)
    jp.write_text(json.dumps(data), encoding="utf-8")
    return load_dataset("coco_val2017", json_path=jp, images_dir=imgs)


class Oracle:
    """Modelo que devolve predições pré-definidas (definidas pelo teste antes do run)."""

    def __init__(self):
        self.pred = None
        self.seen_shapes = []

    def load(self):
        pass

    def encode_text(self, prompts):
        self.prompts = list(prompts)

    def predict(self, image_rgb, prompts, conf_threshold=0.01):
        self.seen_shapes.append(image_rgb.shape)
        return self.pred


def _run(bundle, oracle, cond, out):
    return rb.run_benchmark("oracle", bundle, [cond], out, device="cpu",
                            model_factory=lambda k, d: oracle)["conditions"][cond]


def _pred(boxes, masks):
    return Prediction(np.asarray(boxes, np.float32), np.array([0.9, 0.8]), np.array([0, 1]),
                      masks_rle=[rb._encode_rle(m) for m in masks])


# --------------------------------------------------------------------------
def test_parse_new_conditions():
    for t in ("light", "moderate", "severe"):
        assert rb.parse_condition(f"occlusion:{t}") == ("occlusion", "occlusion", t)
        assert rb.condition_needs_gt(f"occlusion:{t}")
    for s in range(1, 6):
        assert rb.parse_condition(f"resolution_native:{s}") == ("resolution_native", "resolution_native", s)
    assert not rb.condition_needs_gt("resolution:3") and not rb.condition_needs_gt("clean")
    for bad in ("occlusion:extreme", "occlusion:3", "resolution_native:6", "resolution_native:0"):
        with pytest.raises(ValueError):
            rb.parse_condition(bad)
    img = np.zeros((8, 8, 3), np.uint8)
    with pytest.raises(ValueError):
        rb.apply_condition(img, "occlusion:light", 1)  # exige a amostra (GT)


def test_all_phase3_conditions_apply(coco):
    """Toda condição do kit roda no runner (inclui `*:light` da Trilha B, antes quebrado)."""
    s = coco.samples[0]
    img = rb.load_image_rgb(s.path)
    conds = (["clean"] + [f"{a}:{k}" for a in ("low_light", "overexposure", "resolution", "defocus_blur",
                                                "motion_blur", "jpeg") for k in range(1, 6)]
             + [f"{f}:{t}" for f in ("realesrgan", "bsrgan") for t in ("light", "moderate", "severe")]
             + [f"occlusion:{t}" for t in ("light", "moderate", "severe")]
             + [f"resolution_native:{k}" for k in range(1, 6)])
    for c in conds:
        out, ov = rb.apply_condition_with_gt(img, c, s)
        assert out.dtype == np.uint8 and out.ndim == 3
        assert (ov is not None) == rb.condition_needs_gt(c)


def test_occlusion_gt_rule_and_tiers(coco):
    s = coco.samples[0]
    img = rb.load_image_rgb(s.path)
    orig = [rb._decode_rle(r) for r in s.gt_masks_rle]
    ranges = {"light": (0.75, 1.0), "moderate": (0.50, 0.75), "severe": (0.0, 0.50)}
    for tier, (lo, hi) in ranges.items():
        out, ov = rb.apply_condition_with_gt(img, f"occlusion:{tier}", s)
        out2, ov2 = rb.apply_condition_with_gt(img, f"occlusion:{tier}", s)
        assert np.array_equal(out, out2) and ov == ov2            # determinístico
        assert ov["occluded_idx"] == [0, 1]
        assert not np.array_equal(out, img)
        vis = [rb._decode_rle(r) for r in ov["masks_rle"]]
        for v, m in zip(vis, orig):
            assert not (v & ~m).any()                             # M_vis ⊆ M_orig
        # tier alvo (objetos isolados; oclusor de um pode tocar o outro só marginalmente)
        assert lo - 0.05 <= ov["visible_ratio_mean"] <= hi + 0.05, (tier, ov["visible_ratio_mean"])
    # pixels fora de todos os oclusores ficam intactos e a imagem original não é mutada
    assert np.array_equal(img, rb.load_image_rgb(s.path))


def test_occlusion_skips_small_objects():
    import types

    img = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    small = np.zeros((64, 64), bool); small[2:12, 2:12] = True   # 100 px < 32x32
    s = types.SimpleNamespace(image_id=9, gt_masks_rle=[rb._encode_rle(small), None])
    out, ov = rb.occlude_sample(img, s, "severe")
    assert ov["occluded_idx"] == [] and ov["visible_ratio_mean"] is None
    assert np.array_equal(out, img) and ov["masks_rle"][1] is None
    assert np.array_equal(rb._decode_rle(ov["masks_rle"][0]), small)


def test_occlusion_eval_amodal_box_visible_mask(coco, tmp_path):
    s = coco.samples[0]
    img = rb.load_image_rgb(s.path)
    cond = "occlusion:severe"
    _, ov = rb.apply_condition_with_gt(img, cond, s)
    vis = [rb._decode_rle(r) for r in ov["masks_rle"]]
    orig = [rb._decode_rle(r) for r in s.gt_masks_rle]
    amodal = s.gt_boxes_xyxy

    o = Oracle()
    o.pred = _pred(amodal, vis)                       # caixa amodal + máscara visível
    m = _run(coco, o, cond, tmp_path / "a")
    assert m["bbox"]["mAP"] == pytest.approx(1.0)
    assert m["mask"]["mask_AP"] == pytest.approx(1.0)

    o2 = Oracle()
    o2.pred = _pred(amodal, orig)                     # máscara AMODAL não é o GT de segmentação
    m2 = _run(coco, o2, cond, tmp_path / "b")
    assert m2["bbox"]["mAP"] == pytest.approx(1.0)
    assert m2["mask"]["mask_AP"] < 0.5

    # o cache guarda o override -> métricas recomputáveis offline (sem GPU)
    from visionmodels.eval import cache_io

    cache = next((tmp_path / "a").rglob("*.jsonl.zst"))
    rec = next(iter(cache_io.read_jsonl_zst(cache)))
    assert rec["gt_override"]["kind"] == "occlusion" and len(rec["gt_override"]["masks_rle"]) == 2
    done = json.loads(next((tmp_path / "a").rglob("*.done")).read_text(encoding="utf-8"))
    assert done["occlusion_visible_ratio_mean"] < 0.55


def test_resolution_native_eval_rescaled_gt(coco, tmp_path):
    s = coco.samples[0]
    img = rb.load_image_rgb(s.path)
    cond = "resolution_native:3"                      # fator 4
    small, ov = rb.apply_condition_with_gt(img, cond, s)
    f = track_a.RESOLUTION_FACTOR[2]
    assert small.shape[:2] == (H // f, W // f) == tuple(ov["size"])
    assert ov["scale"] == [(W // f) / W, (H // f) / H]

    orig = [rb._decode_rle(r) for r in s.gt_masks_rle]
    gb, gm = rb.rescale_gt(s.gt_boxes_xyxy, orig, ov)
    np.testing.assert_allclose(gb, s.gt_boxes_xyxy / f, atol=1e-4)
    assert all(mm.shape == small.shape[:2] for mm in gm)

    o = Oracle()
    o.pred = _pred(gb, gm)                            # predições na grade REDUZIDA
    m = _run(coco, o, cond, tmp_path / "a")
    assert o.seen_shapes == [small.shape]             # o modelo viu a imagem nativa reduzida
    assert m["bbox"]["mAP"] == pytest.approx(1.0)
    assert m["mask"]["mask_AP"] == pytest.approx(1.0)
    assert "iqa" not in m                             # shapes diferentes: sem PSNR/SSIM

    o2 = Oracle()
    o2.pred = _pred(s.gt_boxes_xyxy, gm)              # caixas na grade original: erradas
    m2 = _run(coco, o2, cond, tmp_path / "b")
    assert m2["bbox"]["mAP"] < 0.5


def test_run_tag_separates_summaries(coco, tmp_path):
    o = Oracle()
    o.pred = Prediction(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    a = rb.run_benchmark("oracle", coco, ["clean"], tmp_path, device="cpu", model_factory=lambda k, d: o)
    b = rb.run_benchmark("oracle", coco, ["resolution_native:1"], tmp_path, device="cpu",
                         model_factory=lambda k, d: o, run_tag="abl")
    assert Path(a["summary_path"]).name == "summary_shard0of1.json"
    assert Path(b["summary_path"]).name == "summary_abl_shard0of1.json"
    assert Path(a["summary_path"]).exists() and Path(b["summary_path"]).exists()
