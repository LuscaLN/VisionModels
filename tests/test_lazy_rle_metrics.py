"""Avaliação lazy de máscaras RLE (job #5828: OOM em 32 GB ao decodificar tudo).

Prova que as métricas dão resultados BIT-IDÊNTICOS com máscaras `np.ndarray` bool
ou RLE dicts COCO, e que `_build_eval_images` mantém as máscaras como RLE (nenhum
ndarray HxW materializado por imagem).
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from visionmodels.eval import cache_io
from visionmodels.eval import calibration as cal
from visionmodels.eval import metrics_det_seg as M

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_rb_lazy", ROOT / "scripts" / "run_benchmark.py")
rb = importlib.util.module_from_spec(_spec)
sys.modules["_rb_lazy"] = rb
_spec.loader.exec_module(rb)

H, W = 60, 80


def _rand_mask(rng):
    m = np.zeros((H, W), bool)
    x0, y0 = rng.integers(0, W - 10), rng.integers(0, H - 10)
    x1, y1 = rng.integers(x0 + 3, W + 1), rng.integers(y0 + 3, H + 1)
    m[y0:y1, x0:x1] = True
    m &= rng.random((H, W)) > 0.08          # bordas irregulares (boundary-IoU não trivial)
    if rng.random() < 0.05:
        m[:] = False                        # máscara vazia (mask2box -> [0,0,0,0])
    return m


def _box(m):
    bb = M.mask_to_bbox(m)
    if bb is None:
        return [0.0, 0.0, 1.0, 1.0]
    x, y, w, h = bb
    return [float(x), float(y), float(x + w), float(y + h)]


def _perturb(m, rng):
    k = int(rng.integers(-3, 4))
    return np.roll(np.roll(m, k, axis=0), int(rng.integers(-3, 4)), axis=1)


def _dataset(seed=0, n_img=6):
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n_img):
        g = int(rng.integers(1, 5))
        gm = [_rand_mask(rng) for _ in range(g)]
        gc = rng.integers(1, 4, size=g)
        dm, dc = [], []
        for k in range(g):
            dm.append(_perturb(gm[k], rng)); dc.append(gc[k])
        for _ in range(int(rng.integers(0, 4))):           # falsos positivos
            dm.append(_rand_mask(rng)); dc.append(int(rng.integers(1, 4)))
        images.append({
            "image_id": i,
            "gt_boxes": np.asarray([_box(m) for m in gm], np.float32),
            "gt_cats": np.asarray(gc, np.int64),
            "gt_masks": gm,
            "dt_boxes": np.asarray([_box(m) for m in dm], np.float32),
            "dt_scores": rng.random(len(dm)).astype(np.float32),
            "dt_cats": np.asarray(dc, np.int64),
            "dt_masks": dm,
            "pos_cats": set(gc.tolist()), "neg_cats": {3},
        })
    return images


def _as_rle(images):
    out = []
    for im in images:
        im2 = dict(im)
        im2["gt_masks"] = [rb._encode_rle(m) for m in im["gt_masks"]]
        im2["dt_masks"] = [rb._encode_rle(m) for m in im["dt_masks"]]
        out.append(im2)
    return out


def _same(a, b):
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.fixture(scope="module")
def pair():
    nd = _dataset()
    return nd, _as_rle(nd)


def test_to_mask_accepts_ndarray_and_rle():
    m = _rand_mask(np.random.default_rng(1))
    assert M._to_mask(m) is m                                  # bool: sem cópia
    r = rb._encode_rle(m)
    np.testing.assert_array_equal(M._to_mask(r), m)
    r_bytes = {"size": r["size"], "counts": r["counts"].encode("ascii")}
    np.testing.assert_array_equal(M._to_mask(r_bytes), m)


@pytest.mark.parametrize("sim", ["box", "mask", "boundary", "mask2box"])
def test_average_precision_bit_identical(pair, sim):
    nd, rle = pair
    a = M.average_precision(nd, sim)
    b = M.average_precision(rle, sim)
    _same(a, b)
    assert a["AP"] == b["AP"] and a["AP50"] == b["AP50"] and a["AP75"] == b["AP75"]
    if sim != "box":
        assert 0.0 < a["AP"] < 1.0                             # caso não trivial


def test_average_precision_federated_bit_identical(pair):
    nd, rle = pair
    _same(M.average_precision(nd, "mask", federated=True), M.average_precision(rle, "mask", federated=True))


@pytest.mark.parametrize("iou_type,m2b", [("segm", False), ("bbox", True), ("bbox", False)])
def test_coco_eval_bit_identical(pair, iou_type, m2b):
    nd, rle = pair
    _same(M.coco_eval(nd, iou_type, use_mask2box=m2b), M.coco_eval(rle, iou_type, use_mask2box=m2b))


def test_trilayer_recall_bit_identical(pair):
    nd, rle = pair
    for thr in (0.5, 0.75):
        a = M.trilayer_recall(nd, iou_thr=thr, score_thr=0.1)
        b = M.trilayer_recall(rle, iou_thr=thr, score_thr=0.1)
        _same(a, b)
        assert a["recall_mask"] is not None


def test_d_ece_mask_similarity_bit_identical(pair):
    nd, rle = pair
    _same(cal.d_ece(nd, similarity="mask"), cal.d_ece(rle, similarity="mask"))


def test_rescale_gt_rle_matches_bool():
    rng = np.random.default_rng(3)
    ms = [_rand_mask(rng) for _ in range(3)]
    ov = {"scale": [0.25, 0.25], "size": [H // 4, W // 4]}
    b1, m1 = rb.rescale_gt(np.zeros((3, 4)), ms, ov)
    b2, m2 = rb.rescale_gt(np.zeros((3, 4)), [rb._encode_rle(m) for m in ms], ov)
    np.testing.assert_array_equal(b1, b2)
    assert all(isinstance(r, dict) for r in m2)
    for a, r in zip(m1, m2):
        np.testing.assert_array_equal(a, rb._decode_rle(r))


# --------------------------------------------------------------------------
# _build_eval_images: máscaras ficam RLE (lazy), métricas idênticas ao caminho decodificado
# --------------------------------------------------------------------------
def _bundle_and_cache(tmp_path, nd, override=None):
    samples, recs = [], []
    cats = sorted({int(c) for im in nd for c in np.concatenate([im["gt_cats"], im["dt_cats"]])})
    for im in nd:
        samples.append(types.SimpleNamespace(
            image_id=im["image_id"], gt_boxes_xyxy=im["gt_boxes"], gt_category_ids=im["gt_cats"],
            gt_masks_rle=[rb._encode_rle(m) for m in im["gt_masks"]],
            pos_category_ids=im["pos_cats"], neg_category_ids=im["neg_cats"]))
        rec = {"image_id": im["image_id"], "boxes_xyxy": im["dt_boxes"].tolist(),
               "scores": im["dt_scores"].tolist(),
               "category_ids": [cats.index(int(c)) for c in im["dt_cats"]],
               "masks_rle": [rb._encode_rle(m) for m in im["dt_masks"]]}
        if override is not None:
            rec["gt_override"] = override
        recs.append(rec)
    path = tmp_path / "c.jsonl.zst"
    cache_io.write_jsonl_zst(path, recs)
    bundle = types.SimpleNamespace(samples=samples, has_masks=True, federated=False, freq_by_cat=None,
                                   eval_protocol="ap", iou_eval=None)
    return bundle, cats, path


def test_build_eval_images_keeps_rle(tmp_path, pair):
    nd, _ = pair
    bundle, cats, path = _bundle_and_cache(tmp_path, nd)
    imgs = rb._build_eval_images(bundle, cats, path, {im["image_id"] for im in nd})
    assert len(imgs) == len(nd)
    n_masks = 0
    for im in imgs:
        for key in ("gt_masks", "dt_masks"):
            assert all(isinstance(m, dict) and "counts" in m for m in im[key])   # nenhum ndarray
            n_masks += len(im[key])
    assert n_masks == sum(len(im["gt_masks"]) + len(im["dt_masks"]) for im in nd)

    decoded = [dict(im, gt_masks=[M._to_mask(m) for m in im["gt_masks"]],
                    dt_masks=[M._to_mask(m) for m in im["dt_masks"]]) for im in imgs]
    for sim in ("box", "mask", "boundary", "mask2box"):
        _same(M.average_precision(imgs, sim), M.average_precision(decoded, sim))
    _same(M.trilayer_recall(imgs), M.trilayer_recall(decoded))
    _same(M.coco_eval(imgs, "segm"), M.coco_eval(decoded, "segm"))

    out = rb.compute_condition_metrics(bundle, cats, path, {im["image_id"] for im in nd})
    assert set(out["mask"]) == {"mask_AP", "boundary_AP", "mask2box_AP"}


def test_build_eval_images_resolution_native_rle(tmp_path, pair):
    nd, _ = pair
    ov = {"kind": "resolution_native", "severity": 2, "scale": [0.5, 0.5], "size": [H // 2, W // 2]}
    bundle, cats, path = _bundle_and_cache(tmp_path, nd, override=ov)
    imgs = rb._build_eval_images(bundle, cats, path, {im["image_id"] for im in nd})
    for im, ref in zip(imgs, nd):
        assert all(isinstance(m, dict) and list(m["size"]) == [H // 2, W // 2] for m in im["gt_masks"])
        _, expect = rb.rescale_gt(ref["gt_boxes"], ref["gt_masks"], ov)
        for r, e in zip(im["gt_masks"], expect):
            np.testing.assert_array_equal(M._to_mask(r), e)


def test_rle_footprint_far_below_decoded(pair):
    """Proxy de memória: RLE (~bytes de counts) << HxW bool por máscara."""
    _, rle = pair
    ms = [m for im in rle for m in im["gt_masks"] + im["dt_masks"]]
    rle_bytes = sum(len(m["counts"]) for m in ms)
    assert rle_bytes * 5 < len(ms) * H * W
