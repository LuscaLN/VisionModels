"""Loader Tri-Layer (Occluded/Separated COCO) a partir de .pkl no esquema REAL.

Esquema observado no Sauron (2026-12-10): list de registros
  [file_name, class_name, aux_int, bbox, {'size': [h, w], 'counts': bytes}]
com bbox xywh no occluded_coco e xyxy no separated_coco.
"""
import json
import pickle

import numpy as np
import pytest
from pycocotools import mask as mask_utils

from visionmodels.data import load_dataset
from visionmodels.data.datasets import COCO80, coco_categories
from visionmodels.eval.metrics_det_seg import trilayer_recall


def _rle(h, w, box_xyxy):
    m = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = (int(v) for v in box_xyxy)
    m[y0:y1, x0:x1] = 1
    r = mask_utils.encode(np.asfortranarray(m))
    return {"size": [int(r["size"][0]), int(r["size"][1])], "counts": r["counts"]}  # counts: bytes


def _write_pkl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(records, f)


@pytest.fixture()
def root(tmp_path):
    # occluded: xywh ; separated: xyxy (como os .pkl oficiais)
    occ = [
        ["000000000139.jpg", "person", 8, [10.0, 20.0, 30.0, 40.0], _rle(100, 120, (10, 20, 40, 60))],
        ["000000000139.jpg", "tv", 1, [50.0, 10.0, 20.0, 20.0], _rle(100, 120, (50, 10, 70, 30))],
        ["000000000285.jpg", "bear", 0, [5.0, 5.0, 50.0, 60.0], _rle(80, 90, (5, 5, 55, 65))],
    ]
    sep = [
        ["000000000632.jpg", "couch", 1, [1.0, 2.0, 60.0, 50.0], _rle(64, 64, (1, 2, 60, 50))],
        ["000000000632.jpg", "bed", 3, [10.0, 10.0, 40.0, 30.0], _rle(64, 64, (10, 10, 40, 30))],
    ]
    _write_pkl(tmp_path / "trilayer" / "occluded_coco.pkl", occ)
    _write_pkl(tmp_path / "trilayer" / "separated_coco.pkl", sep)
    return tmp_path


def test_occluded_pkl_xywh_to_xyxy(root):
    b = load_dataset("occluded_coco", data_root=root)
    assert b.name == "occluded_coco"
    assert b.eval_protocol == "trilayer_recall" and b.iou_eval == 0.75
    assert not b.federated and b.has_masks
    assert len(b) == 2
    s = {x.image_id: x for x in b.samples}
    s139 = s[139]
    assert s139.path.replace("\\", "/").endswith("coco/val2017/000000000139.jpg")
    assert (s139.height, s139.width) == (100, 120)
    np.testing.assert_allclose(s139.gt_boxes_xyxy[0], [10, 20, 40, 60])
    np.testing.assert_allclose(s139.gt_boxes_xyxy[1], [50, 10, 70, 30])
    assert s139.gt_category_ids.tolist() == [1, 72]  # person, tv (ids oficiais COCO)
    assert s139.pos_category_ids == {1, 72} and s139.neg_category_ids == set()
    # vocabulário de consulta = 80 classes COCO (GT parcial, não federado)
    assert len(b.id_to_name) == 80


def test_separated_pkl_is_xyxy_and_masks_decode(root):
    b = load_dataset("separated_coco", data_root=root)
    (s,) = b.samples
    assert s.image_id == 632
    np.testing.assert_allclose(s.gt_boxes_xyxy[0], [1, 2, 60, 50])
    assert s.gt_category_ids.tolist() == [63, 65]  # couch, bed
    rle = s.gt_masks_rle[0]
    assert isinstance(rle["counts"], str) and rle["size"] == [64, 64]
    m = mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")})
    assert m.sum() == (60 - 1) * (50 - 2)


def test_no_masks_option(root):
    b = load_dataset("occluded_coco", data_root=root, want_masks=False)
    assert all(s.gt_masks_rle is None for s in b.samples)


def test_categories_from_instances_json(root):
    ann = root / "coco" / "annotations"
    ann.mkdir(parents=True)
    cats = [{"id": i, "name": n} for i, n in COCO80.items()]
    (ann / "instances_val2017.json").write_text(json.dumps({"categories": cats}), encoding="utf-8")
    assert coco_categories(ann / "instances_val2017.json") == COCO80
    b = load_dataset("occluded_coco", data_root=root)
    assert b.id_to_name == COCO80


def test_json_fallback_when_no_pkl(tmp_path):
    tri = tmp_path / "trilayer"
    tri.mkdir(parents=True)
    data = {
        "images": [{"id": 139, "file_name": "000000000139.jpg", "height": 100, "width": 120}],
        "annotations": [{"image_id": 139, "category_id": 1, "bbox": [10, 20, 30, 40],
                         "segmentation": [[10, 20, 40, 20, 40, 60, 10, 60]]}],
        "categories": [{"id": i, "name": n} for i, n in COCO80.items()],
    }
    (tri / "occluded_coco.json").write_text(json.dumps(data), encoding="utf-8")
    b = load_dataset("occluded_coco", data_root=tmp_path)
    assert b.eval_protocol == "trilayer_recall" and not b.federated
    assert b.samples[0].neg_category_ids == set()
    np.testing.assert_allclose(b.samples[0].gt_boxes_xyxy[0], [10, 20, 40, 60])


def test_unknown_class_raises(tmp_path):
    _write_pkl(tmp_path / "trilayer" / "occluded_coco.pkl",
               [["000000000001.jpg", "unicorn", 0, [0, 0, 1, 1], _rle(4, 4, (0, 0, 1, 1))]])
    with pytest.raises(KeyError):
        load_dataset("occluded_coco", data_root=tmp_path)


def test_max_images_deterministic(root):
    a = load_dataset("occluded_coco", data_root=root, max_images=1)
    b = load_dataset("occluded_coco", data_root=root, max_images=1)
    assert [s.image_id for s in a.samples] == [s.image_id for s in b.samples]
    assert len(a) == 1


def test_trilayer_recall_metric():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    images = [{
        "gt_boxes": gt, "gt_cats": np.array([1, 2]),
        "dt_boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30], [20, 20, 30, 30]], np.float32),
        "dt_scores": np.array([0.9, 0.2, 0.8]),     # 2a det abaixo do score_thr
        "dt_cats": np.array([1, 2, 3]),             # 3a det com classe errada
    }]
    r = trilayer_recall(images, iou_thr=0.75, score_thr=0.3)
    assert r["n_objects"] == 2
    assert r["recall_box"] == pytest.approx(0.5)
    assert r["recall_mask"] is None
