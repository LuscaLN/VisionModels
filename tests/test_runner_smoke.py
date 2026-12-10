"""Testes da Fase 2B — loaders de datasets + runner end-to-end com resume.

Usa COCO/LVIS sintéticos (JSON + PNGs minúsculos em tmp) e um modelo *dummy*
determinístico (sem baixar pesos). Valida o formato dos samples, o protocolo
federado, o cache .jsonl.zst, o --resume (não recomputa) e o summary.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from visionmodels.data import load_dataset  # noqa: E402
from visionmodels.models.base import Prediction  # noqa: E402

# importa scripts/run_benchmark.py como módulo
_spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "scripts" / "run_benchmark.py")
run_benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_benchmark)


# ==========================================================================
# Fixtures: datasets sintéticos
# ==========================================================================
def _write_png(path: Path, h=48, w=48):
    import cv2
    rng = np.random.default_rng(abs(hash(path.name)) % (2**32))
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)


def _coco_json(tmp_path: Path, n_imgs=6):
    imgs_dir = tmp_path / "coco" / "val2017"
    images, anns = [], []
    aid = 1
    for i in range(1, n_imgs + 1):
        fn = f"{i:012d}.jpg"
        _write_png(imgs_dir / fn)
        images.append({"id": i, "file_name": fn, "height": 48, "width": 48})
        # densidade variável -> estratos distintos
        for k in range((i % 3) + 1):
            anns.append({"id": aid, "image_id": i, "category_id": 1 + (k % 2),
                         "bbox": [5 + k, 5, 15, 15], "area": 225, "iscrowd": 0})
            aid += 1
    data = {"images": images,
            "annotations": anns,
            "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}]}
    jp = tmp_path / "coco" / "annotations" / "instances_val2017.json"
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(data), encoding="utf-8")
    return jp, imgs_dir


def _lvis_json(tmp_path: Path, n_imgs=4):
    imgs_dir = tmp_path / "coco" / "val2017"
    images, anns = [], []
    aid = 1
    for i in range(1, n_imgs + 1):
        fn = f"{i:012d}.jpg"
        _write_png(imgs_dir / fn)
        images.append({"id": i, "coco_url": f"http://x/{fn}", "height": 48, "width": 48,
                       "neg_category_ids": [3], "not_exhaustive_category_ids": []})
        anns.append({"id": aid, "image_id": i, "category_id": 1,
                     "bbox": [5, 5, 15, 15], "area": 225})
        aid += 1
    data = {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "cat", "frequency": "f"},
                           {"id": 2, "name": "rare_thing", "frequency": "r"},
                           {"id": 3, "name": "common_thing", "frequency": "c"}]}
    jp = tmp_path / "lvis" / "lvis_v1_minival_val2017.json"
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(data), encoding="utf-8")
    return jp, imgs_dir


# ==========================================================================
# Modelo dummy determinístico
# ==========================================================================
class DummyModel:
    def __init__(self):
        self.key = "dummy"
        self.predict_calls = 0
        self.loaded = False

    def load(self):
        self.loaded = True

    def encode_text(self, prompts):
        self.n_prompts = len(prompts)

    def predict(self, image_rgb, prompts, conf_threshold=0.01):
        self.predict_calls += 1
        h, w = image_rgb.shape[:2]
        # detecção determinística: caixa fixa, categoria do 1º prompt
        return Prediction(
            boxes_xyxy=np.array([[5, 5, 20, 20]], float),
            scores=np.array([0.9]),
            category_ids=np.array([0]),
        )


# ==========================================================================
# 1. Loaders
# ==========================================================================
def test_load_coco_format(tmp_path):
    jp, imgs = _coco_json(tmp_path)
    b = load_dataset("coco_val2017", json_path=jp, images_dir=imgs)
    assert b.name == "coco_val2017" and not b.federated
    assert len(b) == 6
    s = b.samples[0]
    assert s.gt_boxes_xyxy.shape[1] == 4
    # bbox xywh [5,5,15,15] -> xyxy [5,5,20,20]
    assert list(s.gt_boxes_xyxy[0]) == [5, 5, 20, 20]
    # COCO exaustivo: pos ∪ neg cobre todas as categorias
    assert s.pos_category_ids | s.neg_category_ids == {1, 2}
    assert b.id_to_name[1] == "person"


def test_load_lvis_federated(tmp_path):
    jp, imgs = _lvis_json(tmp_path)
    b = load_dataset("lvis_minival_federated", json_path=jp, images_dir=imgs)
    assert b.federated is True
    s = b.samples[0]
    assert s.pos_category_ids == {1}
    assert s.neg_category_ids == {3}            # negativa do manifesto
    assert s.query_category_ids == [1, 3]       # pos ∪ neg (cat 2 NÃO avaliada)
    assert b.freq_by_cat == {1: "f", 2: "r", 3: "c"}


def test_stratified_sampling_deterministic(tmp_path):
    jp, imgs = _coco_json(tmp_path, n_imgs=6)
    b1 = load_dataset("coco_val2017", json_path=jp, images_dir=imgs, max_images=4)
    b2 = load_dataset("coco_val2017", json_path=jp, images_dir=imgs, max_images=4)
    ids1 = [s.image_id for s in b1.samples]
    ids2 = [s.image_id for s in b2.samples]
    assert len(ids1) == 4
    assert ids1 == ids2                         # determinístico


# ==========================================================================
# 2. Condições de degradação
# ==========================================================================
def test_parse_and_apply_condition():
    assert run_benchmark.parse_condition("clean") == ("clean", "clean", None)
    assert run_benchmark.parse_condition("jpeg:2") == ("track_a", "jpeg", 2)
    assert run_benchmark.parse_condition("realesrgan:moderate") == ("track_b", "realesrgan", "moderate")
    img = np.full((48, 48, 3), 128, np.uint8)
    assert run_benchmark.apply_condition(img, "clean", 1) is img
    deg = run_benchmark.apply_condition(img, "jpeg:5", 1)
    assert deg.shape == img.shape and deg.dtype == np.uint8
    deg_b = run_benchmark.apply_condition(img, "realesrgan:moderate", 1)
    assert deg_b.shape == img.shape


# ==========================================================================
# 3. Runner end-to-end + resume
# ==========================================================================
def test_run_benchmark_end_to_end_and_resume(tmp_path):
    jp, imgs = _lvis_json(tmp_path, n_imgs=4)
    bundle = load_dataset("lvis_minival_federated", json_path=jp, images_dir=imgs)
    dummy = DummyModel()
    out = tmp_path / "out"
    conds = ["clean", "jpeg:2"]

    summary = run_benchmark.run_benchmark(
        "dummy", bundle, conds, out, model_factory=lambda k, dev: dummy, device="cpu",
    )
    # cache .zst e summary.json existem
    cache = out / "dummy" / bundle.name / "clean" / "shard0of1.jsonl.zst"
    done = out / "dummy" / bundle.name / "clean" / "shard0of1.done"
    assert cache.exists() and done.exists()
    assert Path(summary["summary_path"]).exists()
    assert set(summary["conditions"].keys()) == {"clean", "jpeg:2"}
    assert "mAP" in summary["conditions"]["clean"]["bbox"]
    assert "lvis_federated" in summary["conditions"]["clean"]
    assert summary["conditions"]["clean"]["recomputed"] is True

    calls_after_first = dummy.predict_calls
    assert calls_after_first == 4 * 2            # 4 imgs × 2 condições

    # --resume: não recomputa (predict não é chamado de novo)
    summary2 = run_benchmark.run_benchmark(
        "dummy", bundle, conds, out, resume=True,
        model_factory=lambda k, dev: dummy, device="cpu",
    )
    assert dummy.predict_calls == calls_after_first          # inalterado
    assert summary2["conditions"]["clean"]["recomputed"] is False


def test_sharding_partitions_samples(tmp_path):
    jp, imgs = _coco_json(tmp_path, n_imgs=6)
    bundle = load_dataset("coco_val2017", json_path=jp, images_dir=imgs)
    s0 = run_benchmark.shard_samples(bundle.samples, 0, 3)
    s1 = run_benchmark.shard_samples(bundle.samples, 1, 3)
    s2 = run_benchmark.shard_samples(bundle.samples, 2, 3)
    allids = {s.image_id for s in s0 + s1 + s2}
    assert allids == {s.image_id for s in bundle.samples}     # partição completa
    assert len(s0) + len(s1) + len(s2) == len(bundle.samples)


# ==========================================================================
# 4. LVIS federado: prompts por imagem (pos ∪ neg), não o vocabulário inteiro
# ==========================================================================
class RecordingModel(DummyModel):
    def __init__(self):
        super().__init__()
        self.seen_prompts = []

    def predict(self, image_rgb, prompts, conf_threshold=0.01):
        self.seen_prompts.append(list(prompts))
        self.predict_calls += 1
        # índice local 0 (acerta a classe positiva) e último índice local
        return Prediction(
            boxes_xyxy=np.array([[5, 5, 20, 20], [30, 30, 40, 40]], float),
            scores=np.array([0.9, 0.5]),
            category_ids=np.array([0, len(prompts) - 1]),
        )


def test_federated_passes_only_per_image_prompts(tmp_path):
    from visionmodels.eval import cache_io

    jp, imgs = _lvis_json(tmp_path, n_imgs=4)
    bundle = load_dataset("lvis_minival_federated", json_path=jp, images_dir=imgs)
    assert len(bundle.id_to_name) == 3
    model = RecordingModel()
    out = tmp_path / "out"
    summary = run_benchmark.run_benchmark(
        "dummy", bundle, ["clean"], out, model_factory=lambda k, d: model, device="cpu",
    )
    # só pos ∪ neg = {cat, common_thing}; nunca as 3 classes
    assert len(model.seen_prompts) == 4
    for p, s in zip(model.seen_prompts, bundle.samples):
        assert len(p) == len(s.query_category_ids) == 2
        assert p == ["cat", "common_thing"]

    # cache em espaço do dataset (índice local 1 -> category_id 3)
    cache = out / "dummy" / bundle.name / "clean" / "shard0of1.jsonl.zst"
    recs = list(cache_io.read_jsonl_zst(cache))
    assert len(recs) == 4
    for r in recs:
        assert r["cat_id_space"] == "dataset"
        assert r["category_ids"] == [1, 3]

    # métricas calculadas a partir do cache
    c = summary["conditions"]["clean"]
    assert c["bbox"]["mAP"] > 0
    assert "lvis_federated" in c
    assert "query_presence" in json.dumps(c)


def test_non_federated_keeps_global_prompts(tmp_path):
    jp, imgs = _coco_json(tmp_path, n_imgs=3)
    bundle = load_dataset("coco_val2017", json_path=jp, images_dir=imgs)
    model = RecordingModel()
    run_benchmark.run_benchmark(
        "dummy", bundle, ["clean"], tmp_path / "out", model_factory=lambda k, d: model, device="cpu",
    )
    assert all(p == ["person", "dog"] for p in model.seen_prompts)
