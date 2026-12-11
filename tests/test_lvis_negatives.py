"""Negativas LVIS federadas: amostradas SÓ dentro das `neg_category_ids` oficiais.

Decisão do Gestor (2026-12-10, PREREGISTRATION v2 §4/§9.3): nenhuma negativa
pode vir de fora das `neg_category_ids` oficiais (verificadas como ausentes) nem
coincidir com uma positiva / `not_exhaustive_category_ids`; < K oficiais -> usa
todas, sem inventar negativas.
"""
import copy
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("_fetch_datasets", ROOT / "scripts" / "fetch_datasets.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_fetch_datasets"] = mod
    spec.loader.exec_module(mod)
    return mod


fd = _load()
N_CATS = 1203


def _synthetic_lvis(n_imgs=300, seed=0):
    """LVIS sintético com sobreposições propositais (positiva/not_exhaustive dentro de neg oficial)."""
    rng = np.random.default_rng(seed)
    cats = [{"id": c, "name": f"c{c}", "frequency": "f"} for c in range(1, N_CATS + 1)]
    images, anns = [], []
    aid = 1
    for iid in range(1, n_imgs + 1):
        pos = rng.choice(np.arange(1, N_CATS + 1), size=int(rng.integers(0, 6)), replace=False).tolist()
        n_off = int(rng.integers(0, 40))  # inclui imagens com 0 e com < K oficiais
        official = rng.choice(np.arange(1, N_CATS + 1), size=n_off, replace=False).tolist()
        nonex = rng.choice(np.arange(1, N_CATS + 1), size=int(rng.integers(0, 4)), replace=False).tolist()
        # contaminação deliberada: a regra tem de excluí-las mesmo se o JSON listá-las como negativas
        if pos and official:
            official.append(pos[0])
        if nonex and official:
            official.append(nonex[0])
        images.append({"id": iid, "coco_url": f"http://x/{iid:012d}.jpg", "height": 10, "width": 10,
                       "neg_category_ids": sorted(set(official)), "not_exhaustive_category_ids": nonex})
        for c in pos:
            anns.append({"id": aid, "image_id": iid, "category_id": int(c), "bbox": [0, 0, 2, 2], "area": 4})
            aid += 1
    return {"images": images, "annotations": anns, "categories": cats}


def _pos_by_img(data):
    out = {}
    for a in data["annotations"]:
        out.setdefault(a["image_id"], set()).add(a["category_id"])
    return out


def test_negatives_strictly_within_official_and_disjoint_from_positives():
    data = _synthetic_lvis()
    original = {im["id"]: set(im["neg_category_ids"]) for im in data["images"]}
    pos = _pos_by_img(data)
    stats = fd.apply_official_negatives(data, k_neg=12)
    n_lt_k = 0
    for im in data["images"]:
        iid = im["id"]
        neg = set(im["neg_category_ids"])
        nonex = set(im["not_exhaustive_category_ids"])
        assert neg <= original[iid], "negativa fora das neg_category_ids oficiais"
        assert not (neg & pos.get(iid, set())), "negativa coincide com positiva"
        assert not (neg & nonex), "negativa coincide com not_exhaustive"
        assert len(neg) == len(im["neg_category_ids"]), "duplicatas"
        valid = original[iid] - pos.get(iid, set()) - nonex
        if len(valid) <= 12:
            assert neg == valid  # < K oficiais válidas -> todas, sem inventar
            n_lt_k += int(len(valid) < 12)
        else:
            assert len(neg) == 12
        assert set(im["neg_category_ids_official"]) == original[iid]  # auditoria preservada
    assert stats["n_lt_k"] == n_lt_k and n_lt_k > 0
    assert stats["n_images"] == len(data["images"])


def test_negatives_deterministic_and_seed_dependent():
    a = fd.sample_official_negatives(42, range(100, 160), [101], [102], k_neg=12)
    b = fd.sample_official_negatives(42, list(reversed(range(100, 160))), {101}, (102,), k_neg=12)
    assert a == b and len(a) == 12 and a == sorted(a)
    assert 101 not in a and 102 not in a
    c = fd.sample_official_negatives(42, range(100, 160), [101], [102], k_neg=12, seed=fd.MASTER_SEED + 1)
    assert c != a
    d = fd.sample_official_negatives(43, range(100, 160), [101], [102], k_neg=12)
    assert d != a  # depende do image_id


def test_apply_official_negatives_idempotent():
    data = _synthetic_lvis(n_imgs=50, seed=3)
    fd.apply_official_negatives(data, k_neg=12)
    first = copy.deepcopy(data)
    fd.apply_official_negatives(data, k_neg=12)  # 2ª passada parte de neg_category_ids_official
    assert data == first


def test_fetch_lvis_minival_end_to_end(tmp_path, monkeypatch):
    """fetch_lvis_minival (sem rede) grava o minival com negativas só oficiais."""
    data = _synthetic_lvis(n_imgs=40, seed=7)
    original = {im["id"]: set(im["neg_category_ids"]) for im in data["images"]}
    lvis = tmp_path / "lvis"
    lvis.mkdir(parents=True)
    with zipfile.ZipFile(lvis / "lvis_v1_val.json.zip", "w") as z:
        z.writestr("lvis_v1_val.json", json.dumps(data))
    monkeypatch.setattr(fd, "_download", lambda url, dst: dst.exists())
    fd.fetch_lvis_minival(tmp_path, k_neg=12)
    out = json.loads((lvis / "lvis_v1_minival_val2017.json").read_text(encoding="utf-8"))
    assert out["info"]["neg_sampling"] == "official_neg_only_v2"
    pos = _pos_by_img(out)
    for im in out["images"]:
        neg = set(im["neg_category_ids"])
        assert neg <= original[im["id"]]
        assert not (neg & pos.get(im["id"], set()))
        assert len(neg) <= 12

    # o loader federado consome exatamente essas negativas
    from visionmodels.data.datasets import _load_lvis_federated

    b = _load_lvis_federated(lvis / "lvis_v1_minival_val2017.json", tmp_path / "coco" / "val2017", want_masks=False)
    by_id = {im["id"]: set(im["neg_category_ids"]) for im in out["images"]}
    for s in b.samples:
        assert s.neg_category_ids == by_id[s.image_id]
        assert not (s.neg_category_ids & s.pos_category_ids)
