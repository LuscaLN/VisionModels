"""Agregador offline da Fase 3 (`scripts/eval_phase3_caches.py`).

Um run sintético (LVIS federado + COCO com máscaras RLE e `gt_override` de oclusão +
Tri-Layer) é gravado duas vezes: como um único shard (`shard0of1`) e particionado em 3
(`shard{0,1,2}of3`, mesma partição `i % n` do runner). O agregador deve produzir
métricas IDÊNTICAS nos dois casos — e idênticas a `compute_condition_metrics` sobre o
cache único — além da média de IQA ponderada igual à de todas as imagens.
"""
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from visionmodels.eval import cache_io  # noqa: E402
from visionmodels.eval.iqa import summarize_iqa  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load("eval_phase3_caches", "scripts/eval_phase3_caches.py")
rb = ev.rb

H = W = 40
MODEL = "dummy"
MAIN_CONDS = ["clean", "low_light:1", "low_light:3", "jpeg:2", "resolution:4",
              "realesrgan:moderate", "bsrgan:light"]
TRI_CONDS = ["clean", "low_light:3", "realesrgan:moderate"]
ABL_CONDS = ["occlusion:moderate", "resolution_native:2"]
SHARD_KEYS = {"shards_found", "num_shards_expected", "missing_shards", "other_shard_sets"}
# agregados ponderados dos .done (soma em ordem diferente): conferidos com approx(rel=1e-12)
APPROX_KEYS = {"iqa", "occlusion_visible_ratio_mean"}


# --------------------------------------------------------------------------
# Dados sintéticos
# --------------------------------------------------------------------------
def _rect_mask(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def _make_bundle(name, n_img, cats, rng, federated=False, protocol="ap", masks=True):
    samples = []
    for i in range(n_img):
        g = int(rng.integers(1, 4))
        boxes, gcats, rles = [], [], []
        for _ in range(g):
            x0, y0 = int(rng.integers(0, 22)), int(rng.integers(0, 22))
            x1, y1 = x0 + int(rng.integers(8, 17)), y0 + int(rng.integers(8, 17))
            boxes.append([x0, y0, x1, y1])
            gcats.append(int(rng.choice(cats)))
            rles.append(rb._encode_rle(_rect_mask(x0, y0, x1, y1)))
        pos = set(gcats) if federated else set()
        neg = ({int(c) for c in cats if c not in pos} if federated else set())
        samples.append(types.SimpleNamespace(
            image_id=100 + i, path="", width=W, height=H,
            gt_boxes_xyxy=np.asarray(boxes, np.float32), gt_category_ids=np.asarray(gcats, np.int64),
            gt_masks_rle=rles if masks else None, pos_category_ids=pos, neg_category_ids=neg,
            query_category_ids=sorted(pos | neg)))
    return types.SimpleNamespace(
        name=name, samples=samples, id_to_name={c: f"c{c}" for c in cats}, has_masks=masks,
        federated=federated, freq_by_cat=({c: "rcf"[k % 3] for k, c in enumerate(cats)} if federated else None),
        eval_protocol=protocol, iou_eval=(0.75 if protocol == "trilayer_recall" else None))


def _record(sample, bundle, cond, rng, with_masks):
    """Detecções ruidosas a partir do GT (+ falsos positivos), por condição."""
    cats = sorted(bundle.id_to_name)
    jitter = {"clean": 1.0}.get(cond, 3.0)
    boxes, scores, cids, rles = [], [], [], []
    for b, c in zip(sample.gt_boxes_xyxy, sample.gt_category_ids):
        if rng.random() < 0.15:
            continue  # FN
        bb = np.clip(b + rng.normal(0, jitter, 4), 0, W - 1)
        bb = [float(min(bb[0], bb[2] - 2)), float(min(bb[1], bb[3] - 2)), float(bb[2]), float(bb[3])]
        boxes.append(bb); scores.append(float(rng.uniform(0.2, 0.99))); cids.append(int(c))
        x0, y0, x1, y1 = (int(round(v)) for v in bb)
        rles.append(rb._encode_rle(_rect_mask(x0, y0, max(x1, x0 + 1), max(y1, y0 + 1))))
    for _ in range(int(rng.integers(0, 3))):  # FPs
        x0, y0 = int(rng.integers(0, 30)), int(rng.integers(0, 30))
        boxes.append([x0, y0, x0 + 8.0, y0 + 8.0]); scores.append(float(rng.uniform(0.01, 0.6)))
        cids.append(int(rng.choice(cats))); rles.append(rb._encode_rle(_rect_mask(x0, y0, x0 + 8, y0 + 8)))
    rec = {"image_id": sample.image_id, "model": MODEL, "boxes_xyxy": [[round(v, 3) for v in b] for b in boxes],
           "scores": [round(s, 5) for s in scores]}
    if bundle.federated:
        rec["category_ids"] = cids
        rec["cat_id_space"] = "dataset"
    else:
        rec["category_ids"] = [cats.index(c) for c in cids]   # índice do prompt
    if with_masks:
        rec["masks_rle"] = rles
    if cond.startswith("occlusion:"):
        vis = []
        for r in sample.gt_masks_rle:
            m = rb._decode_rle(r).copy()
            m[:, : W // 4] = False                             # oclusor sintético
            vis.append(rb._encode_rle(m))
        rec["gt_override"] = {"kind": "occlusion", "tier": cond.split(":")[1], "masks_rle": vis,
                              "occluded_idx": list(range(len(vis))),
                              "visible_ratio_mean": float(rng.uniform(0.5, 0.75))}
    elif cond.startswith("resolution_native:"):
        rec["gt_override"] = {"kind": "resolution_native", "severity": 2, "scale": [0.5, 0.5],
                              "size": [H // 2, W // 2]}
        rec["boxes_xyxy"] = [[v * 0.5 for v in b] for b in rec["boxes_xyxy"]]
        rec.pop("masks_rle", None)
    return rec


def _iqa_values(n, rng, cond):
    p = rng.uniform(18, 35, n)
    if cond.startswith("low_light"):
        p[::4] = np.inf                                        # imagens inalteradas
    s = rng.uniform(0.4, 0.95, n)
    return p.tolist(), s.tolist()


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    rng = np.random.default_rng(7)
    bundles = {
        "lvis_minival_federated": _make_bundle("lvis_minival_federated", 13, [1, 2, 3, 4, 5, 6], rng,
                                               federated=True, masks=True),
        "coco_val2017": _make_bundle("coco_val2017", 14, [1, 2, 3], rng, masks=True),
        "occluded_coco": _make_bundle("occluded_coco", 11, [1, 2, 3], rng, protocol="trilayer_recall",
                                      masks=True),
    }
    plan = {"lvis_minival_federated": MAIN_CONDS, "coco_val2017": MAIN_CONDS + ABL_CONDS,
            "occluded_coco": TRI_CONDS}
    data = {}  # (ds, cond) -> (records, psnrs, ssims)
    for ds, conds in plan.items():
        b = bundles[ds]
        for cond in conds:
            recs = [_record(s, b, cond, rng, with_masks=True) for s in b.samples]
            p, s = _iqa_values(len(recs), rng, cond)
            data[(ds, cond)] = (recs, p, s)

    roots = {}
    for n_shards in (1, 3):
        root = tmp_path_factory.mktemp(f"phase3_{n_shards}")
        for (ds, cond), (recs, p, s) in data.items():
            b = bundles[ds]
            for i in range(n_shards):
                idx = [k for k in range(len(b.samples)) if k % n_shards == i]   # == shard_samples
                assert [b.samples[k] for k in idx] == rb.shard_samples(b.samples, i, n_shards)
                cache, done = rb._cond_paths(root, MODEL, ds, cond, i, n_shards)
                n = cache_io.write_jsonl_zst(cache, [recs[k] for k in idx])
                meta = {"n": n, "recomputed": True, "cache_path": str(cache)}
                if cond != "clean":
                    meta["iqa"] = summarize_iqa([p[k] for k in idx], [s[k] for k in idx])
                vr = [recs[k]["gt_override"]["visible_ratio_mean"] for k in idx
                      if (recs[k].get("gt_override") or {}).get("visible_ratio_mean") is not None]
                if vr:
                    meta["occlusion_visible_ratio_mean"] = float(np.mean(vr))
                done.write_text(json.dumps(meta), encoding="utf-8")
            # summaries por bloco (main vs. abl), como o runner grava
            for i in range(n_shards):
                for tag, sel in (("", [c for c in plan[ds] if c not in ABL_CONDS]),
                                 ("abl", [c for c in plan[ds] if c in ABL_CONDS])):
                    if not sel:
                        continue
                    t = f"{tag}_" if tag else ""
                    sp = root / MODEL / ds / f"summary_{t}shard{i}of{n_shards}.json"
                    sp.write_text(json.dumps({"conditions": {c: {} for c in sel}}), encoding="utf-8")
        roots[n_shards] = root
    loader = lambda name, max_images: bundles[name]  # noqa: E731
    return bundles, data, roots, loader


def _strip(d):
    """Remove campos que DEVEM diferir entre os runs (contagem de shards, iqa aproximada)."""
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if k not in SHARD_KEYS | APPROX_KEYS}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def _assert_identical(a, b, path="$"):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: chaves {set(a) ^ set(b)}"
        for k in a:
            _assert_identical(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_identical(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        assert math.isnan(b), path
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


# --------------------------------------------------------------------------
# Testes
# --------------------------------------------------------------------------
@pytest.mark.parametrize("run_tag", ["", "abl"])
def test_three_shards_equal_single_run(synthetic_run, run_tag):
    bundles, data, roots, loader = synthetic_run
    r1 = ev.evaluate_model(MODEL, roots[1], loader, run_tag=run_tag, log=lambda s: None)
    r3 = ev.evaluate_model(MODEL, roots[3], loader, run_tag=run_tag, log=lambda s: None)
    assert r1["all_complete"] and r3["all_complete"]
    expected_ds = {"coco_val2017"} if run_tag else set(bundles)
    assert set(r3["datasets"]) == expected_ds

    for ds, d3 in r3["datasets"].items():
        for cond, m in d3["conditions"].items():
            assert m["complete"] and m["shards_found"] == m["num_shards_expected"] == 3
            assert m["n_preds"] == m["n_matched"] == len(bundles[ds].samples)
            assert r1["datasets"][ds]["conditions"][cond]["num_shards_expected"] == 1
    _assert_identical(_strip(r1["datasets"]), _strip(r3["datasets"]))

    # e idêntico ao caminho do runner (compute_condition_metrics sobre o cache único)
    for ds, d3 in r3["datasets"].items():
        b = bundles[ds]
        cats = sorted(b.id_to_name)
        for cond, m in d3["conditions"].items():
            cache, _ = rb._cond_paths(roots[1], MODEL, ds, cond, 0, 1)
            ref = rb.compute_condition_metrics(b, cats, cache, {s.image_id for s in b.samples})
            for k, v in ref.items():
                _assert_identical(v, m[k], f"{ds}/{cond}/{k}")


def test_metrics_cover_all_requested_fields(synthetic_run):
    bundles, data, roots, loader = synthetic_run
    r = ev.evaluate_model(MODEL, roots[3], loader, log=lambda s: None)
    lv = r["datasets"]["lvis_minival_federated"]
    assert set(lv["conditions"]) == set(MAIN_CONDS)
    clean = lv["summary"]["clean"]
    assert {"AP_r", "AP_c", "AP_f"} <= set(clean["lvis_federated"])
    assert clean["d_ece"] is not None and clean["query_presence_auroc"] is not None
    assert set(clean["bbox"]) == {"mAP", "AP50", "AP75"}
    for ds in r["datasets"].values():                     # métricas não degeneradas
        c = ds["summary"]["clean"]
        assert 0.05 < c["bbox"]["mAP"] < 1.0
        assert 0.05 < c["mask"]["mask_AP"] < 1.0
    rob = lv["summary"]["robustness"]["bbox_mAP"]
    assert set(rob["track_a"]["per_axis_mPC"]) == {"low_light", "jpeg", "resolution"}
    assert set(rob["track_b"]["per_family_mean"]) == {"realesrgan", "bsrgan"}

    # mPC/rPC recomputados à mão
    ap = {c: lv["conditions"][c]["bbox"]["mAP"] for c in MAIN_CONDS}
    ta = [ap[c] for c in ("low_light:1", "low_light:3", "jpeg:2", "resolution:4")]
    assert rob["track_a"]["mPC"] == pytest.approx(np.mean(ta), abs=0, rel=1e-15)
    assert rob["track_a"]["rPC"] == pytest.approx(np.mean(ta) / ap["clean"], rel=1e-15)
    assert rob["track_a"]["per_axis_rPC"]["low_light"] == pytest.approx(
        (ap["low_light:1"] + ap["low_light:3"]) / 2 / ap["clean"], rel=1e-15)
    assert rob["track_b"]["mean"] == pytest.approx(
        (ap["realesrgan:moderate"] + ap["bsrgan:light"]) / 2, rel=1e-15)

    tri = r["datasets"]["occluded_coco"]
    assert tri["eval_protocol"] == "trilayer_recall"
    assert tri["summary"]["clean"]["trilayer_recall"]["recall_mask"] is not None
    assert "recall_box" in tri["summary"]["robustness"]
    assert "mask_AP" in r["datasets"]["coco_val2017"]["summary"]["clean"]["mask"]


def test_iqa_weighted_mean_matches_all_images(synthetic_run):
    bundles, data, roots, loader = synthetic_run
    r1 = ev.evaluate_model(MODEL, roots[1], loader, log=lambda s: None)
    r3 = ev.evaluate_model(MODEL, roots[3], loader, log=lambda s: None)
    n_checked = 0
    for ds, d in r3["datasets"].items():
        for cond, m in d["conditions"].items():
            if cond == "clean":
                assert "iqa" not in m
                continue
            _, p, s = data[(ds, cond)]
            ref = summarize_iqa(p, s)
            for res in (m["iqa"], r1["datasets"][ds]["conditions"][cond]["iqa"]):
                assert res["n"] == ref["n"] and res["psnr_inf_count"] == ref["psnr_inf_count"]
                assert res["psnr"] == pytest.approx(ref["psnr"], rel=1e-12)
                assert res["ssim"] == pytest.approx(ref["ssim"], rel=1e-12)
            n_checked += 1
    assert n_checked and any(data[k][1].count(np.inf) for k in data)   # houve PSNR=inf

    occ = ev.evaluate_model(MODEL, roots[3], loader, run_tag="abl", log=lambda s: None)
    m = occ["datasets"]["coco_val2017"]["conditions"]["occlusion:moderate"]
    recs = data[("coco_val2017", "occlusion:moderate")][0]
    assert m["occlusion_visible_ratio_mean"] == pytest.approx(
        np.mean([r["gt_override"]["visible_ratio_mean"] for r in recs]), rel=1e-12)


def test_incomplete_shard_set_is_flagged(synthetic_run, tmp_path):
    import shutil

    bundles, data, roots, loader = synthetic_run
    root = tmp_path / "p3"
    shutil.copytree(roots[3], root)
    cdir = root / MODEL / "coco_val2017" / "jpeg_2"
    (cdir / "shard1of3.done").unlink()
    r = ev.evaluate_model(MODEL, root, loader, datasets=["coco_val2017"], log=lambda s: None)
    m = r["datasets"]["coco_val2017"]["conditions"]["jpeg:2"]
    assert m["complete"] is False and m["shards_found"] == 2 and m["missing_shards"] == [1]
    assert "bbox" not in m and m["metrics_skipped"]
    assert r["all_complete"] is False
    assert r["datasets"]["coco_val2017"]["conditions"]["clean"]["complete"] is True

    r2 = ev.evaluate_model(MODEL, root, loader, datasets=["coco_val2017"], allow_incomplete=True,
                           log=lambda s: None)
    m2 = r2["datasets"]["coco_val2017"]["conditions"]["jpeg:2"]
    assert m2["complete"] is False and "bbox" in m2
    assert m2["n_matched"] == len(bundles["coco_val2017"].samples) - len(
        rb.shard_samples(bundles["coco_val2017"].samples, 1, 3))


def test_cli_writes_atomic_json_and_markdown(synthetic_run, tmp_path, monkeypatch, capsys):
    bundles, data, roots, loader = synthetic_run
    monkeypatch.setattr(ev, "default_bundle_loader", lambda data_dir: loader)
    out = tmp_path / "summ" / "dummy.json"
    rc = ev.main(["--model", MODEL, "--phase3-dir", str(roots[3]), "--output", str(out),
                  "--bench-config", str(tmp_path / "nao_existe.yaml")])
    assert rc == 0 and out.exists()
    assert not list(out.parent.glob("*.tmp*"))
    res = json.loads(out.read_text(encoding="utf-8"))     # JSON estrito (NaN -> null)
    assert res["model"] == MODEL and res["all_complete"] is True
    stdout = capsys.readouterr().out
    assert "| dataset | imgs |" in stdout and "lvis_minival_federated" in stdout

    rc = ev.main(["--all-done", "--phase3-dir", str(roots[3]), "--output-dir", str(tmp_path / "all"),
                  "--run-tag", "abl", "--bench-config", ""])
    assert rc == 0 and (tmp_path / "all" / f"{MODEL}_abl.json").exists()


def test_condition_dir_roundtrip():
    for c in MAIN_CONDS + ABL_CONDS + ["motion_blur:5", "overexposure:2", "defocus_blur:1"]:
        assert ev.dir_to_condition(ev.condition_to_dir(c)) == c
