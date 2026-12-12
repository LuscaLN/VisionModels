#!/usr/bin/env python
"""run_benchmark.py — Fase 2B. Runner end-to-end com checkpoint/resume.

Fluxo por condição (zero cache de pixels):
  1. gera a imagem degradada ON-THE-FLY (track_a/track_b, determinístico por seed);
  2. roda model.predict(...) e grava predições cruas em .jsonl.zst
     (conf >= 0.01, top-100/img, via cache_io);
  3. ao concluir o shard, computa métricas completas e acumula o summary.json.

Checkpoint/resume por (model, dataset, condition, shard): um marcador `.done`
ao lado do cache permite pular shards já concluídos sem recomputar.

As funções principais são importáveis (testes injetam um modelo dummy e um
DatasetBundle sintético, sem baixar pesos nem imagens reais).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionmodels.degradation import track_a, track_b  # noqa: E402
from visionmodels.eval import cache_io  # noqa: E402
from visionmodels.eval import calibration as cal  # noqa: E402
from visionmodels.eval import metrics_det_seg as M  # noqa: E402
from visionmodels.eval.iqa import psnr, ssim, summarize_iqa  # noqa: E402
from visionmodels.utils.seeding import get_rng  # noqa: E402

PILOT_CONDITIONS = ["clean", "jpeg:2", "jpeg:5", "low_light:3", "defocus_blur:3", "realesrgan:moderate"]
_TRACK_A_AXES = {"jpeg", "low_light", "overexposure", "resolution", "defocus_blur", "motion_blur"}
_TRACK_B_FAMILIES = {"realesrgan", "bsrgan"}
# Oclusão sintética object-aware (Trilha A): `occlusion:<tier>`, tier ∈ {light, moderate, severe}
# (razão visível alvo >0,75 / 0,50–0,75 / <0,50). Regra de GT (PREREGISTRATION §5.1):
# caixa = AMODAL (GT original intacto); máscara = VISÍVEL M_vis = M_orig \ ∪ oclusores.
_OCCLUSION = "occlusion"
# Ablação de resolução nativa: `resolution_native:<sev>` — imagem reduzida (fator 2/3/4/6/8)
# entregue ao modelo SEM voltar à grade original; GT (caixas e máscaras) reescalado.
_RES_NATIVE = "resolution_native"
# Só instâncias com máscara >= 32x32 px (COCO "medium"+) recebem oclusor próprio: ocluir
# objetos minúsculos não é interpretável; todas as instâncias têm M_vis recalculada.
OCCLUSION_MIN_AREA = 32 * 32


# --------------------------------------------------------------------------
# Degradação on-the-fly
# --------------------------------------------------------------------------
def parse_condition(cond: str):
    """Condição -> (kind, name, param).

    'clean' | '<axis>:<severity>' (Trilha A) | '<family>:<tier>' (Trilha B) |
    'occlusion:<light|moderate|severe>' | 'resolution_native:<1..5>'.
    """
    if cond == "clean":
        return ("clean", "clean", None)
    if ":" not in cond:
        raise ValueError(f"condição inválida: {cond!r} (use 'axis:sev' ou 'family:tier')")
    name, param = cond.split(":", 1)
    if name in _TRACK_A_AXES:
        return ("track_a", name, int(param))
    if name in _TRACK_B_FAMILIES:
        return ("track_b", name, param)
    if name == _OCCLUSION:
        if param not in track_a.OCCLUSION_TIERS:
            raise ValueError(f"tier de oclusão inválido em {cond!r}; use {sorted(track_a.OCCLUSION_TIERS)}")
        return ("occlusion", name, param)
    if name == _RES_NATIVE:
        sev = int(param)
        if sev not in track_a.SEVERITIES:
            raise ValueError(f"severidade inválida em {cond!r}; use {track_a.SEVERITIES}")
        return ("resolution_native", name, sev)
    raise ValueError(f"eixo/família desconhecido em {cond!r}")


def condition_needs_gt(cond: str) -> bool:
    """True se a condição altera o GT (oclusão: máscara visível; resolução nativa: escala)."""
    return parse_condition(cond)[0] in ("occlusion", "resolution_native")


def apply_condition(image_rgb: np.ndarray, cond: str, image_id) -> np.ndarray:
    """Aplica a condição à imagem (uint8 RGB), determinística via seed por amostra.

    Condições que alteram o GT (`occlusion:*`, `resolution_native:*`) exigem a amostra:
    use `apply_condition_with_gt`.
    """
    kind, name, param = parse_condition(cond)
    if kind in ("occlusion", "resolution_native"):
        raise ValueError(f"{cond!r} altera o GT: use apply_condition_with_gt(img, cond, sample)")
    if kind == "clean":
        return image_rgb
    if kind == "track_a":
        rng = get_rng(image_id, name, param)
        fn = getattr(track_a, name)
        out = fn(image_rgb, param, rng) if name != "resolution" else fn(image_rgb, param, mode="downup")
        return out
    # track_b
    rng = get_rng(image_id, f"track_b:{name}", param)
    fn = track_b.realesrgan_2nd_order if name == "realesrgan" else track_b.bsrgan_shuffle
    out, _meta = fn(image_rgb, param, rng)
    return out


def _decode_rle(r) -> np.ndarray:
    from pycocotools import mask as mu

    counts = r["counts"]
    rr = {"size": list(r["size"]), "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
    return mu.decode(rr).astype(bool)


def _encode_rle(m: np.ndarray) -> dict:
    from pycocotools import mask as mu

    r = mu.encode(np.asfortranarray(m.astype(np.uint8)))
    c = r["counts"]
    return {"size": [int(r["size"][0]), int(r["size"][1])], "counts": c.decode("ascii") if isinstance(c, bytes) else c}


def occlude_sample(image_rgb: np.ndarray, sample, tier: str):
    r"""Oclusão sintética object-aware de TODAS as instâncias elegíveis da imagem.

    Cada instância com |M| >= OCCLUSION_MIN_AREA recebe um oclusor (cut-paste,
    `track_a.occlusion_synth`) que a deixa com a razão visível alvo do tier; os
    oclusores são aplicados em sequência com um único RNG por (image_id, tier).
    GT: caixas AMODAIS inalteradas; máscara de CADA instância vira
    M_vis = M_orig \ (∪ oclusores) (um oclusor pode cobrir outro objeto).
    Retorna (imagem_ocluída, gt_override).
    """
    rles = getattr(sample, "gt_masks_rle", None)
    if not rles:
        raise ValueError(f"occlusion:{tier} exige máscaras GT (image_id={sample.image_id})")
    h, w = image_rgb.shape[:2]
    masks = []
    for r in rles:
        m = _decode_rle(r) if r is not None else None
        masks.append(m if (m is not None and m.shape == (h, w)) else None)
    rng = get_rng(sample.image_id, _OCCLUSION, tier)
    out = image_rgb
    occ_union = np.zeros((h, w), bool)
    targets = [i for i, m in enumerate(masks) if m is not None and int(m.sum()) >= OCCLUSION_MIN_AREA]
    for i in targets:
        res = track_a.occlusion_synth(out, masks[i], tier, rng)
        out = res.image
        occ_union |= res.occluder_mask
    vis_rles, ratios = [], []
    for i, m in enumerate(masks):
        if m is None:
            vis_rles.append(None)
            continue
        v = m & ~occ_union
        vis_rles.append(_encode_rle(v))
        if i in targets:
            ratios.append(float(v.sum()) / float(m.sum()))
    override = {
        "kind": "occlusion",
        "tier": tier,
        "masks_rle": vis_rles,          # M_vis por instância (mesma ordem do GT)
        "occluded_idx": targets,
        "visible_ratio_mean": float(np.mean(ratios)) if ratios else None,
    }
    return (out if targets else image_rgb.copy()), override


def apply_condition_with_gt(image_rgb: np.ndarray, cond: str, sample):
    """Como `apply_condition`, mas devolve (imagem, gt_override | None).

    gt_override (gravado no cache, por imagem) permite recomputar as métricas SEM GPU:
      - occlusion:<tier>         -> {"kind": "occlusion", "masks_rle": [M_vis...], ...}
      - resolution_native:<sev>  -> {"kind": "resolution_native", "scale": [sx, sy], "size": [h', w']}
    """
    kind, name, param = parse_condition(cond)
    if kind == "occlusion":
        return occlude_sample(image_rgb, sample, param)
    if kind == "resolution_native":
        h, w = image_rgb.shape[:2]
        small, _f = track_a.resolution(image_rgb, param, mode="native")
        nh, nw = small.shape[:2]
        return small, {"kind": "resolution_native", "severity": param,
                       "scale": [nw / w, nh / h], "size": [nh, nw]}
    return apply_condition(image_rgb, cond, sample.image_id), None


def rescale_gt(boxes_xyxy: np.ndarray, masks: Optional[List], override: dict):
    """GT -> grade reduzida da ablação `resolution_native` (caixas × escala; máscaras por área ≥ 0,5).

    Máscaras podem ser bool HxW (-> bool) ou RLE dicts (-> RLE): no caso RLE cada
    máscara é decodificada, reescalada e re-codificada uma por vez (RAM O(1 máscara)).
    """
    import cv2

    sx, sy = override["scale"]
    nh, nw = override["size"]
    b = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4) * np.asarray([sx, sy, sx, sy], np.float32)
    if masks is None:
        return b, None

    def _rs(m):
        return cv2.resize(m.astype(np.float32), (int(nw), int(nh)), interpolation=cv2.INTER_AREA) >= 0.5

    out = [_encode_rle(_rs(_decode_rle(m))) if isinstance(m, dict) else _rs(m) for m in masks]
    return b, out


def load_image_rgb(path: str) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"imagem não encontrada: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------
# Sharding + checkpoint
# --------------------------------------------------------------------------
def shard_samples(samples: List, shard_idx: int, num_shards: int) -> List:
    if num_shards <= 1:
        return list(samples)
    return [s for i, s in enumerate(samples) if i % num_shards == shard_idx]


def _cond_paths(out_dir: Path, model_key: str, dataset: str, cond: str, shard_idx: int, num_shards: int):
    d = out_dir / model_key / dataset / cond.replace(":", "_")
    tag = f"shard{shard_idx}of{num_shards}"
    return d / f"{tag}.jsonl.zst", d / f"{tag}.done"


# --------------------------------------------------------------------------
# Predição de um shard (com resume)
# --------------------------------------------------------------------------
def run_condition_shard(
    model,
    bundle,
    prompts: Sequence[str],
    cond: str,
    out_dir: Path,
    shard_idx: int,
    num_shards: int,
    resume: bool = False,
    compute_iqa: bool = False,
) -> Dict:
    shard = shard_samples(bundle.samples, shard_idx, num_shards)
    cache_path, done_path = _cond_paths(out_dir, model.key, bundle.name, cond, shard_idx, num_shards)

    if resume and done_path.exists() and cache_path.exists():
        meta = json.loads(done_path.read_text(encoding="utf-8"))
        meta["recomputed"] = False
        meta["cache_path"] = str(cache_path)
        print(f"[{model.key} | {cond}] resume: shard já concluído ({meta.get('n')} imgs)", flush=True)
        return meta

    import time as _time

    records, psnrs, ssims, vis_ratios = [], [], [], []
    n_total = len(shard)
    t0 = _time.perf_counter()
    for i, s in enumerate(shard, 1):
        img = load_image_rgb(s.path)
        deg, gt_override = apply_condition_with_gt(img, cond, s)
        img_cat_ids = list(s.query_category_ids) if (
            bundle.federated and (s.pos_category_ids or s.neg_category_ids)
        ) else None
        if img_cat_ids is not None:
            # LVIS federado: apenas pos ∪ neg (~15 classes/img), não as 1203.
            img_prompts = [bundle.id_to_name[c] for c in img_cat_ids]
            pred = model.predict(deg, img_prompts, conf_threshold=cache_io.CACHE_CONF_THRESHOLD)
            # índice local -> category_id real do dataset
            local = np.asarray(pred.category_ids, np.int64)
            pred.category_ids = np.asarray([img_cat_ids[i] for i in local], np.int64)
        else:
            pred = model.predict(deg, prompts, conf_threshold=cache_io.CACHE_CONF_THRESHOLD)
        pred.image_id = s.image_id
        rec = cache_io.prediction_to_record(pred, image_id=s.image_id, model=model.key)
        if img_cat_ids is not None:
            rec["cat_id_space"] = "dataset"
        if gt_override is not None:
            rec["gt_override"] = gt_override
            if gt_override.get("visible_ratio_mean") is not None:
                vis_ratios.append(gt_override["visible_ratio_mean"])
        records.append(rec)
        if compute_iqa and cond != "clean" and deg.shape == img.shape:
            psnrs.append(psnr(img, deg))
            ssims.append(ssim(img, deg))
        if i % 25 == 0 or i == n_total:
            el = _time.perf_counter() - t0
            print(f"[{model.key} | {cond}] {i}/{n_total} ({el:.1f}s, {el / i:.3f} s/img)", flush=True)

    n = cache_io.write_jsonl_zst(cache_path, records)
    meta = {"n": n, "recomputed": True, "cache_path": str(cache_path)}
    if psnrs:
        meta["iqa"] = summarize_iqa(psnrs, ssims)  # PSNR=inf (img inalterada) fora da média
    if vis_ratios:
        # auditoria do tier: razão visível média alcançada nas instâncias ocluídas
        meta["occlusion_visible_ratio_mean"] = float(np.mean(vis_ratios))
    done_path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


# --------------------------------------------------------------------------
# Métricas de uma condição (a partir do cache + GT)
# --------------------------------------------------------------------------
def _build_eval_images(bundle, prompts_cat_ids: List[int], cache_path, shard_ids: set,
                       stats: Optional[Dict] = None) -> List[Dict]:
    """Imagens no formato de `metrics_det_seg`, com máscaras mantidas como RLE dicts.

    NÃO decodifica máscaras aqui: decodificar ~100 dets + GT de milhares de imagens
    (HxW bool cada) estourava a RAM (job #5828, OOM em 32 GB). As métricas decodificam
    sob demanda por imagem×categoria (`metrics_det_seg._to_mask`).

    `cache_path` pode ser um caminho OU uma sequência de caminhos (caches de shards de
    um run particionado, unidos aqui — `scripts/eval_phase3_caches.py`). Se `stats` for
    um dict, recebe `n_records`, `n_duplicates` e `n_matched` (imagens de `shard_ids`
    com predição no cache) para auditoria de completude.
    """
    paths = [cache_path] if isinstance(cache_path, (str, Path)) else list(cache_path)
    preds_by_img = {}
    n_records = n_dup = 0
    for p in paths:
        for rec in cache_io.read_jsonl_zst(p):
            n_records += 1
            if rec["image_id"] in preds_by_img:
                n_dup += 1
            preds_by_img[rec["image_id"]] = rec
    if stats is not None:
        stats["n_records"] = n_records
        stats["n_duplicates"] = n_dup
        stats["n_matched"] = sum(1 for s in bundle.samples
                                 if s.image_id in shard_ids and s.image_id in preds_by_img)

    images = []
    for s in bundle.samples:
        if s.image_id not in shard_ids:
            continue
        rec = preds_by_img.get(s.image_id)
        if rec is None:
            dt_boxes = np.zeros((0, 4), np.float32); dt_scores = np.zeros(0); dt_cats = np.zeros(0, int); dt_masks = None
        else:
            dt_boxes = np.asarray(rec["boxes_xyxy"], np.float32).reshape(-1, 4)
            dt_scores = np.asarray(rec["scores"], np.float32)
            # índice do prompt -> category_id do dataset
            idx = np.asarray(rec["category_ids"], int)
            if rec.get("cat_id_space") == "dataset":
                valid = np.ones(len(idx), bool)      # já são category_ids do dataset
                dt_cats = idx.astype(np.int64)
            else:
                valid = (idx >= 0) & (idx < len(prompts_cat_ids))
                dt_cats = np.asarray([prompts_cat_ids[i] for i in idx[valid]], np.int64)
            dt_boxes, dt_scores = dt_boxes[valid], dt_scores[valid]
            dt_masks = None
            if rec.get("masks_rle") is not None and bundle.has_masks:
                dt_masks = [rec["masks_rle"][j] for j in np.where(valid)[0]]   # RLE (lazy)
        im = {
            "image_id": s.image_id,
            "gt_boxes": s.gt_boxes_xyxy,
            "gt_cats": s.gt_category_ids,
            "dt_boxes": dt_boxes,
            "dt_scores": dt_scores,
            "dt_cats": dt_cats,
            "pos_cats": set(s.pos_category_ids),
            "neg_cats": set(s.neg_category_ids),
        }
        override = (rec or {}).get("gt_override") or {}
        gt_rles = s.gt_masks_rle
        if override.get("kind") == "occlusion":
            gt_rles = override["masks_rle"]          # segmentação contra M_vis; caixa segue amodal
        if bundle.has_masks and gt_rles is not None and dt_masks is not None:
            gmasks = None if any(r is None for r in gt_rles) else list(gt_rles)   # RLE (lazy)
            if gmasks is not None:
                im["gt_masks"] = gmasks
                im["dt_masks"] = dt_masks
        if override.get("kind") == "resolution_native":
            im["gt_boxes"], gm = rescale_gt(im["gt_boxes"], im.get("gt_masks"), override)
            if gm is not None:
                im["gt_masks"] = gm
        images.append(im)
    return images


def compute_condition_metrics(bundle, prompts_cat_ids: List[int], cache_path, shard_ids: set,
                              stats: Optional[Dict] = None) -> Dict:
    """Métricas de uma condição; `cache_path` = caminho ou lista de caminhos (shards)."""
    images = _build_eval_images(bundle, prompts_cat_ids, cache_path, shard_ids, stats=stats)
    out: Dict = {"n_images": len(images)}

    if getattr(bundle, "eval_protocol", "ap") == "trilayer_recall":
        # Occluded/Separated COCO: GT parcial -> métrica primária = recall@IoU.
        # (AP abaixo é mantido só como diagnóstico: objetos não listados viram FP.)
        out["trilayer_recall"] = M.trilayer_recall(images, iou_thr=bundle.iou_eval or 0.75)

    box = M.average_precision(images, "box", federated=bundle.federated)
    out["bbox"] = {"mAP": box["AP"], "AP50": box["AP50"], "AP75": box["AP75"]}

    if bundle.federated and bundle.freq_by_cat:
        out["lvis_federated"] = M.lvis_federated_ap(images, bundle.freq_by_cat)

    if any("gt_masks" in im for im in images):
        mask = M.average_precision(images, "mask")
        bnd = M.average_precision(images, "boundary")
        m2b = M.average_precision(images, "mask2box")
        out["mask"] = {"mask_AP": mask["AP"], "boundary_AP": bnd["AP"], "mask2box_AP": m2b["AP"]}

    out["top1_acc"] = {
        "acc@0.5": M.top1_accuracy(images, 0.5),
        "acc@0.75": M.top1_accuracy(images, 0.75),
    }

    try:
        out["d_ece"] = cal.d_ece(images, n_bins=10)["d_ece"]
    except Exception as e:  # pragma: no cover - robustez
        out["d_ece"] = None

    # presença de consulta (AUROC/AUPRC) + distribuição de scores pos vs. neg (anomalia G4)
    q_scores, q_labels, pos_scores, neg_scores = [], [], [], []
    for im in images:
        dcat = np.asarray(im["dt_cats"]); dsc = np.asarray(im["dt_scores"], float)
        present = set(np.asarray(im["gt_cats"]).tolist())
        query = sorted(set(im["pos_cats"]) | set(im["neg_cats"])) or sorted(set(dcat.tolist()))
        for c in query:
            sel = dsc[dcat == c]
            score = float(sel.max()) if sel.size else 0.0
            label = 1 if c in present else 0
            q_scores.append(score); q_labels.append(label)
            (pos_scores if label else neg_scores).append(score)
    if len(set(q_labels)) == 2:
        out["query_presence"] = cal.query_presence_metrics(q_scores, q_labels)
    out["score_dist"] = {
        "median_pos": float(np.median(pos_scores)) if pos_scores else None,
        "median_neg": float(np.median(neg_scores)) if neg_scores else None,
    }
    return out


# --------------------------------------------------------------------------
# Orquestração
# --------------------------------------------------------------------------
def run_benchmark(
    model_key: str,
    bundle,
    conditions: Sequence[str],
    out_dir: str | Path,
    shard_idx: int = 0,
    num_shards: int = 1,
    resume: bool = False,
    compute_iqa: bool = False,
    device: str = "cuda",
    model_factory: Optional[Callable] = None,
    skip_metrics: bool = False,
    run_tag: str = "",
) -> Dict:
    out_dir = Path(out_dir)
    if model_factory is None:
        from visionmodels.models import build as _build
        model_factory = lambda k, dev: _build(k, device=dev)
    model = model_factory(model_key, device)
    model.key = model_key
    if hasattr(model, "load"):
        model.load()

    prompts_cat_ids = sorted(bundle.id_to_name.keys())
    prompts = [bundle.id_to_name[c] for c in prompts_cat_ids]
    model.encode_text(prompts)

    shard = shard_samples(bundle.samples, shard_idx, num_shards)
    shard_ids = {s.image_id for s in shard}

    summary = {
        "model": model_key,
        "dataset": bundle.name,
        "shard": f"{shard_idx}of{num_shards}",
        "n_images": len(shard),
        "federated": bundle.federated,
        "run_tag": run_tag,
        "conditions": {},
    }
    for cond in conditions:
        meta = run_condition_shard(model, bundle, prompts, cond, out_dir,
                                   shard_idx, num_shards, resume=resume, compute_iqa=compute_iqa)
        if skip_metrics:
            # shards de um run particionado: AP por shard != AP do dataset; as métricas
            # finais são recomputadas sem GPU a partir dos caches .jsonl.zst unidos.
            metrics = {"n_images": len(shard), "metrics_skipped": True}
        else:
            metrics = compute_condition_metrics(bundle, prompts_cat_ids, Path(meta["cache_path"]), shard_ids)
        if "iqa" in meta:
            metrics["iqa"] = meta["iqa"]
        metrics["recomputed"] = meta["recomputed"]
        summary["conditions"][cond] = metrics

    # run_tag separa summaries de blocos distintos (ex.: ablação) com o mesmo shard i-of-n
    tag = f"{run_tag}_" if run_tag else ""
    sum_path = out_dir / model_key / bundle.name / f"summary_{tag}shard{shard_idx}of{num_shards}.json"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["summary_path"] = str(sum_path)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Runner end-to-end (Fase 2B)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--conditions", nargs="+", default=PILOT_CONDITIONS)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out-dir", default="results/phase2")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compute-iqa", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-metrics", action="store_true",
                    help="só grava predições (cache) — métricas recomputadas offline (runs particionados)")
    ap.add_argument("--run-tag", default="",
                    help="sufixo do summary (ex.: 'abl' p/ o bloco occlusion/resolution_native)")
    args = ap.parse_args()

    from visionmodels.data import load_dataset

    bundle = load_dataset(args.dataset, data_root=args.data_root, max_images=args.max_images)
    summary = run_benchmark(
        args.model, bundle, args.conditions, args.out_dir,
        shard_idx=args.shard_idx, num_shards=args.num_shards,
        resume=args.resume, compute_iqa=args.compute_iqa, device=args.device,
        skip_metrics=args.skip_metrics, run_tag=args.run_tag,
    )
    print(json.dumps(summary["conditions"], indent=2, ensure_ascii=False)[:2000], flush=True)
    print(f"[done] summary -> {summary['summary_path']}", flush=True)


if __name__ == "__main__":
    main()
