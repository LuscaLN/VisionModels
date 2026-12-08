"""Calibração: D-ECE, AUROC/AUPRC (presença de consulta), ECE binário e t*.

- `d_ece`: Detection-ECE (Küppers et al., CVPRW'20) — erro entre confiança e
  precisão por bin, sobre detecções casadas a um IoU-threshold.
- `query_presence_metrics`: no nível de consulta (há objeto da classe na imagem?)
  — AUROC, AUPRC, ECE binário e bins de *reliability diagram*.
- `optimize_threshold_kfold`: t* por 5-fold aninhado determinístico (hash do
  image_id), com IC bootstrap no próprio t*.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics_det_seg import _sim_matrix


# --------------------------------------------------------------------------
# Casamento detecção -> rótulo TP/FP (base do D-ECE)
# --------------------------------------------------------------------------
def match_detections(
    images: List[Dict], iou_thr: float = 0.5, similarity: str = "box"
) -> Tuple[np.ndarray, np.ndarray]:
    """Devolve (scores, is_tp) por detecção, casando por imagem/classe (guloso)."""
    scores_all, tp_all = [], []
    for im in images:
        dc = np.asarray(im["dt_cats"])
        gc = np.asarray(im["gt_cats"])
        dscores = np.asarray(im["dt_scores"], float)
        for cat in np.unique(dc):
            dsel = np.where(dc == cat)[0]
            gsel = np.where(gc == cat)[0]
            ds = dscores[dsel]
            dboxes = np.asarray(im["dt_boxes"], float).reshape(-1, 4)[dsel]
            gboxes = np.asarray(im["gt_boxes"], float).reshape(-1, 4)[gsel]
            dmasks = [im["dt_masks"][i] for i in dsel] if im.get("dt_masks") is not None else None
            gmasks = [im["gt_masks"][i] for i in gsel] if im.get("gt_masks") is not None else None
            sim = _sim_matrix(dboxes, dmasks, gboxes, gmasks, similarity)
            order = np.argsort(-ds, kind="stable")
            used = np.zeros(len(gsel), bool)
            for di in order:
                best, best_iou = -1, iou_thr
                for gi in range(len(gsel)):
                    if used[gi]:
                        continue
                    if sim[di, gi] >= best_iou:
                        best_iou, best = sim[di, gi], gi
                scores_all.append(ds[di])
                if best >= 0:
                    used[best] = True
                    tp_all.append(True)
                else:
                    tp_all.append(False)
    return np.asarray(scores_all, float), np.asarray(tp_all, bool)


# --------------------------------------------------------------------------
# D-ECE
# --------------------------------------------------------------------------
def d_ece(images: List[Dict], n_bins: int = 10, iou_thr: float = 0.5, similarity: str = "box") -> Dict:
    """Detection-ECE: Σ_b (N_b/N)|precisão_b − confiança_b|."""
    scores, tp = match_detections(images, iou_thr=iou_thr, similarity=similarity)
    if scores.size == 0:
        return {"d_ece": float("nan"), "n": 0, "bins": []}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(scores, edges[1:-1], right=False), 0, n_bins - 1)
    n = scores.size
    ece = 0.0
    bins = []
    for b in range(n_bins):
        m = idx == b
        nb = int(m.sum())
        if nb == 0:
            bins.append({"conf": None, "prec": None, "count": 0})
            continue
        conf = float(scores[m].mean())
        prec = float(tp[m].mean())
        ece += (nb / n) * abs(prec - conf)
        bins.append({"conf": conf, "prec": prec, "count": nb})
    return {"d_ece": float(ece), "n": n, "bins": bins}


# --------------------------------------------------------------------------
# Nível de consulta: AUROC / AUPRC / ECE binário / reliability
# --------------------------------------------------------------------------
def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> List[Dict]:
    probs = np.asarray(probs, float)
    labels = np.asarray(labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, edges[1:-1], right=False), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        nb = int(m.sum())
        out.append({
            "bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]),
            "conf": float(probs[m].mean()) if nb else None,
            "acc": float(labels[m].mean()) if nb else None,
            "count": nb,
        })
    return out


def binary_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    probs = np.asarray(probs, float)
    labels = np.asarray(labels).astype(float)
    n = probs.size
    if n == 0:
        return float("nan")
    ece = 0.0
    for b in reliability_bins(probs, labels, n_bins):
        if b["count"]:
            ece += (b["count"] / n) * abs(b["acc"] - b["conf"])
    return float(ece)


def query_presence_metrics(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> Dict:
    """AUROC/AUPRC + ECE binário + bins (consulta presente=1 vs. ausente=0)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    probs = np.asarray(probs, float)
    labels = np.asarray(labels).astype(int)
    has_both = len(np.unique(labels)) == 2
    return {
        "auroc": float(roc_auc_score(labels, probs)) if has_both else float("nan"),
        "auprc": float(average_precision_score(labels, probs)) if has_both else float("nan"),
        "ece": binary_ece(probs, labels, n_bins),
        "bins": reliability_bins(probs, labels, n_bins),
        "n": int(probs.size),
        "prevalence": float(labels.mean()) if labels.size else float("nan"),
    }


# --------------------------------------------------------------------------
# t* por k-fold aninhado (determinístico por hash de image_id)
# --------------------------------------------------------------------------
def _fold_of(image_id, k: int) -> int:
    h = hashlib.blake2b(str(image_id).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") % k


def _f1_at(scores: np.ndarray, labels: np.ndarray, t: float) -> float:
    pred = scores >= t
    tp = np.sum(pred & (labels == 1))
    fp = np.sum(pred & (labels == 0))
    fn = np.sum(~pred & (labels == 1))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def _best_threshold(scores: np.ndarray, labels: np.ndarray, grid: np.ndarray) -> float:
    f1s = [_f1_at(scores, labels, t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def optimize_threshold_kfold(
    image_ids: Sequence,
    scores: Sequence[float],
    labels: Sequence[int],
    k: int = 5,
    grid: Optional[Sequence[float]] = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261207,
) -> Dict:
    """t* ótimo (F1) por 5-fold aninhado + IC bootstrap no t*.

    Determinístico: o fold de cada amostra vem de blake2b(image_id) % k. Para
    cada fold de teste, t* é ajustado nos demais folds (treino) e aplicado no
    teste; devolve o t* mediano e a métrica de teste agregada.
    """
    image_ids = list(image_ids)
    scores = np.asarray(scores, float)
    labels = np.asarray(labels).astype(int)
    grid = np.linspace(0.0, 1.0, 101) if grid is None else np.asarray(grid, float)
    folds = np.array([_fold_of(i, k) for i in image_ids])

    fold_thresholds, test_f1 = [], []
    for f in range(k):
        train = folds != f
        test = folds == f
        if train.sum() == 0 or test.sum() == 0:
            continue
        t = _best_threshold(scores[train], labels[train], grid)
        fold_thresholds.append(t)
        test_f1.append(_f1_at(scores[test], labels[test], t))

    t_star = _best_threshold(scores, labels, grid)
    # IC bootstrap no t* (reamostra amostras com reposição e reajusta)
    rng = np.random.default_rng(seed)
    n = scores.size
    boot_t = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot_t[b] = _best_threshold(scores[idx], labels[idx], grid)
    lo, hi = np.quantile(boot_t, [alpha / 2, 1 - alpha / 2])
    return {
        "t_star": float(t_star),
        "t_star_ci": (float(lo), float(hi)),
        "fold_thresholds": [float(x) for x in fold_thresholds],
        "cv_f1_mean": float(np.mean(test_f1)) if test_f1 else float("nan"),
        "cv_f1_std": float(np.std(test_f1)) if test_f1 else float("nan"),
    }
