"""Métricas de detecção/segmentação (recomputáveis sem GPU a partir dos caches).

Formato de dataset (lista de dicts, um por imagem):
    {
      "image_id": hashável,
      "gt_boxes": (G,4) xyxy, "gt_cats": (G,),
      "gt_masks": [bool HxW | RLE]*G  # opcional (segmentação)
      "dt_boxes": (D,4) xyxy, "dt_scores": (D,), "dt_cats": (D,),
      "dt_masks": [bool HxW | RLE]*D  # opcional

Máscaras podem ser `np.ndarray` bool HxW OU dicts RLE COCO `{"size": [h, w],
"counts": str|bytes}`. RLE é decodificado SOB DEMANDA (só o par imagem×categoria
em avaliação) e descartado em seguida — avaliar milhares de imagens com ~100
máscaras cada nunca materializa todas as máscaras bool na RAM. Resultados são
bit-idênticos entre as duas representações.
      "pos_cats": set, "neg_cats": set   # opcional — federação LVIS
    }

Núcleo próprio (`average_precision`) em NumPy puro, parametrizado pela
*similaridade* (box / mask / boundary / mask→tight-bbox), usado para Boundary-AP
e para a comparação direta segmentador↔detector. `coco_eval` usa pycocotools
para os números oficiais (AP_S/M/L); `lvis_federated_ap` aplica a semântica
federada do LVIS (categorias fora de `pos ∪ neg` são ignoradas por imagem).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .boundary_iou import boundary_iou, mask_iou
from .mask_to_bbox import mask_to_bbox

COCO_IOU_THRS = np.round(np.arange(0.5, 1.0, 0.05), 2)
_REC_THRS = np.linspace(0.0, 1.0, 101)


# --------------------------------------------------------------------------
# Máscaras: ndarray bool OU RLE COCO (decodificação sob demanda)
# --------------------------------------------------------------------------
def _is_rle(m) -> bool:
    return isinstance(m, dict) and "counts" in m and "size" in m


def _rle_compressed(m: dict) -> dict:
    """RLE no formato aceito pelo pycocotools (counts bytes comprimido)."""
    from pycocotools import mask as mu

    h, w = int(m["size"][0]), int(m["size"][1])
    c = m["counts"]
    if isinstance(c, list):  # RLE não comprimido
        return mu.frPyObjects({"size": [h, w], "counts": c}, h, w)
    return {"size": [h, w], "counts": c.encode("ascii") if isinstance(c, str) else c}


def _to_mask(m) -> np.ndarray:
    """ndarray -> bool (sem cópia se já for bool); RLE dict -> bool decodificado."""
    if _is_rle(m):
        from pycocotools import mask as mu

        return mu.decode(_rle_compressed(m)).astype(bool)
    return np.asarray(m, dtype=bool)


def _to_masks(masks):
    return None if masks is None else [_to_mask(m) for m in masks]


# --------------------------------------------------------------------------
# Matrizes de similaridade
# --------------------------------------------------------------------------
def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU (D,G) entre caixas xyxy."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def mask_iou_matrix(masks_a: Sequence[np.ndarray], masks_b: Sequence[np.ndarray]) -> np.ndarray:
    masks_a, masks_b = _to_masks(masks_a), _to_masks(masks_b)
    out = np.zeros((len(masks_a), len(masks_b)))
    for i, ma in enumerate(masks_a):
        for j, mb in enumerate(masks_b):
            out[i, j] = mask_iou(ma, mb)
    return out


def boundary_sim_matrix(masks_a: Sequence[np.ndarray], masks_b: Sequence[np.ndarray]) -> np.ndarray:
    """Boundary IoU (Cheng et al.): min(mask-IoU, boundary-IoU) por par."""
    masks_a, masks_b = _to_masks(masks_a), _to_masks(masks_b)
    out = np.zeros((len(masks_a), len(masks_b)))
    for i, ma in enumerate(masks_a):
        for j, mb in enumerate(masks_b):
            out[i, j] = min(mask_iou(ma, mb), boundary_iou(ma, mb))
    return out


def _masks_to_boxes(masks: Sequence[np.ndarray]) -> np.ndarray:
    boxes = []
    for m in masks:
        bb = mask_to_bbox(_to_mask(m))  # decodifica uma máscara por vez
        if bb is None:
            boxes.append([0, 0, 0, 0])
        else:
            x, y, w, h = bb
            boxes.append([x, y, x + w, y + h])
    return np.asarray(boxes, np.float64).reshape(-1, 4)


# --------------------------------------------------------------------------
# AP 101-point (COCO)
# --------------------------------------------------------------------------
def _ap_101(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if scores.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1.0 - tp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # envelope decrescente
    idx = np.searchsorted(recall, _REC_THRS, side="left")
    q = np.where(idx < precision.size, precision[np.minimum(idx, precision.size - 1)], 0.0)
    q[idx >= precision.size] = 0.0
    return float(q.mean())


def _sim_matrix(dt_boxes, dt_masks, gt_boxes, gt_masks, similarity):
    if similarity == "box":
        return box_iou_matrix(dt_boxes, gt_boxes)
    if similarity == "mask":
        return mask_iou_matrix(dt_masks, gt_masks)
    if similarity == "boundary":
        return boundary_sim_matrix(dt_masks, gt_masks)
    if similarity == "mask2box":
        return box_iou_matrix(_masks_to_boxes(dt_masks), gt_boxes)
    raise ValueError(f"similaridade desconhecida: {similarity!r}")


def average_precision(
    images: List[Dict],
    similarity: str = "box",
    iou_thrs: Optional[Sequence[float]] = None,
    cat_ids: Optional[Sequence[int]] = None,
    federated: bool = False,
) -> Dict:
    """AP@[.5:.95], AP50, AP75 (COCO 101-point) para a similaridade dada.

    Casamento guloso por imagem (1 GT por detecção, maior-score primeiro); a
    curva PR agrega todas as detecções da categoria ordenadas por score. Com
    `federated=True`, imagens onde a categoria não está em `pos ∪ neg` são
    ignoradas para aquela categoria (protocolo LVIS).
    """
    thrs = COCO_IOU_THRS if iou_thrs is None else np.asarray(iou_thrs, float)
    if cat_ids is None:
        s = set()
        for im in images:
            s |= set(np.asarray(im["gt_cats"]).tolist())
            s |= set(np.asarray(im["dt_cats"]).tolist())
        cat_ids = sorted(s)

    ap_mat = np.full((len(thrs), len(cat_ids)), np.nan)
    for ci, cat in enumerate(cat_ids):
        per_img = []
        n_gt = 0
        for im in images:
            if federated:
                evalset = set(im.get("pos_cats", set())) | set(im.get("neg_cats", set()))
                if cat not in evalset:
                    continue
            gc = np.asarray(im["gt_cats"])
            dc = np.asarray(im["dt_cats"])
            gsel = np.where(gc == cat)[0]
            dsel = np.where(dc == cat)[0]
            gt_boxes = np.asarray(im["gt_boxes"], float).reshape(-1, 4)[gsel]
            dt_boxes = np.asarray(im["dt_boxes"], float).reshape(-1, 4)[dsel]
            dt_scores = np.asarray(im["dt_scores"], float)[dsel]
            gt_masks = [im["gt_masks"][i] for i in gsel] if im.get("gt_masks") is not None else None
            dt_masks = [im["dt_masks"][i] for i in dsel] if im.get("dt_masks") is not None else None
            n_gt += len(gsel)
            if len(dsel) == 0:
                continue
            sim = _sim_matrix(dt_boxes, dt_masks, gt_boxes, gt_masks, similarity)
            per_img.append((dt_scores, sim, len(gsel)))
        if n_gt == 0:
            continue
        for ti, thr in enumerate(thrs):
            scores_all, tp_all = [], []
            for dt_scores, sim, g in per_img:
                order = np.argsort(-dt_scores, kind="stable")
                gt_used = np.zeros(g, bool)
                tp = np.zeros(order.size, bool)
                for rank, di in enumerate(order):
                    best, best_iou = -1, thr
                    for gi in range(g):
                        if gt_used[gi]:
                            continue
                        if sim[di, gi] >= best_iou:
                            best_iou, best = sim[di, gi], gi
                    if best >= 0:
                        gt_used[best] = True
                        tp[rank] = True
                scores_all.append(dt_scores[order])
                tp_all.append(tp)
            s = np.concatenate(scores_all) if scores_all else np.zeros(0)
            t = np.concatenate(tp_all) if tp_all else np.zeros(0, bool)
            ap_mat[ti, ci] = _ap_101(s, t, n_gt)

    ap_per_thr = np.nanmean(ap_mat, axis=1)
    i50 = int(np.argmin(np.abs(thrs - 0.5)))
    i75 = int(np.argmin(np.abs(thrs - 0.75)))
    per_cat = {
        int(cat_ids[ci]): float(np.nanmean(ap_mat[:, ci]))
        for ci in range(len(cat_ids))
        if not np.all(np.isnan(ap_mat[:, ci]))
    }
    return {
        "AP": float(np.nanmean(ap_per_thr)),
        "AP50": float(ap_per_thr[i50]),
        "AP75": float(ap_per_thr[i75]),
        "per_cat_AP": per_cat,
    }


# --------------------------------------------------------------------------
# LVIS federado
# --------------------------------------------------------------------------
def lvis_federated_ap(
    images: List[Dict],
    freq_by_cat: Dict[int, str],
    iou_thrs: Optional[Sequence[float]] = None,
) -> Dict:
    """AP federado + AP_r/AP_c/AP_f (freq_by_cat: cat -> 'r'|'c'|'f').

    Respeita `pos_cats`/`neg_cats` por imagem (categorias fora de pos∪neg não
    são penalizadas). AP_x = média das categorias do grupo efetivamente avaliadas.
    """
    cat_ids = sorted(freq_by_cat.keys())
    res = average_precision(images, "box", iou_thrs=iou_thrs, cat_ids=cat_ids, federated=True)
    per_cat = res["per_cat_AP"]
    groups = {"r": [], "c": [], "f": []}
    for cat, ap in per_cat.items():
        g = freq_by_cat.get(cat)
        if g in groups:
            groups[g].append(ap)
    out = {
        "AP": float(np.mean(list(per_cat.values()))) if per_cat else float("nan"),
        "AP_r": float(np.mean(groups["r"])) if groups["r"] else float("nan"),
        "AP_c": float(np.mean(groups["c"])) if groups["c"] else float("nan"),
        "AP_f": float(np.mean(groups["f"])) if groups["f"] else float("nan"),
        "n_evaluated": len(per_cat),
    }
    return out


# --------------------------------------------------------------------------
# pycocotools (números oficiais: AP_S/M/L)
# --------------------------------------------------------------------------
def _coco_rle(m, with_area: bool = False):
    """Máscara -> RLE COCO (counts str). RLE dict passa direto, sem decodificar."""
    from pycocotools import mask as mask_utils

    if _is_rle(m):
        rle = _rle_compressed(m)
        area = float(mask_utils.area(rle)) if with_area else None
    else:
        rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
        area = float(m.astype(bool).sum()) if with_area else None
    out = {"size": [int(rle["size"][0]), int(rle["size"][1])],
           "counts": rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"]}
    return (out, area) if with_area else out


def _image_hw(im: Dict):
    """(H, W) da imagem: campos explícitos ou o shape/size da primeira máscara."""
    if im.get("height") and im.get("width"):
        return int(im["height"]), int(im["width"])
    for key in ("gt_masks", "dt_masks"):
        for m in im.get(key) or []:
            if _is_rle(m):
                return int(m["size"][0]), int(m["size"][1])
            return tuple(int(x) for x in np.shape(m)[:2])
    return None


def coco_eval(images: List[Dict], iou_type: str = "bbox", use_mask2box: bool = False) -> Dict:
    """AP/AP50/AP75/AP_S/M/L via pycocotools COCOeval.

    iou_type: 'bbox' ou 'segm'. use_mask2box converte máscaras preditas em caixas
    tight antes de avaliar como 'bbox' (comparação segmentador↔detector).
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cats = set()
    for im in images:
        cats |= set(np.asarray(im["gt_cats"]).tolist())
        cats |= set(np.asarray(im["dt_cats"]).tolist())
    cat_ids = sorted(int(c) for c in cats) or [1]

    gt = {"images": [], "annotations": [], "categories": [{"id": c, "name": str(c)} for c in cat_ids]}
    dts = []
    ann_id = 1
    for idx, im in enumerate(images):
        image_id = int(im.get("image_id", idx)) if str(im.get("image_id", idx)).isdigit() else idx
        img_entry = {"id": image_id}
        hw = _image_hw(im)
        if hw is not None:  # COCOeval(segm) lê height/width da imagem (annToRLE)
            img_entry["height"], img_entry["width"] = hw
        gt["images"].append(img_entry)
        gboxes = np.asarray(im["gt_boxes"], float).reshape(-1, 4)
        gcats = np.asarray(im["gt_cats"])
        gmasks = im.get("gt_masks")
        for k in range(len(gcats)):
            x0, y0, x1, y1 = gboxes[k]
            ann = {
                "id": ann_id,
                "image_id": image_id,
                "category_id": int(gcats[k]),
                "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                "area": float((x1 - x0) * (y1 - y0)),
                "iscrowd": 0,
            }
            if iou_type == "segm" and gmasks is not None:
                ann["segmentation"], ann["area"] = _coco_rle(gmasks[k], with_area=True)
            ann_id += 1
            gt["annotations"].append(ann)

        dboxes = np.asarray(im["dt_boxes"], float).reshape(-1, 4)
        dscores = np.asarray(im["dt_scores"], float)
        dcats = np.asarray(im["dt_cats"])
        dmasks = im.get("dt_masks")
        if use_mask2box and dmasks is not None:
            dboxes = _masks_to_boxes(dmasks)
        for k in range(len(dcats)):
            x0, y0, x1, y1 = dboxes[k]
            d = {
                "image_id": image_id,
                "category_id": int(dcats[k]),
                "score": float(dscores[k]),
                "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
            }
            if iou_type == "segm" and dmasks is not None:
                d["segmentation"] = _coco_rle(dmasks[k])
            dts.append(d)

    coco_gt = COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(dts) if dts else COCO()
    ev = COCOeval(coco_gt, coco_dt, "bbox" if use_mask2box else iou_type)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    st = ev.stats
    return {
        "AP": float(st[0]), "AP50": float(st[1]), "AP75": float(st[2]),
        "AP_S": float(st[3]), "AP_M": float(st[4]), "AP_L": float(st[5]),
    }


# --------------------------------------------------------------------------
# Robustez: mPC / rPC / Kendall-τ
# --------------------------------------------------------------------------
def mpc_rpc(ap_clean: float, ap_degraded: Dict[str, Sequence[float]]) -> Dict:
    """mPC (média da performance sob corrupção) e rPC relativa (mPC/clean).

    ap_degraded: eixo -> lista de AP por severidade.
    """
    all_vals = [v for vals in ap_degraded.values() for v in vals]
    mpc = float(np.mean(all_vals)) if all_vals else float("nan")
    rpc = float(mpc / ap_clean) if ap_clean else float("nan")
    per_axis = {ax: float(np.mean(vals)) for ax, vals in ap_degraded.items()}
    return {"mPC": mpc, "rPC": rpc, "mPC_clean": float(ap_clean), "per_axis_mPC": per_axis}


def kendall_tau(ranking_a: Sequence[float], ranking_b: Sequence[float]) -> Dict:
    """Kendall-τ entre dois rankings (ex.: ordem de modelos limpo vs. degradado)."""
    from scipy.stats import kendalltau

    tau, p = kendalltau(ranking_a, ranking_b)
    return {"tau": float(tau), "p_value": float(p)}


# --------------------------------------------------------------------------
# Métrica secundária: top-1 Acc@IoU (continuidade com SpotAR)
# --------------------------------------------------------------------------
def top1_accuracy(images: List[Dict], iou_thr: float = 0.5) -> float:
    """Fração de imagens cujo detecção de MAIOR score casa um GT de mesma classe."""
    correct, total = 0, 0
    for im in images:
        dscores = np.asarray(im["dt_scores"], float)
        total += 1
        if dscores.size == 0:
            continue
        di = int(np.argmax(dscores))
        dcat = int(np.asarray(im["dt_cats"])[di])
        dbox = np.asarray(im["dt_boxes"], float).reshape(-1, 4)[di]
        gcats = np.asarray(im["gt_cats"])
        gsel = np.where(gcats == dcat)[0]
        if gsel.size == 0:
            continue
        gt_boxes = np.asarray(im["gt_boxes"], float).reshape(-1, 4)[gsel]
        ious = box_iou_matrix(dbox[None], gt_boxes)[0]
        if ious.max(initial=0.0) >= iou_thr:
            correct += 1
    return correct / total if total else float("nan")


def trilayer_recall(images: List[Dict], iou_thr: float = 0.75, score_thr: float = 0.3) -> Dict:
    """Recall por objeto do protocolo Occluded/Separated COCO (Zhan et al., BMVC'22).

    O GT é PARCIAL (só os objetos oclusos/separados listados), então AP não é
    definido: um GT conta como recuperado se existe uma detecção da MESMA classe
    com score >= `score_thr` e IoU >= `iou_thr` (caixa; e máscara, se houver).
    Igual ao `CocoOccludedSeparatedMetric` do mmdet (iou 0.75, score 0.3).
    """
    n_obj, hit_box, hit_mask, n_mask = 0, 0, 0, 0
    for im in images:
        gcats = np.asarray(im["gt_cats"])
        gboxes = np.asarray(im["gt_boxes"], float).reshape(-1, 4)
        dcats = np.asarray(im["dt_cats"])
        dscores = np.asarray(im["dt_scores"], float)
        dboxes = np.asarray(im["dt_boxes"], float).reshape(-1, 4)
        keep = dscores >= score_thr
        gmasks = im.get("gt_masks")
        dmasks = im.get("dt_masks")
        for g in range(len(gcats)):
            n_obj += 1
            sel = np.where(keep & (dcats == gcats[g]))[0]
            if sel.size and box_iou_matrix(dboxes[sel], gboxes[g:g + 1]).max() >= iou_thr:
                hit_box += 1
            if gmasks is not None and dmasks is not None:
                n_mask += 1
                if sel.size:
                    gm = _to_mask(gmasks[g])  # decodifica só este GT e as dets do par
                    if max(mask_iou(_to_mask(dmasks[i]), gm) for i in sel) >= iou_thr:
                        hit_mask += 1
    return {
        "n_objects": n_obj,
        "iou_thr": iou_thr,
        "score_thr": score_thr,
        "recall_box": hit_box / n_obj if n_obj else float("nan"),
        "recall_mask": (hit_mask / n_mask) if n_mask else None,
    }
