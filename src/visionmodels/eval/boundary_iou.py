"""Boundary-IoU (Cheng et al., CVPR'21) — implementação pura NumPy/OpenCV.

Mede a qualidade da FRONTEIRA da máscara (não só a sobreposição de região),
capturando a hipótese H2 (fronteira degrada mais rápido sob blur/defocus).
`dilation_ratio=0.02` conforme o paper.
"""
from __future__ import annotations

import cv2
import numpy as np


def _mask_to_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    """Região de fronteira = máscara menos sua erosão (faixa de largura ~dilation_ratio*diag)."""
    mask = np.asarray(mask, dtype=np.uint8)
    h, w = mask.shape
    img_diag = np.sqrt(h ** 2 + w ** 2)
    dilation = int(round(dilation_ratio * img_diag))
    if dilation < 1:
        dilation = 1
    # padding para evitar erosão artificial na borda da imagem
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(padded, kernel, iterations=dilation)
    eroded = eroded[1:h + 1, 1:w + 1]
    return (mask - eroded).astype(bool)


def boundary_iou(gt_mask: np.ndarray, dt_mask: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Boundary-IoU entre máscara GT e predita (ambas bool HxW de mesmo shape)."""
    gt = np.asarray(gt_mask, dtype=bool)
    dt = np.asarray(dt_mask, dtype=bool)
    if gt.shape != dt.shape:
        raise ValueError(f"shapes diferentes: {gt.shape} vs {dt.shape}")
    gb = _mask_to_boundary(gt, dilation_ratio)
    db = _mask_to_boundary(dt, dilation_ratio)
    inter = np.logical_and(gb, db).sum()
    union = np.logical_or(gb, db).sum()
    if union == 0:
        return 1.0  # ambas sem fronteira (ex.: máscaras vazias) -> concordam
    return float(inter) / float(union)


def mask_iou(gt_mask: np.ndarray, dt_mask: np.ndarray) -> float:
    """IoU de região (máscara) — referência para comparar com Boundary-IoU."""
    gt = np.asarray(gt_mask, dtype=bool)
    dt = np.asarray(dt_mask, dtype=bool)
    if gt.shape != dt.shape:
        raise ValueError(f"shapes diferentes: {gt.shape} vs {dt.shape}")
    inter = np.logical_and(gt, dt).sum()
    union = np.logical_or(gt, dt).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)
