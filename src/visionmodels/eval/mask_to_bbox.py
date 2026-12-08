"""mask -> tight bbox: comparação 1:1 entre segmentadores e detectores puros.

Decisão v3 do Gestor: modelos de máscara também são avaliados em box-AP usando a
caixa mínima derivada da máscara (`mask -> bbox`), garantindo comparação direta.
Formato de caixa: (x, y, w, h) no formato COCO.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def mask_to_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Caixa mínima (x, y, w, h) que contém a máscara; None se vazia."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"mask deve ser 2D; recebido {m.shape}")
    ys, xs = np.where(m)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def masks_to_bboxes(masks: List[np.ndarray]) -> List[Optional[Tuple[int, int, int, int]]]:
    """Vetoriza mask_to_bbox sobre uma lista de máscaras."""
    return [mask_to_bbox(m) for m in masks]
