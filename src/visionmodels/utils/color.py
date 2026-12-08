"""Conversões de cor sRGB <-> RGB linear (gamma), para o modelo físico de captura.

Usado pela degradação de iluminação (Trilha A): atenuação de exposição e ruído de
sensor ocorrem no espaço LINEAR (fótons), não no sRGB perceptual.
"""
from __future__ import annotations

import numpy as np

# Limiar e expoente do padrão sRGB (IEC 61966-2-1).
_THRESH_SRGB = 0.04045
_THRESH_LIN = 0.0031308


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """sRGB em [0,1] -> RGB linear em [0,1]."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= _THRESH_SRGB, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """RGB linear em [0,1] -> sRGB em [0,1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= _THRESH_LIN, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)
