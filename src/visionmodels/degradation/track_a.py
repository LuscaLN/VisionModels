"""Trilha A — degradações isoladas calibradas (estilo COCO-C), 6 eixos x 5 severidades.

Tudo em NumPy/SciPy/OpenCV puro (sem imagecorruptions/Wand; compatível com
Python 3.12 / Blackwell). Convenção de imagem: np.uint8, shape (H, W, 3), canal RGB.
Determinismo: toda aleatoriedade vem de `rng` (np.random.Generator) semeado por
visionmodels.utils.seeding.get_rng(image_id, axis, severity).

Eixos:
  occlusion_synth, low_light, overexposure, resolution, defocus_blur, motion_blur, jpeg
Preservam a grade espacial das anotações (exceto `resolution(mode="native")`,
que devolve a imagem reduzida + fator de escala para a ablação).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..utils.color import linear_to_srgb, srgb_to_linear

SEVERITIES = (1, 2, 3, 4, 5)

# --- Tabelas de parâmetros por severidade (índice = severity-1) ---
LOW_LIGHT_ALPHA = (0.50, 0.30, 0.15, 0.08, 0.04)
OVEREXPOSURE_GAIN = (1.5, 2.0, 3.0, 4.5, 6.0)
RESOLUTION_FACTOR = (2, 3, 4, 6, 8)
DEFOCUS = ((3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5))  # (radius, alias_blur) ~ ImageNet-C
MOTION_LENGTH = (5, 9, 13, 17, 21)                              # comprimento do kernel linear
JPEG_QUALITY = (70, 50, 35, 25, 15)

# Modelo de sensor (câmera) para o ruído Poisson-Gaussiano em pouca luz.
_FULL_WELL = 200.0     # fótons de escala no sinal linear [0,1] (quanto menor, mais ruído)
_READ_NOISE_E = 2.0    # ruído de leitura em elétrons (gaussiano)


def _check_img(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"esperado uint8 (H,W,3) RGB; recebido {a.dtype} {a.shape}")
    return a


def _sev_idx(severity: int) -> int:
    if severity not in SEVERITIES:
        raise ValueError(f"severity deve estar em {SEVERITIES}; recebido {severity}")
    return severity - 1


# ---------------------------------------------------------------------------
# Iluminação
# ---------------------------------------------------------------------------
def low_light(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Pouca luz física em RGB linear: inversa do gamma -> atenuação -> ruído sensor -> gamma."""
    img = _check_img(img)
    alpha = LOW_LIGHT_ALPHA[_sev_idx(severity)]
    lin = srgb_to_linear(img / 255.0)
    lin = lin * alpha
    # ruído de sensor: shot (Poisson) + read (Gaussiano), em unidades de elétrons.
    photons = np.clip(lin, 0.0, None) * _FULL_WELL
    shot = rng.poisson(photons).astype(np.float64)
    read = rng.normal(0.0, _READ_NOISE_E, size=lin.shape)
    noisy = (shot + read) / _FULL_WELL
    srgb = linear_to_srgb(noisy)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def overexposure(img: np.ndarray, severity: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Superexposição/contraste extremo: ganho no domínio linear + clipping (saturação)."""
    img = _check_img(img)
    gain = OVEREXPOSURE_GAIN[_sev_idx(severity)]
    lin = srgb_to_linear(img / 255.0) * gain
    lin = np.clip(lin, 0.0, 1.0)  # saturação do sensor
    srgb = linear_to_srgb(lin)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Resolução
# ---------------------------------------------------------------------------
def resolution(img: np.ndarray, severity: int, mode: str = "downup"):
    """Perda de resolução por downsampling bicúbico.

    mode="downup": down (1/f) -> up para a grade original; retorna ndarray (H,W,3).
    mode="native": retorna (ndarray_reduzido, fator_escala) para ablação (GT reescalado).
    """
    img = _check_img(img)
    f = RESOLUTION_FACTOR[_sev_idx(severity)]
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_CUBIC)
    if mode == "native":
        return small, 1.0 / f
    if mode == "downup":
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        return up
    raise ValueError(f"mode invalido: {mode!r} (use 'downup' ou 'native')")


# ---------------------------------------------------------------------------
# Blur
# ---------------------------------------------------------------------------
def _disk_kernel(radius: int, alias_blur: float) -> np.ndarray:
    """Kernel de disco (defocus), fiel ao imagecorruptions/ImageNet-C."""
    if radius <= 8:
        L = np.arange(-8, 8 + 1)
        ksize = (3, 3)
    else:
        L = np.arange(-radius, radius + 1)
        ksize = (5, 5)
    X, Y = np.meshgrid(L, L)
    aliased = np.asarray((X ** 2 + Y ** 2) <= radius ** 2, dtype=np.float32)
    aliased /= aliased.sum()
    return cv2.GaussianBlur(aliased, ksize=ksize, sigmaX=alias_blur)


def defocus_blur(img: np.ndarray, severity: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Defocus blur via kernel de disco (ImageNet-C)."""
    img = _check_img(img)
    radius, alias = DEFOCUS[_sev_idx(severity)]
    kernel = _disk_kernel(radius, alias)
    x = img.astype(np.float32) / 255.0
    chans = [cv2.filter2D(x[:, :, d], -1, kernel) for d in range(3)]
    out = np.stack(chans, axis=2)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Kernel linear direcional normalizado (motion blur)."""
    length = max(3, int(length) | 1)  # ímpar
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    s = k.sum()
    return k / s if s > 0 else k


def motion_blur(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Motion blur com kernel linear; ângulo determinístico por seed."""
    img = _check_img(img)
    length = MOTION_LENGTH[_sev_idx(severity)]
    angle = float(rng.uniform(0.0, 180.0))  # determinístico via rng semeado
    kernel = _motion_kernel(length, angle)
    x = img.astype(np.float32) / 255.0
    chans = [cv2.filter2D(x[:, :, d], -1, kernel, borderType=cv2.BORDER_REFLECT) for d in range(3)]
    out = np.stack(chans, axis=2)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# JPEG
# ---------------------------------------------------------------------------
def jpeg(img: np.ndarray, severity: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Compressão JPEG (controle; continuidade com o piloto)."""
    img = _check_img(img)
    q = JPEG_QUALITY[_sev_idx(severity)]
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        raise RuntimeError("falha ao codificar JPEG")
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Oclusão sintética object-aware
# ---------------------------------------------------------------------------
# Razão de área VISÍVEL alvo por tier (área_visível / área_amodal).
OCCLUSION_TIERS = {"light": 0.85, "moderate": 0.62, "severe": 0.35}


@dataclass
class OcclusionResult:
    image: np.ndarray                 # imagem com o oclusor composto (uint8 HxWx3)
    amodal_bbox: tuple                 # (x, y, w, h) — INVARIANTE (objeto inteiro)
    visible_mask: np.ndarray           # M_vis = M_orig \ M_oclusor (bool HxW)
    occluder_mask: np.ndarray          # bool HxW
    achieved_visible_ratio: float      # |M_vis| / |M_orig|
    tier: str = field(default="")


def _as_bbox(mask: np.ndarray) -> tuple:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return (0, 0, 0, 0)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def occlusion_synth(
    img: np.ndarray,
    mask: np.ndarray,
    tier: str,
    rng: np.random.Generator,
    occluder_rgb: Optional[np.ndarray] = None,
) -> OcclusionResult:
    """Cut-paste object-aware: oclui o objeto-alvo até a razão de área visível do tier.

    A caixa AMODAL (objeto inteiro) é preservada para a avaliação de DETECÇÃO; a
    máscara VISÍVEL `M_vis = M_orig \\ M_oclusor` é devolvida para SEGMENTAÇÃO.
    O oclusor é uma elipse (cresce até atingir a fração alvo) preenchida com uma
    textura real deslocada da própria imagem (aparência de "outro objeto").
    """
    img = _check_img(img)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != img.shape[:2]:
        raise ValueError("mask deve ter shape (H, W) igual à imagem")
    if tier not in OCCLUSION_TIERS:
        raise ValueError(f"tier deve ser um de {list(OCCLUSION_TIERS)}; recebido {tier!r}")
    target_ratio = OCCLUSION_TIERS[tier]
    amodal = _as_bbox(mask)
    area = int(mask.sum())
    h, w = mask.shape
    if area == 0:
        empty = np.zeros((h, w), dtype=bool)
        return OcclusionResult(img.copy(), amodal, empty, empty, 1.0, tier)

    ys, xs = np.where(mask)
    cy, cx = float(ys.mean()), float(xs.mean())
    # jitter determinístico do centro do oclusor (dentro do objeto)
    cy += float(rng.uniform(-0.1, 0.1)) * (ys.max() - ys.min() + 1)
    cx += float(rng.uniform(-0.1, 0.1)) * (xs.max() - xs.min() + 1)
    bbw = xs.max() - xs.min() + 1
    bbh = ys.max() - ys.min() + 1
    angle = float(rng.uniform(0, 180))

    needed_occluded = 1.0 - target_ratio
    # Janela local: a maior elipse (t = 1.2) cabe num quadrado de meio-lado
    # max(ax, ay) em torno do centro; fora dela `ell` é sempre False. Calcular só
    # na janela dá o MESMO resultado (bit a bit) que na imagem inteira, ~10-50x mais rápido.
    r_max = max(1.0, 1.2 * max(bbw, bbh) / 2.0) + 2.0
    y0w, y1w = max(0, int(np.floor(cy - r_max))), min(h, int(np.ceil(cy + r_max)) + 1)
    x0w, x1w = max(0, int(np.floor(cx - r_max))), min(w, int(np.ceil(cx + r_max)) + 1)
    yy, xx = np.ogrid[y0w:y1w, x0w:x1w]
    mask_win = mask[y0w:y1w, x0w:x1w]
    th = np.deg2rad(angle)
    xr0 = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
    yr0 = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
    ell = np.zeros(mask_win.shape, dtype=bool)
    # cresce o semi-eixo da elipse até ocluir a fração necessária do objeto
    for t in np.linspace(0.05, 1.2, 60):
        ax = max(1.0, t * bbw / 2.0)
        ay = max(1.0, t * bbh / 2.0)
        ell = (xr0 / ax) ** 2 + (yr0 / ay) ** 2 <= 1.0
        frac = (mask_win & ell).sum() / area
        if frac >= needed_occluded:
            break
    occ_mask = np.zeros((h, w), dtype=bool)
    occ_mask[y0w:y1w, x0w:x1w] = ell

    # textura do oclusor: crop deslocado (roll) da própria imagem
    shift_y = int(rng.integers(h // 4, max(h // 4 + 1, h // 2)))
    shift_x = int(rng.integers(w // 4, max(w // 4 + 1, w // 2)))
    donor = occluder_rgb if occluder_rgb is not None else np.roll(img, (shift_y, shift_x), axis=(0, 1))
    out = img.copy()
    out[occ_mask] = donor[occ_mask]

    visible = mask & (~occ_mask)
    achieved = float(visible.sum()) / float(area)
    return OcclusionResult(out, amodal, visible, occ_mask, achieved, tier)
