"""Trilha B — degradação composta realista (Real-ESRGAN 2ª ordem + BSRGAN shuffle).

3 tiers (mild/moderate/severe) por FAIXAS FIXAS de parâmetros (SEM rejection
sampling em LPIPS — ver docs/PREREGISTRATION.md §5.2). Tudo em NumPy/SciPy/OpenCV
puro. Convenção: uint8 (H,W,3) RGB. Determinismo via `rng` semeado por
visionmodels.utils.seeding.get_rng(image_id, "track_b:<family>", tier).

Cada função devolve (imagem_uint8_na_grade_original, meta) onde meta registra os
parâmetros efetivamente sorteados (para reprodutibilidade e análise IQA->ΔAP).
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from scipy import special

TIERS = ("mild", "moderate", "severe")
# configs/benchmark.yaml e a matriz da Fase 3 usam "light" para o 1º tier; mesmo
# conjunto de parâmetros que "mild" (sem isso, `realesrgan:light`/`bsrgan:light`
# levantavam ValueError em runtime).
TIER_ALIASES = {"light": "mild"}


def normalize_tier(tier: str) -> str:
    """'light' -> 'mild'; demais tiers inalterados."""
    return TIER_ALIASES.get(tier, tier)

# Faixas fixas de parâmetros por tier (alinhadas a configs/benchmark.yaml track_b).
REAL_ESRGAN_PARAMS = {
    "mild":     dict(blur_sigma=(0.2, 1.0), resize=(0.85, 1.0), noise_sigma=(1, 8),  jpeg_q=(70, 95), sinc_prob=0.1),
    "moderate": dict(blur_sigma=(1.0, 2.0), resize=(0.5, 0.85), noise_sigma=(8, 20), jpeg_q=(40, 70), sinc_prob=0.5),
    "severe":   dict(blur_sigma=(2.0, 3.5), resize=(0.25, 0.5), noise_sigma=(20, 40),jpeg_q=(15, 40), sinc_prob=0.8),
}
BSRGAN_PARAMS = {
    "mild":     dict(blur_sigma=(0.2, 1.0), scale=(1, 2), noise_level=(1, 8),  jpeg_q=(70, 95)),
    "moderate": dict(blur_sigma=(1.0, 2.4), scale=(2, 3), noise_level=(8, 22), jpeg_q=(40, 70)),
    "severe":   dict(blur_sigma=(2.4, 4.0), scale=(3, 4), noise_level=(22, 50),jpeg_q=(15, 40)),
}


def _check(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"esperado uint8 (H,W,3) RGB; recebido {a.dtype} {a.shape}")
    return a


def _gauss_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return x
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(x, (k, k), sigmaX=sigma, sigmaY=sigma)


def _add_gauss_noise(x01: np.ndarray, sigma_255: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma_255 / 255.0, size=x01.shape)
    return np.clip(x01 + noise, 0.0, 1.0)


def _jpeg(x01: np.ndarray, q: int) -> np.ndarray:
    u8 = np.clip(x01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        raise RuntimeError("falha JPEG")
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0


def _circular_lowpass_sinc(cutoff: float, ksize: int) -> np.ndarray:
    """Kernel sinc circular (ringing/overshoot), estilo BasicSR/Real-ESRGAN."""
    if ksize % 2 == 0:
        ksize += 1
    r0 = ksize // 2
    k = np.arange(-r0, r0 + 1)
    xx, yy = np.meshgrid(k, k)
    r = np.sqrt(xx ** 2 + yy ** 2)
    r[r0, r0] = 1.0  # evita divisão por zero; centro definido à parte
    kernel = cutoff * special.j1(cutoff * r) / (2 * np.pi * r)
    kernel[r0, r0] = cutoff ** 2 / (4 * np.pi)
    s = kernel.sum()
    return (kernel / s).astype(np.float32) if s != 0 else kernel.astype(np.float32)


def _apply_sinc(x01: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cutoff = float(rng.uniform(np.pi / 3, np.pi))
    ksize = int(rng.choice([7, 9, 11, 13]))
    kernel = _circular_lowpass_sinc(cutoff, ksize)
    out = cv2.filter2D(x01.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REFLECT)
    return np.clip(out, 0.0, 1.0).astype(np.float64)


def _resize_rel(x01: np.ndarray, factor: float, h: int, w: int) -> np.ndarray:
    nh, nw = max(1, int(round(h * factor))), max(1, int(round(w * factor)))
    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(x01, (nw, nh), interpolation=interp)


def realesrgan_2nd_order(img: np.ndarray, tier: str, rng: np.random.Generator) -> Tuple[np.ndarray, Dict]:
    """Degradação de 2ª ordem: 2x (blur -> resize -> ruído -> JPEG) + sinc; volta à grade."""
    img = _check(img)
    tier = normalize_tier(tier)
    if tier not in REAL_ESRGAN_PARAMS:
        raise ValueError(f"tier invalido: {tier!r}")
    p = REAL_ESRGAN_PARAMS[tier]
    h, w = img.shape[:2]
    x = img.astype(np.float64) / 255.0
    meta: Dict = {"family": "realesrgan_2nd_order", "tier": tier, "rounds": []}

    for _ in range(2):
        sigma = float(rng.uniform(*p["blur_sigma"]))
        x = _gauss_blur(x.astype(np.float32), sigma).astype(np.float64)
        fac = float(rng.uniform(*p["resize"]))
        x = _resize_rel(x.astype(np.float32), fac, h, w).astype(np.float64)
        nsig = float(rng.uniform(*p["noise_sigma"]))
        x = _add_gauss_noise(x, nsig, rng)
        q = int(rng.integers(p["jpeg_q"][0], p["jpeg_q"][1] + 1))
        x = _jpeg(x, q)
        meta["rounds"].append({"blur_sigma": sigma, "resize": fac, "noise_sigma": nsig, "jpeg_q": q})

    applied_sinc = bool(rng.random() < p["sinc_prob"])
    if applied_sinc:
        x = _apply_sinc(x, rng)
    meta["sinc_applied"] = applied_sinc

    # volta à resolução nativa (GT válido)
    x = cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    out = np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out, meta


def bsrgan_shuffle(img: np.ndarray, tier: str, rng: np.random.Generator) -> Tuple[np.ndarray, Dict]:
    """Degradação BSRGAN: ordem aleatória (determinística) de blur/down/ruído/JPEG."""
    img = _check(img)
    tier = normalize_tier(tier)
    if tier not in BSRGAN_PARAMS:
        raise ValueError(f"tier invalido: {tier!r}")
    p = BSRGAN_PARAMS[tier]
    h, w = img.shape[:2]
    x = img.astype(np.float64) / 255.0
    meta: Dict = {"family": "bsrgan_shuffle", "tier": tier}

    ops = ["blur", "down", "noise", "jpeg"]
    order = list(rng.permutation(ops))
    meta["order"] = order
    for op in order:
        if op == "blur":
            sigma = float(rng.uniform(*p["blur_sigma"]))
            x = _gauss_blur(x.astype(np.float32), sigma).astype(np.float64)
            meta["blur_sigma"] = sigma
        elif op == "down":
            sc = float(rng.uniform(*p["scale"]))
            x = _resize_rel(x.astype(np.float32), 1.0 / sc, h, w).astype(np.float64)
            meta["down_scale"] = sc
        elif op == "noise":
            nlev = float(rng.uniform(*p["noise_level"]))
            x = _add_gauss_noise(x, nlev, rng)
            meta["noise_level"] = nlev
        elif op == "jpeg":
            q = int(rng.integers(p["jpeg_q"][0], p["jpeg_q"][1] + 1))
            x = _jpeg(x, q)
            meta["jpeg_q"] = q

    x = cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    out = np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out, meta
