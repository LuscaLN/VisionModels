"""Métricas de qualidade de imagem (ponte A<->B): PSNR, SSIM, LPIPS, NIQE.

PSNR/SSIM são leves (skimage) e usados nos testes unitários locais.
LPIPS (torch/`lpips`) e NIQE (`pyiqa`) são pesados e carregados PREGUIÇOSAMENTE,
com cache do modelo — rodam no job da B200 (não exigidos para os testes de
degradação). Convenção de entrada: uint8 (H,W,3) RGB.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np


def _check_pair(a: np.ndarray, b: np.ndarray):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shapes diferentes: {a.shape} vs {b.shape}")
    return a, b


def psnr(ref: np.ndarray, deg: np.ndarray) -> float:
    """PSNR em dB (full-reference). Maior = melhor."""
    from skimage.metrics import peak_signal_noise_ratio
    ref, deg = _check_pair(ref, deg)
    return float(peak_signal_noise_ratio(ref, deg, data_range=255))


def summarize_iqa(psnrs, ssims) -> dict:
    """Médias de resumo de IQA robustas a PSNR = inf.

    PSNR é +inf quando a imagem degradada é idêntica à original (ex.: oclusão sem
    instância >= 32x32 px -> nada a ocluir). Esses valores são EXCLUÍDOS da média
    de PSNR e contados em `psnr_inf_count`; SSIM (=1 nesses casos) é mantido.
    `psnr` é None se nenhum valor finito existir (JSON válido, sem Infinity/NaN).
    """
    p = np.asarray(list(psnrs), float)
    s = np.asarray(list(ssims), float)
    fin = np.isfinite(p)
    out = {
        "psnr": float(p[fin].mean()) if fin.any() else None,
        "ssim": float(s[np.isfinite(s)].mean()) if np.isfinite(s).any() else None,
        "n": int(p.size),
        "psnr_inf_count": int((~fin).sum()),
    }
    return out


def ssim(ref: np.ndarray, deg: np.ndarray) -> float:
    """SSIM em [−1,1] (full-reference). Maior = melhor."""
    from skimage.metrics import structural_similarity
    ref, deg = _check_pair(ref, deg)
    return float(structural_similarity(ref, deg, channel_axis=2, data_range=255))


@lru_cache(maxsize=2)
def _lpips_model(net: str = "alex"):
    import lpips  # pesado
    import torch
    model = lpips.LPIPS(net=net)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


def lpips_distance(ref: np.ndarray, deg: np.ndarray, net: str = "alex") -> float:
    """LPIPS perceptual (menor = melhor). net in {'alex','vgg'}."""
    import torch
    ref, deg = _check_pair(ref, deg)
    model = _lpips_model(net)

    def to_t(x):
        t = torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
        return t.cuda() if torch.cuda.is_available() else t

    with torch.no_grad():
        d = model(to_t(ref), to_t(deg))
    return float(d.flatten()[0].item())


@lru_cache(maxsize=1)
def _niqe_metric():
    import pyiqa  # pesado
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return pyiqa.create_metric("niqe", device=device)


def niqe(deg: np.ndarray) -> float:
    """NIQE sem referência (menor = melhor) — essencial para deploy real sem imagem limpa."""
    import torch
    metric = _niqe_metric()
    t = torch.from_numpy(np.asarray(deg).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    if torch.cuda.is_available():
        t = t.cuda()
    with torch.no_grad():
        return float(metric(t).flatten()[0].item())


def compute_all(ref: np.ndarray, deg: np.ndarray, with_perceptual: bool = True,
                lpips_net: str = "alex") -> dict:
    """Retorna PSNR/SSIM sempre; LPIPS/NIQE se with_perceptual (requer torch/lpips/pyiqa)."""
    out = {"psnr": psnr(ref, deg), "ssim": ssim(ref, deg)}
    if with_perceptual:
        out["lpips"] = lpips_distance(ref, deg, net=lpips_net)
        out["niqe"] = niqe(deg)
    return out
