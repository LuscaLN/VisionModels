#!/usr/bin/env python
"""Gera uma grade visual de inspeção da Fase 1 (Trilha A + Trilha B + oclusão).

Saída: results/phase1/degradation_grid.png (+ um JSON com PSNR/SSIM por célula).
Determinístico. Usa uma imagem sintética por padrão, ou --image <path> se fornecida.
IQA perceptual (LPIPS/NIQE) é opcional via --perceptual (requer torch/lpips/pyiqa;
roda no job da B200).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from visionmodels.degradation import track_a as A  # noqa: E402
from visionmodels.degradation import track_b as B  # noqa: E402
from visionmodels.eval import iqa as IQA  # noqa: E402
from visionmodels.eval.iqa import psnr, ssim  # noqa: E402
from visionmodels.utils.seeding import get_rng  # noqa: E402


def iqa_cell(ref, deg, perceptual: bool) -> dict:
    """PSNR/SSIM sempre; LPIPS (alex) + NIQE se perceptual (valida lpips/pyiqa na B200)."""
    m = {"psnr": round(psnr(ref, deg), 2), "ssim": round(ssim(ref, deg), 4)}
    if perceptual:
        m["lpips"] = round(IQA.lpips_distance(ref, deg, net="alex"), 4)
        m["niqe"] = round(IQA.niqe(deg), 3)
    return m


def make_image(h=384, w=384) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    r = (xx * 255 // w).astype(np.uint8)
    g = (yy * 255 // h).astype(np.uint8)
    b = ((xx + yy) * 255 // (h + w)).astype(np.uint8)
    img = np.stack([r, g, b], axis=2).astype(np.uint8)
    cv2.circle(img, (w // 3, h // 2), 55, (240, 30, 30), -1)
    cv2.rectangle(img, (w // 2, h // 5), (w - 24, h // 2), (20, 200, 60), -1)
    cv2.circle(img, (2 * w // 3, 2 * h // 3), 42, (40, 60, 230), -1)
    return img


def make_mask(h=384, w=384) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(m, (w // 2, h // 2), 85, 1, -1)
    return m.astype(bool)


def label(tile: np.ndarray, text: str) -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--out", default="results/phase1/degradation_grid.png")
    ap.add_argument("--perceptual", action="store_true", help="inclui LPIPS/NIQE (pesado)")
    args = ap.parse_args()

    if args.image:
        bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (384, 384))
    else:
        img = make_image()
    mask = make_mask(*img.shape[:2])

    rows = []
    metrics = {}

    pixel_axes = ["low_light", "overexposure", "resolution", "defocus_blur", "motion_blur", "jpeg"]
    for axis in pixel_axes:
        tiles = [label(img, "clean")]
        for sev in A.SEVERITIES:
            rng = get_rng("grid", axis, sev)
            if axis == "low_light":
                deg = A.low_light(img, sev, rng)
            elif axis == "overexposure":
                deg = A.overexposure(img, sev, rng)
            elif axis == "resolution":
                deg = A.resolution(img, sev, mode="downup")
            elif axis == "defocus_blur":
                deg = A.defocus_blur(img, sev, rng)
            elif axis == "motion_blur":
                deg = A.motion_blur(img, sev, rng)
            elif axis == "jpeg":
                deg = A.jpeg(img, sev, rng)
            cell = iqa_cell(img, deg, args.perceptual)
            metrics[f"{axis}/sev{sev}"] = cell
            tiles.append(label(deg, f"{axis[:6]} s{sev} {cell['psnr']:.0f}dB"))
        rows.append(np.hstack(tiles))

    # Trilha B
    for fam, fn in [("realesrgan", B.realesrgan_2nd_order), ("bsrgan", B.bsrgan_shuffle)]:
        tiles = [label(img, "clean")]
        for tier in B.TIERS:
            rng = get_rng("grid", f"track_b:{fam}", tier)
            deg, meta = fn(img, tier, rng)
            cell = iqa_cell(img, deg, args.perceptual)
            metrics[f"{fam}/{tier}"] = cell
            tiles.append(label(deg, f"{fam[:5]} {tier[:3]} {cell['psnr']:.0f}dB"))
        # preenche para o mesmo nº de colunas (6) das linhas da Trilha A
        while len(tiles) < 6:
            tiles.append(np.zeros_like(img))
        rows.append(np.hstack(tiles))

    # oclusão sintética (3 tiers)
    tiles = [label(img, "clean")]
    for tier in ("light", "moderate", "severe"):
        rng = get_rng("grid", f"occlusion:{tier}", tier)
        res = A.occlusion_synth(img, mask, tier, rng)
        vis = res.image.copy()
        cont = (res.visible_mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(cont, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 255, 0), 2)
        x, y, w, h = res.amodal_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 2)
        metrics[f"occlusion/{tier}"] = {"visible_ratio": round(res.achieved_visible_ratio, 3)}
        tiles.append(label(vis, f"occ {tier[:3]} vr{res.achieved_visible_ratio:.2f}"))
    while len(tiles) < 6:
        tiles.append(np.zeros_like(img))
    rows.append(np.hstack(tiles))

    grid = np.vstack(rows)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[grid] salvo: {out_path} ({grid.shape[1]}x{grid.shape[0]})")
    print(f"[grid] metricas: {out_path.with_suffix('.json')}")


if __name__ == "__main__":
    main()
