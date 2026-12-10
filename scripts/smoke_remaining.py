#!/usr/bin/env python
"""smoke_remaining.py — Etapa B1: smoke dos 5 modelos/famílias restantes.

Para cada chave (via `visionmodels.models.registry`, mesmos wrappers do benchmark):
  1. `build()` + `load()` (pesos em HF_HOME; ultralytics em HF_HOME/ultralytics);
  2. 1 forward de aquecimento + 1 forward medido numa imagem real (COCO val2017
     se existir em data/) ou sintética;
  3. valida a `Prediction` (caixas finitas; máscaras RLE quando `produces_masks`).

Defensivo: falha de um modelo não derruba os demais. Também verifica a Regra 7
(nenhum peso novo `.pt/.pth/.ts/.safetensors` surgiu no cwd do projeto).

Saída: results/phase2_remaining/smoke_remaining.json com, por modelo:
  status, load_s, sec_per_img, peak_vram_mb, n_boxes, n_masks, error.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_MODELS = [
    "mm_grounding_dino",
    "yolo_world_s",
    "yolo_world_l",
    "yoloe_s",
    "yoloe_l",
    "grounded_sam2",
    "ape",
]
PROMPTS = ["person", "dog", "car", "chair", "cup"]
WEIGHT_EXTS = (".pt", ".pth", ".ts", ".safetensors", ".bin", ".onnx")


def _weights_in_cwd() -> set:
    return {p for p in os.listdir(".") if p.lower().endswith(WEIGHT_EXTS)}


def load_image():
    """Imagem real (1ª do COCO val2017) se disponível; senão sintética 640x640."""
    from PIL import Image

    files = sorted(glob.glob("data/coco/val2017/*.jpg"))[:1]
    if files:
        return np.asarray(Image.open(files[0]).convert("RGB")), files[0]
    rng = np.random.default_rng(20261210)
    return rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8), "synthetic"


def validate(pred, produces_masks: bool) -> list:
    problems = []
    if not np.all(np.isfinite(pred.boxes_xyxy)):
        problems.append("caixas não finitas")
    if len(pred) and np.any(pred.boxes_xyxy[:, 2:] < pred.boxes_xyxy[:, :2]):
        problems.append("caixas com x1<x0 ou y1<y0")
    if produces_masks and pred.masks_rle is None:
        problems.append("produces_masks=True mas masks_rle=None")
    return problems


def smoke_one(key: str, img: np.ndarray, torch, device: str, conf: float) -> dict:
    from visionmodels.models import build

    rec = {"model": key, "status": "unknown", "error": None}
    model = None
    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = build(key, device=device)
        rec["source"] = model.source
        rec["produces_masks"] = bool(model.produces_masks)
        t0 = time.time()
        model.load()
        rec["load_s"] = round(time.time() - t0, 2)

        model.predict(img, PROMPTS, conf_threshold=conf)  # aquecimento
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        pred = model.predict(img, PROMPTS, conf_threshold=conf)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        rec["sec_per_img"] = round(time.time() - t1, 4)
        rec["peak_vram_mb"] = (
            round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else 0.0
        )
        rec["n_boxes"] = len(pred)
        rec["n_masks"] = len(pred.masks_rle) if pred.masks_rle is not None else 0
        if len(pred):
            rec["max_score"] = round(float(pred.scores.max()), 4)
            rec["cats_seen"] = sorted({int(c) for c in pred.category_ids})
        if pred.masks_rle and len(pred):
            bfm = pred.boxes_from_mask_xyxy
            rec["box_vs_mask_mean_abs_px"] = round(float(np.abs(bfm - pred.boxes_xyxy).mean()), 2)
        for k in ("detector", "segmenter"):
            if k in pred.meta:
                rec[k] = pred.meta[k]
        problems = validate(pred, model.produces_masks)
        rec["status"] = "ok" if not problems else "invalid_prediction"
        if problems:
            rec["error"] = "; ".join(problems)
    except Exception as e:
        rec["status"] = "failed"
        rec["error"] = f"{type(e).__name__}: {e}"[:600]
        rec["trace_tail"] = traceback.format_exc().splitlines()[-4:]
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--only", nargs="+", default=None, help="restringe a estas chaves (sobrepõe --models)")
    ap.add_argument("--out", default="results/phase2_remaining/smoke_remaining.json")
    ap.add_argument("--conf", type=float, default=0.05)
    args = ap.parse_args()
    if args.only:
        args.models = args.only

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "hf_home": os.environ.get("HF_HOME", "<nao definido>"),
        "yolo_config_dir": os.environ.get("YOLO_CONFIG_DIR"),
    }
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import ultralytics

        env["ultralytics"] = ultralytics.__version__
    except Exception as e:
        env["ultralytics"] = f"indisponivel: {e}"
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        env["device_name"] = torch.cuda.get_device_name(0)
        env["sm"] = f"sm_{cap[0]}{cap[1]}"
        env["bf16"] = torch.cuda.is_bf16_supported()

    img, img_src = load_image()
    env["image"] = img_src
    env["image_hw"] = list(img.shape[:2])
    print(f"[smoke-rem] device={device} sm={env.get('sm', '?')} img={img_src}", flush=True)

    before = _weights_in_cwd()
    results = []
    for key in args.models:
        print(f"[smoke-rem] -> {key}", flush=True)
        rec = smoke_one(key, img, torch, device, args.conf)
        new_files = sorted(_weights_in_cwd() - before)
        if new_files:
            rec["cwd_pollution"] = new_files  # violação da Regra 7
        print(
            f"   {rec['status']} load={rec.get('load_s')}s spi={rec.get('sec_per_img')}s "
            f"vram={rec.get('peak_vram_mb')}MB boxes={rec.get('n_boxes')} masks={rec.get('n_masks')} "
            f"{rec.get('error') or ''}",
            flush=True,
        )
        results.append(rec)

    report = {"env": env, "results": results}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    n_ok = sum(r["status"] == "ok" for r in results)
    print(f"[smoke-rem] OK={n_ok}/{len(results)} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
