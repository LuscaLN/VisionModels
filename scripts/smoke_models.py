#!/usr/bin/env python
"""smoke_models.py — Fase 0, Job 3.

Smoke test progressivo: para cada modelo disponivel, tenta (1) carregar os pesos
(de HF_HOME quando via `transformers`) e (2) rodar UM forward numa imagem sintetica,
registrando tempo de carga, pico de VRAM/RAM e segundos/imagem.

Objetivos:
  - validar que o .venv + pesos funcionam em B200 sm_100 ANTES da matriz pesada;
  - produzir results/phase0/smoke_report.json com as medidas para o Gate 0.

Conformidade Sauron: modelos `transformers` baixam para HF_HOME automaticamente
(cache compartilhado, permitido). Frameworks que baixam pesos para a pasta do
projeto (ex.: ultralytics .pt no cwd) ficam DIFERIDOS por padrao (Regra 7); so
rodam com VM_SMOKE_HEAVY=1 apos o peso ser pre-buscado para HF_HOME na Fase 1.

Este script e DEFENSIVO: falha de um modelo nao derruba os demais.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import time
import traceback
from datetime import datetime, timezone

import numpy as np

try:
    import yaml
except Exception as e:  # pragma: no cover
    raise SystemExit(f"PyYAML ausente: {e}")

import torch


def peak_ram_mb() -> float:
    # ru_maxrss em KB no Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def reset_cuda_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 2**20
    return 0.0


def synth_image(h: int = 640, w: int = 640):
    from PIL import Image
    rng = np.random.default_rng(20261207)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr)


PROMPTS = ["person", "dog", "car"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def hf_token() -> str | None:
    """Le HF_TOKEN do ambiente (vem de `source .env` no job). NUNCA logar o valor."""
    return os.environ.get("HF_TOKEN") or None


# ---- carregadores por modelo (apenas os triviais via transformers no smoke) ----
def load_owlv2(hf_id):
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    proc = Owlv2Processor.from_pretrained(hf_id)
    model = Owlv2ForObjectDetection.from_pretrained(hf_id).to(DEVICE).eval()

    def run(img):
        inp = proc(text=[PROMPTS], images=img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            model(**inp)
    return model, run


def load_zero_shot_od(hf_id):
    # Grounding DINO / OmDet-Turbo expostos como zero-shot object detection no transformers
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    proc = AutoProcessor.from_pretrained(hf_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(hf_id).to(DEVICE).eval()
    text = ". ".join(PROMPTS) + " ."

    def run(img):
        inp = proc(images=img, text=text, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            model(**inp)
    return model, run


def load_sam3(hf_id):
    """SAM 3 (facebook/sam3) via HF_HOME + HF_TOKEN (licenca ja obtida pelo Gestor).

    Repo gated: exige `token=` no from_pretrained. A API exata (nomes de classe)
    ainda pode variar entre versoes do `transformers`; tentamos as rotas mais
    prováveis em ordem e propagamos um erro claro se nenhuma funcionar — o
    smoke_one() captura e registra status=failed sem derrubar os demais modelos.
    """
    tok = hf_token()
    attempts = []

    try:
        from transformers import Sam3Model, Sam3Processor  # nome esperado (API dedicada)
        proc = Sam3Processor.from_pretrained(hf_id, token=tok)
        model = Sam3Model.from_pretrained(hf_id, token=tok).to(DEVICE).eval()

        def run(img):
            inp = proc(images=img, text=[PROMPTS[0]], return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                model(**inp)
        return model, run
    except Exception as e:
        attempts.append(f"Sam3Model/Sam3Processor: {e}")

    try:
        from transformers import AutoModel, AutoProcessor  # fallback generico (Auto*)
        proc = AutoProcessor.from_pretrained(hf_id, token=tok, trust_remote_code=True)
        model = AutoModel.from_pretrained(hf_id, token=tok, trust_remote_code=True).to(DEVICE).eval()

        def run(img):
            inp = proc(images=img, text=[PROMPTS[0]], return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                model(**inp)
        return model, run
    except Exception as e:
        attempts.append(f"AutoModel/AutoProcessor(trust_remote_code): {e}")

    raise RuntimeError(
        "SAM 3 indisponivel nesta versao de transformers/sam3. Tentativas: "
        + " | ".join(attempts)[:500]
    )


# chave do modelo -> (fn_loader, kwargs) ; so os carregaveis trivialmente no smoke
TRANSFORMERS_LOADERS = {
    "sam3": (load_sam3, "facebook/sam3"),
    "owlv2_base": (load_owlv2, "google/owlv2-base-patch16-ensemble"),
    "owlv2_large": (load_owlv2, "google/owlv2-large-patch14-ensemble"),
    "grounding_dino_base": (load_zero_shot_od, "IDEA-Research/grounding-dino-base"),
    "omdet_turbo": (load_zero_shot_od, "omlab/omdet-turbo-swin-tiny-hf"),
}

# diferidos p/ Fase 1 (precisam de wrapper dedicado e/ou pesos pre-buscados em HF_HOME)
DEFERRED = {
    "mm_grounding_dino": "port transformers a confirmar; senao mmdet/mmcv (compila sm_100)",
    "yolo_world_l": "ultralytics baixa .pt no cwd (Regra 7); pre-buscar p/ HF_HOME",
    "yolo_world_s": "ultralytics baixa .pt no cwd (Regra 7); pre-buscar p/ HF_HOME",
    "yoloe_l": "ultralytics YOLOE; pre-buscar pesos p/ HF_HOME",
    "yoloe_s": "ultralytics YOLOE; pre-buscar pesos p/ HF_HOME",
    "ape": "detectron2 + ops custom (TORCH_CUDA_ARCH_LIST=10.0); build dedicado",
    "grounded_sam2": "pipeline MM-G-DINO + SAM 2; wrapper dedicado",
}


def smoke_one(key: str) -> dict:
    rec = {"model": key, "status": "unknown"}
    loader = TRANSFORMERS_LOADERS.get(key)
    if loader is None:
        rec["status"] = "deferred_fase1"
        rec["reason"] = DEFERRED.get(key, "requer wrapper dedicado")
        return rec
    fn, hf_id = loader
    rec["hf_id"] = hf_id
    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        reset_cuda_peak()
        t0 = time.time()
        model, run = fn(hf_id)
        rec["load_s"] = round(time.time() - t0, 2)
        img = synth_image()
        run(img)  # warm-up
        reset_cuda_peak()
        t1 = time.time()
        run(img)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        rec["sec_per_img"] = round(time.time() - t1, 3)
        rec["peak_vram_mb"] = round(peak_vram_mb(), 1)
        rec["peak_ram_mb"] = round(peak_ram_mb(), 1)
        rec["status"] = "ok"
        del model, run
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        rec["status"] = "failed"
        rec["error"] = str(e)[:300]
        rec["trace_tail"] = traceback.format_exc().splitlines()[-3:]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/models.yaml")
    ap.add_argument("--out", default="results/phase0/smoke_report.json")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_keys = list(cfg.get("models", {}).keys())

    env = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "device": DEVICE,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "hf_home": os.environ.get("HF_HOME", "<nao definido>"),
        "heavy_enabled": os.environ.get("VM_SMOKE_HEAVY", "0") == "1",
    }
    if torch.cuda.is_available():
        i = torch.cuda.current_device()
        cap = torch.cuda.get_device_capability(i)
        env["device_name"] = torch.cuda.get_device_name(i)
        env["sm"] = f"sm_{cap[0]}{cap[1]}"
        env["bf16"] = torch.cuda.is_bf16_supported()

    print(f"[smoke] device={DEVICE} torch={env['torch']} sm={env.get('sm','?')}")
    results = []
    for key in model_keys:
        print(f"[smoke] -> {key}")
        rec = smoke_one(key)
        print(f"         {rec.get('status')} "
              f"{rec.get('sec_per_img','')} {rec.get('peak_vram_mb','')}MB "
              f"{rec.get('reason', rec.get('error',''))}")
        results.append(rec)

    report = {"env": env, "results": results}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_def = sum(1 for r in results if r["status"] == "deferred_fase1")
    n_fail = sum(1 for r in results if r["status"] == "failed")
    print(f"[smoke] OK={n_ok} diferidos={n_def} falhas={n_fail} -> {args.out}")


if __name__ == "__main__":
    main()
