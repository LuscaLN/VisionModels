#!/usr/bin/env bash
# run_p3_latency.sh — Fase 3 / RQ5. Gerado por scripts/generate_phase3_jobs.py.
set -euo pipefail
echo "=== VisionModels · Fase 3 · latência · $(date -u +%FT%TZ) ==="
set -a
# shellcheck disable=SC1091
[ -f .env ] && . ./.env
set +a
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0
export WANDB_MODE=disabled
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export YOLO_CONFIG_DIR="${HF_HOME}/ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"
export APE_SRC="$HF_HOME/ape_src/APE-main"
# shellcheck disable=SC1091
. .venv/bin/activate
python -u scripts/run_latency_benchmark.py \
  --models sam3 owlv2_base owlv2_large grounding_dino_base mm_grounding_dino omdet_turbo yolo_world_l yolo_world_s yoloe_l yoloe_s ape grounded_sam2 \
  --n 200 --warmup 10 --resume \
  --out results/phase3_latency/latency_b200.json
echo "=== latência concluida -> results/phase3_latency/latency_b200.json ==="
