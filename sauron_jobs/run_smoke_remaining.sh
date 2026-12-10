#!/usr/bin/env bash
# run_smoke_remaining.sh — Etapa B1. Smoke (load + 1 forward validado) dos 5
# modelos restantes: mm_grounding_dino, yolo_world_{s,l}, yoloe_{s,l},
# grounded_sam2, ape. Pesos SEMPRE em HF_HOME (Regra 7).
set -euo pipefail
echo "=== VisionModels · Fase 2 · SMOKE RESTANTES · $(date -u +%FT%TZ) ==="
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0

# .env -> ambiente (HF_TOKEN, HF_HOME, ...)
set -a
# shellcheck disable=SC1091
[ -f .env ] && . ./.env
set +a

# ultralytics: config + pesos sob HF_HOME (nunca no cwd do projeto)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$HF_HOME/ultralytics/config}"
mkdir -p "$YOLO_CONFIG_DIR"

# shellcheck disable=SC1091
. .venv/bin/activate
mkdir -p results/phase2_remaining

# CLIP (ultralytics) via tarball HTTP, sem git (YOLO-World/YOLOE precisam)
python -c "import clip" 2>/dev/null || python -m pip install --no-input -c constraints.txt https://github.com/ultralytics/CLIP/archive/refs/heads/main.tar.gz

python -u scripts/smoke_remaining.py \
  --out results/phase2_remaining/smoke_remaining.json

echo "=== SMOKE RESTANTES concluido -> results/phase2_remaining/smoke_remaining.json ==="
