#!/usr/bin/env bash
# run_smoke.sh — Job 3 (Fase 0). Smoke test progressivo de carga + 1 forward.
set -euo pipefail
echo "=== VisionModels · Fase 0 · SMOKE · $(date -u +%FT%TZ) ==="
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi
mkdir -p results/phase0
# shellcheck disable=SC1091
. .venv/bin/activate
python scripts/smoke_models.py \
  --config configs/models.yaml \
  --out results/phase0/smoke_report.json
echo "=== SMOKE concluido -> results/phase0/smoke_report.json ==="
