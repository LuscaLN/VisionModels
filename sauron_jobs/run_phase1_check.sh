#!/usr/bin/env bash
# run_phase1_check.sh — Fase 1. Valida o pipeline de degradação na B200 com
# lpips/pyiqa reais: roda os testes unitários e gera a grade visual + IQA perceptual.
set -euo pipefail
echo "=== VisionModels · Fase 1 · CHECK · $(date -u +%FT%TZ) ==="
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0
# shellcheck disable=SC1091
. .venv/bin/activate
mkdir -p results/phase1

echo "## pytest (determinismo, dimensões, oclusão, PSNR/SSIM, Boundary-IoU)"
python -c "import pytest" 2>/dev/null || python -m pip install --no-input -c constraints.txt pytest
python -m pytest tests/test_degradation.py -q

echo "## grade visual + IQA perceptual (LPIPS/NIQE reais na GPU)"
python scripts/generate_phase1_grid.py --perceptual \
  --out results/phase1/degradation_grid.png

echo "=== Fase 1 CHECK concluido -> results/phase1/ ==="
