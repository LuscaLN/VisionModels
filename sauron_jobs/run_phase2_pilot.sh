#!/usr/bin/env bash
# run_phase2_pilot.sh — Fase 2B. Piloto: 200 imgs estratificadas do LVIS minival
# federado x 6 condições x 4 modelos validados na B200, com checkpoint/resume.
set -euo pipefail
echo "=== VisionModels · Fase 2 · PILOTO · $(date -u +%FT%TZ) ==="
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0

# .env -> ambiente (HF_TOKEN é obrigatório p/ SAM 3, repo gated)
set -a
# shellcheck disable=SC1091
[ -f .env ] && . ./.env
set +a

# shellcheck disable=SC1091
. .venv/bin/activate
mkdir -p results/phase2_pilot

echo "## fetch_datasets (idempotente, ~1.2 GB)"
rm -f data/coco/*.part data/lvis/*.part
python -u scripts/fetch_datasets.py --root data

DATASET="lvis_minival_federated"
OUT="results/phase2_pilot"
CONDS="clean jpeg:2 jpeg:5 low_light:3 defocus_blur:3 realesrgan:moderate"
MODELS="sam3 owlv2_base grounding_dino_base omdet_turbo"

for m in $MODELS; do
  echo "## modelo: $m"
  # shellcheck disable=SC2086
  python scripts/run_benchmark.py \
    --model "$m" \
    --dataset "$DATASET" \
    --max-images 200 \
    --conditions $CONDS \
    --out-dir "$OUT" \
    --resume \
    --compute-iqa
done

echo "## consolidação do piloto"
python scripts/aggregate_pilot.py --in-dir "$OUT" --out "$OUT"

echo "=== PILOTO concluido -> $OUT/pilot_summary.(md|json) ==="
