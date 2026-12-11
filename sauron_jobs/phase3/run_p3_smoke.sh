#!/usr/bin/env bash
# run_p3_smoke.sh — Fase 3. Gerado por scripts/generate_phase3_jobs.py (NÃO editar à mão).
# modelo(s): yolo_world_s,sam3 | uso: run_p3_smoke.sh <shard_idx> <num_shards>
set -euo pipefail
SHARD_IDX="${1:-0}"
NUM_SHARDS="${2:-1}"
# shards de run particionado: métricas finais offline a partir dos caches unidos
SKIP_METRICS=""
[ "$NUM_SHARDS" -gt 1 ] && SKIP_METRICS="--skip-metrics"
echo "=== VisionModels · Fase 3 · p3_smoke · shard $SHARD_IDX/$NUM_SHARDS · $(date -u +%FT%TZ) ==="

# .env -> ambiente (HF_TOKEN p/ repos gated, ex.: SAM 3); nunca impresso
set -a
# shellcheck disable=SC1091
[ -f .env ] && . ./.env
set +a
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0
export WANDB_MODE=disabled
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # só fallback: NUNCA trocar (Regra 7)
export YOLO_CONFIG_DIR="${HF_HOME}/ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"

# shellcheck disable=SC1091
. .venv/bin/activate

for f in data/coco/val2017 data/coco/annotations/instances_val2017.json \
         data/lvis/lvis_v1_minival_val2017.json data/trilayer/occluded_coco.pkl data/trilayer/separated_coco.pkl; do
  [ -e "$f" ] || { echo "ERRO: $f ausente (baixe no nó de login antes do submit)" >&2; exit 1; }
done

# ultralytics: CLIP via tarball HTTP (sem git); pesos/config sob HF_HOME
python -c "import clip" 2>/dev/null || python -m pip install --no-input -c constraints.txt https://github.com/ultralytics/CLIP/archive/refs/heads/main.tar.gz

OUT="results/phase3_smoke"
mkdir -p "$OUT"
CONDS_0="clean realesrgan:severe"
CONDS_1="clean realesrgan:light occlusion:moderate resolution_native:3"
CONDS_2="clean low_light:3"

echo "## yolo_world_s · lvis_minival_federated · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model yolo_world_s \
  --dataset lvis_minival_federated \
  --max-images 8 \
  --conditions $CONDS_0 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa

echo "## yolo_world_s · coco_val2017 · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model yolo_world_s \
  --dataset coco_val2017 \
  --max-images 8 \
  --conditions $CONDS_1 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa

echo "## yolo_world_s · occluded_coco · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model yolo_world_s \
  --dataset occluded_coco \
  --max-images 8 \
  --conditions $CONDS_2 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa

echo "## yolo_world_s · separated_coco · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model yolo_world_s \
  --dataset separated_coco \
  --max-images 8 \
  --conditions $CONDS_2 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa

echo "## sam3 · lvis_minival_federated · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model sam3 \
  --dataset lvis_minival_federated \
  --max-images 8 \
  --conditions $CONDS_0 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa

echo "## sam3 · coco_val2017 · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model sam3 \
  --dataset coco_val2017 \
  --max-images 8 \
  --conditions $CONDS_1 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa

echo "## sam3 · occluded_coco · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model sam3 \
  --dataset occluded_coco \
  --max-images 8 \
  --conditions $CONDS_2 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa

echo "## sam3 · separated_coco · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model sam3 \
  --dataset separated_coco \
  --max-images 8 \
  --conditions $CONDS_2 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa

echo "=== p3_smoke shard $SHARD_IDX/$NUM_SHARDS concluido -> $OUT ==="
