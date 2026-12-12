#!/usr/bin/env bash
# run_p3_yolo_world_l_abl.sh — Fase 3. Gerado por scripts/generate_phase3_jobs.py (NÃO editar à mão).
# modelo(s): yolo_world_l | uso: run_p3_yolo_world_l_abl.sh <shard_idx> <num_shards>
set -euo pipefail
SHARD_IDX="${1:-0}"
NUM_SHARDS="${2:-1}"
# produção (pré-registro §7): só inferência na GPU; métricas recomputadas offline,
# sem GPU, a partir dos caches .jsonl.zst (evita minutos de B200 e OOM de RAM, job #5828)
SKIP_METRICS="--skip-metrics"
echo "=== VisionModels · Fase 3 · p3_yolo_world_l_abl · shard $SHARD_IDX/$NUM_SHARDS · $(date -u +%FT%TZ) ==="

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

OUT="results/phase3"
mkdir -p "$OUT"
CONDS_0="occlusion:light occlusion:moderate occlusion:severe resolution_native:1 resolution_native:2 resolution_native:3 resolution_native:4 resolution_native:5"

echo "## yolo_world_l · coco_val2017 · shard $SHARD_IDX/$NUM_SHARDS"
# shellcheck disable=SC2086
python -u scripts/run_benchmark.py \
  --model yolo_world_l \
  --dataset coco_val2017 \
  --conditions $CONDS_0 \
  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" \
  --out-dir "$OUT" $SKIP_METRICS \
  --resume --compute-iqa --run-tag abl

echo "=== p3_yolo_world_l_abl shard $SHARD_IDX/$NUM_SHARDS concluido -> $OUT ==="
