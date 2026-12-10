#!/usr/bin/env bash
# run_smoke_ape.sh - smoke real do APE-L_D (load + 1 forward validado).
# Checkpoint -> HF_HOME via hf_hub_download; fonte/configs do APE -> $HF_HOME/ape_src (nunca no cwd).
set -euo pipefail
echo "=== VisionModels - SMOKE APE - $(date -u +%FT%TZ) ==="
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0

set -a
# shellcheck disable=SC1091
[ -f .env ] && . ./.env
set +a
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

# shellcheck disable=SC1091
. .venv/bin/activate
mkdir -p results/phase2_remaining

python -c "import detectron2, ape" || { echo "ERRO: detectron2/ape ausentes no .venv (rode vm-build-ape)"; exit 1; }

# arvore do repo APE (configs .py), fora do projeto
export APE_SRC="$HF_HOME/ape_src/APE-main"
if [ ! -f "$APE_SRC/configs/LVISCOCOCOCOSTUFF_O365_OID_VGR_SA1B_REFCOCO_GQA_PhraseCut_Flickr30k/ape_deta/ape_deta_vitl_eva02_clip_vlf_lsj1024_cp_16x4_1080k.py" ]; then
  mkdir -p "$HF_HOME/ape_src"
  python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/shenyunhang/APE/archive/refs/heads/main.tar.gz', '$HF_HOME/ape_src/ape.tar.gz')"
  tar -xzf "$HF_HOME/ape_src/ape.tar.gz" -C "$HF_HOME/ape_src"
fi

# deps de config (best-effort; torch travado por constraints.txt)
python -m pip install --no-input -c constraints.txt timm einops pycocotools open_clip_torch ftfy regex scipy shapely lvis 2>&1 | tail -3 || true
python -c "import fairscale, open_clip, ftfy, nltk, sentencepiece, shapely" 2>/dev/null || \
  python -m pip install --no-input -c constraints.txt fairscale open-clip-torch ftfy regex nltk sentencepiece shapely
python -c "import panopticapi" 2>/dev/null || python -m pip install --no-input --no-deps -c constraints.txt https://github.com/cocodataset/panopticapi/archive/refs/heads/master.tar.gz 2>&1 | tail -3 || true
python -c "import wandb" 2>/dev/null || python -m pip install --no-input -c constraints.txt wandb 2>&1 | tail -3 || true
export WANDB_MODE=disabled
python -c "import detrex" 2>/dev/null || python -m pip install --no-input --no-build-isolation --no-deps -c constraints.txt https://github.com/IDEA-Research/detrex/archive/refs/heads/main.tar.gz 2>&1 | tail -3 || true

python -u scripts/smoke_remaining.py --only ape --out results/phase2_remaining/smoke_ape.json
echo "=== SMOKE APE concluido -> results/phase2_remaining/smoke_ape.json ==="