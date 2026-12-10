#!/usr/bin/env bash
# run_build_ape.sh — build dedicado de detectron2 + APE para Blackwell sm_100.
# Instala via tarball HTTP (sem git), protegendo o PyTorch da imagem (Diretriz §13.2).
set -uo pipefail
echo "=== VisionModels · BUILD detectron2/APE · $(date -u +%FT%TZ) ==="
export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0
export FORCE_CUDA=1
export MAX_JOBS=8

mkdir -p results/phase2_remaining
REPORT=results/phase2_remaining/build_ape_report.txt
: > "$REPORT"
log() { echo "$*" | tee -a "$REPORT"; }

# shellcheck disable=SC1091
. .venv/bin/activate

# constraints.txt: trava torch/vision/audio/triton da imagem
python - <<'PY' > constraints.txt
import importlib.metadata as md
for pkg in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
TORCH_BEFORE=$(python -c "import torch; print(torch.__version__)")
log "torch antes: $TORCH_BEFORE"

DET_OK=NAO; APE_OK=NAO; DET_ERR=""; APE_ERR=""

log "## deps leves"
python -m pip install --no-input -c constraints.txt \
  fvcore iopath omegaconf hydra-core yacs cloudpickle termcolor tabulate \
  || log "AVISO: falha ao instalar deps leves"

log "## detectron2 (tarball HTTP, --no-build-isolation --no-deps)"
if python -c "import detectron2; from detectron2 import _C" 2>/dev/null; then
  log "detectron2 ja instalado com _C: pulando reinstalacao"
  DET_OK=SIM
elif python -m pip install --no-input --no-build-isolation --no-deps -c constraints.txt \
     https://github.com/facebookresearch/detectron2/archive/refs/heads/main.tar.gz; then
  if python -c "import detectron2; from detectron2 import _C; print('detectron2', detectron2.__version__)"; then
    DET_OK=SIM
  else
    DET_ERR="instalou mas import/_C falhou"
  fi
else
  DET_ERR="pip install falhou (ver log do job)"
fi

if [ "$DET_OK" = SIM ]; then
  log "## APE (tarball HTTP + patch PyTorch 2.13, --no-build-isolation --no-deps)"
  APE_DIR=/tmp/ape_build
  rm -rf "$APE_DIR"; mkdir -p "$APE_DIR"
  if python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/shenyunhang/APE/archive/refs/heads/main.tar.gz', '/tmp/ape_build/ape.tar.gz')" && tar -xzf /tmp/ape_build/ape.tar.gz -C "$APE_DIR"; then
    SRC="$APE_DIR/APE-main"
    CSRC="$SRC/ape/layers/csrc/MsDeformAttn"
    # PyTorch 2.13: Tensor::type() removido. Primeiro .type().is_cuda() -> .is_cuda(),
    # depois o restante .type() (AT_DISPATCH_*, value.type()) -> .scalar_type().
    find "$CSRC" -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.cpp' \) \
      -exec sed -i -e 's/\.type()\.is_cuda()/.is_cuda()/g' -e 's/\.type()/.scalar_type()/g' {} +
    log "patch aplicado; .type() restantes: $(grep -rE '\.type\(\)' "$CSRC" | wc -l)"
    if python -m pip install --no-input --no-build-isolation --no-deps -c constraints.txt "$SRC"; then
      if python -c "import detectron2; from detectron2 import _C; import ape; print('ape ok')"; then
        APE_OK=SIM
      else
        APE_ERR="instalou mas import ape falhou"
      fi
    else
      APE_ERR="pip install falhou (ver log do job)"
    fi
  else
    APE_ERR="download do tarball APE falhou"
  fi
else
  APE_ERR="pulado: detectron2 nao compilou"
fi

TORCH_AFTER=$(python -c "import torch; print(torch.__version__)")
{
  echo "detectron2: $DET_OK ${DET_ERR}"
  echo "ape: $APE_OK ${APE_ERR}"
  echo "torch depois: $TORCH_AFTER"
  [ "$TORCH_BEFORE" = "$TORCH_AFTER" ] && echo "torch preservado: SIM" || echo "torch preservado: NAO"
} | tee -a "$REPORT"
echo "=== BUILD concluido -> $REPORT ==="
