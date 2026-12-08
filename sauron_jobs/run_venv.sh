#!/usr/bin/env bash
# run_venv.sh — Job 2 (Fase 0). Cria .venv persistente protegendo o PyTorch Blackwell.
# Diretriz Sauron §6 e §13.1/§13.2.
set -euo pipefail
echo "=== VisionModels · Fase 0 · VENV · $(date -u +%FT%TZ) ==="
export PYTHONNOUSERSITE=1          # impede ~/.local furar o venv (Diretriz §6)
export TORCH_CUDA_ARCH_LIST=10.0   # Blackwell sm_100 p/ eventuais ops CUDA (§13.1)
mkdir -p results/phase0

if [ ! -d .venv ]; then
  echo "## criando .venv (--without-pip --system-site-packages)"
  python -m venv --without-pip --system-site-packages .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate

# pip e resolvido via system-site-packages; so instala pip no venv se faltar.
python -m pip --version >/dev/null 2>&1 || python -m ensurepip --upgrade

echo "## gerando constraints.txt (trava torch/vision/audio/triton da imagem)"
python - <<'PY' > constraints.txt
import importlib.metadata as md
for pkg in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
echo "constraints.txt:"; sed 's/^/  /' constraints.txt

echo "## instalando requirements-sauron.txt (com -c constraints.txt)"
python -m pip install --no-input -c constraints.txt -r requirements-sauron.txt

echo "## validacao de imports"
python - <<'PY' | tee results/phase0/venv_imports.txt
import importlib
mods = ["torch","torchvision","transformers","huggingface_hub","timm","einops",
        "cv2","skimage","lpips","pyiqa","pycocotools","lvis",
        "sklearn","pandas","pyarrow","zstandard","ultralytics","supervision","PIL"]
ok, bad = [], []
for m in mods:
    try:
        importlib.import_module(m); ok.append(m)
    except Exception as e:
        bad.append((m, str(e)[:140]))
import torch
print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| available", torch.cuda.is_available())
print("OK (%d): %s" % (len(ok), ", ".join(ok)))
if bad:
    print("FALHAS (%d):" % len(bad))
    for m, e in bad:
        print("  -", m, "::", e)
else:
    print("FALHAS: nenhuma")
PY
echo "=== VENV concluido ==="
