#!/usr/bin/env bash
# run_diag.sh — Job 1 (Fase 0). Diagnostico do ambiente Sauron.
# NAO imprime segredos. Confirma B200 MIG sm_100, torch/CUDA, RAM, disco, HF_HOME, .env.
set -euo pipefail
echo "=== VisionModels · Fase 0 · DIAG · $(date -u +%FT%TZ) ==="
mkdir -p results/phase0
OUT=results/phase0/diag_report.txt
{
  echo "# DIAG $(date -u +%FT%TZ)"
  echo "## pwd"; pwd
  echo
  echo "## nvidia-smi"
  nvidia-smi || echo "nvidia-smi INDISPONIVEL (nao deveria em job com GPU)"
  echo
  echo "## torch / GPU / arquitetura"
  python - <<'PY'
import sys, platform
print("python", sys.version.split()[0], "|", platform.platform())
try:
    import torch
    print("torch", torch.__version__, "| cuda_build", torch.version.cuda)
    print("cuda_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        i = torch.cuda.current_device()
        cap = torch.cuda.get_device_capability(i)
        print("device", torch.cuda.get_device_name(i))
        print("capability  sm_%d%d  (esperado sm_100 em B200 Blackwell)" % cap)
        print("bf16_supported", torch.cuda.is_bf16_supported())
        free, total = torch.cuda.mem_get_info(i)
        print("vram_free_GiB %.1f | total_GiB %.1f" % (free/2**30, total/2**30))
except Exception as e:
    print("ERRO torch:", e)
PY
  echo
  echo "## RAM (GB)"; free -g 2>/dev/null || cat /proc/meminfo | head -3
  echo
  echo "## CPUs"; nproc 2>/dev/null || true
  echo
  echo "## Disco ~/workspace"
  df -h "$HOME/workspace" 2>/dev/null || df -h .
  echo
  echo "## Caches compartilhados (NAO alterar — Regra 7)"
  echo "HF_HOME=${HF_HOME:-<nao definido>}"
  echo "TORCH_HOME=${TORCH_HOME:-<nao definido>}"
  if [ -n "${HF_HOME:-}" ] && [ -d "${HF_HOME}" ]; then
    echo "HF_HOME existe. Tamanho aproximado:"
    du -sh "${HF_HOME}" 2>/dev/null | awk '{print "  "$1}' || true
  fi
  echo
  echo "## .env (chaves apenas, valores ocultos)"
  if [ -f .env ]; then
    perm=$(stat -c '%a' .env 2>/dev/null || echo '?')
    echo ".env presente (perm ${perm}; esperado 600)."
    sed -E 's/=.*/=<hidden>/' .env
  else
    echo ".env AUSENTE em $(pwd). Criar com: chmod 600 .env  (contendo apenas HF_TOKEN)"
  fi
} | tee "$OUT"
echo "=== DIAG concluido -> $OUT ==="
