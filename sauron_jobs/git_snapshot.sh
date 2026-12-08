#!/usr/bin/env bash
# git_snapshot.sh — rodar no NÓ DE LOGIN antes de todo `sauron submit`.
# Grava commit atual + estado dirty em .git/sauron-snapshot (Diretriz Sauron §12/§13.4).
# A imagem pytorch/pytorch NÃO tem git dentro do container; loggers leem este snapshot.
set -eu   # rodado com `sh` no no de login (dash); dash nao suporta `pipefail`
test -d .git || { echo "ERRO: nao e um repositorio git (rode na raiz do projeto)"; exit 1; }
SNAP=.git/sauron-snapshot
COMMIT=$(git rev-parse HEAD)
if [ -z "$(git status --porcelain)" ]; then STATE=clean; else STATE=dirty; fi
{
  echo "commit=$COMMIT"
  echo "state=$STATE"
  echo "branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "snapshot_utc=$(date -u +%FT%TZ)"
} > "$SNAP"
echo "snapshot gravado: $COMMIT ($STATE)"
