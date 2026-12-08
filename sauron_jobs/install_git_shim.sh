#!/usr/bin/env bash
# install_git_shim.sh — roda DENTRO do container (no job), sem root.
# Cria um shim de `git` em .venv/bin/git para loggers de experimento que chamam
# git dentro do container (a imagem pytorch/pytorch nao tem git). O commit e o
# estado dirty vem de .git/sauron-snapshot (Diretriz Sauron §12).
set -euo pipefail
test -d .venv || { echo "ERRO: .venv ausente (rode o job venv antes)"; exit 1; }
SHIM=.venv/bin/git
cat > "$SHIM" <<'EOF'
#!/usr/bin/env bash
# git shim minimo (Fase Sauron). Le .git/sauron-snapshot.
SNAP=".git/sauron-snapshot"
get(){ grep -E "^$1=" "$SNAP" 2>/dev/null | head -1 | cut -d= -f2-; }
case "$1 $2" in
  "rev-parse HEAD")          get commit ;;
  "rev-parse --abbrev-ref")  get branch ;;
  "describe "*|"describe ")  get commit ;;
  "status --porcelain")      [ "$(get state)" = "dirty" ] && echo " M (snapshot)" || true ;;
  *)                         exit 0 ;;   # nao suportado: silencioso e sucesso
esac
EOF
chmod +x "$SHIM"
echo "shim de git instalado em $SHIM (commit=$(.venv/bin/git rev-parse HEAD 2>/dev/null || echo '?'))"
