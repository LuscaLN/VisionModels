#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) referenciado em job_diag.yaml (Diretriz §12/§13.3).
# cwd = ~/workspace/VisionModels (campo workspace do yaml).
set -e
exec bash sauron_jobs/run_diag.sh
