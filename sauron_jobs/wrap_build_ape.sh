#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) referenciado em job_build_ape.yaml (Diretriz §12/§13.3).
set -e
exec bash sauron_jobs/run_build_ape.sh
