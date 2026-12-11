#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) de job_p3_ape_s10of14.yaml (Diretriz §12/§13.3).
set -e
exec bash sauron_jobs/phase3/run_p3_ape.sh 10 14
