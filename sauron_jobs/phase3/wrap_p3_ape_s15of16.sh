#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) de job_p3_ape_s15of16.yaml (Diretriz §12/§13.3).
set -e
exec bash sauron_jobs/phase3/run_p3_ape.sh 15 16
