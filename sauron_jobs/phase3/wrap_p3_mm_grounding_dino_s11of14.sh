#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) de job_p3_mm_grounding_dino_s11of14.yaml (Diretriz §12/§13.3).
set -e
exec bash sauron_jobs/phase3/run_p3_mm_grounding_dino.sh 11 14
