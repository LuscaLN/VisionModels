#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) de job_p3_grounding_dino_base_s06of11.yaml (Diretriz §12/§13.3).
set -e
exec bash sauron_jobs/phase3/run_p3_grounding_dino_base.sh 6 11
