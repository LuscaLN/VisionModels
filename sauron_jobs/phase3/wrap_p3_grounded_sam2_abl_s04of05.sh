#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) de job_p3_grounded_sam2_abl_s04of05.yaml (Diretriz §12/§13.3).
set -e
exec bash sauron_jobs/phase3/run_p3_grounded_sam2_abl.sh 4 5
