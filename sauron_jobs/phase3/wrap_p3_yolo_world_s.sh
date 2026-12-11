#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) de job_p3_yolo_world_s.yaml (Diretriz §12/§13.3).
set -e
exec bash sauron_jobs/phase3/run_p3_yolo_world_s.sh 0 1
