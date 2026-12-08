#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) referenciado em job_phase1_check.yaml (Diretriz §12/§13.3).
# cwd = ~/workspace/VisionModels.
set -e
exec bash sauron_jobs/run_phase1_check.sh
