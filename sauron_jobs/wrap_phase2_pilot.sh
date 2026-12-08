#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) referenciado em job_phase2_pilot.yaml (Diretriz §12/§13.3).
set -e
exec bash sauron_jobs/run_phase2_pilot.sh
