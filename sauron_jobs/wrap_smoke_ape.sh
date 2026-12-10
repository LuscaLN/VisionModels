#!/usr/bin/env bash
# Wrapper curto (<=4096 chars) referenciado em job_smoke_ape.yaml.
set -e
exec bash sauron_jobs/run_smoke_ape.sh
