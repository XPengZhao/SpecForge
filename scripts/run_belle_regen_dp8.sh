#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible entry point for existing BELLE jobs.
DATASET=belle exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_regen_dp8.sh" "$@"
