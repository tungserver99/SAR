#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[SPSR benchmark] Starting Python with faulthandler enabled" >&2
python -u -X faulthandler -m spsr.benchmark_inference
