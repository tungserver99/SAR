#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[SPSR benchmark] Starting Python with faulthandler enabled" >&2
export PYTORCH_NVML_BASED_CUDA_CHECK=1
python -u -X faulthandler -m spsr.benchmark_inference
