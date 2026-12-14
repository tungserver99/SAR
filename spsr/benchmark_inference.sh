#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u -m spsr.benchmark_inference
