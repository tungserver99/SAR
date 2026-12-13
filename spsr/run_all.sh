#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u main_radioactive_sar.py --mode spsr-all --output radioactive_sar_runs/spsr_noise_aware_r128_e3
