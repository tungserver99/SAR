#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u main_radioactive_sar.py --mode spsr-student --output radioactive_sar_runs/spsr_pilot_001_r128_e3
