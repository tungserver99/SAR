#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR/portable_bundle"
OUTPUT_DIR="$SCRIPT_DIR/radioactive_sar_runs/psar_pilot_001"
CLI="$SCRIPT_DIR/main_radioactive_sar.py"

if [[ ! -f "$SCRIPT_DIR/klrd_rs/e2/frozen.py" ]]; then
  echo "SAR's vendored KLRD-RS modules are missing. Restore the tracked klrd_rs/ folder." >&2
  exit 2
fi
if [[ ! -f "$REPO_ROOT/sar_portable_assets.json" ]]; then
  echo "P-SAR requires SAR's frozen E1 portable bundle at $REPO_ROOT." >&2
  echo "Upload the existing portable_bundle/ folder to the SAR directory on this server, then rerun this launcher." >&2
  exit 2
fi
if [[ $# -ne 0 ]]; then
  echo "Usage: bash run_projected_sar.sh" >&2
  exit 2
fi

python "$CLI" --mode inspect --strict --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
python "$CLI" --mode psar-calibrate --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
python "$CLI" --mode psar-generate --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
python "$CLI" --mode psar-verify-teacher --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
python "$CLI" --mode sft --arm sar --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
python "$CLI" --mode evaluate --arm sar --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
python "$CLI" --mode psar-report --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
