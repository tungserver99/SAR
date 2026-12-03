#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/klrd_rs/e2/frozen.py" ]]; then
  REPO_ROOT="$SCRIPT_DIR"
elif [[ -f "$SCRIPT_DIR/../KLRD_RS/klrd_rs/e2/frozen.py" ]]; then
  REPO_ROOT="$(cd -- "$SCRIPT_DIR/../KLRD_RS" && pwd)"
else
  echo "KLRD_RS source not found. Place this folder beside the KLRD_RS checkout." >&2
  exit 2
fi

if [[ $# -gt 3 ]]; then
  echo "Usage: bash run_radioactive_sar.sh [TRAIN_PROMPTS.jsonl [EVAL_PROMPTS.jsonl] [OUTPUT_DIR]]" >&2
  echo "With no prompts, receipt-verified E3 pilot training prompts and frozen E2 group0 are used." >&2
  exit 2
fi

PROMPT_ARGS=()
if [[ $# -ge 1 && -n "$1" ]]; then
  TRAIN_PROMPTS="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
  PROMPT_ARGS+=(--train-prompts "$TRAIN_PROMPTS")
fi
if [[ $# -ge 2 && -n "$2" ]]; then
  EVAL_PROMPTS="$(cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2")"
  PROMPT_ARGS+=(--eval-prompts "$EVAL_PROMPTS")
fi
OUTPUT_DIR="${3:-$SCRIPT_DIR/radioactive_sar_runs/pilot_001}"
CLI="$SCRIPT_DIR/main_radioactive_sar.py"

python "$CLI" --mode inspect --strict --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR" \
  "${PROMPT_ARGS[@]}"
python "$CLI" --mode calibrate --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"

for ARM in clean klrd sar random_gate; do
  python "$CLI" --mode generate --arm "$ARM" --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR" \
    "${PROMPT_ARGS[@]}"
done

for ARM in clean klrd sar random_gate; do
  python "$CLI" --mode sft --arm "$ARM" --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
done

for ARM in clean klrd sar random_gate; do
  python "$CLI" --mode evaluate --arm "$ARM" --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
done

python "$CLI" --mode report --repo-root "$REPO_ROOT" --output "$OUTPUT_DIR"
