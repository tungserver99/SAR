#!/usr/bin/env python3
"""Standalone SAR V1 experiment CLI; KLRD_RS source is resolved read-only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sar_pipeline import (
    inspect_source,
    run_calibration,
    run_evaluate,
    run_generation,
    run_inspect,
    run_report,
    run_sft,
)


ARMS = ("clean", "klrd", "sar", "random_gate")


def validate_output_path(repo_root: str | Path, output: str | Path) -> Path:
    target = Path(output).resolve()
    allowed = (Path(__file__).resolve().parent / "radioactive_sar_runs").resolve()
    if target == allowed or allowed not in target.parents:
        raise ValueError(f"UNSAFE_OUTPUT_PATH: SAR outputs must be below {allowed}")
    return target


def resolve_repo_root(value: str | None) -> Path:
    if value:
        return Path(value).resolve()
    here = Path(__file__).resolve().parent
    candidates = [here / "KLRD_RS", here.parent / "KLRD_RS", here]
    for path in candidates:
        if (path / "klrd_rs" / "e2" / "frozen.py").is_file():
            return path.resolve()
    return (here.parent / "KLRD_RS").resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KLRD-RS SAR V1 radioactive fingerprinting")
    parser.add_argument("--mode", required=True,
        choices=("inspect", "calibrate", "generate", "sft", "evaluate", "report"))
    parser.add_argument("--repo-root", help="KLRD_RS checkout; defaults to the sibling checkout")
    parser.add_argument("--output", help="isolated run directory; default: <SAR folder>/radioactive_sar_runs/pilot_001")
    parser.add_argument("--arm", choices=ARMS, help="one arm only; required for generate/sft/evaluate")
    parser.add_argument("--train-prompts", help="optional JSONL with exactly 2,200 train+validation prompts; defaults to receipt-verified E3 pilot selection")
    parser.add_argument("--eval-prompts", help="optional JSONL with exactly 1,000 held-out prompts; defaults to frozen E2 group0")
    parser.add_argument("--strict", action="store_true", help="inspect exits nonzero when required E1 artifacts are missing")
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = resolve_repo_root(args.repo_root)
    output = validate_output_path(root, Path(args.output).resolve() if args.output else
                                  Path(__file__).resolve().parent / "radioactive_sar_runs" / "pilot_001")
    try:
        if args.mode == "inspect":
            result = run_inspect(root, output, strict=args.strict,
                                 train_prompts_path=args.train_prompts,
                                 eval_prompts_path=args.eval_prompts)
        elif args.mode == "calibrate":
            result = run_calibration(root, output)
        elif args.mode == "generate":
            if not args.arm: parser.error("--mode generate requires --arm")
            result = run_generation(root, output, args.arm, args.train_prompts, args.eval_prompts)
        elif args.mode == "sft":
            if not args.arm: parser.error("--mode sft requires --arm")
            result = run_sft(root, output, args.arm)
        elif args.mode == "evaluate":
            if not args.arm: parser.error("--mode evaluate requires --arm")
            result = run_evaluate(root, output, args.arm)
        else:
            result = run_report(output, repo_root=root)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(run_cli())
