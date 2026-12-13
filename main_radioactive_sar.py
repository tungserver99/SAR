#!/usr/bin/env python3
"""Standalone SAR V1 experiment CLI with the required KLRD code vendored locally."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from sar_pipeline import (
    _log_progress,
    inspect_source,
    run_calibration,
    run_evaluate,
    run_generation,
    run_inspect,
    run_report,
    run_sft,
    run_diagnose,
    run_teacher_verification,
    run_psar_calibration,
    run_psar_generation,
    run_psar_teacher_verification,
    run_psar_report,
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
    return Path(__file__).resolve().parent / "portable_bundle"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KLRD-RS SAR V1 radioactive fingerprinting")
    parser.add_argument("--mode", required=True,
        choices=("inspect", "calibrate", "generate", "sft", "evaluate", "report", "verify-teacher", "diagnose",
                 "psar-calibrate", "psar-generate", "psar-verify-teacher", "psar-report",
                 "spsr-teacher", "spsr-student", "spsr-all"))
    parser.add_argument("--repo-root", "--artifact-root", dest="repo_root",
        help="SAR-local portable artifact bundle; defaults to ./portable_bundle (no KLRD_RS checkout needed)")
    parser.add_argument("--output", help="isolated run directory; default: <SAR folder>/radioactive_sar_runs/pilot_001")
    parser.add_argument("--arm", choices=ARMS, help="one arm only; required for generate/sft/evaluate")
    parser.add_argument("--train-prompts", help="optional JSONL with exactly 2,200 train+validation prompts; defaults to receipt-verified E3 pilot selection")
    parser.add_argument("--eval-prompts", help="optional JSONL with exactly 1,000 held-out prompts; defaults to frozen E2 group0")
    parser.add_argument("--strict", action="store_true", help="inspect exits nonzero when required E1 artifacts are missing")
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # SPSR continuations reuse artifacts beneath the SAR checkout and do not
    # require the private SAR portable bundle after their cohorts are frozen.
    root = (Path(__file__).resolve().parent if args.mode.startswith("spsr-") and not args.repo_root
            else resolve_repo_root(args.repo_root))
    default_run_name = ("spsr_noise_aware_r128_e3" if args.mode == "spsr-all" else
                        "spsr_pilot_001" if args.mode.startswith("spsr-") else "pilot_001")
    output = validate_output_path(root, Path(args.output).resolve() if args.output else
                                  Path(__file__).resolve().parent / "radioactive_sar_runs" / default_run_name)
    if args.mode.startswith("spsr-"):
        log_path = output / "logs" / "pipeline.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        os.environ["SAR_LOG_FILE"] = str(log_path)
    stage_name = args.mode + (f" ({args.arm})" if args.arm else "")
    started = time.perf_counter()
    _log_progress(stage_name, detail="started")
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
        elif args.mode == "verify-teacher":
            result = run_teacher_verification(root, output)
        elif args.mode == "diagnose":
            result = run_diagnose(root, output)
        elif args.mode == "psar-calibrate":
            result = run_psar_calibration(root, output)
        elif args.mode == "psar-generate":
            result = run_psar_generation(root, output, args.train_prompts, args.eval_prompts)
        elif args.mode == "psar-verify-teacher":
            result = run_psar_teacher_verification(root, output)
        elif args.mode == "psar-report":
            result = run_psar_report(output)
        elif args.mode == "spsr-teacher":
            from spsr.pipeline import run_teacher
            result = run_teacher(root, output, train_prompts_path=args.train_prompts,
                                 eval_prompts_path=args.eval_prompts)
        elif args.mode == "spsr-student":
            from spsr.pipeline import run_student
            result = run_student(root, output)
        elif args.mode == "spsr-all":
            from spsr.pipeline import run_all
            result = run_all(root, output)
        else:
            result = run_report(output, repo_root=root)
        _log_progress(stage_name, detail=f"completed in {time.perf_counter() - started:.1f}s")
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str))
        return 0
    except Exception as exc:
        from spsr.pipeline import SPSRCheckpointedPause
        if isinstance(exc, SPSRCheckpointedPause):
            _log_progress(stage_name, detail=str(exc))
            print(json.dumps({"status": "CHECKPOINTED_PAUSED", "stage": exc.stage,
                "resume": "rerun the same command with the same output directory"}, ensure_ascii=False, indent=2))
            return 0
        _log_progress(stage_name, detail=f"failed after {time.perf_counter() - started:.1f}s")
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(run_cli())
