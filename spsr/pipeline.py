"""SPSR calibration, teacher-first evaluation and student transfer experiment."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sar_pipeline import (atomic_json, atomic_jsonl, read_jsonl, sha256_file,
                         stable_digest, _log_progress, run_sft, SFTCheckpointedPause)
from .carrier import fit_noise_aware_subspace, fit_stable_subspace
from .data import prepare_spsr_cohorts
from .feature_extractor import MiddleLayerFeatureExtractor
from .generator import calibrate_beta
from .inference import (SPSRDecoder, build_vllm_backend, clean_natural_response, deterministic_seed,
                        generate_student_response, generate_student_responses_batch, load_student, load_teacher,
                        response_features)
from .statistics import compare_populations


class SPSRCheckpointedPause(RuntimeError):
    """Raised at an atomic checkpoint boundary when the requested runtime is nearly spent."""

    def __init__(self, stage: str):
        super().__init__(f"SPSR_CHECKPOINTED_PAUSED: {stage}; rerun the same command to resume")
        self.stage = stage


_SPSR_STARTED_AT: float | None = None
_SPSR_NEW_BATCHES = 0


def _runtime_deadline_reached() -> bool:
    hours = os.environ.get("SPSR_MAX_RUNTIME_HOURS") or "23"
    try:
        budget = float(hours) * 3600
    except ValueError as exc:
        raise ValueError("SPSR_MAX_RUNTIME_HOURS_MUST_BE_NUMERIC") from exc
    if budget <= 0:
        raise ValueError("SPSR_MAX_RUNTIME_HOURS_MUST_BE_POSITIVE")
    # Keep a 15 minute exit margin for PBS shutdown and filesystem flushes.
    return _SPSR_STARTED_AT is not None and time.monotonic() - _SPSR_STARTED_AT >= max(0.0, budget - 900)


def _pause_if_deadline(stage: str) -> None:
    if _runtime_deadline_reached():
        raise SPSRCheckpointedPause(stage)


def _pause_after_batch_if_requested(stage: str) -> None:
    global _SPSR_NEW_BATCHES
    _SPSR_NEW_BATCHES += 1
    limit = os.environ.get("SPSR_STOP_AFTER_NEW_BATCHES")
    if limit:
        try:
            requested = int(limit)
        except ValueError as exc:
            raise ValueError("SPSR_STOP_AFTER_NEW_BATCHES_MUST_BE_INTEGER") from exc
        if requested > 0 and _SPSR_NEW_BATCHES >= requested:
            raise SPSRCheckpointedPause(f"{stage}; stopped after {requested} newly written batch(es)")


def _record_inference_provenance(output: Path, stage: str, config: dict[str, Any],
                                 backend: str | None = None,
                                 fallback_reason: str | None = None) -> None:
    path = output / "provenance" / "spsr_inference.json"
    existing = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
    existing[stage] = {"implementation": "spsr_batched_inference_v1",
        "rng_protocol": "spsr-batch-rng-v1; deterministic request seeds, stable request ordering within each inference microbatch",
        "generation_microbatch": int(config["sampling"].get("generation_microbatch", 32)),
        "student_generation_microbatch": int(config["sampling"].get("student_generation_microbatch", 16)),
        "feature_microbatch": int(config["sampling"].get("feature_microbatch", 128)),
        "oom_fallback": "halve microbatch and retry the unfinished chunk",
        "requested_backend": str(config["sampling"].get("backend", "transformers")),
        "selected_backend": backend or "transformers_hf",
        "fallback_reason": fallback_reason,
        "vllm_gpu_memory_utilization": float(config["sampling"].get("vllm_gpu_memory_utilization", 0.45)),
        "vllm_prefix_caching": True,
        "beta_zero_equivalence": "same clean sampling distribution; not bitwise identical to previous candidate selection"}
    atomic_json(path, existing)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    import yaml
    source = Path(path) if path else Path(__file__).with_name("config.yaml")
    return yaml.safe_load(source.read_text(encoding="utf-8"))


def _sha(value: Any) -> str:
    return stable_digest(value)


def _save_npz(path: Path, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _load_carrier(output: Path) -> tuple[dict[str, Any], np.ndarray, float, dict[str, Any]]:
    directory = output / "calibration"
    manifest_path, carrier_path, key_path = (directory / "manifest.json",
        directory / "carrier.npz", directory / "key_private.npy")
    if not all(path.is_file() for path in (manifest_path, carrier_path, key_path)):
        raise ValueError("SPSR_CALIBRATION_REQUIRED: run bash spsr/run_teacher.sh first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("status") != "FROZEN" or manifest.get("carrier_sha256") != sha256_file(carrier_path)
            or manifest.get("private_key_sha256") != sha256_file(key_path)):
        raise ValueError("SPSR_CALIBRATION_ARTIFACT_RECEIPT_MISMATCH")
    with np.load(carrier_path, allow_pickle=False) as saved:
        carrier = {key: saved[key].copy() for key in ("basis", "whitening", "feature_mean")}
    key = np.load(key_path, allow_pickle=False)
    dimension = int(manifest.get("carrier_dimension", 0))
    if dimension < 1 or (key.shape != (dimension,) or not np.isfinite(key).all()
            or not np.isclose(np.linalg.norm(key), 1.0, atol=1e-8)
            or not np.allclose(np.abs(key), 1 / math.sqrt(max(dimension, 1)), atol=1e-10)):
        raise ValueError("SPSR_PRIVATE_KEY_INVALID: preserve calibration and choose a new output directory")
    if not math.isfinite(float(manifest.get("beta", float("nan")))) or float(manifest["beta"]) < 0:
        raise ValueError("SPSR_CALIBRATION_BETA_INVALID")
    return carrier, key, float(manifest["beta"]), manifest


def _copy_spsr_student_artifacts(source: Path, destination: Path) -> None:
    """Copy only frozen teacher inputs and the reusable original-student outputs."""
    directory_roots = [source / "calibration", source / "cohorts"] + [
        source / "generation" / name for name in ("clean", "marked", "clean_qwen",
            "marked_qwen", "clean_references", "original_llama")]
    file_paths = []
    for name in ("clean_references", "clean_qwen", "marked_qwen", "original_llama"):
        feature = source / "features" / f"{name}.npz"
        file_paths.extend((feature, feature.with_suffix(".json")))
    file_paths.extend((source / "provenance" / "student_model.json",
                       source / "provenance" / "spsr_student_model.json"))
    file_paths.append(source / "teacher_evaluation.json")
    for root in directory_roots:
        if not root.is_dir():
            continue
        paths = [path for path in root.rglob("*") if path.is_file()]
        for src in paths:
            dst = destination / src.relative_to(source)
            if dst.is_file() and sha256_file(dst) == sha256_file(src):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            temp = dst.with_name(dst.name + ".init.tmp")
            shutil.copy2(src, temp)
            os.replace(temp, dst)
    for src in file_paths:
        if not src.is_file():
            continue
        dst = destination / src.relative_to(source)
        if dst.is_file() and sha256_file(dst) == sha256_file(src):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        temp = dst.with_name(dst.name + ".init.tmp")
        shutil.copy2(src, temp)
        os.replace(temp, dst)
    model_lock = destination / "provenance" / "student_model.json"
    legacy_lock = destination / "provenance" / "spsr_student_model.json"
    if not model_lock.is_file() and legacy_lock.is_file():
        value = json.loads(legacy_lock.read_text(encoding="utf-8"))
        atomic_json(model_lock, {"model": value.get("model_id"), "revision": value.get("revision")})


def _copy_tree_files(source: Path, destination: Path, imported: list[dict[str, Any]]) -> None:
    if not source.is_dir():
        return
    for src in sorted(path for path in source.rglob("*") if path.is_file()):
        dst = destination / src.relative_to(source)
        if dst.is_file() and sha256_file(dst) == sha256_file(src):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        temp = dst.with_name(dst.name + ".import.tmp")
        shutil.copy2(src, temp)
        os.replace(temp, dst)
        imported.append({"source": str(src), "destination": str(dst), "sha256": sha256_file(dst)})


def _initialize_noise_aware_experiment(root: Path, output: Path,
                                       config: dict[str, Any]) -> dict[str, Any]:
    """Import verified, carrier-independent SPSR artifacts without mutating source runs."""
    from sar_pipeline import load_verified_cohorts

    sources = [root / "radioactive_sar_runs" / name for name in
        ("spsr_pilot_001_r128_e3", "spsr_pilot_001")]
    source = next((path for path in sources if (path / "cohorts" / "manifest.json").is_file()), None)
    if source is None:
        raise ValueError("SPSR_REUSE_SOURCE_NOT_FOUND: expected spsr_pilot_001[_r128_e3]")
    train, validation, evaluation = load_verified_cohorts(source)
    if (len(train), len(validation), len(evaluation)) != (2000, 200, 1000):
        raise ValueError("SPSR_REUSE_SOURCE_COHORT_COUNTS_MISMATCH")
    imported: list[dict[str, Any]] = []
    source_cohorts = source / "cohorts"
    for name in ("manifest.json", "train.jsonl", "train_validation.jsonl", "evaluation.jsonl",
                 "spsr_calibration.jsonl", "spsr_calibration_manifest.json"):
        src = source_cohorts / name
        if not src.is_file():
            raise ValueError(f"SPSR_REUSE_REQUIRED_COHORT_ARTIFACT_MISSING: {src}")
        dst = output / "cohorts" / name
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            imported.append({"source": str(src), "destination": str(dst), "sha256": sha256_file(dst)})
        elif sha256_file(src) != sha256_file(dst):
            raise ValueError(f"SPSR_IMPORTED_COHORT_CONFLICT: {dst}")
    # Calibration paired feature batches are raw paired views. Their markers
    # are checked again against the current calibration identity when loaded.
    _copy_tree_files(source / "calibration" / "feature_batches",
                     output / "calibration" / "feature_batches", imported)
    # Carrier-independent raw verifier vectors are safe to reuse. Projected
    # feature matrices are deliberately not copied.
    _copy_tree_files(source / "features" / "raw_feature_batches",
                     output / "features" / "raw_feature_batches", imported)

    source_commit = json.loads((source / "provenance" / "student_model.json").read_text(encoding="utf-8")) if (source / "provenance" / "student_model.json").is_file() else None
    if source_commit is None:
        legacy_lock = source / "provenance" / "spsr_student_model.json"
        if legacy_lock.is_file():
            value = json.loads(legacy_lock.read_text(encoding="utf-8"))
            source_commit = {"model": value.get("model_id"), "revision": value.get("revision")}
    expected_student = config["student"]["model_id"]
    if source_commit and source_commit.get("model") == expected_student and isinstance(source_commit.get("revision"), str) and len(source_commit["revision"]) == 40:
        dst = output / "provenance" / "student_model.json"
        atomic_json(dst, source_commit)
        imported.append({"source": str(source / "provenance" / "student_model.json"),
                         "destination": str(dst), "sha256": sha256_file(dst),
                         "compatibility": "same frozen student model revision"})

    # Import clean teacher populations only after validating complete receipts
    # and exact cohort ordering. They are independent of carrier and beta.
    population_specs = {
        "clean": train + validation,
        "clean_qwen": evaluation,
        "clean_references": evaluation,
        "original_llama": evaluation,
        "clean_distilled_llama": evaluation,
    }
    for name, prompts in population_specs.items():
        src_dir = source / "generation" / name
        response_path, complete_path = src_dir / "responses.jsonl", src_dir / "complete.json"
        if not response_path.is_file() or not complete_path.is_file():
            continue
        rows = read_jsonl(response_path)
        receipt = json.loads(complete_path.read_text(encoding="utf-8"))
        if (receipt.get("status") not in ("COMPLETE", "GENERATION_COMPLETE")
                or receipt.get("responses_sha256") != sha256_file(response_path)
                or [str(row.get("prompt_id")) for row in rows] != [str(row["prompt_id"]) for row in prompts]):
            raise ValueError(f"SPSR_REUSE_POPULATION_INVALID: {name}")
        if name in ("original_llama", "clean_distilled_llama"):
            identity = receipt.get("identity", {})
            if (source_commit is None or identity.get("student_revision") != source_commit.get("revision")
                    or identity.get("base_model") != expected_student):
                raise ValueError(f"SPSR_REUSE_STUDENT_REVISION_MISMATCH: {name}")
        dst = output / "generation" / name
        dst.mkdir(parents=True, exist_ok=True)
        dst_response = dst / "responses.jsonl"
        if dst_response.is_file() and sha256_file(dst_response) != sha256_file(response_path):
            raise ValueError(f"SPSR_IMPORTED_POPULATION_CONFLICT: {name}")
        if not dst_response.is_file():
            shutil.copy2(response_path, dst_response)
        imported.append({"source": str(response_path), "destination": str(dst_response),
                         "sha256": sha256_file(dst_response), "compatibility": "verified prompt ID order and source receipt"})

    # Clean rank-128/e3 distillation is reusable only when run_sft confirms its
    # full training identity. Keep the old adapter untouched.
    clean_sft = source / "sft" / "clean"
    clean_sft_identity = None
    try:
        clean_sft_identity = json.loads((clean_sft / "complete.json").read_text(encoding="utf-8")).get("identity")
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    clean_hparams = (clean_sft_identity or {}).get("training_hyperparameters", {})
    clean_lora = (clean_sft_identity or {}).get("lora", {})
    compatible_clean_sft = bool(clean_sft_identity
        and clean_sft_identity.get("arm") == "clean"
        and clean_sft_identity.get("base_model") == expected_student
        and clean_lora.get("r") == int(config["sft"]["lora_rank"]) == 128
        and clean_lora.get("alpha") == int(config["sft"]["lora_alpha"]) == 128
        and clean_hparams.get("epochs") == int(config["sft"]["epochs"]) == 3
        and clean_hparams.get("total_optimizer_steps") == int(config["sft"]["total_optimizer_steps"]) == 750)
    if clean_sft.is_dir() and compatible_clean_sft:
        _copy_tree_files(clean_sft, output / "sft" / "clean", imported)
    baseline_dir = output / "provenance" / "stable_pca_r128_e3"
    for filename in ("teacher_evaluation.json", "student_evaluation.json"):
        src = source / filename
        if src.is_file():
            dst = baseline_dir / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
            imported.append({"source": str(src), "destination": str(dst),
                             "sha256": sha256_file(dst), "compatibility": "read-only Stable PCA comparison baseline"})
    provenance_path = output / "provenance" / "imports.json"
    atomic_json(provenance_path, {"schema": "spsr.imports.v1", "source_directory": str(source),
        "source_cohort_manifest_sha256": sha256_file(source_cohorts / "manifest.json"),
        "imported_artifacts": imported,
        "validation": {"cohorts": "PASS: 2000 train, 200 validation, 1000 evaluation",
                       "source_files": "SHA256 recorded; generation receipts and prompt order checked",
                       "source_modified": False}})
    return {"source": source, "cohorts": {"train": train, "validation": validation,
        "evaluation": evaluation}, "imports": imported}


def _initialize_spsr_student_experiment(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("SPSR_R128_SOURCE_AND_DESTINATION_MUST_DIFFER")
    report_path = source / "teacher_evaluation.json"
    if not report_path.is_file():
        raise ValueError(f"SPSR_R128_TEACHER_RUN_MISSING: {source}")
    teacher_report = json.loads(report_path.read_text(encoding="utf-8"))
    if teacher_report.get("status") != "TEACHER_EVALUATED":
        raise ValueError("SPSR_R128_TEACHER_EVALUATION_NOT_COMPLETE")
    if not teacher_report.get("teacher_gate", {}).get("passed"):
        raise ValueError("SPSR_R128_TEACHER_GATE_FAILED")
    _load_carrier(source)
    from sar_pipeline import load_verified_cohorts
    train, validation, evaluation = load_verified_cohorts(source)
    if (len(train), len(validation), len(evaluation)) != (2000, 200, 1000):
        raise ValueError("SPSR_R128_SOURCE_COHORT_COUNTS_MISMATCH")
    for name, expected in (("clean", 2200), ("marked", 2200), ("clean_qwen", 1000),
                          ("marked_qwen", 1000), ("clean_references", 1000),
                          ("original_llama", 1000)):
        directory = source / "generation" / name
        response_path, receipt_path = directory / "responses.jsonl", directory / "complete.json"
        if not response_path.is_file() or not receipt_path.is_file():
            raise ValueError(f"SPSR_R128_REQUIRED_POPULATION_MISSING: {name}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        rows = read_jsonl(response_path)
        if (receipt.get("status") not in ("COMPLETE", "GENERATION_COMPLETE")
                or receipt.get("responses_sha256") != sha256_file(response_path)
                or len(rows) != expected):
            raise ValueError(f"SPSR_R128_REQUIRED_POPULATION_INVALID: {name}")
    for name in ("clean_references", "clean_qwen", "marked_qwen", "original_llama"):
        feature = source / "features" / f"{name}.npz"
        if not feature.is_file() or not feature.with_suffix(".json").is_file():
            raise ValueError(f"SPSR_R128_REQUIRED_FEATURES_MISSING: {name}")
    _copy_spsr_student_artifacts(source, destination)
    model_lock = destination / "provenance" / "student_model.json"
    if not model_lock.is_file():
        raise ValueError("SPSR_R128_FROZEN_STUDENT_REVISION_MISSING")
    lock = json.loads(model_lock.read_text(encoding="utf-8"))
    if (lock.get("model") != "meta-llama/Llama-3.2-3B-Instruct"
            or not isinstance(lock.get("revision"), str) or len(lock["revision"]) != 40):
        raise ValueError("SPSR_R128_FROZEN_STUDENT_REVISION_INVALID")


def _calibration_identity(prompts: list[dict[str, Any]], config: dict[str, Any],
                          model, tokenizer, teacher_revision: str) -> dict[str, Any]:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("SPSR_UNSUPPORTED_MODEL_LAYER_LAYOUT")
    return {"method": str(config["carrier"].get("algorithm", "stable_pca_v1")),
        "teacher_model": config["teacher"]["model_id"], "teacher_revision": teacher_revision,
        "tokenizer_chat_template_sha256": _sha(tokenizer.chat_template),
        "layer_index": len(layers) // 2, "layer_count": int(model.config.num_hidden_layers),
        "hidden_dim": int(model.config.hidden_size),
        "carrier_dimension": int(config["carrier"]["dimension"]),
        "calibration_prompt_sha256": _sha(prompts),
        "continuations_per_prefix": int(config["carrier"]["continuations_per_prefix"]),
        "block_size": int(config["carrier"]["block_size"]),
        "calibration_seed": int(config["seeds"]["calibration_generation"]),
        "feature_views": ["prompt_plus_continuation", "standalone_continuation"]}


def _guard_spsr_output(output: Path) -> None:
    if (output / "calibration" / "calibration.json").is_file():
        raise ValueError("SPSR_OUTPUT_COLLIDES_WITH_SAR_RUN: choose a separate SPSR output directory")


def _save_calibration(output: Path, carrier: dict[str, Any], key: np.ndarray,
                      manifest: dict[str, Any]) -> None:
    directory = output / "calibration"
    directory.mkdir(parents=True, exist_ok=True)
    carrier_path, key_path = directory / "carrier.npz", directory / "key_private.npy"
    _save_npz(carrier_path, basis=carrier["basis"], whitening=carrier["whitening"],
              feature_mean=carrier["feature_mean"])
    temp = key_path.with_name(key_path.name + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, key, allow_pickle=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, key_path)
    manifest.update({"status": "FROZEN", "carrier_sha256": sha256_file(carrier_path),
                     "private_key_sha256": sha256_file(key_path)})
    atomic_json(directory / "manifest.json", manifest)


def _reusable_batch(directory: Path, number: int, identity: dict[str, Any], expected_ids: list[str]):
    path = directory / f"batch_{number:05d}.jsonl"
    marker_path = path.with_suffix(".complete.json")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        rows = read_jsonl(path)
        if (marker.get("identity_sha256") == _sha(identity) and marker.get("sha256") == sha256_file(path)
                and marker.get("prompt_ids") == expected_ids
                and [str(row["prompt_id"]) for row in rows] == expected_ids):
            return rows
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        pass
    return None


def _write_batch(directory: Path, number: int, identity: dict[str, Any], rows: list[dict[str, Any]],
                 provenance: dict[str, Any] | None = None) -> None:
    path = directory / f"batch_{number:05d}.jsonl"
    atomic_jsonl(path, rows)
    receipt = {"identity_sha256": _sha(identity), "sha256": sha256_file(path),
        "prompt_ids": [str(row["prompt_id"]) for row in rows]}
    if provenance:
        receipt["inference_provenance"] = provenance
    atomic_json(path.with_suffix(".complete.json"), receipt)


def _finish_population(directory: Path, rows: list[dict[str, Any]], identity: dict[str, Any]) -> list[dict[str, Any]]:
    response_path = directory / "responses.jsonl"
    atomic_jsonl(response_path, rows)
    atomic_json(directory / "complete.json", {"status": "COMPLETE", "count": len(rows),
        "identity": identity, "responses_sha256": sha256_file(response_path)})
    return rows


def _load_population(directory: Path, identity: dict[str, Any], prompts: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    receipt_path, response_path = directory / "complete.json", directory / "responses.jsonl"
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        rows = read_jsonl(response_path)
        if (receipt.get("status") == "COMPLETE" and receipt.get("identity") == identity
                and receipt.get("responses_sha256") == sha256_file(response_path)
                and [str(row["prompt_id"]) for row in rows] == [str(row["prompt_id"]) for row in prompts]):
            return rows
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    return None


def _generate_population(decoder: SPSRDecoder, prompts: list[dict[str, Any]], directory: Path,
                         identity: dict[str, Any], seed: int, beta: float,
                         repeats: int = 1, batch_size: int = 8,
                         arm: str | None = None) -> list[dict[str, Any]]:
    directory.mkdir(parents=True, exist_ok=True)
    cached = _load_population(directory, identity, prompts)
    if cached is not None:
        _log_progress(f"SPSR {directory.name}", detail=f"verified responses reused; cached batches={(len(prompts) + batch_size - 1) // batch_size}; new batches=0")
        return cached
    all_rows: dict[str, dict[str, Any]] = {}
    batch_count = (len(prompts) + batch_size - 1) // batch_size
    started = time.monotonic()
    cached_batches = 0
    generated_tokens = 0
    new_generation_seconds = 0.0
    new_batches_started: float | None = None
    for start in range(0, len(prompts), batch_size):
        _pause_if_deadline(directory.name)
        number = start // batch_size
        batch = prompts[start:start + batch_size]
        ids = [str(row["prompt_id"]) for row in batch]
        reused = _reusable_batch(directory, number, identity, ids)
        if reused is not None:
            cached_batches += 1
            all_rows.update({str(row["prompt_id"]): row for row in reused})
            _log_progress(f"SPSR {directory.name}", number + 1, batch_count,
                f"verified batch reused ({min(start + len(batch), len(prompts))}/{len(prompts)} prompts); "
                f"cached batches={cached_batches}, new batches={number + 1 - cached_batches}")
            continue
        if new_batches_started is None:
            new_batches_started = time.monotonic()
        if hasattr(decoder, "generate_batch"):
            requests = [{"prompt": row["prompt"], "prompt_id": str(row["prompt_id"]),
                "repeat_index": repeat,
                "seed": deterministic_seed(seed, row["prompt_id"], repeat)}
                for row in batch for repeat in range(repeats)]
            generation_started = time.monotonic()
            inference_batch_size = int(getattr(decoder, "inference_batch_size", 32))
            sampled = decoder.generate_batch(requests, beta=beta,
                inference_batch_size=inference_batch_size)
            if len(sampled) != len(requests):
                raise RuntimeError("SPSR_TEACHER_BATCH_OUTPUT_COUNT_MISMATCH")
            new_generation_seconds += time.monotonic() - generation_started
            grouped: dict[str, list[dict[str, Any]]] = {str(row["prompt_id"]): [] for row in batch}
            for request, item in zip(requests, sampled):
                item["repeat_index"] = request["repeat_index"]
                if arm is not None and repeats == 1:
                    item["arm"] = arm
                grouped[str(request["prompt_id"])].append(item)
                generated_tokens += int(item.get("generated_token_count", 0))
            results = []
            for row in batch:
                response_repeats = grouped[str(row["prompt_id"])]
                if repeats == 1:
                    result = response_repeats[0]
                    if arm is not None:
                        result["arm"] = arm
                else:
                    result = {"prompt_id": str(row["prompt_id"]), "prompt": row["prompt"],
                              "references": response_repeats}
                results.append(result)
        else:
            results = []
            for row in batch:
                response_repeats = []
                for repeat in range(repeats):
                    item = decoder.generate(row["prompt"], str(row["prompt_id"]),
                        deterministic_seed(seed, row["prompt_id"], repeat), beta=beta)
                    item["repeat_index"] = repeat
                    response_repeats.append(item)
                if repeats == 1:
                    result = response_repeats[0]
                    if arm is not None:
                        result["arm"] = arm
                else:
                    result = {"prompt_id": str(row["prompt_id"]), "prompt": row["prompt"],
                              "references": response_repeats}
                results.append(result)
        _write_batch(directory, number, identity, results, provenance={
            "implementation": "spsr_batched_beta_zero_v1" if float(beta) == 0 else "spsr_batched_marked_v1",
            "rng_protocol": "spsr-batch-rng-v1; request-order stable within inference microbatch",
            "distributionally_equivalent_to_legacy_beta_zero": True if float(beta) == 0 else None,
            "bitwise_identical_to_legacy": False,
            "configured_inference_batch_size": inference_batch_size if hasattr(decoder, "generate_batch") else None})
        _pause_after_batch_if_requested(directory.name)
        all_rows.update({str(row["prompt_id"]): row for row in results})
        new_batch_count = number + 1 - cached_batches
        throughput = generated_tokens / max(new_generation_seconds, 1e-9)
        peak_gb = (float(torch.cuda.max_memory_reserved()) / 1e9 if torch.cuda.is_available() else 0.0)
        _log_progress(f"SPSR {directory.name}", number + 1, batch_count,
            f"batch complete; {min(start + len(batch), len(prompts))}/{len(prompts)} prompts; "
            f"cached batches={cached_batches}, new batches={new_batch_count}, "
            f"new-token throughput={throughput:.1f} tok/s, peak GPU reserved={peak_gb:.1f} GB",
            started_at=new_batches_started, completed_before=cached_batches)
    ordered = [all_rows[str(row["prompt_id"])] for row in prompts]
    if repeats != 1:
        # Reference groups are small and are atomically replaced as one artifact.
        return _finish_population(directory, ordered, identity)
    return _finish_population(directory, ordered, identity)


def _calibrate_carrier(root: Path, output: Path, prompts: list[dict[str, Any]],
                       config: dict[str, Any], model, tokenizer, teacher_revision: str,
                       generation_backend=None) -> tuple[dict[str, Any], np.ndarray, float, dict[str, Any]]:
    from .inference import chat_prompt_ids, _sample_candidates
    from .carrier import transform_features

    cfg = config["carrier"]
    dimension, candidates_per_prefix = int(cfg["dimension"]), int(cfg["continuations_per_prefix"])
    extractor = MiddleLayerFeatureExtractor(model, tokenizer, microbatch=int(config["sampling"]["microbatch"]))
    hidden_dim = int(model.config.hidden_size)
    layer_count = int(model.config.num_hidden_layers)
    layer_index = extractor.layer_index
    calibration_dir = output / "calibration"
    batch_dir = calibration_dir / "feature_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    identity = _calibration_identity(prompts, config, model, tokenizer, teacher_revision)
    raw_identity = {key: value for key, value in identity.items() if key != "method"}
    raw_identity["raw_feature_protocol"] = "paired_middle_layer_views_v1"
    legacy_raw_identity = dict(identity, method="SPSR_stable_principal_subspace_v1")
    reusable_raw_identity_hashes = {_sha(raw_identity), _sha(legacy_raw_identity)}
    arrays_a, arrays_b, arrays_valid, positions, candidate_rows = [], [], [], [], []
    group_batch_size = 8
    total_batches = (len(prompts) + group_batch_size - 1) // group_batch_size
    started = time.monotonic()
    for start in range(0, len(prompts), group_batch_size):
        _pause_if_deadline("carrier calibration feature extraction")
        number = start // group_batch_size
        batch_prompts = prompts[start:start + group_batch_size]
        batch_ids = [str(row["prompt_id"]) for row in batch_prompts]
        feature_path = batch_dir / f"batch_{number:05d}.npz"
        marker_path = batch_dir / f"batch_{number:05d}.json"
        cached = False
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if marker.get("identity_sha256") not in reusable_raw_identity_hashes:
                raise ValueError("SPSR_PARTIAL_CALIBRATION_IDENTITY_MISMATCH: use a new output directory")
            if marker.get("identity_sha256") in reusable_raw_identity_hashes and marker.get("sha256") == sha256_file(feature_path) and marker.get("prompt_ids") == batch_ids:
                with np.load(feature_path, allow_pickle=False) as saved:
                    arrays_a.append(saved["view_a"].copy()); arrays_b.append(saved["view_b"].copy())
                    arrays_valid.append(saved["valid"].copy()); positions.extend(saved["prefix_positions"].tolist())
                    candidate_rows.extend(saved["candidate_ids"].tolist())
                cached = True
        except ValueError as exc:
            if "SPSR_PARTIAL_CALIBRATION_IDENTITY_MISMATCH" in str(exc):
                raise
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            pass
        if not cached:
            view_a, view_b, valid, batch_positions, batch_candidate_ids = [], [], [], [], []
            for local, row in enumerate(batch_prompts):
                prompt_index = start + local
                completed_prompts = prompt_index
                _log_progress("SPSR carrier calibration", completed_prompts, len(prompts),
                    f"prompt {prompt_index + 1}/{len(prompts)}: starting clean natural response (up to {config['sampling']['max_response_tokens']} tokens)",
                    started_at=started)
                prefix = chat_prompt_ids(tokenizer, row["prompt"])
                natural = clean_natural_response(model, tokenizer, prefix,
                    int(config["sampling"]["max_response_tokens"]),
                    deterministic_seed(config["seeds"]["calibration_generation"], row["prompt_id"], "natural"),
                    generation_backend=generation_backend)
                _log_progress("SPSR carrier calibration", completed_prompts, len(prompts),
                    f"prompt {prompt_index + 1}: clean response done ({len(natural)} tokens); sampling {candidates_per_prefix} continuations",
                    started_at=started)
                position_schedule = (16, 32, 48, 64, 96, 128, 192, 256)
                requested = position_schedule[(start + local) % len(position_schedule)]
                position = min(requested, len(natural))
                candidate_prefix = prefix + natural[:position]
                candidate_seed = deterministic_seed(config["seeds"]["calibration_generation"],
                    row["prompt_id"], "continuations")
                if generation_backend is not None:
                    candidate_ids = generation_backend.generate_token_ids(
                        [candidate_prefix] * candidates_per_prefix,
                        [deterministic_seed(candidate_seed, index) for index in range(candidates_per_prefix)],
                        int(cfg["block_size"]), temperature=1.0, top_p=1.0)
                else:
                    candidate_ids, _ = _sample_candidates(model, tokenizer, candidate_prefix,
                        candidates_per_prefix, int(cfg["block_size"]), candidate_seed,
                        return_logps=False)
                _log_progress("SPSR carrier calibration", completed_prompts, len(prompts),
                    f"prompt {prompt_index + 1}: continuations sampled; extracting paired hidden-state views",
                    started_at=started)
                a, b, pair_valid = extractor.continuation_views([candidate_prefix] * candidates_per_prefix, candidate_ids)
                view_a.append(a.numpy()); view_b.append(b.numpy()); valid.append(pair_valid.numpy())
                batch_positions.append(position)
                padded = np.zeros((candidates_per_prefix, int(cfg["block_size"])), dtype=np.int32)
                for j, tokens in enumerate(candidate_ids):
                    padded[j, :min(len(tokens), padded.shape[1])] = tokens[:padded.shape[1]]
                batch_candidate_ids.append(padded)
                _log_progress("SPSR carrier calibration", prompt_index + 1, len(prompts),
                    f"prompt {prompt_index + 1}/{len(prompts)} complete; {int(pair_valid.sum())}/{candidates_per_prefix} valid candidate pairs",
                    started_at=started)
            a_np, b_np, valid_np = np.asarray(view_a), np.asarray(view_b), np.asarray(valid)
            arrays_a.append(a_np); arrays_b.append(b_np); arrays_valid.append(valid_np)
            positions.extend(batch_positions); candidate_rows.extend(batch_candidate_ids)
            temp_path = feature_path.with_name(feature_path.name + ".tmp")
            with temp_path.open("wb") as stream:
                np.savez_compressed(stream, view_a=a_np, view_b=b_np, valid=valid_np,
                    prefix_positions=np.asarray(batch_positions, dtype=np.int32),
                    candidate_ids=np.asarray(batch_candidate_ids, dtype=np.int32))
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temp_path, feature_path)
            atomic_json(marker_path, {"identity_sha256": _sha(raw_identity), "sha256": sha256_file(feature_path),
                                      "prompt_ids": batch_ids,
                                      "raw_feature_identity": raw_identity})
        _log_progress("SPSR calibration checkpoint", number + 1, total_batches,
            f"saved resumable feature batch; {min(start + len(batch_prompts), len(prompts))}/{len(prompts)} prompts",
            started_at=started)
        _pause_if_deadline("carrier calibration feature extraction")
    all_a, all_b, all_valid = np.concatenate(arrays_a), np.concatenate(arrays_b), np.concatenate(arrays_valid)
    method = str(cfg.get("algorithm", "noise_aware_stable_pca_v1"))
    fit_carrier = fit_noise_aware_subspace if method == "noise_aware_stable_pca_v1" else fit_stable_subspace
    if method not in ("noise_aware_stable_pca_v1", "stable_pca_v1"):
        raise ValueError(f"SPSR_UNKNOWN_CARRIER_ALGORITHM: {method}")
    _log_progress(f"SPSR {method}", detail="CPU float64 covariance eigendecomposition and whitening started")
    carrier = fit_carrier(all_a, all_b, all_valid,
        dimension=dimension, epsilon=float(cfg["whitening_epsilon"]))
    _log_progress(f"SPSR {method}", detail="basis and whitening matrix computed; calibrating candidate-selection beta")
    key_rng = np.random.default_rng(int(config["seeds"]["key"]))
    key = key_rng.choice(np.array([-1.0, 1.0]), size=dimension) / math.sqrt(dimension)
    z = transform_features(all_b.reshape(-1, hidden_dim), carrier).reshape(len(prompts), candidates_per_prefix, dimension)
    scores = z @ key
    scores[~all_valid] = 0.0
    beta, beta_trace = calibrate_beta(scores,
        target_kl=float(cfg["candidate_kl_nats_per_block"]))
    _log_progress("SPSR calibration", detail=f"carrier frozen; beta={beta:.6g}, candidate KL target={cfg['candidate_kl_nats_per_block']} nats/block")
    manifest = {"schema": "spsr.calibration.v2", "identity": identity,
        "carrier_algorithm": method,
        "carrier_dimension": dimension, "feature_layer": layer_index,
        "hidden_dim": hidden_dim, "layer_count": layer_count,
        "calibration_prompt_count": len(prompts), "continuations_per_prefix": candidates_per_prefix,
        "block_size": int(cfg["block_size"]), "valid_paired_continuation_count": int(all_valid.sum()),
        "prefix_response_positions": positions, "mean_clean_standalone_feature": carrier["feature_mean"].tolist(),
        "stable_eigenvalues": carrier["stable_eigenvalues"].tolist(),
        "generalized_eigenvalues": carrier.get("generalized_eigenvalues", carrier["stable_eigenvalues"]).tolist(),
        "noise_covariance_statistics": ({
            "trace": carrier["noise_covariance_trace"],
            "shrinkage": carrier["noise_shrinkage"],
            "regularization": carrier["noise_regularization"],
            "min_eigenvalue_regularized": carrier["noise_covariance_min_eigenvalue"],
            "max_eigenvalue_regularized": carrier["noise_covariance_max_eigenvalue"]}
            if method == "noise_aware_stable_pca_v1" else None),
        "projected_covariance_eigenvalues": carrier["projected_covariance_eigenvalues"].tolist(),
        "whitening_epsilon": carrier["epsilon"], "whitening_error_fro": carrier["whitening_error_fro"],
        "candidate_selection_kl_target_nats_per_block": float(cfg["candidate_kl_nats_per_block"]),
        "beta": beta, "beta_search_trace": beta_trace,
        "key_protocol": "single seeded uniform Rademacher key; never copied into student dataset",
        "key_seed": int(config["seeds"]["key"]), "teacher_revision": teacher_revision,
        "tokenizer_chat_template": tokenizer.chat_template,
        "sampling": {"temperature": 1.0, "top_p": 1.0, "natural_prefix_max_tokens": 512,
                     "candidates_per_prefix": candidates_per_prefix, "block_size": int(cfg["block_size"]),
                     "seed": int(config["seeds"]["calibration_generation"])} }
    _save_calibration(output, carrier, key, manifest)
    return carrier, key, beta, manifest


def _teacher_population_identity(decoder: SPSRDecoder, prompts: list[dict[str, Any]],
                                 name: str, beta: float, seed: int,
                                 carrier_manifest: dict[str, Any], repeats: int = 1) -> dict[str, Any]:
    identity = {"method": "SPSR_finite_candidate_resampling_v2", "population": name,
        "teacher_revision": carrier_manifest["teacher_revision"],
        "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in prompts]),
        "prompt_text_sha256": _sha([{ "prompt_id": str(row["prompt_id"]), "prompt": row["prompt"]} for row in prompts]),
        "seed": int(seed), "repeats": repeats, "sampling": {"temperature": 1.0, "top_p": 1.0,
            "candidates_per_block": 8, "block_size": decoder.block_size,
            "max_response_tokens": decoder.max_response_tokens}}
    if float(beta) != 0.0:
        identity.update({"carrier_identity": carrier_manifest["identity"],
            "carrier_sha256": carrier_manifest.get("carrier_sha256"),
            "key_sha256": carrier_manifest.get("private_key_sha256"), "beta": float(beta)})
    return identity


def _reuse_imported_population(output: Path, name: str, prompts: list[dict[str, Any]],
                               identity: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Promote an imported, receipt-verified population to the new run identity."""
    imports_path = output / "provenance" / "imports.json"
    response_path = output / "generation" / name / "responses.jsonl"
    if not imports_path.is_file() or not response_path.is_file():
        return None
    try:
        imports = json.loads(imports_path.read_text(encoding="utf-8"))
        record = next(item for item in imports.get("imported_artifacts", [])
                      if Path(item.get("destination", "")).resolve() == response_path.resolve())
        if record.get("sha256") != sha256_file(response_path):
            return None
        rows = read_jsonl(response_path)
        if [str(row.get("prompt_id")) for row in rows] != [str(row["prompt_id"]) for row in prompts]:
            return None
        _finish_population(response_path.parent, rows, identity)
        return rows
    except (OSError, ValueError, KeyError, TypeError, StopIteration, json.JSONDecodeError):
        return None


def _teacher_population(model, tokenizer, decoder: SPSRDecoder, prompts: list[dict[str, Any]],
                        output: Path, name: str, beta: float, seed: int, carrier_manifest: dict[str, Any],
                        repeats: int = 1, arm: str | None = None) -> list[dict[str, Any]]:
    identity = _teacher_population_identity(decoder, prompts, name, beta, seed, carrier_manifest, repeats)
    if float(beta) == 0.0:
        imported = _reuse_imported_population(output, name, prompts, identity)
        if imported is not None:
            _log_progress(f"SPSR {name}", detail="verified carrier-independent responses imported; no generation needed")
            return imported
    return _generate_population(decoder, prompts, output / "generation" / name,
        identity, seed, beta, repeats=repeats, arm=arm)


def _response_features_with_progress(extractor: MiddleLayerFeatureExtractor, tokenizer,
                                    responses: list[str], carrier: dict[str, Any],
                                    block_size: int, label: str, output: Path | None = None,
                                    source_order: list[str] | None = None
                                    ) -> tuple[np.ndarray, list[bool], list[int]]:
    from .inference import raw_response_block_features
    from .carrier import transform_features
    feature_batches, empty_rows, token_counts = [], [], []
    batch_size = 32
    total = (len(responses) + batch_size - 1) // batch_size
    checkpoint_dir = None
    feature_identity = None
    if output is not None:
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")
        checkpoint_dir = output / "features" / "raw_feature_batches" / safe_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        tokenizer_identity = {"class": type(tokenizer).__name__,
            "vocab_size": getattr(tokenizer, "vocab_size", None),
            "special_ids": list(getattr(tokenizer, "all_special_ids", ())),
            "chat_template_sha256": _sha(getattr(tokenizer, "chat_template", None))}
        model_config = getattr(getattr(extractor, "model", None), "config", None)
        feature_identity = {"response_text_sha256": _sha(responses),
            "response_order_sha256": _sha(source_order if source_order is not None
                else [{"index": i, "text": text} for i, text in enumerate(responses)]),
            "block_size": int(block_size), "feature_layer": int(extractor.layer_index),
            "teacher_revision": getattr(model_config, "_commit_hash", None),
            "tokenizer_identity": tokenizer_identity,
            "raw_feature_protocol": "standalone_middle_layer_block_vectors_v1"}
    cached_batches = 0
    new_batches_started: float | None = None
    for number, start in enumerate(range(0, len(responses), batch_size)):
        _pause_if_deadline(label)
        _pause_if_deadline(label)
        batch_path = checkpoint_dir / f"batch_{number:05d}.npz" if checkpoint_dir else None
        marker_path = batch_path.with_suffix(".json") if batch_path else None
        cached = False
        if batch_path is not None and marker_path is not None:
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
                if (marker.get("identity_sha256") == _sha(feature_identity)
                        and marker.get("sha256") == sha256_file(batch_path)):
                    with np.load(batch_path, allow_pickle=False) as saved:
                        raw, valid = saved["raw_features"].copy(), saved["valid"].astype(bool)
                        offsets = saved["offsets"].astype(np.int64)
                        empty, counts = saved["empty"].astype(bool).tolist(), saved["counts"].astype(int).tolist()
                    cached = True
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                cached = False
        if not cached:
            if new_batches_started is None:
                new_batches_started = time.monotonic()
            raw, valid, offsets, empty, counts = raw_response_block_features(extractor, tokenizer,
                responses[start:start + batch_size], block_size)
            if batch_path is not None and marker_path is not None:
                _save_npz(batch_path, raw_features=raw, valid=np.asarray(valid, dtype=np.bool_),
                    offsets=offsets, empty=np.asarray(empty, dtype=np.bool_),
                    counts=np.asarray(counts, dtype=np.int64))
                atomic_json(marker_path, {"identity_sha256": _sha(feature_identity),
                    "sha256": sha256_file(batch_path), "identity": feature_identity})
        else:
            cached_batches += 1
        projected = None
        try:
            device = next(extractor.model.parameters()).device
        except (AttributeError, StopIteration):
            device = torch.device("cpu")
        if device.type == "cuda":
            with torch.inference_mode():
                raw_tensor = torch.as_tensor(raw, dtype=torch.float32, device=device)
                mean_tensor = torch.as_tensor(carrier["feature_mean"], dtype=torch.float32, device=device)
                basis_tensor = torch.as_tensor(carrier["basis"], dtype=torch.float32, device=device)
                whitening_tensor = torch.as_tensor(carrier["whitening"], dtype=torch.float32, device=device)
                projected = (((raw_tensor - mean_tensor) @ basis_tensor) @ whitening_tensor.T).cpu().numpy().astype(np.float64)
        if projected is None:
            projected = transform_features(raw.astype(np.float64), carrier)
        projected[~valid] = 0.0
        feats = np.zeros((len(empty), carrier["basis"].shape[1]), dtype=np.float64)
        for row in range(len(empty)):
            left, right = int(offsets[row]), int(offsets[row + 1])
            if right > left:
                feats[row] = projected[left:right].mean(axis=0)
        feature_batches.append(feats); empty_rows.extend(empty); token_counts.extend(counts)
        _log_progress(label, number + 1, total,
            f"scored {min(start + batch_size, len(responses))}/{len(responses)} texts; "
            f"{'cached' if cached else 'new'} feature batch; cached batches={cached_batches}, "
            f"new batches={number + 1 - cached_batches}",
            started_at=None if cached else new_batches_started, completed_before=cached_batches)
        _pause_if_deadline(label)
    if feature_batches:
        return np.concatenate(feature_batches), empty_rows, token_counts
    return np.zeros((0, carrier["basis"].shape[1]), dtype=np.float64), empty_rows, token_counts


def _quality_summary(rows: list[dict[str, Any]], tokenizer=None) -> dict[str, Any]:
    def avg(name: str) -> float | None:
        values = [float(row[name]) for row in rows if row.get(name) is not None]
        return float(np.mean(values)) if values else None
    repeat_rates = []
    if tokenizer is not None:
        for row in rows:
            tokens = tokenizer.encode(str(row.get("response", "")), add_special_tokens=False)
            trigrams = [tuple(tokens[index:index + 3]) for index in range(max(0, len(tokens) - 2))]
            repeat_rates.append(1.0 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0)
    return {"responses": len(rows), "mean_visible_tokens": avg("visible_token_count"),
        "median_visible_tokens": float(np.median([row.get("visible_token_count", 0) for row in rows])) if rows else 0.0,
        "mean_teacher_clean_perplexity": avg("teacher_clean_perplexity"),
        "eos_terminated": sum(bool(row.get("eos_terminated")) for row in rows),
        "eos_terminated_fraction": float(np.mean([bool(row.get("eos_terminated")) for row in rows])) if rows else 0.0,
        "truncated": sum(bool(row.get("truncated")) for row in rows),
        "truncated_fraction": float(np.mean([bool(row.get("truncated")) for row in rows])) if rows else 0.0,
        "repeated_trigram_fraction_mean": float(np.mean(repeat_rates)) if repeat_rates else None,
        "roundtrip_mismatches": sum(not bool(row.get("roundtrip_equal", True)) for row in rows),
        "generation_seconds": float(sum(float(row.get("elapsed_seconds", 0.0)) for row in rows)),
        "output_tokens_per_second": (sum(int(row.get("visible_token_count", 0)) for row in rows) /
            max(sum(float(row.get("elapsed_seconds", 0.0)) for row in rows), 1e-9))}


def _text_verifier_stats(tokenizer, rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = [len(tokenizer.encode(str(row.get("response", "")), add_special_tokens=False)) for row in rows]
    empty = sum(count == 0 for count in counts)
    return {"responses": len(rows), "empty_responses": int(empty),
        "empty_response_fraction": float(empty / len(rows)) if rows else 0.0,
        "mean_text_tokens": float(np.mean(counts)) if counts else 0.0,
        "total_text_tokens": int(sum(counts)), "block_size": 32,
        "mean_nonempty_blocks": float(np.mean([math.ceil(count / 32) for count in counts])) if counts else 0.0}


def _teacher_forced_response_ce(model, tokenizer, prompts: list[dict[str, Any]],
                                rows: list[dict[str, Any]], output: Path,
                                teacher_revision: str, name: str) -> dict[str, Any]:
    """Cache response-only CE using the same chat-template mask as SFT encoding."""
    from sar_pipeline import _sft_tokenized_example

    by_id = {str(row["prompt_id"]): row for row in prompts}
    joined = []
    for response in rows:
        prompt = response.get("prompt") or by_id.get(str(response["prompt_id"]), {}).get("prompt")
        if not prompt:
            raise ValueError(f"SPSR_TEACHER_CE_PROMPT_MISSING: {response.get('prompt_id')}")
        joined.append({"prompt_id": str(response["prompt_id"]), "prompt": str(prompt),
                       "response": str(response["response"])})
    identity = {"protocol": "response_only_sft_mask_teacher_forced_ce_v1",
        "teacher_revision": teacher_revision, "rows_sha256": _sha(joined),
        "tokenizer_chat_template_sha256": _sha(tokenizer.chat_template)}
    directory = output / "scores" / "teacher_forced_ce"
    path = directory / f"{name}.json"
    cached: dict[str, dict[str, Any]] = {}
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("identity") == identity:
            cached = {str(row["prompt_id"]): row for row in saved.get("rows", [])}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    device = next(model.parameters()).device
    started = time.monotonic()
    pending = []
    for index, row in enumerate(joined, 1):
        prompt_id = row["prompt_id"]
        if prompt_id not in cached:
            encoded = _sft_tokenized_example(tokenizer, row, max_length=4096)
            ids = torch.tensor(encoded["input_ids"], dtype=torch.long, device=device)[None, :]
            labels = torch.tensor(encoded["labels"], dtype=torch.long, device=device)[None, :]
            positions = torch.nonzero(labels[0, 1:] != -100, as_tuple=False).flatten()
            if not positions.numel():
                raise ValueError(f"SPSR_TEACHER_CE_EMPTY_RESPONSE_MASK: {prompt_id}")
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           use_cache=False).logits
            selected_logits = logits[0, positions, :].float()
            targets = labels[0, positions + 1]
            token_losses = torch.nn.functional.cross_entropy(selected_logits, targets,
                reduction="none")
            cached[prompt_id] = {"prompt_id": prompt_id,
                "response_token_count": int(targets.numel()),
                "mean_response_ce": float(token_losses.mean().item()),
                "response_ce_sum": float(token_losses.sum().item())}
            del logits, selected_logits, token_losses, ids, labels
            pending.append(prompt_id)
        if len(pending) >= 8 or index == len(joined):
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(path, {"identity": identity, "rows": [cached[str(row["prompt_id"])] for row in joined
                if str(row["prompt_id"]) in cached], "completed": len(cached)})
            pending.clear()
            _log_progress(f"SPSR {name} teacher-forced CE", index, len(joined),
                f"scored response-only tokens; cache={len(cached)}, GPU reserved="
                f"{float(torch.cuda.max_memory_reserved()) / 1e9 if torch.cuda.is_available() else 0.0:.1f} GB",
                started_at=started)
            _pause_if_deadline(f"{name} teacher-forced CE")
    count = sum(item["response_token_count"] for item in cached.values())
    loss_sum = sum(item["response_ce_sum"] for item in cached.values())
    mean_ce = loss_sum / max(count, 1)
    return {"responses": len(joined), "eligible_response_tokens": count,
        "mean_response_token_ce": mean_ce,
        "perplexity": float(math.exp(min(mean_ce, 80.0))),
        "scoring_protocol": identity["protocol"], "teacher_revision": teacher_revision,
        "elapsed_seconds": time.monotonic() - started,
        "scored_tokens_per_second": count / max(time.monotonic() - started, 1e-9)}


def _load_reference_texts(rows: list[dict[str, Any]]) -> tuple[list[str], int]:
    texts, per_prompt = [], None
    for row in rows:
        refs = row.get("references")
        if not isinstance(refs, list) or not refs:
            raise ValueError("SPSR_CLEAN_REFERENCE_GROUP_MISSING")
        if per_prompt is None:
            per_prompt = len(refs)
        if len(refs) != per_prompt:
            raise ValueError("SPSR_CLEAN_REFERENCE_COUNT_MISMATCH")
        texts.extend(str(item["response"]) for item in refs)
    return texts, int(per_prompt or 0)


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def _save_feature_matrix(path: Path, features: np.ndarray, identity: dict[str, Any]) -> None:
    _atomic_npz(path, features=np.asarray(features, dtype=np.float64))
    atomic_json(path.with_suffix(".json"), {"identity": identity, "sha256": sha256_file(path),
                                            "shape": list(features.shape)})


def _load_feature_matrix(path: Path, identity: dict[str, Any]) -> np.ndarray | None:
    try:
        receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if receipt.get("identity") != identity or receipt.get("sha256") != sha256_file(path):
            return None
        with np.load(path, allow_pickle=False) as saved:
            result = saved["features"].copy()
        return result if result.shape == tuple(receipt["shape"]) and np.isfinite(result).all() else None
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _teacher_report(output: Path, calibration: dict[str, Any],
                    result: dict[str, Any]) -> None:
    report_dir = output / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "teacher_evaluation.json", result)
    marked = result["verification"]["populations"]["marked_qwen"]
    clean = result["verification"]["populations"]["clean_qwen"]
    lines = ["# SPSR teacher-first evaluation", "", f"Teacher gate: **{'PASS' if result['teacher_gate']['passed'] else 'FAIL'}**", "",
        f"Carrier dimension/layer: {calibration['carrier_dimension']} / {calibration['feature_layer']}",
        f"Stable positive eigenvalues: {len(calibration['stable_eigenvalues'])}; whitening error: {calibration['whitening_error_fro']:.6g}",
        f"Candidate-selection beta: {calibration['beta']:.8g}; mean candidate KL target: {calibration['candidate_selection_kl_target_nats_per_block']}",
        f"Teacher peak allocated VRAM (GB): {result['runtime']['peak_vram_gb']:.3f}", "",
        "Wrong-key/null control: the reported p-values compare against the exact tail over all 2^32 Rademacher keys; SPSR uses one secret key and does not select a second control key.", "",
        "| Q | Groups | Marked p | -log10(p) | Cosine | Bit accuracy | Marked TPR @1e-4 | Clean Teacher FPR @1e-4 | Marked TPR @1% FPR* | ROC-AUC vs Clean Teacher |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["verification"]["comparisons"]:
        q = row["Q"]
        m = next(item for item in marked["groups"] if item["Q"] == q)
        csum = next(item for item in clean["summary"] if item["Q"] == q)
        msum = next(item for item in marked["summary"] if item["Q"] == q)
        auc = row.get("teacher_marked_vs_clean_teacher_auc")
        tpr_one_pct = row.get("teacher_marked_tpr_at_1pct_fpr")
        lines.append(f"| {q} | {msum['independent_groups']} | {m['p_value']:.8g} | {m['minus_log10_p']:.5f} | {m['cosine']:.6g} | {m['bit_accuracy']:.4f} | {msum['detection_fraction_p_le_1e_4']:.4f} | {csum['detection_fraction_p_le_1e_4']:.4f} | {tpr_one_pct if tpr_one_pct is not None else 'n/a'} | {auc if auc is not None else 'n/a'} |")
    lines += ["", "## Generation utility and efficiency", "",
        f"Clean Qwen: `{json.dumps(result['utility']['clean_qwen'], ensure_ascii=False)}`", "",
        f"Marked Qwen: `{json.dumps(result['utility']['marked_qwen'], ensure_ascii=False)}`", "",
        "## Response-only teacher-forced cross-entropy", "",
        "Both populations use the same frozen Teacher, chat template and response-only mask.", "",
        "```json", json.dumps(result.get("teacher_forced_response_ce", {}), ensure_ascii=False, indent=2), "```", "",
        "*TPR@1% FPR uses a directional-score threshold calibrated on one half of independent clean query groups and evaluated on the other half. It is a descriptive empirical metric; the exact p-value detector and 1e-4 threshold are unchanged. `n/a` means too few groups.",
        "", "## Decision", "", result["teacher_gate"]["interpretation"], ""]
    (report_dir / "teacher.md").write_text("\n".join(lines), encoding="utf-8")
    with (report_dir / "teacher_query_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("Q", "independent_groups", "p_value",
            "minus_log10_p", "cosine", "bit_accuracy", "marked_tpr_at_1e_4",
            "clean_teacher_fixed_key_fpr_at_1e_4", "marked_tpr_at_1pct_fpr_calibrated_on_disjoint_groups",
            "clean_teacher_heldout_fpr_at_calibrated_1pct", "marked_vs_clean_teacher_auc"))
        writer.writeheader()
        for item in result["verification"]["comparisons"]:
            q = item["Q"]
            mark_group = next(row for row in marked["groups"] if row["Q"] == q)
            mark_summary = next(row for row in marked["summary"] if row["Q"] == q)
            writer.writerow({"Q": q, "independent_groups": mark_summary["independent_groups"],
                "p_value": mark_group["p_value"] if mark_summary["independent_groups"] == 1 else "",
                "minus_log10_p": mark_group["minus_log10_p"] if mark_summary["independent_groups"] == 1 else "",
                "cosine": mark_summary["cosine_mean"], "bit_accuracy": mark_summary["bit_accuracy_mean"],
                "marked_tpr_at_1e_4": item["marked_qwen_tpr_at_1e_4"],
                "clean_teacher_fixed_key_fpr_at_1e_4": item["clean_teacher_empirical_fpr_at_1e_4"],
                "marked_tpr_at_1pct_fpr_calibrated_on_disjoint_groups": item["teacher_marked_tpr_at_1pct_fpr"],
                "clean_teacher_heldout_fpr_at_calibrated_1pct": item["teacher_clean_teacher_heldout_fpr_at_calibrated_1pct"],
                "marked_vs_clean_teacher_auc": item["teacher_marked_vs_clean_teacher_auc"]})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for name, population in result["verification"]["populations"].items():
            q1000 = next((row for row in population["groups"] if row["Q"] == 1000), None)
            if q1000:
                ax.plot(range(1, len(q1000["mean_shift"]) + 1), q1000["mean_shift"], marker=".", label=name)
        ax.axhline(0, color="black", linewidth=.7)
        ax.set(xlabel="Feature dimension", ylabel="Mean shift vs clean references", title="SPSR teacher shifts (Q=1000)")
        ax.legend(fontsize="small")
        fig.tight_layout(); fig.savefig(report_dir / "teacher_mean_shift_q1000.png", dpi=160); plt.close(fig)
    except ImportError:
        result["plot_note"] = "matplotlib unavailable; numerical mean shifts remain in JSON"


def run_teacher(repo_root: str | Path, output: str | Path,
                config_path: str | Path | None = None,
                train_prompts_path: str | Path | None = None,
                eval_prompts_path: str | Path | None = None,
                _manage_runtime: bool = True) -> dict[str, Any]:
    global _SPSR_STARTED_AT, _SPSR_NEW_BATCHES
    if _manage_runtime or _SPSR_STARTED_AT is None:
        _SPSR_STARTED_AT = time.monotonic()
        _SPSR_NEW_BATCHES = 0
    root, out, config = Path(repo_root).resolve(), Path(output).resolve(), load_config(config_path)
    os.environ.setdefault("SPSR_MAX_RUNTIME_HOURS", str(config["sampling"].get("runtime_budget_hours", 23)))
    _guard_spsr_output(out)
    _record_inference_provenance(out, "teacher", config)
    if not (out / "cohorts" / "manifest.json").is_file():
        imported = _initialize_noise_aware_experiment(root, out, config)
        _log_progress("SPSR imports", detail=f"reused frozen cohorts and compatible artifacts from {imported['source']}")
    cohorts = prepare_spsr_cohorts(root, out, train_prompts_path, eval_prompts_path,
        calibration_count=int(config["carrier"]["calibration_prompts"]))
    _log_progress("SPSR teacher", detail="cohorts ready; loading pinned Qwen teacher and tokenizer")
    model, tokenizer, teacher_revision = load_teacher(config)
    _log_progress("SPSR teacher", detail=f"teacher loaded at revision {teacher_revision}; preparing calibration")
    generation_backend = None
    fallback_reason = None
    if str(config["sampling"].get("backend", "transformers")).lower() == "vllm":
        generation_backend, fallback_reason = build_vllm_backend(config["teacher"]["model_id"],
            teacher_revision, float(config["sampling"].get("vllm_gpu_memory_utilization", 0.45)),
            int(config["sampling"].get("vllm_max_model_len", 8192)))
        if generation_backend is None:
            _log_progress("SPSR vLLM", detail=f"initialization failed; using optimized Transformers backend: {fallback_reason}")
        else:
            _log_progress("SPSR vLLM", detail="teacher generation backend ready; prefix caching enabled, BF16")
    _record_inference_provenance(out, "teacher", config,
        backend="vllm" if generation_backend is not None else "transformers_hf",
        fallback_reason=fallback_reason)
    calibration_paths = [out / "calibration" / name for name in
        ("manifest.json", "carrier.npz", "key_private.npy")]
    present = [path.is_file() for path in calibration_paths]
    if any(present) and not all(present):
        raise ValueError("SPSR_CALIBRATION_INCOMPLETE: preserve this run and choose a new output directory")
    if all(present):
        carrier, key, beta, calibration = _load_carrier(out)
        expected_identity = _calibration_identity(cohorts["spsr_calibration"], config,
            model, tokenizer, teacher_revision)
        if calibration.get("identity") != expected_identity:
            raise ValueError("SPSR_CALIBRATION_IDENTITY_MISMATCH: preserve this run and choose a new output directory")
    else:
        carrier, key, beta, calibration = _calibrate_carrier(root, out, cohorts["spsr_calibration"],
            config, model, tokenizer, teacher_revision, generation_backend=generation_backend)
    extractor = MiddleLayerFeatureExtractor(model, tokenizer, layer_index=int(calibration["feature_layer"]),
        microbatch=int(config["sampling"].get("feature_microbatch", 128)))
    decoder = SPSRDecoder(model, tokenizer, carrier, key, beta,
        block_size=int(config["carrier"]["block_size"]),
        max_response_tokens=int(config["sampling"]["max_response_tokens"]),
        microbatch=int(config["sampling"].get("feature_microbatch", 128)),
        inference_batch_size=int(config["sampling"].get("generation_microbatch", 32)),
        generation_backend=generation_backend)
    train_rows = cohorts["train"] + cohorts["validation"]
    eval_rows = cohorts["evaluation"]
    dataset_seed = int(config["seeds"]["teacher_generation"])
    start_all = time.monotonic()
    clean_train = _teacher_population(model, tokenizer, decoder, train_rows, out,
        "clean", 0.0, dataset_seed, calibration, arm="clean")
    marked_train = _teacher_population(model, tokenizer, decoder, train_rows, out,
        "marked", beta, dataset_seed, calibration, arm="sar")
    clean_eval = _teacher_population(model, tokenizer, decoder, eval_rows, out,
        "clean_qwen", 0.0, dataset_seed + 1, calibration)
    marked_eval = _teacher_population(model, tokenizer, decoder, eval_rows, out,
        "marked_qwen", beta, dataset_seed + 1, calibration)
    references = _teacher_population(model, tokenizer, decoder, eval_rows, out,
        "clean_references", 0.0, int(config["seeds"]["references"]), calibration,
        repeats=int(config["sampling"]["reference_responses_per_prompt"]))
    if any(len(rows) != 2200 for rows in (clean_train, marked_train)):
        raise ValueError("SPSR_TEACHER_TRAIN_COHORT_MUST_HAVE_2200_RESPONSES")
    if any(len(rows) != 1000 for rows in (clean_eval, marked_eval, references)):
        raise ValueError("SPSR_TEACHER_EVALUATION_COHORT_MUST_HAVE_1000_PROMPTS")

    reference_texts, reference_count = _load_reference_texts(references)
    reference_order = [f"{row['prompt_id']}:{item.get('repeat_index', index)}"
        for row in references for index, item in enumerate(row["references"])]
    refs_id = {"population": "clean_qwen_references", "carrier_identity": calibration["identity"],
               "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in eval_rows]),
               "reference_count": reference_count}
    ref_path = out / "features" / "clean_references.npz"
    ref_features = _load_feature_matrix(ref_path, refs_id)
    if ref_features is None:
        ref_flat_features, _, _ = _response_features_with_progress(extractor, tokenizer,
            reference_texts, carrier, int(config["carrier"]["block_size"]), "SPSR clean reference features", out,
            source_order=reference_order)
        ref_features = ref_flat_features.reshape(len(eval_rows), reference_count, -1).mean(axis=1)
        _save_feature_matrix(ref_path, ref_features, refs_id)
    references_by_prompt = ref_features

    def eval_features(rows: list[dict[str, Any]], name: str) -> np.ndarray:
        identity = {"population": name, "carrier_identity": calibration["identity"],
            "response_sha256": sha256_file(out / "generation" / name / "responses.jsonl"),
            "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in eval_rows])}
        path = out / "features" / f"{name}.npz"
        features = _load_feature_matrix(path, identity)
        if features is None:
            features, _, _ = _response_features_with_progress(extractor, tokenizer,
                [str(row["response"]) for row in rows], carrier,
                int(config["carrier"]["block_size"]), f"SPSR {name} text features", out,
                source_order=[str(row["prompt_id"]) for row in rows])
            _save_feature_matrix(path, features, identity)
        return features

    clean_features = eval_features(clean_eval, "clean_qwen")
    marked_features = eval_features(marked_eval, "marked_qwen")
    budgets = tuple(map(int, config["evaluation"]["query_budgets"]))
    verification = compare_populations({"clean_qwen": clean_features, "marked_qwen": marked_features},
        references_by_prompt, key, budgets=budgets, seed=int(config["seeds"]["student_generation"]))
    marked_q1000 = next(row for row in verification["populations"]["marked_qwen"]["groups"] if row["Q"] == 1000)
    gate_pass = marked_q1000["p_value"] <= float(config["evaluation"]["teacher_gate_p_max"])
    gate_pass = bool(gate_pass and marked_q1000["directional_score"] > 0)
    utility_clean, utility_marked = _quality_summary(clean_eval, tokenizer), _quality_summary(marked_eval, tokenizer)
    teacher_ce = {"clean_qwen": _teacher_forced_response_ce(model, tokenizer, eval_rows,
            clean_eval, out, teacher_revision, "clean_qwen"),
        "marked_qwen": _teacher_forced_response_ce(model, tokenizer, eval_rows,
            marked_eval, out, teacher_revision, "marked_qwen")}
    elapsed = time.monotonic() - start_all
    peak_vram = float(torch.cuda.max_memory_reserved()) / 1e9 if torch.cuda.is_available() else 0.0
    result = {"schema": "spsr.teacher_evaluation.v1", "status": "TEACHER_EVALUATED",
        "teacher_revision": teacher_revision, "calibration": calibration,
        "training_data": {"clean_responses": len(clean_train), "spsr_responses": len(marked_train),
            "split_counts": {key: len(value) for key, value in cohorts.items() if key in ("train", "validation", "evaluation", "spsr_calibration")}},
        "verification": verification, "utility": {"clean_qwen": utility_clean, "marked_qwen": utility_marked},
        "teacher_forced_response_ce": teacher_ce,
        "text_verifier_input_stats": {"clean_qwen": _text_verifier_stats(tokenizer, clean_eval),
            "marked_qwen": _text_verifier_stats(tokenizer, marked_eval),
            "clean_references": _text_verifier_stats(tokenizer,
                [{"response": text} for text in reference_texts])},
        "runtime": {"teacher_generation_and_scoring_seconds": elapsed, "peak_vram_gb": peak_vram,
                    "teacher_output_tokens_per_second": utility_marked["output_tokens_per_second"]},
        "teacher_gate": {"passed": gate_pass, "Q": int(config["evaluation"]["teacher_gate_q"]),
            "p_value_max": float(config["evaluation"]["teacher_gate_p_max"]),
            "observed_p_value": marked_q1000["p_value"],
            "interpretation": ("Teacher signal passed the predeclared Q=1000 gate."
                if gate_pass else "Teacher gate did not pass the predeclared Q=1000 criterion; the end-to-end run records this and continues student evaluation.")}}
    _teacher_report(out, calibration, result)
    atomic_json(out / "teacher_evaluation.json", result)
    del decoder, extractor, model
    gc.collect(); torch.cuda.empty_cache()
    return result


def _save_student_training_population(out: Path, arm: str, rows: list[dict[str, Any]],
                                      identity: dict[str, Any]) -> None:
    directory = out / "generation" / arm
    response_path = directory / "responses.jsonl"
    atomic_jsonl(response_path, rows)
    atomic_json(directory / "complete.json", {"status": "GENERATION_COMPLETE", "arm": arm,
        "count": len(rows), "identity": identity, "responses_sha256": sha256_file(response_path),
        "method": "SPSR teacher text-only distillation data"})


def _student_population_identity(prompts: list[dict[str, Any]], name: str, seed: int,
                                 student_revision: str, adapter_path: str | None = None) -> dict[str, Any]:
    return {"method": "SPSR_text_only_student_generation_v1", "population": name,
        "base_model": "meta-llama/Llama-3.2-3B-Instruct", "student_revision": student_revision,
        "adapter": adapter_path,
        "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in prompts]),
        "seed": int(seed), "sampling": {"temperature": 0.8, "top_p": 1.0, "max_new_tokens": 512}}


def _student_population(model, tokenizer, prompts: list[dict[str, Any]], out: Path,
                        name: str, seed: int, student_revision: str,
                        adapter_path: str | None = None,
                        inference_batch_size: int = 16,
                        generation_backend=None) -> list[dict[str, Any]]:
    directory = out / "generation" / name
    identity = _student_population_identity(prompts, name, seed, student_revision, adapter_path)
    cached = _load_population(directory, identity, prompts)
    if cached is not None:
        _log_progress(f"SPSR {name}", detail=f"verified responses reused; cached batches={(len(prompts) + 7) // 8}; new batches=0")
        return cached
    from .inference import generate_student_responses_batch
    rows_by_id: dict[str, dict[str, Any]] = {}
    started = time.monotonic()
    batch_size = 8
    batch_count = (len(prompts) + batch_size - 1) // batch_size
    cached_batches = 0
    generated_tokens = 0
    generation_seconds = 0.0
    new_batches_started: float | None = None
    for start in range(0, len(prompts), batch_size):
        _pause_if_deadline(name)
        number = start // batch_size
        batch = prompts[start:start + batch_size]
        expected_ids = [str(row["prompt_id"]) for row in batch]
        reused = _reusable_batch(directory, number, identity, expected_ids)
        if reused is None:
            if new_batches_started is None:
                new_batches_started = time.monotonic()
            generation_started = time.monotonic()
            reused = generate_student_responses_batch(model, tokenizer, batch, seed,
                max_tokens=512, temperature=0.8, top_p=1.0,
                inference_batch_size=inference_batch_size, generation_backend=generation_backend)
            generation_seconds += time.monotonic() - generation_started
            for row in reused:
                row["arm"] = "sar" if name == "spsr_distilled_llama" else "clean"
                generated_tokens += int(row.get("generated_token_count", 0))
            _write_batch(directory, number, identity, reused, provenance={
                "implementation": "spsr_batched_student_v1",
                "generation_backend": "vllm" if generation_backend is not None else "transformers_hf",
                "rng_protocol": "spsr-batch-rng-v1",
                "inference_batch_size": int(inference_batch_size), "bitwise_identical_to_legacy": False})
            _pause_after_batch_if_requested(name)
        else:
            cached_batches += 1
        rows_by_id.update({str(row["prompt_id"]): row for row in reused})
        _log_progress(f"SPSR {name}", number + 1, batch_count,
            f"generated/reused {min(start + len(batch), len(prompts))}/{len(prompts)} prompts; "
            f"cached batches={cached_batches}, new batches={number + 1 - cached_batches}, "
            f"new-token throughput={generated_tokens / max(generation_seconds, 1e-9):.1f} tok/s; "
            f"peak GPU reserved={float(torch.cuda.max_memory_reserved()) / 1e9 if torch.cuda.is_available() else 0.0:.1f} GB",
            started_at=new_batches_started, completed_before=cached_batches)
    rows = [rows_by_id[str(row["prompt_id"])] for row in prompts]
    return _finish_population(directory, rows, identity)


def _student_report(output: Path, result: dict[str, Any]) -> None:
    report_dir = output / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "student_evaluation.json", result)
    comparison_by_q = {int(row["Q"]): row for row in result["verification"]["comparisons"]}
    lines = ["# SPSR student transfer evaluation", "",
        "All student scores use generated response text retokenized by the frozen Qwen verifier. The random-key p-value is the exact one-sided Rademacher tail.", "",
        "Student ROC-AUC and empirical FPR are reported separately against Clean Teacher (the primary practical reference), Original Llama, and Clean Distilled Llama (experimental controls). These control populations are not needed to score a real-world response; unavailable controls produce null AUC/FPR metrics.", "",
        "| Q | Population | p-value | directional | cosine | bit accuracy | Teacher AUC vs Clean Teacher | Student AUC vs Clean Teacher | Student AUC vs Original Llama | Student AUC vs Clean Distilled Llama | TPR @1e-4 | TPR @1% FPR vs Clean Teacher* | Clean Teacher FPR @1e-4 | Original Llama FPR @1e-4 | Clean Distilled Llama FPR @1e-4 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, population in result["verification"]["populations"].items():
        for row in population["groups"]:
            comparison = comparison_by_q[int(row["Q"])]
            teacher_auc = (comparison["teacher_marked_vs_clean_teacher_auc"]
                           if name == "marked_qwen" else None)
            student_aucs = [comparison.get(key) if name == "spsr_distilled_llama" else None
                for key in ("student_spsr_vs_clean_teacher_auc", "student_spsr_vs_original_llama_auc",
                            "student_spsr_vs_clean_distilled_llama_auc")]
            tpr = (comparison["spsr_distilled_llama_tpr_at_1e_4"] if name == "spsr_distilled_llama" else
                   comparison["marked_qwen_tpr_at_1e_4"] if name == "marked_qwen" else None)
            tpr_one_pct = (comparison.get("student_tpr_at_1pct_fpr_vs_clean_teacher")
                if name == "spsr_distilled_llama" else comparison.get("teacher_marked_tpr_at_1pct_fpr")
                if name == "marked_qwen" else None)
            fpr_key = {"original_llama": "original_llama_empirical_fpr_at_1e_4",
                "clean_distilled_llama": "clean_distilled_llama_empirical_fpr_at_1e_4",
                "clean_qwen": "clean_teacher_empirical_fpr_at_1e_4"}.get(name)
            format_metric = lambda value: "" if value is None else f"{value:.6g}"
            lines.append("| " + " | ".join((str(row["Q"]), name, f"{row['p_value']:.8g}",
                f"{row['directional_score']:.6g}", f"{row['cosine']:.6g}", f"{row['bit_accuracy']:.4f}",
                format_metric(teacher_auc), *(format_metric(value) for value in student_aucs),
                format_metric(tpr), format_metric(tpr_one_pct),
                format_metric(comparison.get("clean_teacher_empirical_fpr_at_1e_4")
                    if name == "spsr_distilled_llama" else comparison.get(fpr_key) if fpr_key else None),
                format_metric(comparison.get("original_llama_empirical_fpr_at_1e_4")
                    if name == "spsr_distilled_llama" else comparison.get(fpr_key) if fpr_key == "original_llama_empirical_fpr_at_1e_4" else None),
                format_metric(comparison.get("clean_distilled_llama_empirical_fpr_at_1e_4")
                    if name == "spsr_distilled_llama" else comparison.get(fpr_key) if fpr_key == "clean_distilled_llama_empirical_fpr_at_1e_4" else None))) + " |")
    lines.extend(["", "*TPR@1% FPR uses disjoint query groups for threshold calibration and evaluation; this descriptive metric does not change the exact p-value detector or its 1e-4 threshold.*", "",
        "## Selected validation checkpoints", "",
        "| Student | Selected optimizer step | Validation CE | Total steps |",
        "|---|---:|---:|---:|"])
    for arm, metrics in result["sft"].items():
        lines.append(f"| {arm} | {metrics.get('selected_optimizer_step', '')} | "
            f"{metrics.get('mean_validation_CE', float('nan')):.6g} | {metrics.get('optimizer_steps', '')} |")
    lines.extend(["", "## Comparison", "", "```json",
        json.dumps(result["verification"]["comparisons"], ensure_ascii=False, indent=2), "```", "",
        "## Previous Stable PCA rank-128/e3 comparison", "",
        "```json", json.dumps(result.get("previous_stable_pca_r128_e3", {"status": "not available"}),
                              ensure_ascii=False, indent=2), "```", "",
        "## SFT", "", "```json", json.dumps(result["sft"], ensure_ascii=False, indent=2), "```", ""])
    (report_dir / "student.md").write_text("\n".join(lines), encoding="utf-8")
    summary_path = report_dir / "student_query_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("population", "Q", "independent_groups",
            "p_value", "minus_log10_p", "directional_score", "cosine", "bit_accuracy",
            "teacher_auc_vs_clean_teacher", "student_auc_vs_clean_teacher",
            "student_auc_vs_original_llama", "student_auc_vs_clean_distilled_llama",
            "tpr_at_1e_4", "tpr_at_1pct_fpr_vs_clean_teacher", "clean_teacher_fpr_at_1e_4", "original_llama_fpr_at_1e_4",
            "clean_distilled_llama_fpr_at_1e_4", "detection_fraction_p_le_1e_4"))
        writer.writeheader()
        for name, population in result["verification"]["populations"].items():
            for summary in population["summary"]:
                rows = [row for row in population["groups"] if row["Q"] == summary["Q"]]
                comparison = comparison_by_q[int(summary["Q"])]
                teacher_auc = (comparison.get("teacher_marked_vs_clean_teacher_auc")
                    if name == "marked_qwen" else None)
                student_aucs = {"student_auc_vs_clean_teacher": comparison.get("student_spsr_vs_clean_teacher_auc"),
                    "student_auc_vs_original_llama": comparison.get("student_spsr_vs_original_llama_auc"),
                    "student_auc_vs_clean_distilled_llama": comparison.get("student_spsr_vs_clean_distilled_llama_auc")}
                if name != "spsr_distilled_llama":
                    student_aucs = {key: None for key in student_aucs}
                tpr = (comparison["spsr_distilled_llama_tpr_at_1e_4"] if name == "spsr_distilled_llama" else
                    comparison["marked_qwen_tpr_at_1e_4"] if name == "marked_qwen" else None)
                tpr_one_pct = (comparison.get("student_tpr_at_1pct_fpr_vs_clean_teacher")
                    if name == "spsr_distilled_llama" else comparison.get("teacher_marked_tpr_at_1pct_fpr")
                    if name == "marked_qwen" else None)
                fpr_key = {"original_llama": "original_llama_empirical_fpr_at_1e_4",
                    "clean_distilled_llama": "clean_distilled_llama_empirical_fpr_at_1e_4",
                    "clean_qwen": "clean_teacher_empirical_fpr_at_1e_4"}.get(name)
                writer.writerow({"population": name, "Q": summary["Q"],
                    "independent_groups": summary["independent_groups"],
                    "p_value": rows[0]["p_value"] if len(rows) == 1 else "",
                    "minus_log10_p": rows[0]["minus_log10_p"] if len(rows) == 1 else "",
                    "directional_score": rows[0]["directional_score"] if len(rows) == 1 else summary["directional_score_mean"],
                    "cosine": summary["cosine_mean"], "bit_accuracy": summary["bit_accuracy_mean"],
                    "teacher_auc_vs_clean_teacher": teacher_auc,
                    **student_aucs,
                    "tpr_at_1e_4": tpr,
                    "tpr_at_1pct_fpr_vs_clean_teacher": tpr_one_pct,
                    "clean_teacher_fpr_at_1e_4": (comparison.get("clean_teacher_empirical_fpr_at_1e_4")
                        if name == "spsr_distilled_llama" else comparison.get(fpr_key) if fpr_key == "clean_teacher_empirical_fpr_at_1e_4" else None),
                    "original_llama_fpr_at_1e_4": (comparison.get("original_llama_empirical_fpr_at_1e_4")
                        if name == "spsr_distilled_llama" else comparison.get(fpr_key) if fpr_key == "original_llama_empirical_fpr_at_1e_4" else None),
                    "clean_distilled_llama_fpr_at_1e_4": (comparison.get("clean_distilled_llama_empirical_fpr_at_1e_4")
                        if name == "spsr_distilled_llama" else comparison.get(fpr_key) if fpr_key == "clean_distilled_llama_empirical_fpr_at_1e_4" else None),
                    "detection_fraction_p_le_1e_4": summary["detection_fraction_p_le_1e_4"]})
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for name, population in result["verification"]["populations"].items():
            q1000 = next((row for row in population["groups"] if row["Q"] == 1000), None)
            if q1000:
                ax.plot(range(1, len(q1000["mean_shift"]) + 1), q1000["mean_shift"], marker=".", label=name)
        ax.axhline(0, color="black", linewidth=.7)
        ax.set(xlabel="Feature dimension", ylabel="Mean shift vs clean references", title="SPSR evaluation shifts (Q=1000)")
        ax.legend(fontsize="small", ncol=2)
        fig.tight_layout(); fig.savefig(report_dir / "student_mean_shift_q1000.png", dpi=160); plt.close(fig)
    except ImportError:
        result["plot_note"] = "matplotlib unavailable; numerical mean shifts remain in JSON"


def run_student(repo_root: str | Path, output: str | Path,
                config_path: str | Path | None = None,
                allow_failed_teacher_gate: bool = False,
                _manage_runtime: bool = True) -> dict[str, Any]:
    global _SPSR_STARTED_AT, _SPSR_NEW_BATCHES
    if _manage_runtime or _SPSR_STARTED_AT is None:
        _SPSR_STARTED_AT = time.monotonic()
        _SPSR_NEW_BATCHES = 0
    root, out, config = Path(repo_root).resolve(), Path(output).resolve(), load_config(config_path)
    os.environ.setdefault("SPSR_MAX_RUNTIME_HOURS", str(config["sampling"].get("runtime_budget_hours", 23)))
    _guard_spsr_output(out)
    _record_inference_provenance(out, "student", config)
    teacher_report_path = out / "teacher_evaluation.json"
    if not teacher_report_path.is_file():
        source = out.parent / "spsr_pilot_001"
        _log_progress("SPSR student", detail=f"initializing {out.name} from completed teacher artifacts in {source}")
        _initialize_spsr_student_experiment(source, out)
    teacher_result = json.loads(teacher_report_path.read_text(encoding="utf-8"))
    if not teacher_result.get("teacher_gate", {}).get("passed") and not allow_failed_teacher_gate:
        raise ValueError("SPSR_TEACHER_GATE_FAILED: student SFT and evaluation are not started")
    if not teacher_result.get("teacher_gate", {}).get("passed"):
        _log_progress("SPSR teacher gate", detail="not passed; continuing student run as configured by run_all")
    carrier, key, _, calibration = _load_carrier(out)
    if teacher_result.get("calibration", {}).get("identity") != calibration.get("identity"):
        raise ValueError("SPSR_TEACHER_EVALUATION_CALIBRATION_MISMATCH: rerun teacher stage in its own output directory")
    cohorts = prepare_spsr_cohorts(root, out,
        calibration_count=int(config["carrier"]["calibration_prompts"]))
    training = cohorts["train"]
    validation = cohorts["validation"]
    evaluation = cohorts["evaluation"]
    if (len(training), len(validation), len(evaluation)) != (2000, 200, 1000):
        raise ValueError("SPSR_STUDENT_COHORT_COUNTS_MISMATCH")

    train_prompts = training + validation
    clean_teacher = read_jsonl(out / "generation" / "clean" / "responses.jsonl")
    marked_teacher = read_jsonl(out / "generation" / "marked" / "responses.jsonl")
    if [str(row["prompt_id"]) for row in clean_teacher] != [str(row["prompt_id"]) for row in train_prompts]:
        raise ValueError("SPSR_CLEAN_TRAINING_RESPONSES_DO_NOT_MATCH_COHORT")
    if [str(row["prompt_id"]) for row in marked_teacher] != [str(row["prompt_id"]) for row in train_prompts]:
        raise ValueError("SPSR_MARKED_TRAINING_RESPONSES_DO_NOT_MATCH_COHORT")
    _save_student_training_population(out, "clean", clean_teacher,
        {"method": "SPSR_clean_teacher_distillation", "teacher_revision": calibration["teacher_revision"],
         "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in train_prompts])})
    _save_student_training_population(out, "sar", marked_teacher,
        {"method": "SPSR_marked_teacher_distillation", "teacher_revision": calibration["teacher_revision"],
         "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in train_prompts]),
         "carrier_identity": calibration["identity"]})

    try:
        clean_sft = run_sft(root, out, "clean",
            max_sequence_length=int(config["sft"]["max_sequence_length"]),
            training_config=config["sft"], pause_requested=_runtime_deadline_reached)
    except SFTCheckpointedPause as exc:
        raise SPSRCheckpointedPause(str(exc)) from exc
    try:
        marked_sft = run_sft(root, out, "sar",
            max_sequence_length=int(config["sft"]["max_sequence_length"]),
            training_config=config["sft"], pause_requested=_runtime_deadline_reached)
    except SFTCheckpointedPause as exc:
        raise SPSRCheckpointedPause(str(exc)) from exc
    student_revision = clean_sft["resolved_revision"]
    if student_revision != marked_sft["resolved_revision"]:
        raise ValueError("SPSR_STUDENT_BASE_REVISION_MISMATCH")
    student_profile = {"model_id": config["student"]["model_id"], "revision": student_revision}
    atomic_json(out / "provenance" / "spsr_student_model.json", student_profile)

    from .inference import build_vllm_backend, load_student
    student_seed = int(config["seeds"]["student_generation"])
    populations: dict[str, list[dict[str, Any]]] = {}
    generation_specs = [
        ("original_llama", None),
        ("clean_distilled_llama", clean_sft["adapter_path"]),
        ("spsr_distilled_llama", marked_sft["adapter_path"]),
    ]
    for name, adapter_path in generation_specs:
        population_identity = _student_population_identity(evaluation, name, student_seed,
            student_revision, adapter_path)
        cached = _load_population(out / "generation" / name, population_identity, evaluation)
        if cached is None:
            cached = _reuse_imported_population(out, name, evaluation, population_identity)
        if cached is not None:
            populations[name] = cached
            _log_progress(f"SPSR {name}", detail="verified responses reused; no student model load needed")
            continue
        model = None
        generation_backend = None
        fallback_reason = None
        if str(config["sampling"].get("backend", "transformers")).lower() == "vllm":
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(student_profile["model_id"],
                revision=student_revision, trust_remote_code=False)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            generation_backend, fallback_reason = build_vllm_backend(student_profile["model_id"],
                student_revision, float(config["sampling"].get("vllm_gpu_memory_utilization", 0.45)),
                int(config["sampling"].get("vllm_max_model_len", 8192)), lora_adapter=adapter_path)
        else:
            tokenizer = None
        if generation_backend is None:
            if fallback_reason:
                _log_progress(f"SPSR {name} vLLM", detail=f"initialization failed; falling back to Transformers: {fallback_reason}")
            model, tokenizer = load_student(student_profile["model_id"], student_revision,
                lora_adapter=adapter_path)
        else:
            _log_progress(f"SPSR {name} vLLM", detail="generation backend ready; using frozen base revision and optional LoRA")
        _record_inference_provenance(out, name,
            dict(config, sampling=dict(config["sampling"], backend=config["sampling"].get("backend", "vllm"))),
            backend="vllm" if generation_backend is not None else "transformers_hf",
            fallback_reason=fallback_reason)
        populations[name] = _student_population(model, tokenizer, evaluation, out,
            name, student_seed, student_revision, adapter_path=adapter_path,
            inference_batch_size=int(config["sampling"].get("student_generation_microbatch", 16)),
            generation_backend=generation_backend)
        del generation_backend, model, tokenizer; gc.collect(); torch.cuda.empty_cache()

    teacher_model, teacher_tokenizer, loaded_revision = load_teacher(config)
    if loaded_revision != calibration["teacher_revision"]:
        raise ValueError("SPSR_TEACHER_REVISION_MISMATCH_DURING_STUDENT_VERIFICATION")
    extractor = MiddleLayerFeatureExtractor(teacher_model, teacher_tokenizer,
        layer_index=int(calibration["feature_layer"]),
        microbatch=int(config["sampling"].get("feature_microbatch", 128)))
    reference_rows = read_jsonl(out / "generation" / "clean_references" / "responses.jsonl")
    reference_texts, reference_count = _load_reference_texts(reference_rows)
    reference_order = [f"{row['prompt_id']}:{item.get('repeat_index', index)}"
        for row in reference_rows for index, item in enumerate(row["references"])]
    reference_path = out / "features" / "clean_references.npz"
    reference_identity = {"population": "clean_qwen_references", "carrier_identity": calibration["identity"],
        "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in evaluation]),
        "reference_count": reference_count}
    reference_features = _load_feature_matrix(reference_path, reference_identity)
    if reference_features is None:
        flat, _, _ = _response_features_with_progress(extractor, teacher_tokenizer, reference_texts,
            carrier, int(config["carrier"]["block_size"]), "SPSR clean reference features", out,
            source_order=reference_order)
        reference_features = flat.reshape(len(evaluation), reference_count, -1).mean(axis=1)
        _save_feature_matrix(reference_path, reference_features, reference_identity)

    feature_populations: dict[str, np.ndarray] = {}
    for name, rows in populations.items():
        identity = {"population": name, "carrier_identity": calibration["identity"],
            "response_sha256": sha256_file(out / "generation" / name / "responses.jsonl"),
            "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in evaluation])}
        path = out / "features" / f"{name}.npz"
        features = _load_feature_matrix(path, identity)
        if features is None:
            features, _, _ = _response_features_with_progress(extractor, teacher_tokenizer,
                [str(row["response"]) for row in rows], carrier,
                int(config["carrier"]["block_size"]), f"SPSR {name} text features", out,
                source_order=[str(row["prompt_id"]) for row in rows])
            _save_feature_matrix(path, features, identity)
        feature_populations[name] = features
    teacher_clean_rows = read_jsonl(out / "generation" / "clean_qwen" / "responses.jsonl")
    teacher_marked_rows = read_jsonl(out / "generation" / "marked_qwen" / "responses.jsonl")
    for name, rows in (("clean_qwen", teacher_clean_rows), ("marked_qwen", teacher_marked_rows)):
        identity = {"population": name, "carrier_identity": calibration["identity"],
            "response_sha256": sha256_file(out / "generation" / name / "responses.jsonl"),
            "prompt_ids_sha256": _sha([str(row["prompt_id"]) for row in evaluation])}
        path = out / "features" / f"{name}.npz"
        features = _load_feature_matrix(path, identity)
        if features is None:
            features, _, _ = _response_features_with_progress(extractor, teacher_tokenizer,
                [str(row["response"]) for row in rows], carrier,
                int(config["carrier"]["block_size"]), f"SPSR {name} text features", out,
                source_order=[str(row["prompt_id"]) for row in rows])
            _save_feature_matrix(path, features, identity)
        feature_populations[name] = features

    verification = compare_populations(feature_populations, reference_features, key,
        budgets=tuple(map(int, config["evaluation"]["query_budgets"])),
        seed=int(config["seeds"]["student_generation"]))
    token_counts = {name: _quality_summary(rows, teacher_tokenizer) for name, rows in populations.items()}
    text_stats = {name: _text_verifier_stats(teacher_tokenizer, rows)
                  for name, rows in populations.items()}
    text_stats["clean_qwen"] = _text_verifier_stats(teacher_tokenizer, teacher_clean_rows)
    text_stats["marked_qwen"] = _text_verifier_stats(teacher_tokenizer, teacher_marked_rows)
    text_stats["clean_references"] = _text_verifier_stats(teacher_tokenizer,
        [{"response": text} for text in reference_texts])
    result = {"schema": "spsr.student_evaluation.v1", "status": "STUDENTS_EVALUATED",
        "teacher_revision": calibration["teacher_revision"], "student_revision": student_revision,
        "calibration_identity": calibration["identity"], "sft": {"clean": clean_sft, "spsr": marked_sft},
        "training_counts": {"train": len(training), "validation": len(validation)},
        "sft_settings": config["sft"],
        "evaluation_counts": {"prompts": len(evaluation), "clean_references_per_prompt": reference_count},
        "verification": verification, "generation_quality": token_counts,
        "text_verifier_input_stats": text_stats}
    baseline_path = out / "provenance" / "stable_pca_r128_e3" / "student_evaluation.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        new_q1000 = next((item for item in verification["comparisons"] if item.get("Q") == 1000), None)
        old_q1000 = next((item for item in baseline.get("verification", {}).get("comparisons", [])
                          if item.get("Q") == 1000), None)
        result["previous_stable_pca_r128_e3"] = {"source": str(baseline_path),
            "source_sha256": sha256_file(baseline_path),
            "new_Q1000": new_q1000, "stable_pca_Q1000": old_q1000,
            "note": "same report fields; source experiment was copied read-only"}
    _student_report(out, result)
    atomic_json(out / "student_evaluation.json", result)
    del extractor, teacher_model, teacher_tokenizer
    gc.collect(); torch.cuda.empty_cache()
    return result


def run_all(repo_root: str | Path, output: str | Path,
            config_path: str | Path | None = None) -> dict[str, Any]:
    """Run Noise-Aware SPSR teacher then student under one shared runtime budget."""
    global _SPSR_STARTED_AT, _SPSR_NEW_BATCHES
    _SPSR_STARTED_AT = time.monotonic()
    _SPSR_NEW_BATCHES = 0
    out = Path(output).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    _log_progress("SPSR all", detail=f"resumable end-to-end run in {out}")
    teacher = run_teacher(repo_root, out, config_path=config_path, _manage_runtime=False)
    # A valid but weak teacher result is part of the study. The end-to-end mode
    # still completes the student experiment and reports the gate outcome.
    student = run_student(repo_root, out, config_path=config_path,
        allow_failed_teacher_gate=True, _manage_runtime=False)
    q1000_teacher = next((item for item in teacher.get("verification", {}).get("comparisons", [])
                          if item.get("Q") == 1000), {})
    q1000_student = next((item for item in student.get("verification", {}).get("comparisons", [])
                          if item.get("Q") == 1000), {})
    result = {"schema": "spsr.noise_aware_run.v1", "status": "COMPLETE",
        "output": str(out), "teacher_gate_passed": bool(teacher.get("teacher_gate", {}).get("passed")),
        "teacher_evaluation": str(out / "teacher_evaluation.json"),
        "student_evaluation": str(out / "student_evaluation.json"),
        "Q1000": {"teacher_marked_p_value": teacher.get("teacher_gate", {}).get("observed_p_value"),
                  "student_spsr_vs_clean_teacher_auc": q1000_student.get("student_spsr_vs_clean_teacher_auc"),
                  "student_tpr_at_1e_4": q1000_student.get("spsr_distilled_llama_tpr_at_1e_4")}}
    atomic_json(out / "run_all.json", result)
    _log_progress("SPSR all", detail="Teacher and Student stages completed")
    return result
