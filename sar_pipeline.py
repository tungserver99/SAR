"""Filesystem, cohort and run-integrity helpers for the SAR experiment."""

from __future__ import annotations

import hashlib
import json
import os
import gc
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

VENDORED_KLRD_RS_COMMIT = "b343334444aecce04d5af7db3640721ea34f6b23"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours: return f"{hours}h{minutes:02d}m"
    if minutes: return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def _teacher_generation_batch_size(config: Any) -> int:
    return max(1, int(config.batch_size))


def _log_progress(stage: str, current: int | None = None, total: int | None = None,
                  detail: str | None = None, started_at: float | None = None,
                  completed_before: int = 0) -> None:
    position = f" {current}/{total}" if current is not None and total is not None else ""
    suffix = f": {detail}" if detail else ""
    timing = ""
    if started_at is not None and current is not None and total is not None:
        elapsed = max(0.0, time.monotonic() - started_at)
        units_done = current - completed_before
        units_remaining = max(0, total - current)
        if units_remaining == 0:
            timing = f" | elapsed {_format_duration(elapsed)}, ETA ~0s"
        elif units_done > 0:
            eta = elapsed / units_done * units_remaining
            timing = f" | elapsed {_format_duration(elapsed)}, ETA ~{_format_duration(eta)}"
        else:
            timing = " | ETA pending first completed unit"
    line = f"[SAR] {stage}{position}{suffix}{timing}"
    print(line, file=sys.stderr, flush=True)
    log_path = os.environ.get("SAR_LOG_FILE")
    if log_path:
        try:
            target = Path(log_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
                stream.flush()
        except OSError:
            # Keep console progress available if a redirected log filesystem
            # is temporarily unavailable.
            pass


def atomic_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, target)


def atomic_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, target)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row {line_number} must be an object")
            rows.append(value)
    return rows


def _prompt_key(prompt: str, normalized: bool = False) -> str:
    if normalized:
        prompt = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _id_aliases(prompt_id: Any) -> set[str]:
    pid = str(prompt_id)
    aliases = {pid}
    for prefix in ("train_gen:", "test_gen:", "ultrachat:", "ultrachat_200k:"):
        if pid.startswith(prefix): aliases.add(pid[len(prefix):])
    return aliases


def validate_prompt_splits(train: list[dict], validation: list[dict], evaluation: list[dict],
                           calibration: list[dict] | None = None) -> dict[str, Any]:
    """Reject duplicate IDs and exact/normalized text overlap across all splits."""
    splits = {"train": train, "validation": validation, "evaluation": evaluation,
              "calibration": calibration or []}
    seen_ids: dict[str, str] = {}
    seen_exact: dict[str, str] = {}
    seen_normalized: dict[str, str] = {}
    counts = {}
    for split, rows in splits.items():
        counts[split] = len(rows)
        local_ids = set()
        for index, row in enumerate(rows):
            pid, prompt = str(row.get("prompt_id", "")), row.get("prompt")
            if not pid or not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"INVALID_PROMPT_ROW: {split}[{index}] needs prompt_id and nonempty prompt")
            exact, normalized = _prompt_key(prompt), _prompt_key(prompt, normalized=True)
            aliases = _id_aliases(pid)
            prior_split = next((seen_ids[value] for value in aliases if value in seen_ids), None)
            if aliases & local_ids or prior_split is not None:
                raise ValueError(f"COHORT_OVERLAP: prompt ID alias {pid!r} appears in {prior_split or split} and {split}")
            if exact in seen_exact:
                raise ValueError(f"COHORT_OVERLAP: exact prompt text appears in {seen_exact[exact]} and {split}")
            if normalized in seen_normalized:
                raise ValueError(f"COHORT_OVERLAP: normalized prompt text appears in {seen_normalized[normalized]} and {split}")
            local_ids.update(aliases)
            for alias in aliases: seen_ids[alias] = split
            seen_exact[exact] = split
            seen_normalized[normalized] = split
    return {"counts": counts, "unique_ids": len(seen_ids), "overlap": False}


_NON_SCIENTIFIC_IDENTITY_KEYS = frozenset({
    "code_sha256", "cli_sha256", "sar_source_sha256", "sar_core_sha256", "sar_pipeline_sha256",
    "random_gate_seed",
})


def _resume_identity(value: Any) -> Any:
    """Drop source-edit metadata while retaining model/data/method parameters."""
    if isinstance(value, dict):
        result = {key: _resume_identity(item) for key, item in value.items()
                  if key not in _NON_SCIENTIFIC_IDENTITY_KEYS}
        # Migrate identities written before the SAR-only demo gave the existing
        # method an explicit name; these defaults describe the same protocol.
        if "source" in result and "calibration_keys" in result:
            result.setdefault("sar_method", "contextual_rotation_gate_v1")
        if (result.get("arm") == "sar" and ("cohort_manifest_sha256" in result or "train_validation_sha256" in result)
                and "sampling" in result):
            result.setdefault("sar_method", "contextual_rotation_gate_v1")
            result.pop("cohort_manifest_sha256", None)
            result.pop("train_validation_sha256", None)
        if (result.get("arm") == "sar" and "sampling" in result
                and {"tau", "kl_stride"} <= set(result["sampling"])):
            result["sampling"].setdefault("generation_seed", 2026110102)
            result["sampling"].setdefault("phase", 0)
            result["sampling"].setdefault("seed_protocol", "sar-v1-common")
        if ("adapter_sha256" in result and "eval_prompts_sha256" in result
                and "temperature" in result.get("sampling", {})):
            result["sampling"].setdefault("seed_base", 2026120305)
            result["sampling"].setdefault("phase", 0)
            result["sampling"].setdefault("seed_protocol", "student-eval-common")
        if "base_model" in result and "source_data_sha256" in result:
            result.setdefault("training_protocol", "text_only_lora_response_ce_v1")
        if result.get("training_protocol") == "text_only_lora_response_ce_v1" and "lora" in result:
            legacy_lora = result["lora"]
            if (legacy_lora.get("r") == 16 and legacy_lora.get("alpha") == 32
                    and legacy_lora.get("dropout") == 0.0):
                # v1 hardcoded these historical defaults; normalize them so unchanged
                # SAR/P-SAR runs can still resume their compatible optimizer checkpoints.
                result.setdefault("training_hyperparameters", {
                    "train_samples": 2000, "validation_samples": 200, "epochs": 1,
                    "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.0,
                    "learning_rate": 1e-5, "effective_batch_size": 16, "optimizer": "AdamW",
                    "weight_decay": 0.0, "gradient_checkpointing": True, "autocast": "bfloat16",
                    "max_sequence_length": int(result.get("max_sequence_length", 4096)),
                    "steps_per_epoch": 125, "total_optimizer_steps": 125,
                    "target_modules": list(legacy_lora.get("target_modules", [])),
                    "loss": "response-only standard next-token cross entropy"})
                result["training_protocol"] = "text_only_lora_response_ce_v2"
        return result
    if isinstance(value, list): return [_resume_identity(item) for item in value]
    if isinstance(value, tuple): return tuple(_resume_identity(item) for item in value)
    return value


def verify_run_identity(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    if _resume_identity(previous) != _resume_identity(current):
        raise ValueError("RUN_IDENTITY_CHANGED: preserve this run and choose a new output directory")
    return True


def requires_sar_calibration(arm: str) -> bool:
    if arm not in ("clean", "klrd", "sar", "random_gate"):
        raise ValueError("UNKNOWN_ARM: expected clean, klrd, sar, or random_gate")
    return arm in ("sar", "random_gate")


def source_artifacts(repo_root: str | Path) -> dict[str, Path]:
    root = Path(repo_root)
    return {
        "E1 source receipt": root / "e2_inputs_v2" / "source_receipt.json",
        "E1 calibration manifest": root / "inputs" / "calibration_manifest.json",
        "E1 frozen summary": root / "experiment1_rs_continuation" / "report" / "summary.json",
        "E1 calibration partitions": root / "experiment1_rs_continuation" / "provenance" / "calibration_partitions.json",
        "E1 strength context manifest": root / "experiment1_rs_continuation" / "provenance" / "strength_contexts.json",
        "E1 strength contexts": root / "experiment1_rs_continuation" / "private" / "cache" / "contexts_strength.npz",
        "E1 calibration key IDs": root / "experiment1_rs_continuation" / "keys" / "calibration_key_ids.json",
        "E1 historical context anchor manifest": root / "continuation_inputs" / "manifest.json",
        "E1 historical source manifest": root / "continuation_inputs" / "historical_run_manifest.json",
        "E1 numerical context receipt": root / "experiment1_rs_continuation" / "numerical" / "fp64_diagnostic.json",
    }


def inspect_source(repo_root: str | Path, require_calibration: bool = True) -> dict[str, Any]:
    """Check source and private artifacts without loading model weights."""
    root = Path(repo_root).resolve()
    required = source_artifacts(root)
    missing = [name for name, path in required.items() if not path.is_file()]
    if not require_calibration:
        missing = [name for name in missing if not name.startswith("E1 calibration") and name not in
                   ("E1 strength contexts", "E1 calibration key vectors")]
    git = _git_head(root)
    bundle_manifest = root / "sar_portable_assets.json"
    if not bundle_manifest.is_file(): missing.append("SAR portable artifact bundle manifest")
    elif verify_portable_bundle(root).get("status") != "PASS": missing.append("SAR portable artifact bundle integrity")
    return {"repo_root": str(root), "source_commit": git, "artifacts": {
        name: {"path": str(path), "exists": path.is_file(),
              "sha256": sha256_file(path) if path.is_file() else None}
        for name, path in required.items()}, "missing": missing}


def _git_head(repo_root: Path) -> str | None:
    """Return the exact commit from which the checked-in KLRD modules were vendored."""
    manifest_path = Path(__file__).resolve().parent / "klrd_rs" / "VENDORED_SOURCE.json"
    try:
        source = json.loads(manifest_path.read_text(encoding="utf-8"))
        return VENDORED_KLRD_RS_COMMIT if source.get("source_commit") == VENDORED_KLRD_RS_COMMIT else None
    except (OSError, ValueError):
        return None


def verify_portable_bundle(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    manifest_path = root / "sar_portable_assets.json"
    if not manifest_path.is_file():
        raise ValueError(f"SAR_PORTABLE_BUNDLE_MISSING: run prepare_sar_assets.py and transfer {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "sar.portable_assets.v1" or manifest.get("klrd_rs_source_commit") != VENDORED_KLRD_RS_COMMIT:
        raise ValueError("SAR_PORTABLE_BUNDLE_IDENTITY_MISMATCH")
    for relative, expected in manifest.get("files", {}).items():
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"SAR_PORTABLE_BUNDLE_CHECKSUM_MISMATCH: {relative}")
    receipt = root / "e2_inputs_v2" / "source_receipt.json"
    if not receipt.is_file() or sha256_file(receipt) != manifest.get("source_receipt_sha256"):
        raise ValueError("SAR_PORTABLE_BUNDLE_RECEIPT_MISMATCH")
    return {"status": "PASS", "files": len(manifest.get("files", {})),
            "source_receipt_sha256": manifest["source_receipt_sha256"]}


def load_frozen_source(repo_root: str | Path) -> dict[str, Any]:
    """Call the vendored KLRD E1 loader against the SAR-local artifact bundle."""
    root = Path(repo_root).resolve()
    verify_portable_bundle(root)
    vendor_root = _ensure_klrd_import(root)
    if not (vendor_root / "klrd_rs" / "e2" / "frozen.py").is_file():
        raise ValueError(f"SAR_VENDORED_KLRD_CODE_MISSING: expected {vendor_root / 'klrd_rs' / 'e2' / 'frozen.py'}")
    import klrd_rs
    from klrd_rs.e2.frozen import load_frozen
    return load_frozen(root)


def _ensure_klrd_import(repo_root: str | Path | None = None) -> Path:
    import sys
    import importlib
    vendor_root = Path(__file__).resolve().parent
    if not (vendor_root / "klrd_rs" / "__init__.py").is_file():
        raise ValueError(f"SAR_VENDORED_KLRD_CODE_MISSING: expected {vendor_root / 'klrd_rs'}")
    vendor_path = str(vendor_root)
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != vendor_root]
    sys.path.insert(0, vendor_path)
    existing = sys.modules.get("klrd_rs")
    if existing is not None:
        existing_path = getattr(existing, "__file__", None)
        if not existing_path or Path(existing_path).resolve().parent.parent != vendor_root:
            for name in [name for name in sys.modules if name == "klrd_rs" or name.startswith("klrd_rs.")]:
                del sys.modules[name]
    importlib.invalidate_caches()
    import klrd_rs
    if Path(klrd_rs.__file__).resolve().parent.parent != vendor_root:
        raise ValueError(f"SAR_VENDORED_KLRD_IMPORT_CONFLICT: loaded {klrd_rs.__file__} instead of {vendor_root}")
    return vendor_root


def _calibration_artifacts(repo_root: str | Path) -> tuple[dict, Any, Any, dict]:
    import numpy as np
    root = Path(repo_root).resolve()
    paths = source_artifacts(root)
    required = ["E1 source receipt", "E1 calibration manifest", "E1 frozen summary", "E1 calibration partitions",
                "E1 strength context manifest",
                "E1 strength contexts", "E1 calibration key IDs", "E1 historical context anchor manifest",
                "E1 historical source manifest", "E1 numerical context receipt"]
    missing = [name for name in required if not paths[name].is_file()]
    if missing:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: " + "; ".join(
            f"{name}={paths[name]}" for name in missing))

    frozen = load_frozen_source(root)
    from klrd_rs.config import Config as E1Config
    from klrd_rs.io import read_json, sha256
    from klrd_rs.math import key_ids, keys
    cache_path = paths["E1 strength contexts"]
    marker = cache_path.with_name("contexts_strength.complete.json")
    if not marker.is_file() or read_json(marker).get("sha256") != sha256(cache_path):
        raise ValueError(f"BLOCKED_MISSING_OR_CHANGED_ARTIFACT: strength cache checksum marker {marker}")
    with np.load(cache_path, allow_pickle=False) as cache:
        if not {"residuals", "prompt_ids", "positions"} <= set(cache.files):
            raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: strength contexts cache lacks residuals")
        residuals = cache["residuals"].copy()
        context_prompt_ids = cache["prompt_ids"].astype(str).tolist()
        context_positions = cache["positions"].astype(int).tolist()
    if residuals.ndim != 2 or not np.isfinite(residuals).all():
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: invalid frozen strength residuals")

    cfg = E1Config()
    expected_keys = keys(cfg.calibration_keys, cfg.m, cfg.key_calibration_seed)
    partitions = read_json(paths["E1 calibration partitions"])
    context_manifest = read_json(paths["E1 strength context manifest"])
    # Bind the cache to the independent historical E1 source inventory when present.
    source_inventory = root / "experiment1_rs_continuation" / "provenance" / "historical_source_integrity.json"
    if source_inventory.is_file():
        inventory = read_json(source_inventory)
        expected_cache_hash = inventory.get("files", {}).get("private/cache/contexts_strength.npz", {}).get("sha256")
        if expected_cache_hash and sha256(cache_path) != expected_cache_hash:
            raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: strength cache differs from frozen historical inventory")
    elif context_manifest.get("source_cache_sha256") and context_manifest["source_cache_sha256"] != sha256(cache_path):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 strength cache source hash mismatch")
    # The frozen numerical receipt links the continuation's copied cache to its
    # preserved historical source manifest. Validate the whole hash chain.
    diagnostic_path = paths["E1 numerical context receipt"]
    anchor_manifest_path = paths["E1 historical context anchor manifest"]
    diagnostic = read_json(diagnostic_path)
    anchor = read_json(anchor_manifest_path)
    expected_anchor_hash = diagnostic.get("exact_context_anchor_sha256")
    if expected_anchor_hash != sha256(anchor_manifest_path):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 historical context anchor receipt mismatch")
    anchor_files = anchor.get("files", {})
    expected_source = anchor_files.get("historical_run_manifest.json", {}).get("sha256")
    historical_path = paths["E1 historical source manifest"]
    if not expected_source or sha256(historical_path) != expected_source:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 historical source manifest checksum mismatch")
    historical = read_json(historical_path)
    expected_cache = historical.get("files", {}).get("private/cache/contexts_strength.npz", {}).get("sha256")
    if not expected_cache or sha256(cache_path) != expected_cache:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 strength cache differs from historical source anchor")
    if (len(residuals) != cfg.strength_contexts or len(context_prompt_ids) != len(residuals)
            or len(context_positions) != len(residuals)
            or context_manifest.get("sample_count") != len(residuals)
            or context_manifest.get("cap") != cfg.strength_contexts
            or context_manifest.get("seed") != cfg.partition_seed + 3):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: frozen E1 strength context count/cap mismatch")
    if not set(context_prompt_ids) <= set(str(value) for value in partitions.get("strength", [])):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: strength contexts are outside the E1 strength partition")
    from klrd_rs.io import digest
    context_digest = digest(list(zip(context_prompt_ids, context_positions)))
    if context_manifest.get("context_sha256") != context_digest:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 strength context manifest hash mismatch")
    key_manifest = read_json(paths["E1 calibration key IDs"])
    if key_manifest.get("seed") != cfg.key_calibration_seed or key_manifest.get("keys") != key_ids(expected_keys):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 calibration key seed/hash mismatch")
    return frozen, residuals, expected_keys, {
        "strength_context_sha256": sha256(cache_path),
        "strength_context_count": int(len(residuals)),
        "calibration_manifest_sha256": sha256(paths["E1 calibration manifest"]),
        "calibration_partitions_sha256": sha256(paths["E1 calibration partitions"]),
        "strength_context_manifest_sha256": sha256(paths["E1 strength context manifest"]),
        "calibration_keys_reconstructed_from_verified_E1_seed": cfg.key_calibration_seed,
        "calibration_key_ids_sha256": sha256(paths["E1 calibration key IDs"]),
        "receipt_sha256": frozen["receipt_sha256"],
        "teacher_model": frozen["e1_config"]["model"],
        "teacher_revision": frozen["e1_config"]["revision"],
    }


def run_inspect(repo_root: str | Path, output: str | Path, strict: bool = False,
               train_prompts_path: str | Path | None = None,
               eval_prompts_path: str | Path | None = None) -> dict[str, Any]:
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    result = inspect_source(root)
    result["output"] = str(out)
    result["gpu_loaded"] = False
    result["model_loaded"] = False
    result["prompt_inputs"] = {"train": str(Path(train_prompts_path).resolve()) if train_prompts_path else None,
        "train_exists": bool(train_prompts_path and Path(train_prompts_path).is_file()),
        "evaluation": str(Path(eval_prompts_path).resolve()) if eval_prompts_path else "frozen E2 group0",
        "evaluation_exists": bool(Path(eval_prompts_path).is_file()) if eval_prompts_path else None}
    if train_prompts_path and not Path(train_prompts_path).is_file(): result["missing"].append("train prompt JSONL")
    if eval_prompts_path and not Path(eval_prompts_path).is_file(): result["missing"].append("evaluation prompt JSONL")
    if result["source_commit"] is None and "KLRD_RS source commit" not in result["missing"]:
        result["missing"].append("KLRD_RS source commit")
    try:
        frozen, residuals, keys, calibration_identity = _calibration_artifacts(root)
        result["frozen_validation"] = {"status": "PASS", "calibration_contexts": int(len(residuals)),
            "calibration_keys": int(len(keys)), "receipt_sha256": frozen["receipt_sha256"],
            "calibration_identity": calibration_identity}
    except Exception as exc:
        result["frozen_validation"] = {"status": "BLOCKED", "reason": f"{type(exc).__name__}: {exc}"}
        if "frozen E1 receipt validation" not in result["missing"]:
            result["missing"].append("frozen E1 receipt validation")
    try:
        eval_rows = read_jsonl(eval_prompts_path) if eval_prompts_path and Path(eval_prompts_path).is_file() else _load_e2_eval_prompts(root)
        calibration_rows, _ = _load_e1_calibration_prompts(root)
        if train_prompts_path and Path(train_prompts_path).is_file():
            train_rows = read_jsonl(train_prompts_path)
            if len(train_rows) != 2200: raise ValueError(f"expected 2,200 train+validation prompts, got {len(train_rows)}")
            overlap = validate_prompt_splits(train_rows, [], eval_rows, calibration_rows)
        else:
            train_rows, _ = _load_e3_pilot_prompts(root, eval_rows)
            train = [row for row in train_rows if row["split"] == "train"]
            validation = [row for row in train_rows if row["split"] == "validation"]
            overlap = validate_prompt_splits(train, validation, eval_rows, calibration_rows)
        if len(eval_rows) != 1000:
            raise ValueError(f"expected 1,000 evaluation prompts, got {len(eval_rows)}")
        result["prompt_validation"] = {"status": "PASS", "train_count": len(train_rows),
            "evaluation_count": len(eval_rows), "overlap_audit": overlap}
    except Exception as exc:
        result["prompt_validation"] = {"status": "BLOCKED", "reason": f"{type(exc).__name__}: {exc}"}
        if "prompt cohort validation" not in result["missing"]:
            result["missing"].append("prompt cohort validation")
    atomic_json(out / "provenance" / "inspect.json", result)
    if strict and result["missing"]:
        missing = "; ".join(f"{name}: {result['artifacts'][name]['path']}" if name in result["artifacts"] else name
                             for name in result["missing"])
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: " + missing)
    return result


def _load_e2_eval_prompts(repo_root: str | Path) -> list[dict]:
    _ensure_klrd_import(repo_root)
    from klrd_rs.e3.config import E3Config
    from klrd_rs.io import read_json, read_jsonl, sha256
    root = Path(repo_root)
    source = root / E3Config().e2_run
    manifest_path = source / "provenance" / "prompt_manifest.json"
    prompts_path = source / "private" / "prompts.jsonl"
    if not manifest_path.is_file() or not prompts_path.is_file():
        raise ValueError(f"BLOCKED_MISSING_OR_CHANGED_ARTIFACT: frozen E2 evaluation prompts expected at {prompts_path}")
    manifest = read_json(manifest_path)
    if sha256(prompts_path) != manifest.get("private_prompts_sha256"):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: frozen E2 prompt checksum differs")
    groups = [group for group in manifest.get("groups", []) if group.get("Q") == 1000 and group.get("group_index") == 0]
    if len(groups) != 1 or len(groups[0].get("prompt_ids", [])) != 1000:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E2 group0 manifest must contain exactly 1000 IDs")
    rows = read_jsonl(prompts_path)
    by_id = {str(row["prompt_id"]): row for row in rows}
    ids = [str(value) for value in groups[0]["prompt_ids"]]
    if len(by_id) != len(rows) or len(set(ids)) != 1000 or not set(ids) <= by_id.keys():
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E2 group0 IDs do not match private prompt rows")
    return [dict(by_id[pid], prompt_id=pid) for pid in ids]


def _load_e1_calibration_prompts(repo_root: str | Path) -> tuple[list[dict], dict[str, list[str]]]:
    """Load the actual E1 calibration texts and prove their frozen input receipt."""
    root = Path(repo_root).resolve()
    selection_path = root / "inputs" / "calibration_selection.json"
    receipt_path = root / "experiment1_rs_continuation" / "provenance" / "input_manifest.json"
    partition_path = root / "experiment1_rs_continuation" / "provenance" / "calibration_partitions.json"
    for path in (selection_path, receipt_path, partition_path):
        if not path.is_file():
            raise ValueError(f"BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 calibration cohort prerequisite {path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected = receipt.get("files", {}).get("calibration_selection.json", {}).get("sha256")
    if not expected or sha256_file(selection_path) != expected:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 calibration selection receipt mismatch")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    rows = selection.get("calibration")
    partitions = json.loads(partition_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 2000 or not isinstance(partitions, dict):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: malformed E1 calibration selection/partitions")
    partition_ids = {str(pid) for values in partitions.values() for pid in values}
    row_ids = {str(row.get("prompt_id", "")) for row in rows}
    if len(row_ids) != len(rows) or row_ids != partition_ids:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: E1 calibration selection IDs differ from partitions")
    # normalize shape so the shared overlap audit sees the same canonical fields.
    return ([{"prompt_id": str(row["prompt_id"]), "prompt": row["prompt"]} for row in rows],
            {str(key): [str(pid) for pid in values] for key, values in partitions.items()})


def _load_e3_pilot_prompts(repo_root: Path, evaluation: list[dict]) -> tuple[list[dict], str]:
    selection_path = repo_root / "experiment3_rs" / "run_001" / "private" / "full_selection.json"
    receipt_path = repo_root / "experiment3_rs" / "run_001" / "provenance" / "data_selection.json"
    if not selection_path.is_file() or not receipt_path.is_file():
        raise ValueError(f"TRAIN_COHORT_REQUIRED: pass --train-prompts; frozen E3 selection missing at {selection_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    file_hash = sha256_file(selection_path)
    if receipt.get("selection_sha256") != file_hash or receipt.get("pilot_prefix_counts") != {"train": 2000, "validation": 200}:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: frozen E3 pilot selection receipt mismatch")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    calibration_rows, _ = _load_e1_calibration_prompts(repo_root)
    used_ids = {alias for row in calibration_rows + evaluation for alias in _id_aliases(row["prompt_id"])}
    used_exact = {_prompt_key(row["prompt"]) for row in calibration_rows + evaluation}
    used_normalized = {_prompt_key(row["prompt"], normalized=True) for row in calibration_rows + evaluation}
    chosen = []
    for split, target in (("train", 2000), ("validation", 200)):
        for row in selection.get(split, []):
            aliases = _id_aliases(row.get("prompt_id", ""))
            exact, normalized = _prompt_key(row.get("prompt", "")), _prompt_key(row.get("prompt", ""), True)
            if aliases & used_ids or exact in used_exact or normalized in used_normalized:
                continue
            chosen.append({"prompt_id": str(row["prompt_id"]), "prompt": row["prompt"], "split": split})
            used_ids.update(aliases); used_exact.add(exact); used_normalized.add(normalized)
            if sum(item["split"] == split for item in chosen) == target: break
        if sum(item["split"] == split for item in chosen) != target:
            raise ValueError(f"E3_PILOT_COHORT_EXHAUSTED: cannot select {target} nonoverlapping {split} prompts")
    return chosen, file_hash


def prepare_cohorts(repo_root: str | Path, output: str | Path, train_prompts_path: str | Path | None,
                    eval_prompts_path: str | Path | None = None) -> dict[str, list[dict]]:
    import numpy as np
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    load_frozen_source(root)
    eval_rows = read_jsonl(eval_prompts_path) if eval_prompts_path else _load_e2_eval_prompts(root)
    default_e3_source = train_prompts_path is None
    if default_e3_source:
        train_rows, train_source_hash = _load_e3_pilot_prompts(root, eval_rows)
    else:
        train_rows = read_jsonl(train_prompts_path)
        train_source_hash = sha256_file(train_prompts_path)
    if len(train_rows) != 2200:
        raise ValueError(f"TRAIN_COHORT_SIZE: expected exactly 2200 preselected distinct train+validation prompts, got {len(train_rows)}")
    if len(eval_rows) != 1000:
        raise ValueError(f"EVAL_COHORT_SIZE: expected exactly 1000 held-out prompts, got {len(eval_rows)}")
    held_path = root / "experiment1_rs_continuation" / "provenance" / "calibration_partitions.json"
    calibration_rows, partitions = _load_e1_calibration_prompts(root)
    excluded_ids = {str(pid) for values in partitions.values() for pid in values}
    report = validate_prompt_splits(train_rows, [], eval_rows)
    train_ids = {alias for row in train_rows for alias in _id_aliases(row["prompt_id"])}
    eval_ids = {alias for row in eval_rows for alias in _id_aliases(row["prompt_id"])}
    calibration_aliases = {alias for pid in excluded_ids for alias in _id_aliases(pid)}
    overlap_calibration = (train_ids | eval_ids) & calibration_aliases
    if overlap_calibration:
        raise ValueError(f"COHORT_OVERLAP: prompts include {len(overlap_calibration)} E1 calibration IDs")
    validate_prompt_splits(train_rows, [], eval_rows, calibration_rows)
    if default_e3_source:
        training = [dict(row) for row in train_rows if row["split"] == "train"]
        validation = [dict(row) for row in train_rows if row["split"] == "validation"]
    else:
        order = np.random.default_rng(2026120302).permutation(len(train_rows)).tolist()
        validation_indices = set(order[:200])
        training = [dict(row, split="train") for i, row in enumerate(train_rows) if i not in validation_indices]
        validation = [dict(row, split="validation") for i, row in enumerate(train_rows) if i in validation_indices]
    evaluation = [dict(row, split="evaluation") for row in eval_rows]
    report = validate_prompt_splits(training, validation, evaluation)
    manifest = {"status": "FROZEN", "counts": report["counts"], "split_seed": 2026120302,
                "train_prompt_source_sha256": train_source_hash,
                "train_prompt_source": "frozen E3 run_001 pilot selection" if default_e3_source else str(Path(train_prompts_path).resolve()),
                "eval_prompt_source_sha256": sha256_file(eval_prompts_path) if eval_prompts_path else
                    sha256_file(root / "experiment2_rs" / "run_012" / "private" / "prompts.jsonl"),
                "train_ids_sha256": stable_digest([row["prompt_id"] for row in training]),
                "validation_ids_sha256": stable_digest([row["prompt_id"] for row in validation]),
                "evaluation_ids_sha256": stable_digest([row["prompt_id"] for row in evaluation]),
                "train_rows_sha256": stable_digest(training),
                "validation_rows_sha256": stable_digest(validation),
                "evaluation_rows_sha256": stable_digest(evaluation),
                "excluded_E1_calibration_id_count": len(excluded_ids),
                "E1_calibration_prompts_sha256": stable_digest(calibration_rows),
                "overlap_audit": report}
    cohort_dir = out / "cohorts"
    manifest_path = cohort_dir / "manifest.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        reusable = previous == manifest
        if reusable:
            for name, expected in (("train.jsonl", manifest["train_rows_sha256"]),
                                   ("train_validation.jsonl", manifest["validation_rows_sha256"]),
                                   ("evaluation.jsonl", manifest["evaluation_rows_sha256"])):
                path = cohort_dir / name
                try:
                    valid = path.is_file() and stable_digest(read_jsonl(path)) == expected
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    valid = False
                if not valid:
                    reusable = False
                    break
        if reusable: return {"train": training, "validation": validation, "evaluation": evaluation}
    cohort_dir.mkdir(parents=True, exist_ok=True)
    atomic_jsonl(cohort_dir / "train.jsonl", training)
    atomic_jsonl(cohort_dir / "train_validation.jsonl", validation)
    atomic_jsonl(cohort_dir / "evaluation.jsonl", evaluation)
    atomic_json(cohort_dir / "manifest.json", manifest)
    return {"train": training, "validation": validation, "evaluation": evaluation}


def _stage_identity(directory: Path, identity: dict) -> bool:
    """Write the active stage identity; return whether old results are reusable."""
    path = directory / "identity.json"
    pending_path = directory / "identity.pending.json"
    markers_path = directory / "identity.markers.json"
    current_digest = stable_digest(identity)
    if pending_path.exists():
        try:
            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            same_pending = _resume_identity(pending.get("identity")) == _resume_identity(identity)
        except (OSError, ValueError, TypeError):
            same_pending = False
        if not same_pending:
            atomic_json(pending_path, {"identity": identity, "reuse_batches": False})
            atomic_json(markers_path, {"digests": [current_digest]})
        else:
            try:
                marker_digests = json.loads(markers_path.read_text(encoding="utf-8")).get("digests", [])
                if not isinstance(marker_digests, list): marker_digests = []
            except (OSError, ValueError, TypeError):
                marker_digests = []
            if current_digest not in marker_digests:
                atomic_json(markers_path, {"digests": [current_digest]})
        reusable = False
    elif path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
            reusable = _resume_identity(previous) == _resume_identity(identity)
        except (OSError, ValueError, TypeError):
            reusable = False
        if reusable:
            try:
                marker_digests = json.loads(markers_path.read_text(encoding="utf-8")).get("digests", [])
                if not isinstance(marker_digests, list): marker_digests = []
            except (OSError, ValueError, TypeError):
                marker_digests = [stable_digest(previous)]
            if current_digest not in marker_digests:
                marker_digests.append(current_digest)
            atomic_json(markers_path, {"digests": sorted(set(marker_digests))})
            atomic_json(path, identity)
        else:
            atomic_json(pending_path, {"identity": identity, "reuse_batches": False})
            atomic_json(markers_path, {"digests": [current_digest]})
    else:
        # A new stage has no older scientific outputs to invalidate. Persist its
        # identity now so completed batches survive a later interruption.
        atomic_json(path, identity)
        atomic_json(markers_path, {"digests": [current_digest]})
        reusable = True
    return reusable


def _commit_stage_identity(directory: Path, identity: dict) -> None:
    atomic_json(directory / "identity.json", identity)
    atomic_json(directory / "identity.markers.json", {"digests": [stable_digest(identity)]})
    (directory / "identity.pending.json").unlink(missing_ok=True)


def _stage_marker_digests(directory: Path, identity: dict) -> set[str]:
    current = stable_digest(identity)
    try:
        values = json.loads((directory / "identity.markers.json").read_text(encoding="utf-8")).get("digests", [])
        if not isinstance(values, list): return {current}
        return {value for value in values if isinstance(value, str)} | {current}
    except (OSError, ValueError, TypeError):
        return {current}


def _reusable_jsonl_batch(path: Path, marker_path: Path, expected_ids: list[str],
                          allowed_identity_digests: set[str], current_identity_digest: str,
                          arm: str | None = None,
                          expected_prompts: list[str] | None = None) -> list[dict] | None:
    """Return a complete checksummed batch; incomplete files are regenerated by the caller."""
    if not path.is_file() or not marker_path.is_file(): return None
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        rows = read_jsonl(path)
        ids = [str(row.get("prompt_id", "")) for row in rows]
        if (marker.get("sha256") != sha256_file(path) or marker.get("prompt_ids") != expected_ids
                or marker.get("identity") not in allowed_identity_digests
                or (expected_prompts is not None
                    and [row.get("prompt") for row in rows] != expected_prompts)
                or ids != expected_ids or (arm is not None and any(row.get("arm") != arm for row in rows))):
            return None
        if marker.get("identity") != current_identity_digest:
            atomic_json(marker_path, dict(marker, identity=current_identity_digest))
        return rows
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _verified_sft_checkpoint(path: Path, identity: dict) -> dict | None:
    complete = path / "complete.json"
    if not complete.is_file(): return None
    try:
        meta = json.loads(complete.read_text(encoding="utf-8"))
        if _resume_identity(meta.get("identity")) != _resume_identity(identity): return None
        actual = {file.relative_to(path).as_posix(): sha256_file(file)
                  for file in sorted(path.rglob("*")) if file.is_file() and file.name != "complete.json"}
        if actual != meta.get("files"): return None
        int(meta["serial"])
        return meta
    except (OSError, ValueError, TypeError):
        return None


def load_latest_sft_checkpoint(checkpoint_root: str | Path, identity: dict) -> tuple[Path, dict] | None:
    """Verify committed checkpoints and return the highest valid serial."""
    root = Path(checkpoint_root)
    if not root.exists(): return None
    candidates = []
    for path in sorted(root.glob("resume_*")):
        meta = _verified_sft_checkpoint(path, identity)
        if meta is not None: candidates.append((int(meta["serial"]), path, meta))
    if not candidates: return None
    _, path, meta = max(candidates, key=lambda item: item[0])
    return path, meta


def save_sft_checkpoint(repo_root: str | Path, checkpoint_root: str | Path, model: Any,
                        optimizer: Any, progress: dict, identity: dict) -> Path:
    import random
    import torch
    _ensure_klrd_import(repo_root)
    from klrd_rs.e3.provenance import atomic_directory, file_manifest
    serial = int(progress.get("serial", 0)) + 1
    destination = Path(checkpoint_root) / f"resume_{serial:08d}"
    next_progress = dict(progress, serial=serial)
    def writer(temp: Path) -> None:
        model.save_pretrained(temp / "adapter", safe_serialization=True)
        torch.save({"optimizer": optimizer.state_dict(), "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}, temp / "runtime.pt")
        meta = dict(next_progress, identity=identity, files=file_manifest(temp))
        atomic_json(temp / "complete.json", meta)
    atomic_directory(destination, writer)
    progress["serial"] = serial
    return destination


def _write_npz(path: Path, **arrays: Any) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _verify_teacher_readout(repo_root: Path, adapter: Any, readout: Any) -> str:
    import sys
    root = Path(repo_root).resolve()
    if str(root) not in sys.path: sys.path.insert(0, str(root))
    from klrd_rs.io import read_json
    from klrd_rs.continuation import tensor_sha256
    expected_path = root / "experiment1_rs_continuation" / "numerical" / "fp64_diagnostic.json"
    if not expected_path.is_file():
        raise ValueError(f"BLOCKED_MISSING_OR_CHANGED_ARTIFACT: expected readout receipt {expected_path}")
    expected = read_json(expected_path)["readout_parameter_sha256"]
    actual = {"weight": tensor_sha256(readout.weight), "gain": tensor_sha256(readout.gain),
              "bias": None if readout.bias is None else tensor_sha256(readout.bias)}
    if actual != expected:
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: loaded Qwen readout parameters differ from E1")
    if adapter.tokenizer.chat_template != read_json(root / "inputs" / "calibration_manifest.json").get("chat_template"):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: loaded Qwen tokenizer chat template differs from E1")
    return stable_digest(actual)


def response_only_labels(prompt_ids: list[int], full_ids: list[int]) -> dict[str, list[int]]:
    """Mask prompt/system tokens; fail if native chat-template prefix drifted."""
    if len(full_ids) <= len(prompt_ids) or full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("CHAT_TEMPLATE_PREFIX_MISMATCH: response boundary cannot be inferred safely")
    return {"input_ids": list(full_ids), "labels": [-100] * len(prompt_ids) + list(full_ids[len(prompt_ids):])}


def aggregate_sar_scores(rows: list[dict], vectors: Any, key_bank: Any,
                        budgets: tuple[int, ...] = (20, 50, 100, 1000),
                        key_indices: list[int] | None = None, seed: int = 2026120304,
                        token_counts: Any = None, repo_root: str | Path | None = None) -> dict[str, Any]:
    """Aggregate text-only verifier vectors over disjoint groups per Q budget."""
    import numpy as np
    _ensure_klrd_import(repo_root)
    from klrd_rs.math import sphere_p
    from klrd_rs.diagnostics import binomial_ci
    values = np.asarray(vectors, dtype=np.float64)
    bank = np.asarray(key_bank, dtype=np.float64)
    if values.ndim != 2 or bank.ndim != 2 or values.shape[0] != len(rows) or values.shape[1] != bank.shape[1]:
        raise ValueError("SCORE_SHAPE_MISMATCH: expected vectors[N,m] and keys[K,m]")
    if not np.isfinite(values).all() or not np.isfinite(bank).all():
        raise ValueError("NONFINITE_SCORE_OR_KEY")
    counts = np.zeros(len(rows), dtype=np.int64) if token_counts is None else np.asarray(token_counts, dtype=np.int64)
    if counts.shape != (len(rows),) or (counts < 0).any(): raise ValueError("INVALID_TOKEN_COUNTS")
    indices = list(key_indices if key_indices is not None else [0])
    if not indices or any(index < 0 or index >= len(bank) for index in indices):
        raise ValueError("INVALID_SCORE_KEY_INDICES")
    groups, detail = [], []
    for q in budgets:
        if q < 1 or len(rows) % q:
            raise ValueError(f"INCOMPLETE_DISJOINT_GROUPS: {len(rows)} responses cannot form groups of Q={q}")
        order = np.random.default_rng(seed + q).permutation(len(rows))
        for group_index, start in enumerate(range(0, len(order), q)):
            selected = order[start:start + q]
            score = values[selected].sum(axis=0, dtype=np.float64)
            norm = float(np.linalg.norm(score))
            cosine = bank @ score / norm if norm else np.zeros(len(bank), dtype=np.float64)
            p_values = np.asarray(sphere_p(score, bank), dtype=np.float64)
            group_id = f"Q{q}_g{group_index:04d}"
            for key_index in indices:
                role = "correct" if key_index == 0 else "wrong"
                item = {"group_id": group_id, "Q": int(q), "group_index": group_index,
                        "key_index": int(key_index), "key_role": role, "responses": int(q),
                        "eligible_tokens": int(counts[selected].sum()),
                        "vector_norm": norm, "cosine": float(cosine[key_index]),
                        "p_value": float(p_values[key_index]),
                        "detected_at_0_01": bool(p_values[key_index] <= .01),
                        "detected_at_0_0001": bool(p_values[key_index] <= .0001),
                        "p_underflow_to_zero": bool(p_values[key_index] == 0),
                        "minus_log10_p": float(-np.log10(max(float(p_values[key_index]), np.finfo(float).tiny)))}
                groups.append(item)
        for key_index in indices:
            role_rows = [row for row in groups if row["Q"] == q and row["key_index"] == key_index]
            for alpha in (.01, .0001):
                count = sum(row["p_value"] <= alpha for row in role_rows)
                ci_low, ci_high = binomial_ci(count, len(role_rows)) if q != 1000 else (None, None)
                detail.append({"Q": int(q), "alpha": alpha, "key_index": int(key_index),
                    "key_role": "correct" if key_index == 0 else "wrong", "groups": len(role_rows),
                    "detections": count, "detection_fraction": count / len(role_rows),
                    "CI95_low": ci_low, "CI95_high": ci_high,
                    "median_p_value": float(np.median([row["p_value"] for row in role_rows])),
                    "median_cosine": float(np.median([row["cosine"] for row in role_rows])),
                    "scope": "disjoint groups for this Q; different Q budgets use independent partitions"})
    return {"groups": groups, "summary": detail, "key_indices": indices,
            "verifier": "unchanged KLRD sphere_p over clean Qwen text replay", "thresholds": [.01, .0001]}


def _load_teacher_verification_rows(output: str | Path, limit: int = 1000) -> list[dict[str, Any]]:
    """Join saved teacher responses to the first train prompts in cohort order."""
    out = Path(output).resolve()
    cohort_path = out / "cohorts" / "train.jsonl"
    response_path = out / "generation" / "sar" / "responses.jsonl"
    if limit < 1:
        raise ValueError("TEACHER_VERIFICATION_LIMIT_MUST_BE_POSITIVE")
    if not cohort_path.is_file():
        raise ValueError(f"TEACHER_TRAIN_COHORT_MISSING: {cohort_path}")
    if not response_path.is_file():
        raise ValueError(f"TEACHER_SAR_RESPONSES_MISSING: {response_path}")
    cohort_rows = read_jsonl(cohort_path)
    response_rows = read_jsonl(response_path)
    if len(cohort_rows) < limit:
        raise ValueError(f"TEACHER_TRAIN_COHORT_TOO_SMALL: need {limit}, found {len(cohort_rows)}")
    responses_by_id: dict[str, dict[str, Any]] = {}
    for row in response_rows:
        prompt_id = str(row.get("prompt_id", ""))
        if not prompt_id:
            raise ValueError("TEACHER_RESPONSE_MISSING_PROMPT_ID")
        if prompt_id in responses_by_id:
            raise ValueError(f"DUPLICATE_TEACHER_RESPONSE_PROMPT_ID: {prompt_id}")
        responses_by_id[prompt_id] = row
    selected = []
    for cohort in cohort_rows[:limit]:
        prompt_id = str(cohort.get("prompt_id", ""))
        prompt = cohort.get("prompt")
        if not prompt_id or not isinstance(prompt, str):
            raise ValueError("INVALID_TEACHER_TRAIN_COHORT_ROW")
        response = responses_by_id.get(prompt_id)
        if response is None:
            raise ValueError(f"TEACHER_RESPONSE_NOT_FOUND_FOR_TRAIN_PROMPT: {prompt_id}")
        text = response.get("response")
        if not isinstance(text, str):
            raise ValueError(f"TEACHER_RESPONSE_TEXT_MISSING: {prompt_id}")
        selected.append({"prompt_id": prompt_id, "prompt": prompt, "response": text, "arm": "sar"})
    return selected


def _write_teacher_review_zip(output: str | Path, archive_path: str | Path | None = None) -> Path:
    """Rebuild the compact pilot review archive with student and teacher results."""
    import zipfile

    out = Path(output).resolve()
    repo_root = Path(__file__).resolve().parent
    archive = Path(archive_path).resolve() if archive_path else repo_root / "SAR_pilot_001_review.zip"
    relative_files = (
        "report/summary.md", "report/summary.json",
        "scores/sar/summary.json", "scores/sar/group_scores.json",
        "scores/teacher_sar/summary.md", "scores/teacher_sar/summary.json",
        "scores/teacher_sar/group_scores.json",
        "sft/sar/metrics.json", "calibration/calibration.json",
    )
    existing = [(out / relative, f"radioactive_sar_runs/{out.name}/{relative.replace(os.sep, '/')}")
                for relative in relative_files if (out / relative).is_file()]
    if not (out / "scores" / "teacher_sar" / "summary.json").is_file():
        raise ValueError("TEACHER_SUMMARY_REQUIRED_BEFORE_REVIEW_ZIP")
    if not (out / "scores" / "sar" / "summary.json").is_file():
        raise ValueError("STUDENT_SUMMARY_REQUIRED_BEFORE_REVIEW_ZIP")
    temp_archive = archive.with_name(archive.name + ".tmp")
    with zipfile.ZipFile(temp_archive, "w", compression=zipfile.ZIP_DEFLATED) as review:
        for path, arcname in existing:
            review.write(path, arcname)
    os.replace(temp_archive, archive)
    return archive


def _teacher_verification_markdown(result: dict[str, Any]) -> str:
    from statistics import median

    scores = result["scores"]
    correct = [row for row in scores["groups"] if row["key_role"] == "correct"]
    summary = scores["summary"]
    lines = ["# SAR teacher fingerprint verification", "",
        f"Responses scored: **{result['teacher_responses']}** (first train cohort rows, saved cohort order).",
        "Protocol: `SphericalBlackBoxVerifier.score_text_batch((prompt, response))`; clean Qwen retokenizes response text.",
        "Correct key: frozen `bank[0]`. No teacher generation, recalibration, student SFT, or student generation was run.", "",
        "## Correct-key results", "",
        "| Q | Groups | median p-value | median -log10(p) | median cosine | median eligible tokens | @0.01 | @0.0001 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for q in (20, 50, 100, 1000):
        q_rows = [item for item in correct if item["Q"] == q]
        detections = {(item["Q"], item["alpha"], item["key_role"]): item for item in summary}
        d01 = detections[(q, .01, "correct")]
        d0001 = detections[(q, .0001, "correct")]
        mid = lambda field: median(item[field] for item in q_rows)
        lines.append(f"| {q} | {d01['groups']} | {mid('p_value'):.8g} | {mid('minus_log10_p'):.5f} | "
                     f"{mid('cosine'):.8g} | {mid('eligible_tokens')} | "
                     f"{d01['detection_fraction']:.3f} | {d0001['detection_fraction']:.3f} |")
    q1000 = next(item for item in correct if item["Q"] == 1000)
    comparison = result["student_comparison"]
    lines += ["", "## Whole-cohort comparison", "",
        f"Teacher correct-key p-value for all 1,000 responses: **{q1000['p_value']:.8g}** "
        f"(`-log10(p)={q1000['minus_log10_p']:.5f}`, cosine={q1000['cosine']:.8g}, "
        f"eligible tokens={q1000['eligible_tokens']}).",
        f"Student reference p-value: **{comparison['reported_student_reference_p_value']}**; "
        f"saved student result: **{comparison['saved_student_p_value']}**.", "",
        "## Wrong-key controls", "",
        "Each Q uses the same 20 wrong keys selected by `wrong_indices(0)` as student evaluation. "
        "Detection fractions below aggregate all wrong-key/group combinations.", "",
        "| Q | Wrong-key groups | @0.01 | @0.0001 | median p | median cosine |", "|---:|---:|---:|---:|---:|---:|"]
    for q in (20, 50, 100, 1000):
        d01 = next(item for item in summary if item["Q"] == q and item["alpha"] == .01 and item["key_role"] == "wrong")
        d0001 = next(item for item in summary if item["Q"] == q and item["alpha"] == .0001 and item["key_role"] == "wrong")
        lines.append(f"| {q} | {d01['groups']} | {d01['detection_fraction']:.3f} | {d0001['detection_fraction']:.3f} | "
                     f"{d01['median_p_value']:.8g} | {d01['median_cosine']:.8g} |")
    return "\n".join(lines) + "\n"


def _select_diagnostic_student_prompts(training_rows: list[dict[str, Any]], count: int = 200) -> list[dict[str, Any]]:
    if count < 1 or len(training_rows) < count:
        raise ValueError(f"DIAGNOSIS_TRAIN_PROMPT_COUNT: need {count}, found {len(training_rows)}")
    return [{"prompt_id": str(row["prompt_id"]), "prompt": row["prompt"]}
            for row in training_rows[:count]]


def _summarize_fingerprint(scores: dict[str, Any], budgets: tuple[int, ...]) -> dict[str, Any]:
    import numpy as np

    groups = scores.get("groups", [])
    result = []
    for q in budgets:
        correct = [row for row in groups if row.get("Q") == q and row.get("key_role") == "correct"]
        wrong = [row for row in groups if row.get("Q") == q and row.get("key_role") == "wrong"]
        def key_summary(rows: list[dict[str, Any]], include_tokens: bool = False) -> dict[str, Any]:
            if not rows:
                return {"groups": 0, "detections_alpha_0_01": 0, "detection_fraction_alpha_0_01": None,
                        "detections_alpha_0_0001": 0, "detection_fraction_alpha_0_0001": None}
            summary = {"groups": len(rows),
                "detections_alpha_0_01": sum(row["p_value"] <= .01 for row in rows),
                "detection_fraction_alpha_0_01": sum(row["p_value"] <= .01 for row in rows) / len(rows),
                "detections_alpha_0_0001": sum(row["p_value"] <= .0001 for row in rows),
                "detection_fraction_alpha_0_0001": sum(row["p_value"] <= .0001 for row in rows) / len(rows),
                "p_value_median": float(np.median([row["p_value"] for row in rows])),
                "minus_log10_p_median": float(np.median([row["minus_log10_p"] for row in rows])),
                "cosine_median": float(np.median([row["cosine"] for row in rows]))}
            if include_tokens:
                summary["eligible_tokens_median"] = float(np.median([row["eligible_tokens"] for row in rows]))
            else:
                summary["wrong_key_count"] = len({row["key_index"] for row in rows})
            return summary
        item = {"Q": int(q), "correct_key": key_summary(correct, include_tokens=True),
                "wrong_keys": key_summary(wrong)}
        if len(correct) == 1:
            item["correct_group"] = correct[0]
        result.append(item)
    return {"budgets": result}


def _response_ce_metrics(loss_sum: float, token_count: int) -> dict[str, Any]:
    import math
    if token_count < 1 or not math.isfinite(loss_sum):
        raise ValueError("INVALID_RESPONSE_CE_TOTALS")
    mean = loss_sum / token_count
    return {"mean_token_ce": mean, "perplexity": math.exp(mean), "tokens": int(token_count)}


def _response_token_cross_entropy(model: Any, examples: list[dict[str, list[int]]], device: str = "cuda",
                                  label: str = "Validation response CE") -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    loss_sum, token_count = 0.0, 0
    started = time.monotonic()
    model.eval()
    with torch.inference_mode():
        for index, example in enumerate(examples):
            ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            logits = output.logits[:, :-1, :].float().contiguous()
            targets = labels[:, 1:].contiguous()
            count = int((targets != -100).sum().item())
            if count < 1:
                raise ValueError("VALIDATION_EXAMPLE_HAS_NO_RESPONSE_TOKENS")
            batch_loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1),
                                         ignore_index=-100, reduction="sum")
            loss_sum += float(batch_loss.item())
            token_count += count
            del output, logits, targets, batch_loss, ids, labels
            if (index + 1) % 10 == 0 or index + 1 == len(examples):
                _log_progress(label, index + 1, len(examples), "validation examples scored", started_at=started)
    return _response_ce_metrics(loss_sum, token_count)


def _diagnosis_conclusion(training_p_value: float, heldout_p_value: float,
                          ce_improvement: float) -> dict[str, Any]:
    if training_p_value <= .01 and heldout_p_value > .01:
        pattern = "TRAIN_DETECTED_HELDOUT_NOT_DETECTED"
        fingerprint = "Fingerprint is detected on the selected training-prompt generations but not on held-out results; this is compatible with limited generalization."
    elif training_p_value <= .01 and heldout_p_value <= .01:
        pattern = "TRAIN_AND_HELDOUT_DETECTED"
        fingerprint = "Fingerprint is detected in both the selected training-prompt generations and held-out results."
    elif training_p_value > .01:
        pattern = "NOT_DETECTED_ON_TRAINING_PROMPTS"
        fingerprint = "Fingerprint is not detected on the selected training-prompt generations at alpha=0.01."
    else:
        pattern = "INCONCLUSIVE"
        fingerprint = "The saved results do not support a clear train-versus-held-out fingerprint pattern."
    if ce_improvement > 0:
        fit_pattern = "VALIDATION_CE_IMPROVED_AFTER_SFT"
        fit = "Validation token-mean CE decreased after SFT, indicating better prediction of these teacher response texts; CE improvement does not establish fingerprint learning."
    else:
        fit_pattern = "VALIDATION_CE_NOT_IMPROVED_AFTER_SFT"
        fit = "Validation token-mean CE did not decrease after SFT, which is consistent with weak general fit to these teacher response texts but does not establish the cause."
    return {"fingerprint_pattern": pattern, "sft_fit_pattern": fit_pattern,
            "fingerprint_interpretation": fingerprint,
            "sft_fit_interpretation": fit,
            "limitations": "Q=200 training and Q=1000 held-out each have one aggregate group; these are descriptive pilot results and do not establish a causal mechanism."}


def _diagnosis_markdown(result: dict[str, Any]) -> str:
    lines = ["# SAR student diagnosis", "", "## Fingerprint results", "",
        "| Data | Q | Correct-key p (median group) | -log10(p) (median group) | Cosine (median) | Eligible tokens (median) | Detected @.01 | Detected @.0001 | Wrong-key @.01 | Wrong-key @.0001 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    datasets = (("SAR teacher train (saved)", result["teacher_fingerprint"]),
                ("Student self-generation on train prompts", result["student_training_fingerprint"]),
                ("Student held-out (saved)", result["student_heldout_fingerprint"]))
    for name, section in datasets:
        for item in section["budgets"]:
            q, correct, wrong = item["Q"], item["correct_key"], item["wrong_keys"]
            row = item.get("correct_group")
            p_value = row["p_value"] if row else correct.get("p_value_median")
            minus_log = row["minus_log10_p"] if row else correct.get("minus_log10_p_median")
            cosine = row["cosine"] if row else correct.get("cosine_median")
            eligible = row["eligible_tokens"] if row else correct.get("eligible_tokens_median")
            lines.append(f"| {name} | {q} | {p_value:.8g} | {minus_log:.5f} | {cosine:.8g} | {eligible:.0f} | "
                f"{correct['detection_fraction_alpha_0_01']:.3f} | {correct['detection_fraction_alpha_0_0001']:.3f} | "
                f"{wrong['detection_fraction_alpha_0_01']:.3f} | {wrong['detection_fraction_alpha_0_0001']:.3f} |")
    ce = result["validation_response_ce"]
    lines += ["", "## Validation response-only CE", "",
        "| Model | Mean CE / token | Perplexity | Response tokens |", "|---|---:|---:|---:|"]
    for model_name in ("base", "after_sft"):
        metrics = ce[model_name]
        lines.append(f"| {model_name} | {metrics['mean_token_ce']:.6f} | {metrics['perplexity']:.6f} | {metrics['tokens']} |")
    lines += ["", f"CE improvement (base − after SFT): **{ce['improvement_ce']:.6f} nats/token** "
        f"({ce['improvement_fraction']:.2%}).", "", "## Interpretation", "",
        result["interpretation"]["fingerprint_interpretation"],
        result["interpretation"]["sft_fit_interpretation"], result["interpretation"]["limitations"], ""]
    return "\n".join(lines)


def run_diagnose(repo_root: str | Path, output: str | Path) -> dict[str, Any]:
    import numpy as np
    import torch
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    sft_dir = out / "sft" / "sar"
    sft_result_path = sft_dir / "complete.json"
    teacher_path = out / "scores" / "teacher_sar" / "summary.json"
    heldout_path = out / "scores" / "sar" / "summary.json"
    for required in (sft_result_path, teacher_path, heldout_path):
        if not required.is_file():
            raise ValueError(f"DIAGNOSIS_INPUT_MISSING: {required}")
    sft_result = json.loads(sft_result_path.read_text(encoding="utf-8"))
    teacher_saved = json.loads(teacher_path.read_text(encoding="utf-8"))
    heldout_saved = json.loads(heldout_path.read_text(encoding="utf-8"))
    if sft_result.get("status") != "SFT_COMPLETE" or sft_result.get("arm") != "sar":
        raise ValueError("DIAGNOSIS_SFT_COMPLETION_INVALID")
    if teacher_saved.get("status") != "TEACHER_VERIFICATION_COMPLETE":
        raise ValueError("DIAGNOSIS_TEACHER_VERIFICATION_MISSING")
    if heldout_saved.get("status") != "EVALUATION_COMPLETE" or heldout_saved.get("arm") != "sar":
        raise ValueError("DIAGNOSIS_HELDOUT_EVALUATION_MISSING")
    if not _adapter_manifest_matches(_adapter_directory(sft_dir, sft_result), sft_result):
        raise ValueError("DIAGNOSIS_SFT_ADAPTER_INVALID")
    revision_lock_path = out / "provenance" / "student_model.json"
    if not revision_lock_path.is_file() or json.loads(revision_lock_path.read_text(encoding="utf-8")) != {
            "model": sft_result.get("identity", {}).get("base_model"),
            "revision": sft_result.get("resolved_revision")}:
        raise ValueError("DIAGNOSIS_STUDENT_REVISION_LOCK_MISMATCH")
    train_rows, validation_rows = _load_training_rows(out, "sar")
    if len(train_rows) != 2000 or len(validation_rows) != 200:
        raise ValueError(f"DIAGNOSIS_COHORT_SIZE_MISMATCH: train={len(train_rows)}, validation={len(validation_rows)}")
    prompts = _select_diagnostic_student_prompts(train_rows, count=200)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU_UNAVAILABLE: student diagnosis requires the server GPU")

    _ensure_klrd_import(root)
    from klrd_rs.e2.config import E2Config
    from klrd_rs.e2.sampler import E2ModelAdapter
    from klrd_rs.e2.verifier import SphericalBlackBoxVerifier
    from klrd_rs.e2.analysis import wrong_indices

    _log_progress("Diagnosis student generation", detail="generating on first 200 train prompts")
    student_rows, _ = _run_student_generation(root, out, "sar", prompts,
        sft_result["identity"], sft_result, batch_size=8, stage_name="student_diagnosis")
    if any("response" not in row or "prompt" not in row for row in student_rows):
        raise ValueError("DIAGNOSIS_STUDENT_GENERATION_INCOMPLETE")

    _log_progress("Diagnosis spherical verification", detail="loading frozen Qwen verifier")
    frozen = load_frozen_source(root)
    teacher_adapter = E2ModelAdapter(E2Config())
    readout = teacher_adapter.readout(frozen["P"], frozen["Q"])
    _verify_teacher_readout(root, teacher_adapter, readout)
    verifier = SphericalBlackBoxVerifier(teacher_adapter.model, teacher_adapter.tokenizer,
        readout, frozen["L"], chunk_size=64)
    vectors, token_counts = [], []
    score_batches = (len(student_rows) + 7) // 8
    score_started = time.monotonic()
    for number, start in enumerate(range(0, len(student_rows), 8)):
        _log_progress("Diagnosis spherical verification", number, score_batches, "text-only score batch started",
                      started_at=score_started)
        values, counts = verifier.score_text_batch(student_rows[start:start + 8])
        vectors.extend(values)
        token_counts.extend(counts)
        _log_progress("Diagnosis spherical verification", number + 1, score_batches,
            f"scored {min(start + 8, len(student_rows))}/{len(student_rows)} responses", started_at=score_started)
    vectors = np.asarray(vectors, dtype=np.float64)
    token_counts = np.asarray(token_counts, dtype=np.int64)
    if vectors.shape != (200, 32) or token_counts.shape != (200,) or not np.isfinite(vectors).all():
        raise ValueError("DIAGNOSIS_STUDENT_SCORE_SHAPE_INVALID")
    student_table = aggregate_sar_scores(student_rows, vectors, frozen["bank"],
        budgets=(20, 50, 100, 200), key_indices=[0] + list(wrong_indices(0)),
        token_counts=token_counts, repo_root=root)
    student_training = _summarize_fingerprint(student_table, (20, 50, 100, 200))
    del verifier, teacher_adapter, readout
    gc.collect(); torch.cuda.empty_cache()

    profile = _student_profile(root)
    model_id, revision = profile["model_id"], sft_result["resolved_revision"]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tokenizer_path = sft_dir / "tokenizer"
    if not tokenizer_path.is_dir():
        raise ValueError(f"DIAGNOSIS_SFT_TOKENIZER_MISSING: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded_validation = [_sft_tokenized_example(tokenizer, row) for row in validation_rows]
    _log_progress("Diagnosis validation CE", detail="loading pinned Llama base weights")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
        torch_dtype=torch.float32, attn_implementation="sdpa", trust_remote_code=False).to("cuda").eval()
    if model.config.model_type != "llama":
        raise ValueError("DIAGNOSIS_STUDENT_ARCHITECTURE_MISMATCH")
    model.requires_grad_(False)
    ce_base = _response_token_cross_entropy(model, encoded_validation, label="Base Llama validation CE")
    _log_progress("Diagnosis validation CE", detail="loading saved SAR LoRA adapter")
    model = PeftModel.from_pretrained(model, str(_adapter_directory(sft_dir, sft_result)),
                                      is_trainable=False).eval()
    ce_sft = _response_token_cross_entropy(model, encoded_validation, label="SFT Llama validation CE")
    if ce_base["tokens"] != ce_sft["tokens"]:
        raise ValueError("DIAGNOSIS_VALIDATION_TOKEN_COUNTS_DIFFER")
    improvement = ce_base["mean_token_ce"] - ce_sft["mean_token_ce"]
    validation_ce = {"samples": len(validation_rows), "base": ce_base, "after_sft": ce_sft,
        "improvement_ce": improvement,
        "improvement_fraction": improvement / ce_base["mean_token_ce"] if ce_base["mean_token_ce"] else 0.0,
        "masking": "same _sft_tokenized_example response-only chat-template masking; token-weighted CE"}
    del model, tokenizer
    gc.collect(); torch.cuda.empty_cache()

    teacher_fp = _summarize_fingerprint(teacher_saved.get("scores", {}), (1000,))
    heldout_fp = _summarize_fingerprint(heldout_saved.get("scores", {}), (1000,))
    teacher_p = teacher_fp["budgets"][0]["correct_group"]["p_value"]
    training_p = student_training["budgets"][-1]["correct_group"]["p_value"]
    heldout_p = heldout_fp["budgets"][0]["correct_group"]["p_value"]
    result = {"status": "DIAGNOSIS_COMPLETE", "teacher_fingerprint": teacher_fp,
        "student_training_fingerprint": student_training,
        "student_heldout_fingerprint": heldout_fp,
        "student_training_generation": {"responses": len(student_rows),
            "prompt_selection": "first 200 rows of the saved 2,000-row training cohort, in cohort order",
            "sampling": {"temperature": .8, "top_p": 1.0, "max_new_tokens": 512}},
        "validation_response_ce": validation_ce,
        "interpretation": _diagnosis_conclusion(training_p, heldout_p, improvement)}
    atomic_json(out / "diagnosis.json", result)
    path = out / "diagnosis.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_diagnosis_markdown(result), encoding="utf-8", newline="\n")
    _log_progress("SAR diagnosis", detail=f"reports saved: {path.name}, diagnosis.json")
    return result


def run_teacher_verification(repo_root: str | Path, output: str | Path) -> dict[str, Any]:
    """Verify saved SAR teacher text with the frozen, text-only KLRD verifier."""
    import numpy as np
    import torch
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    student_summary_path = out / "scores" / "sar" / "summary.json"
    if not student_summary_path.is_file():
        raise ValueError(f"STUDENT_EVALUATION_REQUIRED_FOR_COMPARISON: {student_summary_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU_UNAVAILABLE: Qwen text verification requires the server GPU")
    rows = _load_teacher_verification_rows(out, limit=1000)
    _ensure_klrd_import(root)
    from klrd_rs.e2.config import E2Config
    from klrd_rs.e2.sampler import E2ModelAdapter
    from klrd_rs.e2.verifier import SphericalBlackBoxVerifier
    from klrd_rs.e2.analysis import wrong_indices

    _log_progress("Teacher SAR verification", detail="loading frozen E1 geometry and clean Qwen verifier")
    frozen = load_frozen_source(root)
    adapter = E2ModelAdapter(E2Config())
    readout = adapter.readout(frozen["P"], frozen["Q"])
    _verify_teacher_readout(root, adapter, readout)
    verifier = SphericalBlackBoxVerifier(adapter.model, adapter.tokenizer, readout, frozen["L"], chunk_size=64)
    vectors, token_counts = [], []
    batch_size = 8
    batches = (len(rows) + batch_size - 1) // batch_size
    scoring_started = time.monotonic()
    for number, start in enumerate(range(0, len(rows), batch_size)):
        _log_progress("Teacher SAR verification", number, batches, "text-only score batch started",
                      started_at=scoring_started)
        values, counts = verifier.score_text_batch(rows[start:start + batch_size])
        vectors.extend(values)
        token_counts.extend(counts)
        _log_progress("Teacher SAR verification", number + 1, batches,
                      f"scored {min(start + batch_size, len(rows))}/{len(rows)} responses",
                      started_at=scoring_started)
    vectors = np.asarray(vectors, dtype=np.float64)
    token_counts = np.asarray(token_counts, dtype=np.int64)
    if vectors.shape != (1000, 32) or token_counts.shape != (1000,) or not np.isfinite(vectors).all():
        raise ValueError("INVALID_TEACHER_TEXT_SCORE_OUTPUT")
    table = aggregate_sar_scores(rows, vectors, frozen["bank"], budgets=(20, 50, 100, 1000),
        key_indices=[0] + list(wrong_indices(0)), token_counts=token_counts, repo_root=root)
    student_summary = json.loads(student_summary_path.read_text(encoding="utf-8"))
    student_rows = student_summary.get("scores", {}).get("groups", [])
    student_correct = next((row for row in student_rows
        if row.get("Q") == 1000 and row.get("key_role") == "correct"), None)
    correct_q1000 = next(row for row in table["groups"] if row["Q"] == 1000 and row["key_role"] == "correct")
    result = {"status": "TEACHER_VERIFICATION_COMPLETE", "arm": "sar",
        "teacher_responses": len(rows), "selection": "first 1,000 rows of cohorts/train.jsonl in saved cohort order, joined to generation/sar/responses.jsonl by prompt_id",
        "verifier": "KLRD SphericalBlackBoxVerifier.score_text_batch; clean Qwen text-only retokenization",
        "correct_key": "frozen bank[0]", "wrong_key_indices": list(wrong_indices(0)),
        "eligible_tokens_total": int(token_counts.sum()), "scores": table,
        "student_comparison": {"reported_student_reference_p_value": 0.182806,
            "saved_student_p_value": student_correct.get("p_value") if student_correct else None,
            "teacher_p_value": correct_q1000["p_value"]}}
    score_dir = out / "scores" / "teacher_sar"
    atomic_json(score_dir / "summary.json", result)
    atomic_json(score_dir / "group_scores.json", table["groups"])
    summary_md = _teacher_verification_markdown(result)
    path = score_dir / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary_md, encoding="utf-8", newline="\n")
    archive = _write_teacher_review_zip(out)
    result["review_zip"] = str(archive)
    atomic_json(score_dir / "summary.json", result)
    _log_progress("Teacher SAR verification", detail=f"review ZIP updated: {archive.name}")
    del verifier, adapter, readout
    gc.collect(); torch.cuda.empty_cache()
    return result


def _sft_tokenized_example(tokenizer: Any, row: dict, max_length: int = 4096) -> dict[str, list[int]]:
    from collections.abc import Mapping
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
        tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template([
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["response"]}],
        tokenize=True, add_generation_prompt=False)
    if isinstance(prompt, Mapping): prompt = prompt["input_ids"]
    if isinstance(full, Mapping): full = full["input_ids"]
    if hasattr(prompt, "tolist"): prompt = prompt.tolist()
    if hasattr(full, "tolist"): full = full.tolist()
    if prompt and isinstance(prompt[0], list): prompt = prompt[0]
    if full and isinstance(full[0], list): full = full[0]
    encoded = response_only_labels([int(value) for value in prompt], [int(value) for value in full])
    if len(encoded["input_ids"]) > max_length:
        raise ValueError(f"SFT_SEQUENCE_TOO_LONG: {row['prompt_id']} has {len(encoded['input_ids'])} tokens; limit={max_length}; no truncation applied")
    return encoded


def _student_profile(repo_root: Path) -> dict[str, Any]:
    import re
    path = Path(__file__).resolve().parent / "configs" / "model_profiles" / "llama32_3b.yaml"
    if not path.is_file(): raise ValueError(f"MISSING_REQUIRED_PROFILE: {path}")
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(model_id|revision|hf_architecture|trust_remote_code):\s*(.*?)\s*$", line)
        if match:
            raw = match.group(2).strip('"\'')
            values[match.group(1)] = None if raw.lower() == "null" else (raw.lower() == "true" if raw.lower() in ("true", "false") else raw)
    if values.get("model_id") != "meta-llama/Llama-3.2-3B-Instruct":
        raise ValueError("STUDENT_PROFILE_MISMATCH: expected the frozen Llama 3.2 3B Instruct profile")
    return values


def _resolve_student_revision(model_id: str, requested_revision: str | None,
                              model: Any, tokenizer: Any) -> str | None:
    """Resolve the loaded HF commit, falling back to the cached snapshot directory."""
    import re

    is_commit = lambda value: isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{40}", value)
    tokenizer_kwargs = getattr(tokenizer, "init_kwargs", {})
    candidates = (
        getattr(getattr(model, "config", None), "_commit_hash", None),
        getattr(model, "_commit_hash", None),
        getattr(tokenizer, "_commit_hash", None),
        tokenizer_kwargs.get("_commit_hash") if isinstance(tokenizer_kwargs, dict) else None,
    )
    for candidate in candidates:
        if is_commit(candidate): return candidate.lower()

    try:
        from huggingface_hub import try_to_load_from_cache
        cached_config = try_to_load_from_cache(model_id, "config.json", revision=requested_revision)
    except (ImportError, OSError, ValueError):
        cached_config = None
    if isinstance(cached_config, (str, Path)):
        snapshot_sha = Path(cached_config).parent.name
        if is_commit(snapshot_sha): return snapshot_sha.lower()
    return None


def _directory_manifest(directory: Path) -> dict[str, str]:
    return {path.relative_to(directory).as_posix(): sha256_file(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def _adapter_manifest_matches(directory: Path, result: dict[str, Any]) -> bool:
    return (directory.is_dir() and _directory_manifest(directory) == result.get("adapter_files")
            and sha256_file(directory / "adapter_model.safetensors") == result.get("adapter_sha256"))


def _adapter_directory(sft_dir: Path, result: dict[str, Any]) -> Path:
    value = Path(result.get("adapter_path", sft_dir / "adapter"))
    return value if value.is_absolute() else (sft_dir / value)


def load_verified_cohorts(output: Path) -> tuple[list[dict], list[dict], list[dict]]:
    cohort_dir = output / "cohorts"
    manifest_path = cohort_dir / "manifest.json"
    if not manifest_path.is_file(): raise ValueError("COHORT_MANIFEST_MISSING")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = ("train.jsonl", "train_validation.jsonl", "evaluation.jsonl")
    expected = ("train_rows_sha256", "validation_rows_sha256", "evaluation_rows_sha256")
    values = []
    for filename, key in zip(files, expected):
        path = cohort_dir / filename
        if not path.is_file(): raise ValueError(f"COHORT_FILE_MISSING: {path}")
        rows = read_jsonl(path)
        if stable_digest(rows) != manifest.get(key):
            raise ValueError(f"COHORT_CHECKSUM_MISMATCH: {path}")
        values.append(rows)
    validate_prompt_splits(values[0], values[1], values[2])
    return tuple(values)


def _load_verified_calibration(output: Path) -> dict[str, Any]:
    directory = output / "calibration"
    path, receipt_path = directory / "calibration.json", directory / "calibration.receipt.json"
    distribution = directory / "private_distribution.npz"
    if not path.is_file() or not receipt_path.is_file() or not distribution.is_file():
        raise ValueError("CALIBRATION_REQUIRED: complete SAR calibration artifacts are missing")
    value = json.loads(path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("calibration_sha256") != sha256_file(path)
            or receipt.get("private_distribution_sha256") != sha256_file(distribution)
            or value.get("private_distribution_sha256") != sha256_file(distribution)):
        raise ValueError("CALIBRATION_CHECKSUM_OR_RECEIPT_MISMATCH")
    expected = dict(receipt)
    expected.pop("calibration_sha256", None)
    if expected != value or value.get("status") != "FROZEN":
        raise ValueError("CALIBRATION_RECEIPT_CONTENT_MISMATCH")
    return value


def _load_training_rows(output: Path, arm: str) -> tuple[list[dict], list[dict]]:
    response_path = output / "generation" / arm / "responses.jsonl"
    receipt_path = output / "generation" / arm / "complete.json"
    if not response_path.is_file() or not receipt_path.is_file():
        raise ValueError(f"GENERATION_REQUIRED: missing complete generated responses for arm={arm}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("responses_sha256") != sha256_file(response_path):
        raise ValueError("BLOCKED_MISSING_OR_CHANGED_ARTIFACT: generated response checksum mismatch")
    if receipt.get("status") != "GENERATION_COMPLETE" or receipt.get("arm") != arm:
        raise ValueError("GENERATION_IDENTITY_MISMATCH: completion receipt arm/status differs")
    training, validation, _ = load_verified_cohorts(output)
    generated = read_jsonl(response_path)
    if any(row.get("arm") != arm for row in generated):
        raise ValueError("GENERATION_COHORT_MISMATCH: response rows contain a different arm")
    lookup = {str(row["prompt_id"]): row for row in generated}
    if len(lookup) != len(generated): raise ValueError("GENERATION_COHORT_MISMATCH: duplicate response IDs")
    if set(lookup) != {str(row["prompt_id"]) for row in training + validation}:
        raise ValueError("GENERATION_COHORT_MISMATCH: response IDs differ from frozen train/validation cohorts")
    return ([dict(prompt=prompt["prompt"], prompt_id=prompt["prompt_id"], response=lookup[str(prompt["prompt_id"])]["response"])
             for prompt in training],
            [dict(prompt=prompt["prompt"], prompt_id=prompt["prompt_id"], response=lookup[str(prompt["prompt_id"])]["response"])
             for prompt in validation])


SFT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _sft_training_parameters(sample_count: int, max_sequence_length: int,
                             config: dict[str, Any] | None = None,
                             validation_count: int = 200) -> dict[str, Any]:
    """Normalize SFT settings while preserving the historical defaults for SAR/P-SAR."""
    values = {"train_samples": int(sample_count), "validation_samples": int(validation_count),
        "epochs": 1, "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.0,
        "learning_rate": 1e-5, "effective_batch_size": 16, "optimizer": "AdamW",
        "weight_decay": 0.0, "gradient_checkpointing": True, "autocast": "bfloat16",
        "max_sequence_length": int(max_sequence_length)}
    if config:
        for key in values:
            if key in config and key not in ("train_samples", "validation_samples", "max_sequence_length"):
                values[key] = config[key]
        for key, actual in (("train_samples", sample_count), ("validation_samples", validation_count)):
            if key in config and int(config[key]) != int(actual):
                raise ValueError(f"SFT_{key.upper()}_MISMATCH: configured={config[key]}, actual={actual}")
        if "max_sequence_length" in config and int(config["max_sequence_length"]) != int(max_sequence_length):
            raise ValueError("SFT_MAX_SEQUENCE_LENGTH_MISMATCH")
    for key in ("epochs", "lora_rank", "lora_alpha", "effective_batch_size", "max_sequence_length"):
        values[key] = int(values[key])
        if values[key] < 1:
            raise ValueError(f"SFT_{key.upper()}_MUST_BE_POSITIVE")
    values["lora_dropout"] = float(values["lora_dropout"])
    values["learning_rate"] = float(values["learning_rate"])
    values["weight_decay"] = float(values["weight_decay"])
    if not 0 <= values["lora_dropout"] < 1 or values["learning_rate"] <= 0 or values["weight_decay"] < 0:
        raise ValueError("SFT_HYPERPARAMETER_RANGE_INVALID")
    if values["optimizer"] != "AdamW":
        raise ValueError("SFT_UNSUPPORTED_OPTIMIZER: expected AdamW")
    if values["autocast"] not in ("bfloat16", "float16"):
        raise ValueError("SFT_UNSUPPORTED_AUTOCAST_DTYPE")
    if not isinstance(values["gradient_checkpointing"], bool):
        raise ValueError("SFT_GRADIENT_CHECKPOINTING_MUST_BE_BOOLEAN")
    steps_per_epoch = (sample_count + values["effective_batch_size"] - 1) // values["effective_batch_size"]
    values["steps_per_epoch"] = steps_per_epoch
    values["total_optimizer_steps"] = steps_per_epoch * values["epochs"]
    if config and config.get("total_optimizer_steps") is not None:
        if int(config["total_optimizer_steps"]) != values["total_optimizer_steps"]:
            raise ValueError("SFT_TOTAL_OPTIMIZER_STEPS_MISMATCH")
    values["target_modules"] = list(SFT_TARGET_MODULES)
    values["loss"] = "response-only standard next-token cross entropy"
    return values


def _deterministic_sft_order(sample_count: int, epochs: int, seed: int) -> list[int]:
    import random
    order = []
    for epoch in range(int(epochs)):
        epoch_order = list(range(int(sample_count)))
        random.Random(int(seed) + epoch).shuffle(epoch_order)
        order.extend(epoch_order)
    return order


class SFTCheckpointedPause(RuntimeError):
    pass


def run_sft(repo_root: str | Path, output: str | Path, arm: str,
            max_sequence_length: int = 4096, training_config: dict[str, Any] | None = None,
            pause_requested=None) -> dict[str, Any]:
    import random
    import torch
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    if arm not in ("clean", "klrd", "sar", "random_gate"):
        raise ValueError("UNKNOWN_ARM: expected clean, klrd, sar, or random_gate")
    if not torch.cuda.is_available(): raise RuntimeError("GPU_UNAVAILABLE: student SFT requires the server GPU")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model

    train_rows, validation_rows = _load_training_rows(out, arm)
    sft_parameters = _sft_training_parameters(len(train_rows), max_sequence_length,
        training_config, validation_count=len(validation_rows))
    profile = _student_profile(root)
    model_id = profile["model_id"]
    revision_lock_path = out / "provenance" / "student_model.json"
    revision_lock = json.loads(revision_lock_path.read_text(encoding="utf-8")) if revision_lock_path.is_file() else None
    requested_revision = revision_lock["revision"] if revision_lock else profile["revision"]
    seed = 2026120303
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=requested_revision,
                                              trust_remote_code=False)
    model = None
    if revision_lock is None:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=requested_revision,
            torch_dtype=torch.float32, attn_implementation="sdpa", trust_remote_code=False).to("cuda")
    resolved_revision = (revision_lock["revision"] if revision_lock else
        _resolve_student_revision(model_id, requested_revision, model, tokenizer))
    if not resolved_revision:
        raise ValueError("STUDENT_REVISION_UNRESOLVED: refuse to run without recording the resolved model commit")
    lock = {"model": model_id, "revision": resolved_revision}
    if revision_lock is not None and revision_lock != lock:
        raise ValueError("STUDENT_REVISION_LOCK_MISMATCH: all arms must use the same frozen Llama commit")
    if revision_lock is None:
        atomic_json(revision_lock_path, lock)
    if tokenizer.chat_template is None: raise ValueError("STUDENT_CHAT_TEMPLATE_MISSING")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    encoded_train = [_sft_tokenized_example(tokenizer, row, max_sequence_length) for row in train_rows]
    encoded_val = [_sft_tokenized_example(tokenizer, row, max_sequence_length) for row in validation_rows]
    base_sha = stable_digest({"model": model_id, "revision": resolved_revision,
                              "tokenizer_chat_template": tokenizer.chat_template,
                              "train": [{"prompt_id": r["prompt_id"], "prompt": r["prompt"],
                                         "response": r["response"]} for r in train_rows],
                              "validation": [{"prompt_id": r["prompt_id"], "prompt": r["prompt"],
                                              "response": r["response"]} for r in validation_rows]})
    sft_dir = out / "sft" / arm
    sft_dir.mkdir(parents=True, exist_ok=True)
    source_commit = _git_head(root)
    if source_commit is None: raise ValueError("KLRD_RS_SOURCE_COMMIT_UNRESOLVED: refuse to start SFT without pinning checkout")
    identity = {"arm": arm, "base_model": model_id, "resolved_revision": resolved_revision,
                "klrd_rs_source_commit": source_commit, "seed": seed,
                "lora": {"r": sft_parameters["lora_rank"], "alpha": sft_parameters["lora_alpha"],
                    "dropout": sft_parameters["lora_dropout"],
                    "target_modules": sft_parameters["target_modules"]},
                "loss": sft_parameters["loss"],
                "training_hyperparameters": sft_parameters,
                "objective_excludes_teacher_logits": True,
                "source_data_sha256": base_sha,
                "max_sequence_length": max_sequence_length,
                "teacher_responses_sha256": sha256_file(out / "generation" / arm / "responses.jsonl"),
                "training_protocol": "text_only_lora_response_ce_v2"}
    reuse_stage = _stage_identity(sft_dir, identity)
    completion = sft_dir / "complete.json"
    if completion.exists():
        try:
            result = json.loads(completion.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            result = None
        if (result is not None and reuse_stage
                and _resume_identity(result.get("identity")) == _resume_identity(identity)
                and _adapter_manifest_matches(_adapter_directory(sft_dir, result), result)):
            metrics_path = sft_dir / "metrics.json"
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                metrics = None
            if metrics != result: atomic_json(metrics_path, result)
            return result
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=resolved_revision,
            torch_dtype=torch.float32, attn_implementation="sdpa", trust_remote_code=False).to("cuda")
        loaded_revision = getattr(model.config, "_commit_hash", None)
        if loaded_revision and loaded_revision != resolved_revision:
            raise ValueError("STUDENT_REVISION_LOCK_MISMATCH: loaded model differs from recorded commit")
    model.requires_grad_(False)
    lora_config = LoraConfig(r=sft_parameters["lora_rank"],
        lora_alpha=sft_parameters["lora_alpha"], lora_dropout=sft_parameters["lora_dropout"],
        bias="none", task_type="CAUSAL_LM", target_modules=sft_parameters["target_modules"])
    checkpoint_root = sft_dir / "checkpoints"
    previous_serials = []
    for path in checkpoint_root.glob("resume_*"):
        try: previous_serials.append(int(path.name.removeprefix("resume_")))
        except ValueError: continue
    checkpoint = load_latest_sft_checkpoint(checkpoint_root, identity)
    if checkpoint:
        checkpoint_path, progress = checkpoint
        progress["serial"] = max(int(progress.get("serial", 0)), max(previous_serials, default=0))
        model = PeftModel.from_pretrained(model, str(checkpoint_path / "adapter"), is_trainable=True)
    else:
        checkpoint_path = None
        model = get_peft_model(model, lora_config)
        progress = {"serial": max(previous_serials, default=0), "cursor": 0, "global_step": 0,
                    "order": _deterministic_sft_order(len(encoded_train), sft_parameters["epochs"], seed),
                    "train_losses": [],
                    "best_validation_CE": None, "best_checkpoint_serial": None}
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise RuntimeError("SFT_TRAINABLE_PARAMETER_POLICY_VIOLATION: only LoRA matrices may train")
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("SFT_BASE_MUST_REMAIN_FP32")
    model.config.use_cache = False
    if sft_parameters["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    optimizer = torch.optim.AdamW([parameter for _, parameter in trainable],
        lr=sft_parameters["learning_rate"], weight_decay=sft_parameters["weight_decay"])
    if checkpoint_path is not None:
        runtime = torch.load(checkpoint_path / "runtime.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(runtime["optimizer"])
        random.setstate(runtime["python_rng"]); torch.set_rng_state(runtime["torch_rng"])
        torch.cuda.set_rng_state_all(runtime["cuda_rng"])
    model.train()
    order = progress["order"]
    total_steps = sft_parameters["total_optimizer_steps"]
    autocast_dtype = torch.bfloat16 if sft_parameters["autocast"] == "bfloat16" else torch.float16
    training_started = time.monotonic()
    starting_step = int(progress["global_step"])
    _log_progress("Llama text-only SFT", detail=(
        f"resuming at optimizer step {progress['global_step']}/{total_steps}"))
    cursor = int(progress["cursor"])
    while cursor < len(order):
        epoch_offset = cursor % len(encoded_train)
        batch_size = min(sft_parameters["effective_batch_size"], len(encoded_train) - epoch_offset)
        start = cursor
        batch_ids = order[start:start + batch_size]
        optimizer.zero_grad(set_to_none=True)
        for index in batch_ids:
            example = encoded_train[index]
            ids = torch.tensor([example["input_ids"]], dtype=torch.long, device="cuda")
            labels = torch.tensor([example["labels"]], dtype=torch.long, device="cuda")
            mask = torch.ones_like(ids)
            with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
            if not torch.isfinite(loss): raise RuntimeError("NONFINITE_RESPONSE_CE")
            progress["train_losses"].append(float(loss.detach()))
            (loss / len(batch_ids)).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0, error_if_nonfinite=True)
        if not torch.isfinite(grad_norm) or float(grad_norm) == 0: raise RuntimeError("SFT_LORA_GRADIENT_INVALID")
        optimizer.step()
        progress["global_step"] += 1
        cursor = start + len(batch_ids)
        progress["cursor"] = cursor
        mean_batch_loss = sum(progress["train_losses"][-len(batch_ids):]) / len(batch_ids)
        _log_progress("Llama text-only SFT step", progress["global_step"], total_steps,
                      f"batch loss={mean_batch_loss:.4f}", started_at=training_started,
                      completed_before=starting_step)
        pause_now = bool(pause_requested and pause_requested())
        if (progress["global_step"] % 25 == 0 or progress["cursor"] == len(order) or pause_now):
            model.eval()
            checkpoint_val_losses = []
            _log_progress("SFT validation", detail="scoring 200 validation responses")
            with torch.inference_mode():
                for example in encoded_val:
                    ids = torch.tensor([example["input_ids"]], dtype=torch.long, device="cuda")
                    labels = torch.tensor([example["labels"]], dtype=torch.long, device="cuda")
                    with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                        value = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                                      use_cache=False).loss
                    checkpoint_val_losses.append(float(value))
            checkpoint_val = sum(checkpoint_val_losses) / len(checkpoint_val_losses)
            _log_progress("SFT validation", progress["global_step"], total_steps,
                          f"mean CE={checkpoint_val:.4f}", started_at=training_started,
                          completed_before=starting_step)
            next_serial = int(progress["serial"]) + 1
            if progress["best_validation_CE"] is None or checkpoint_val < progress["best_validation_CE"]:
                progress["best_validation_CE"] = checkpoint_val
                progress["best_checkpoint_serial"] = next_serial
            model.train()
            checkpoint_path = save_sft_checkpoint(root, checkpoint_root, model, optimizer, progress, identity)
        if pause_requested and pause_requested():
            raise SFTCheckpointedPause(f"SFT {arm}; saved optimizer step {progress['global_step']}")
    best_serial = progress.get("best_checkpoint_serial")
    if best_serial is None: raise RuntimeError("SFT_BEST_VALIDATION_CHECKPOINT_MISSING")
    best_checkpoint = checkpoint_root / f"resume_{int(best_serial):08d}"
    checkpoint_meta = _verified_sft_checkpoint(best_checkpoint, identity)
    if checkpoint_meta is None:
        latest = load_latest_sft_checkpoint(checkpoint_root, identity)
        if latest is None: raise RuntimeError("SFT_NO_VALID_CHECKPOINT_TO_FINALIZE")
        latest_path, latest_progress = latest
        model.eval()
        latest_validation_losses = []
        with torch.inference_mode():
            for example in encoded_val:
                ids = torch.tensor([example["input_ids"]], dtype=torch.long, device="cuda")
                labels = torch.tensor([example["labels"]], dtype=torch.long, device="cuda")
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    value = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                                  use_cache=False).loss
                latest_validation_losses.append(float(value))
        progress["best_validation_CE"] = sum(latest_validation_losses) / len(latest_validation_losses)
        progress["best_checkpoint_serial"] = int(latest_progress["serial"])
        best_serial = progress["best_checkpoint_serial"]
        best_checkpoint = latest_path
        checkpoint_meta = latest_progress
    adapter_dir = best_checkpoint / "adapter"
    checkpoint_adapter_files = {name.removeprefix("adapter/"): digest
                                for name, digest in checkpoint_meta.get("files", {}).items()
                                if name.startswith("adapter/")}
    if (not adapter_dir.is_dir() or _directory_manifest(adapter_dir) != checkpoint_adapter_files
            or not (adapter_dir / "adapter_model.safetensors").is_file()):
        raise RuntimeError("SFT_BEST_VALIDATION_ADAPTER_INVALID")
    tokenizer.save_pretrained(sft_dir / "tokenizer")
    adapter_file = adapter_dir / "adapter_model.safetensors"
    result = {"status": "SFT_COMPLETE", "arm": arm, "identity": identity,
        "adapter_sha256": sha256_file(adapter_file), "adapter_files": _directory_manifest(adapter_dir),
        "adapter_path": str(adapter_dir),
        "train_examples": len(train_rows), "validation_examples": len(validation_rows),
        "optimizer_steps": int(progress["global_step"]),
        "selected_optimizer_step": int(checkpoint_meta.get("global_step", -1)),
        "selected_checkpoint_serial": int(best_serial),
        "mean_train_CE": sum(progress["train_losses"]) / len(progress["train_losses"]),
        "mean_validation_CE": float(progress["best_validation_CE"]),
        "validation_response_tokens": sum(sum(label != -100 for label in row["labels"]) for row in encoded_val),
        "objective": "text-only response-token CE; teacher logits/KL/key/rotation are never loaded in this stage",
        "precision": "FP32 base and LoRA master weights; BF16 autocast", "resolved_revision": resolved_revision}
    atomic_json(sft_dir / "metrics.json", result)
    atomic_json(completion, result)
    _commit_stage_identity(sft_dir, identity)
    del model, tokenizer, optimizer
    gc.collect(); torch.cuda.empty_cache()
    return result


def _run_student_generation(root: Path, out: Path, arm: str, prompts: list[dict], sft_identity: dict,
                            sft_result: dict, batch_size: int = 8,
                            stage_name: str = "student_eval") -> tuple[list[dict], dict]:
    import random
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from klrd_rs.e2.cohort import generation_seed

    profile = _student_profile(root)
    model_id, revision = profile["model_id"], sft_result["resolved_revision"]
    student_dir = out / stage_name / arm
    student_dir.mkdir(parents=True, exist_ok=True)
    prompts_sha = (sha256_file(out / "cohorts" / "evaluation.jsonl") if stage_name == "student_eval"
                   else stable_digest([{"prompt_id": row["prompt_id"], "prompt": row["prompt"]} for row in prompts]))
    identity = {"arm": arm, "adapter_sha256": sft_result["adapter_sha256"],
        "eval_ids_sha256": stable_digest([row["prompt_id"] for row in prompts]),
        "eval_prompts_sha256": prompts_sha,
        "model": model_id, "revision": revision,
        "klrd_rs_source_commit": _git_head(root),
        "sampling": {"temperature": .8, "top_p": 1., "top_k": 0, "max_new_tokens": 512,
                     "seed_base": 2026120305, "phase": 0, "seed_protocol": "student-eval-common"}}
    _stage_identity(student_dir, identity)
    marker_digests = _stage_marker_digests(student_dir, identity)
    current_marker_digest = stable_digest(identity)
    records = {}
    cached_batches = 0
    generation_started = time.monotonic()
    for start in range(0, len(prompts), batch_size):
        number = start // batch_size
        total_batches = (len(prompts) + batch_size - 1) // batch_size
        path, marker = student_dir / f"batch_{number:05d}.jsonl", student_dir / f"batch_{number:05d}.complete.json"
        batch = prompts[start:start + batch_size]
        ids = [str(row["prompt_id"]) for row in batch]
        _log_progress("Student free generation", number, total_batches, "batch started",
                      started_at=generation_started, completed_before=cached_batches)
        batch_rows = _reusable_jsonl_batch(path, marker, ids, marker_digests,
                                           current_marker_digest,
                                           expected_prompts=[row["prompt"] for row in batch])
        if batch_rows is not None:
            records.update({str(row["prompt_id"]): row for row in batch_rows})
            cached_batches += 1
            _log_progress("Student free generation", number + 1, total_batches, "valid batch reused",
                          started_at=generation_started, completed_before=cached_batches)
            continue
        if "model" not in locals():
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision,
                                                       trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                torch_dtype=torch.float32, attn_implementation="sdpa",
                trust_remote_code=False).to("cuda").eval()
            if model.config.model_type != "llama": raise ValueError("STUDENT_ARCHITECTURE_MISMATCH: expected Llama")
            model = PeftModel.from_pretrained(model, str(_adapter_directory(out / "sft" / arm, sft_result)), is_trainable=False)
            model = model.merge_and_unload().eval()
            model.requires_grad_(False)
            if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
        batch_result = []
        for row in batch:
            encoded = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                tokenize=True, add_generation_prompt=True, return_tensors="pt")
            from collections.abc import Mapping
            if isinstance(encoded, Mapping): encoded = encoded["input_ids"]
            encoded = encoded.to("cuda")
            eos_ids = model.generation_config.eos_token_id
            eos_ids = [int(eos_ids)] if isinstance(eos_ids, int) else [int(value) for value in (eos_ids or [])]
            if not eos_ids and tokenizer.eos_token_id is not None:
                eos_ids = [int(tokenizer.eos_token_id)]
            request_seed = generation_seed(2026120305, 0, str(row["prompt_id"]), "student-eval-common")
            random.seed(request_seed); torch.manual_seed(request_seed); torch.cuda.manual_seed_all(request_seed)
            with torch.inference_mode():
                output = model.generate(input_ids=encoded, attention_mask=torch.ones_like(encoded),
                    do_sample=True, temperature=.8, top_p=1., top_k=0, max_new_tokens=512,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids or tokenizer.eos_token_id,
                    use_cache=True)
            token_ids = output[0, encoded.shape[1]:].tolist()
            response = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            visible = [token for token in token_ids if token not in tokenizer.all_special_ids]
            recovered = list(tokenizer.encode(response, add_special_tokens=False))
            batch_result.append({"prompt_id": str(row["prompt_id"]), "prompt": row["prompt"],
                "response": response, "seed": request_seed, "raw_student_token_ids": token_ids,
                "visible_token_count": len(visible), "roundtrip_equal": visible == recovered,
                "eos_terminated": bool(token_ids and token_ids[-1] in eos_ids),
                "truncated": len(token_ids) == 512 and not (token_ids and token_ids[-1] in eos_ids),
                "model_identity": {"model": model_id, "revision": revision},
                "sampling": identity["sampling"], "watermark_or_key_loaded": False})
        atomic_jsonl(path, batch_result)
        atomic_json(marker, {"sha256": sha256_file(path), "prompt_ids": ids, "identity": stable_digest(identity)})
        records.update({str(row["prompt_id"]): row for row in batch_result})
        _log_progress("Student free generation", number + 1, total_batches, "batch complete",
                      started_at=generation_started, completed_before=cached_batches)
    if "model" in locals():
        del model, tokenizer
        gc.collect(); torch.cuda.empty_cache()
    ordered = [records[str(row["prompt_id"])] for row in prompts]
    response_path = student_dir / "responses.jsonl"
    atomic_jsonl(response_path, ordered)
    receipt = {"status": "STUDENT_GENERATION_COMPLETE", "identity": identity,
               "count": len(ordered), "responses_sha256": sha256_file(response_path)}
    atomic_json(student_dir / "complete.json", receipt)
    _commit_stage_identity(student_dir, identity)
    return ordered, receipt


def run_evaluate(repo_root: str | Path, output: str | Path, arm: str) -> dict[str, Any]:
    import numpy as np
    import torch
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    if arm not in ("clean", "klrd", "sar", "random_gate"):
        raise ValueError("UNKNOWN_ARM: expected clean, klrd, sar, or random_gate")
    if not torch.cuda.is_available(): raise RuntimeError("GPU_UNAVAILABLE: student generation and Qwen verification require the server GPU")
    _ensure_klrd_import(root)
    from klrd_rs.e2.config import E2Config
    from klrd_rs.e2.sampler import E2ModelAdapter
    from klrd_rs.e2.verifier import SphericalBlackBoxVerifier
    from klrd_rs.e2.analysis import wrong_indices

    sft_dir = out / "sft" / arm
    sft_result = json.loads((sft_dir / "complete.json").read_text(encoding="utf-8")) if (sft_dir / "complete.json").is_file() else None
    if not sft_result: raise ValueError(f"SFT_REQUIRED: missing completion for arm={arm}")
    if sft_result.get("status") != "SFT_COMPLETE" or sft_result.get("arm") != arm:
        raise ValueError("SFT_COMPLETION_IDENTITY_MISMATCH")
    if not _adapter_manifest_matches(_adapter_directory(sft_dir, sft_result), sft_result):
        raise ValueError("SFT_ADAPTER_CHECKSUM_MISMATCH")
    revision_lock_path = out / "provenance" / "student_model.json"
    if not revision_lock_path.is_file() or json.loads(revision_lock_path.read_text(encoding="utf-8")) != {
            "model": sft_result.get("identity", {}).get("base_model"),
            "revision": sft_result.get("resolved_revision")}:
        raise ValueError("STUDENT_REVISION_LOCK_MISMATCH: evaluation model revision is not run-pinned")
    source_commit = _git_head(root)
    if source_commit is None or sft_result.get("identity", {}).get("klrd_rs_source_commit") != source_commit:
        raise ValueError("KLRD_RS_SOURCE_COMMIT_MISMATCH")
    _, _, prompts = load_verified_cohorts(out)
    student_rows, student_receipt = _run_student_generation(root, out, arm, prompts,
        sft_result["identity"], sft_result)
    frozen = load_frozen_source(root)
    _log_progress("Spherical verification", detail="loading pinned Qwen verifier")
    teacher_adapter = E2ModelAdapter(E2Config())
    readout = teacher_adapter.readout(frozen["P"], frozen["Q"])
    verifier_hash = _verify_teacher_readout(root, teacher_adapter, readout)
    verifier = SphericalBlackBoxVerifier(teacher_adapter.model, teacher_adapter.tokenizer,
        readout, frozen["L"], chunk_size=64)
    score_dir = out / "scores" / arm
    score_dir.mkdir(parents=True, exist_ok=True)
    score_identity = {"student_responses_sha256": student_receipt["responses_sha256"],
        "teacher_readout_hash": verifier_hash, "frozen_receipt_sha256": frozen["receipt_sha256"],
        "klrd_rs_source_commit": _git_head(root),
        "verifier": "KLRD SphericalBlackBoxVerifier; text-only Qwen retokenization",
        "verifier_protocol": "klrd_sphere_p_text_v1"}
    _stage_identity(score_dir, score_identity)
    marker_digests = _stage_marker_digests(score_dir, score_identity)
    current_marker_digest = stable_digest(score_identity)
    vectors, token_counts = [], []
    total_score_batches = (len(student_rows) + 7) // 8
    cached_score_batches = 0
    scoring_started = time.monotonic()
    for start in range(0, len(student_rows), 8):
        number = start // 8
        _log_progress("Spherical verification", number, total_score_batches, "score batch started",
                      started_at=scoring_started, completed_before=cached_score_batches)
        path, marker = score_dir / f"batch_{number:05d}.npz", score_dir / f"batch_{number:05d}.complete.json"
        rows = student_rows[start:start + 8]
        ids = [row["prompt_id"] for row in rows]
        reused = False
        if path.is_file() and marker.is_file():
            try:
                check = json.loads(marker.read_text(encoding="utf-8"))
                if (check.get("sha256") == sha256_file(path) and check.get("prompt_ids") == ids
                        and check.get("identity") in marker_digests):
                    with np.load(path, allow_pickle=False) as cache:
                        values, counts = cache["vectors"], cache["eligible_tokens"]
                        cached_ids = cache["prompt_ids"].astype(str).tolist()
                    reused = (cached_ids == ids and values.shape == (len(rows), 32)
                              and counts.shape == (len(rows),) and np.isfinite(values).all())
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                reused = False
        if not reused:
            values, counts = verifier.score_text_batch(rows)
            _write_npz(path, vectors=values, eligible_tokens=counts, prompt_ids=np.asarray(ids, dtype=str))
            atomic_json(marker, {"sha256": sha256_file(path), "prompt_ids": ids,
                                 "identity": stable_digest(score_identity)})
        elif check.get("identity") != current_marker_digest:
            atomic_json(marker, dict(check, identity=current_marker_digest))
        vectors.extend(values); token_counts.extend(counts)
        if reused: cached_score_batches += 1
        _log_progress("Spherical verification", number + 1, total_score_batches,
                      "valid score batch reused" if reused else "score batch complete",
                      started_at=scoring_started, completed_before=cached_score_batches)
    vectors = np.asarray(vectors, dtype=np.float64)
    token_counts = np.asarray(token_counts, dtype=np.int64)
    if vectors.shape != (len(student_rows), 32) or len(token_counts) != len(student_rows) or not np.isfinite(vectors).all():
        raise ValueError("INVALID_STUDENT_SCORE_CACHE")
    wrong = wrong_indices(0)
    table = aggregate_sar_scores(student_rows, vectors, frozen["bank"], key_indices=[0] + list(wrong),
                                 token_counts=token_counts, repo_root=root)
    result = {"status": "EVALUATION_COMPLETE", "arm": arm, "student_generation": student_receipt,
        "student_responses": len(student_rows), "student_response_tokens": int(token_counts.sum()),
        "scoring_identity": score_identity, "scores": table,
        "scope": "descriptive fixed-key results for this checkpoint; not a population TPR or universal fixed-key FPR"}
    from klrd_rs.e2.utility import text_quality
    quality = [text_quality({"response": row["response"], "native_visible_tokens": row["visible_token_count"],
        "eos_terminated": row["eos_terminated"], "max_length_truncated": row["truncated"],
        "roundtrip_equal": row["roundtrip_equal"]}) for row in student_rows]
    result["student_utility"] = {"mean_words": float(np.mean([len(row["response"].split()) for row in student_rows])),
        "median_words": float(np.median([len(row["response"].split()) for row in student_rows])),
        "mean_visible_tokens": float(np.mean([row["visible_token_count"] for row in student_rows])),
        "empty_count": sum(value["empty"] for value in quality),
        "very_short_under5_tokens_count": sum(value["very_short"] for value in quality),
        "severe_repetition_count": sum(value["loop"] for value in quality),
        "mean_repeated4_fraction": float(np.mean([value["repeated4"] for value in quality])),
        "eos_count": sum(row["eos_terminated"] for row in student_rows),
        "max512_truncated_count": sum(row["truncated"] for row in student_rows),
        "roundtrip_mismatch_count": sum(not row["roundtrip_equal"] for row in student_rows)}
    atomic_json(score_dir / "group_scores.json", table["groups"])
    atomic_json(score_dir / "summary.json", result)
    receipt = {"status": "EVALUATION_COMPLETE", "identity": score_identity,
        "summary_sha256": sha256_file(score_dir / "summary.json"),
        "vectors_sha256": stable_digest(vectors.tolist()), "token_count": int(token_counts.sum())}
    atomic_json(score_dir / "complete.json", receipt)
    _commit_stage_identity(score_dir, score_identity)
    del verifier, teacher_adapter, readout
    gc.collect(); torch.cuda.empty_cache()
    return result


def run_report(output: str | Path, repo_root: str | Path | None = None) -> dict[str, Any]:
    import numpy as np
    _ensure_klrd_import(repo_root)
    from klrd_rs.e2.utility import text_quality
    out = Path(output).resolve()
    arm = "sar"
    def read_object(path: Path) -> dict | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
        except (OSError, ValueError, TypeError):
            return None

    calibration_path = out / "calibration" / "calibration.json"
    calibration = {"status": "MISSING_STAGE"}
    if calibration_path.is_file() and not (out / "calibration" / "identity.pending.json").is_file():
        try: calibration = _load_verified_calibration(out)
        except (OSError, ValueError, TypeError, KeyError): calibration = {"status": "INVALID_STAGE"}

    cohort_manifest = read_object(out / "cohorts" / "manifest.json") or {}
    train_validation_sha = (stable_digest({"train": cohort_manifest.get("train_rows_sha256"),
        "validation": cohort_manifest.get("validation_rows_sha256")})
        if cohort_manifest.get("train_rows_sha256") and cohort_manifest.get("validation_rows_sha256") else None)
    generation_dir = out / "generation" / arm
    generation_path = generation_dir / "responses.jsonl"
    generation_receipt = read_object(generation_dir / "complete.json")
    generation_identity = read_object(generation_dir / "identity.json")
    teacher_rows = []
    teacher_complete = False
    if (generation_path.is_file() and generation_receipt and generation_identity
            and not (generation_dir / "identity.pending.json").is_file()
            and calibration.get("status") == "FROZEN"):
        try:
            teacher_rows = read_jsonl(generation_path)
            teacher_complete = (generation_receipt.get("status") == "GENERATION_COMPLETE"
                and generation_receipt.get("arm") == arm and len(teacher_rows) == 2200
                and generation_receipt.get("responses") == 2200
                and generation_receipt.get("responses_sha256") == sha256_file(generation_path)
                and _resume_identity(generation_receipt.get("identity")) == _resume_identity(generation_identity)
                and generation_identity.get("calibration_sha256") == sha256_file(calibration_path)
                and generation_identity.get("frozen_receipt_sha256") == calibration.get("source", {}).get("receipt_sha256")
                and generation_identity.get("train_validation_sha256") == train_validation_sha)
        except (OSError, ValueError, TypeError):
            teacher_complete = False
    if teacher_complete:
        kls = [sample["KL_q_p0"] for row in teacher_rows for sample in row.get("KL_samples", [])]
        weights = [sample["w"] for row in teacher_rows for sample in row.get("w_samples", [])]
        nll = [value for row in teacher_rows for value in row.get("clean_teacher_NLL_token_samples", [])]
        entropy = [sample["clean_entropy"] for row in teacher_rows for sample in row.get("clean_entropy_samples", [])]
        teacher_utility = {"status": "COMPLETE", "responses": len(teacher_rows),
            "responses_path": str(generation_path),
            "mean_visible_tokens": float(np.mean([row.get("visible_token_count", 0) for row in teacher_rows])),
            "median_visible_tokens": float(np.median([row.get("visible_token_count", 0) for row in teacher_rows])),
            "eos_count": sum(bool(row.get("eos_terminated")) for row in teacher_rows),
            "truncated_count": sum(bool(row.get("truncated")) for row in teacher_rows),
            "roundtrip_mismatch_count": sum(not bool(row.get("roundtrip_equal")) for row in teacher_rows),
            "empty_response_count": sum(not row.get("response", "").strip() for row in teacher_rows),
            "very_short_under5_tokens_count": sum(int(row.get("visible_token_count", 0)) < 5 for row in teacher_rows),
            "severe_repetition_count": sum(text_quality({"response": row.get("response", ""),
                "native_visible_tokens": row.get("visible_token_count", 0),
                "eos_terminated": row.get("eos_terminated", False),
                "max_length_truncated": row.get("truncated", False),
                "roundtrip_equal": row.get("roundtrip_equal", False)})["loop"] for row in teacher_rows),
            "visited_prefix_KL_q_p0_mean": float(np.mean(kls)) if kls else None,
            "visited_prefix_KL_q_p0_p99": float(np.quantile(kls, .99)) if kls else None,
            "visited_prefix_KL_samples": len(kls),
            "clean_teacher_NLL_per_generated_token": float(np.mean(nll)) if nll else None,
            "mean_clean_entropy_on_logged_steps": float(np.mean(entropy)) if entropy else None,
            "mean_gate_weight_on_logged_steps": float(np.mean(weights)) if weights else None}
    else:
        teacher_utility = {"status": "MISSING_STAGE"}

    sft_dir = out / "sft" / arm
    sft_result = read_object(sft_dir / "complete.json")
    sft_metrics = sft_result
    sft_complete = (sft_result is not None
        and not (sft_dir / "identity.pending.json").is_file()
        and sft_result.get("status") == "SFT_COMPLETE"
        and sft_result.get("train_examples") == 2000 and sft_result.get("validation_examples") == 200
        and _adapter_manifest_matches(_adapter_directory(sft_dir, sft_result), sft_result)
            and generation_receipt is not None
        and sft_result.get("identity", {}).get("teacher_responses_sha256") == generation_receipt.get("responses_sha256"))
    if sft_complete:
        metrics_path = sft_dir / "metrics.json"
        if read_object(metrics_path) != sft_result: atomic_json(metrics_path, sft_result)
        student_utility = {"status": "COMPLETE", "train_examples": 2000, "validation_examples": 200,
            "mean_validation_CE": sft_result["mean_validation_CE"],
            "mean_train_CE": sft_result["mean_train_CE"], "student_revision": sft_result["resolved_revision"],
            "adapter_path": str(_adapter_directory(sft_dir, sft_result))}
    else:
        student_utility = {"status": "MISSING_STAGE"}

    student_dir = out / "student_eval" / arm
    student_path = student_dir / "responses.jsonl"
    student_receipt = read_object(student_dir / "complete.json")
    student_identity = read_object(student_dir / "identity.json")
    student_rows = []
    student_complete = False
    eval_prompts_path = out / "cohorts" / "evaluation.jsonl"
    if (sft_complete and student_path.is_file() and student_receipt and student_identity
            and not (student_dir / "identity.pending.json").is_file()):
        try:
            student_rows = read_jsonl(student_path)
            student_complete = (student_receipt.get("status") == "STUDENT_GENERATION_COMPLETE"
                and student_receipt.get("count") == 1000 and len(student_rows) == 1000
                and student_receipt.get("responses_sha256") == sha256_file(student_path)
                and _resume_identity(student_receipt.get("identity")) == _resume_identity(student_identity)
                and student_identity.get("adapter_sha256") == sft_result.get("adapter_sha256")
                and student_identity.get("model") == sft_result.get("identity", {}).get("base_model")
                and student_identity.get("revision") == sft_result.get("resolved_revision")
                and student_identity.get("eval_prompts_sha256") == sha256_file(eval_prompts_path))
        except (OSError, ValueError, TypeError):
            student_complete = False
    if student_complete:
        student_generation_utility = {"status": "COMPLETE", "responses": len(student_rows),
            "responses_path": str(student_path)}
    else:
        student_generation_utility = {"status": "MISSING_STAGE"}

    evaluation_path = out / "scores" / arm / "summary.json"
    evaluation_receipt = read_object(out / "scores" / arm / "complete.json")
    evaluation = read_object(evaluation_path)
    group_scores, fingerprint, evaluation_utility = [], {"status": "MISSING_STAGE"}, {"status": "MISSING_STAGE"}
    if (student_complete and evaluation and evaluation_receipt
            and not (out / "scores" / arm / "identity.pending.json").is_file()):
        eval_student_receipt = evaluation.get("student_generation", {})
        score_identity = evaluation.get("scoring_identity", {})
        score_complete = (evaluation_receipt.get("status") == "EVALUATION_COMPLETE"
            and evaluation_receipt.get("summary_sha256") == sha256_file(evaluation_path)
            and _resume_identity(evaluation_receipt.get("identity")) == _resume_identity(score_identity)
            and evaluation_receipt.get("identity", {}).get("student_responses_sha256") == student_receipt.get("responses_sha256")
            and eval_student_receipt.get("responses_sha256") == student_receipt.get("responses_sha256")
            and _resume_identity(eval_student_receipt.get("identity")) == _resume_identity(student_receipt.get("identity")))
        score_complete = score_complete and score_identity.get("frozen_receipt_sha256") == calibration.get("source", {}).get("receipt_sha256")
        if score_complete:
            fingerprint = evaluation.get("scores", {}).get("summary", [])
            group_scores = evaluation.get("scores", {}).get("groups", [])
            evaluation_utility = evaluation.get("student_utility", {"status": "MISSING"})
    item = {"arm": arm, "teacher_utility": teacher_utility, "student_utility": student_utility,
        "student_generation_utility": student_generation_utility, "student_responses": len(student_rows) if student_complete else 0,
        "student_fingerprint": fingerprint, "student_group_scores": group_scores,
        "student_evaluation_utility": evaluation_utility}

    fingerprint_rows = item["student_fingerprint"]
    expected_summary = {(q, alpha, role) for q in (20, 50, 100, 1000)
                        for alpha in (.01, .0001) for role in ("correct", "wrong")}
    fingerprint_ready = (isinstance(fingerprint_rows, list)
        and {(row.get("Q"), row.get("alpha"), row.get("key_role")) for row in fingerprint_rows} == expected_summary)
    student_generation_ready = (item.get("student_responses") == 1000
                                and item["student_generation_utility"].get("status") != "MISSING_STAGE")
    stages = {"sar_calibration": "COMPLETE" if calibration.get("status") == "FROZEN" else "MISSING_STAGE",
        "teacher_sar_generation": "COMPLETE" if item["teacher_utility"].get("status") == "COMPLETE" else "MISSING_STAGE",
        "student_sft": "COMPLETE" if item["student_utility"].get("status") == "COMPLETE" else "MISSING_STAGE",
        "student_free_generation": "COMPLETE" if student_generation_ready else "MISSING_STAGE",
        "spherical_verification": "COMPLETE" if fingerprint_ready else "MISSING_STAGE"}
    report_complete = all(value == "COMPLETE" for value in stages.values())
    result = {"schema": "radioactive_sar.report.v1", "status": "REPORT_COMPILED" if report_complete else "REPORT_INCOMPLETE",
        "interpretation": "Descriptive fixed-checkpoint results; alpha is the key-randomization null level, not a universal fixed-key FPR or population TPR.",
        "calibration": calibration, "stages": stages, "arms": {arm: item}}
    report_dir = out / "report"
    atomic_json(report_dir / "summary.json", result)
    calibration_metrics = "missing"
    if calibration.get("status") == "FROZEN":
        kl = calibration.get("sar_KL", {})
        calibration_metrics = (f"lambda={calibration.get('lambda_sar')}; mean KL={kl.get('mean_KL_q_p0')}; "
                               f"p99 KL={kl.get('p99_KL_q_p0')}")
    lines = ["# SAR V1 demo report", "", f"Overall status: **{result['status']}**", "",
        "## Stage status", "", "| Stage | Status |", "|---|---|"]
    lines.extend(f"| {name} | {status} |" for name, status in stages.items())
    lines += ["", "## SAR calibration", "", calibration_metrics, "",
        "## Teacher generation and student training", "",
        f"Teacher utility: `{json.dumps(item['teacher_utility'], ensure_ascii=False)}`", "",
        f"Student SFT: `{json.dumps(item['student_utility'], ensure_ascii=False)}`", "",
        f"Student free-generation utility: `{json.dumps(item['student_generation_utility'], ensure_ascii=False)}`", "",
        "## Student spherical verification", "",
        "Results are descriptive for this fixed key/checkpoint. Each Q uses disjoint groups; Q=1,000 is one pilot group, not a general TPR estimate.", "",
        "| Q | Group | Key | p-value | -log10(p) | cosine | p≤0.01 | p≤0.0001 |", "|---:|---|---|---:|---:|---:|:---:|:---:|"]
    group_scores = item["student_group_scores"]
    if group_scores:
        for row in group_scores:
            if row.get("key_role") != "correct": continue
            lines.append(f"| {row['Q']} | {row['group_id']} | {row['key_role']} | {row['p_value']:.6g} | "
                f"{row['minus_log10_p']:.4f} | {row['cosine']:.6g} | "
                f"{'yes' if row['p_value'] <= .01 else 'no'} | {'yes' if row['p_value'] <= .0001 else 'no'} |")
    else:
        lines.append("| — | — | — | — | — | — | — | — |")
    lines += ["", "### Detection fractions by Q", "",
        "| Q | Correct key groups | Correct @.01 | Correct @.0001 | Wrong-key controls @.01 | Wrong-key controls @.0001 |", "|---:|---:|---:|---:|---:|---:|"]
    def fraction(count: int, total: int) -> str:
        return f"{count}/{total} ({count / total:.3f})" if total else "pending"
    if group_scores:
        for q in (20, 50, 100, 1000):
            rows = [row for row in group_scores if row.get("Q") == q]
            correct = [row for row in rows if row.get("key_role") == "correct"]
            wrong = [row for row in rows if row.get("key_role") == "wrong"]
            total_keys = len({row.get("key_index") for row in wrong})
            denominator = len(correct)
            c01 = sum(row["p_value"] <= .01 for row in correct)
            c0001 = sum(row["p_value"] <= .0001 for row in correct)
            wden = len(wrong)
            w01 = sum(row["p_value"] <= .01 for row in wrong)
            w0001 = sum(row["p_value"] <= .0001 for row in wrong)
            lines.append(f"| {q} | {denominator} | {fraction(c01, denominator)} | "
                f"{fraction(c0001, denominator)} | "
                f"{fraction(w01, wden)} ({total_keys} wrong keys) | "
                f"{fraction(w0001, wden)} ({total_keys} wrong keys) |")
    else:
        for q in (20, 50, 100, 1000): lines.append(f"| {q} | 0 | pending | pending | pending | pending |")
    lines += ["", "The p-value is KLRD's existing spherical `sphere_p` over Qwen-retokenized student text. No threshold was fitted on teacher text.", ""]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def run_generation(repo_root: str | Path, output: str | Path, arm: str,
                   train_prompts_path: str | Path, eval_prompts_path: str | Path | None = None) -> dict[str, Any]:
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    frozen = load_frozen_source(root)
    import numpy as np
    import torch
    from klrd_rs.e2.config import E2Config
    from klrd_rs.e2.cohort import generation_seed, kl_selected
    from klrd_rs.e2.sampler import E2ModelAdapter, ExactRotationTeacherSampler
    from sar_core import contextual_log_probs, directional_statistics

    if arm not in ("clean", "klrd", "sar", "random_gate"):
        raise ValueError("UNKNOWN_ARM: expected clean, klrd, sar, or random_gate")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU_UNAVAILABLE: teacher generation requires the frozen Qwen FP32 KV-cache sampler")
    calibration_path = out / "calibration" / "calibration.json"
    distribution_path = out / "calibration" / "private_distribution.npz"
    calibration = None
    random_weights = np.empty(0, dtype=np.float64)
    if requires_sar_calibration(arm):
        if not calibration_path.is_file() or not distribution_path.is_file():
            raise ValueError("CALIBRATION_REQUIRED: run --mode calibrate before SAR/random_gate generation")
        calibration = _load_verified_calibration(out)
        if arm == "random_gate":
            with np.load(distribution_path, allow_pickle=False) as saved:
                random_weights = saved["w_random_gate"].astype(np.float64).reshape(-1)
    cohorts = prepare_cohorts(root, out, train_prompts_path, eval_prompts_path)
    rows = cohorts["train"] + cohorts["validation"]
    config = E2Config()
    batch_size = _teacher_generation_batch_size(config)
    source_commit = inspect_source(root)["source_commit"]
    if source_commit is None: raise ValueError("KLRD_RS_SOURCE_COMMIT_UNRESOLVED: run inspect on a valid Git checkout")
    cohort_manifest = json.loads((out / "cohorts" / "manifest.json").read_text(encoding="utf-8"))
    identity = {"arm": arm, "source_commit": source_commit, "frozen_receipt_sha256": frozen["receipt_sha256"],
                "calibration_sha256": sha256_file(calibration_path) if requires_sar_calibration(arm) else None,
                "train_validation_sha256": stable_digest({"train": cohort_manifest["train_rows_sha256"],
                    "validation": cohort_manifest["validation_rows_sha256"]}),
                "sar_method": "contextual_rotation_gate_v1" if arm == "sar" else arm,
                "sampling": {"tau": config.tau, "top_p": 1.0, "top_k": 0,
                             "max_new_tokens": 512, "kl_stride": config.kl_stride,
                             "batch_size": batch_size,
                             "generation_seed": config.generation_seed, "phase": 0,
                             "seed_protocol": "sar-v1-common"}}
    generation_dir = out / "generation" / arm
    generation_dir.mkdir(parents=True, exist_ok=True)
    _stage_identity(generation_dir, identity)
    marker_digests = _stage_marker_digests(generation_dir, identity)
    current_marker_digest = stable_digest(identity)
    records_by_id = {}
    total_batches = (len(rows) + batch_size - 1) // batch_size
    cached_batches = 0
    generation_started = time.monotonic()
    for start in range(0, len(rows), batch_size):
        batch_index = start // batch_size
        _log_progress("Teacher SAR generation", batch_index, total_batches, "batch started",
                      started_at=generation_started, completed_before=cached_batches)
        batch_path = generation_dir / f"batch_{batch_index:05d}.jsonl"
        marker_path = batch_path.with_suffix(".complete.json")
        expected_rows = rows[start:start + batch_size]
        expected_ids = [str(row["prompt_id"]) for row in expected_rows]
        saved_rows = _reusable_jsonl_batch(batch_path, marker_path, expected_ids, marker_digests,
                                           current_marker_digest, arm,
                                           [row["prompt"] for row in expected_rows])
        if saved_rows is not None:
            for row in saved_rows: records_by_id[str(row["prompt_id"])] = row
            cached_batches += 1
            _log_progress("Teacher SAR generation", batch_index + 1, total_batches, "valid batch reused",
                          started_at=generation_started, completed_before=cached_batches)
            continue

        # Load E2's clean FP32 model only after all cohort and receipt checks passed.
        if "sampler" not in locals():
            adapter = E2ModelAdapter(config)
            engine = adapter.readout(frozen["P"], frozen["Q"])
            _verify_teacher_readout(root, adapter, engine)
            owner_key = frozen["bank"][0]
            direction = torch.as_tensor(frozen["L"] @ owner_key, device=engine.weight.device,
                                        dtype=engine.weight.dtype)
            if adapter.tokenizer.chat_template != frozen["chat_template"]:
                raise ValueError("Frozen E1 chat template differs from loaded Qwen tokenizer")
            class SarSampler(ExactRotationTeacherSampler):
                @torch.inference_mode()
                def generate_arm(self, requests, selected_arm, max_new_tokens=512):
                    device = self.readout.weight.device
                    rngs = [torch.Generator(device=device).manual_seed(int(r["seed"])) for r in requests]
                    session = self.session([r["prompt_ids"] for r in requests])
                    active = torch.ones(len(requests), device=device, dtype=torch.bool)
                    generated = [[] for _ in requests]
                    kl_events, a_events, b_events, r_events, w_events, entropy_events, clean_nll = (
                        [[] for _ in requests], [[] for _ in requests], [[] for _ in requests],
                        [[] for _ in requests], [[] for _ in requests], [[] for _ in requests],
                        [[] for _ in requests])
                    if selected_arm == "klrd": fixed = self.strength * direction
                    elif selected_arm == "clean": fixed = torch.zeros_like(direction)
                    else: fixed = None
                    for step in range(max_new_tokens):
                        residual = session.residual
                        clean_logp = self.readout.log_probs(residual).float()
                        weights = torch.ones(len(requests), device=device, dtype=residual.dtype)
                        stats = None
                        if selected_arm in ("sar", "random_gate"):
                            stats = directional_statistics(self.readout, residual, direction)
                            if selected_arm == "sar":
                                weights = torch.as_tensor(
                                    __import__("sar_core").context_strength(stats["a"], stats["b"],
                                        calibration["r_ref"], calibration["a_floor"]), device=device, dtype=residual.dtype)
                            else:
                                import hashlib
                                picked = []
                                for request in requests:
                                    seed = int(hashlib.sha256(f"{request['prompt_id']}|{step}|2026120301".encode()).hexdigest()[:16], 16)
                                    picked.append(float(random_weights[seed % len(random_weights)]))
                                weights = torch.tensor(picked, device=device, dtype=residual.dtype)
                        if selected_arm in ("clean", "klrd"):
                            angles = fixed.unsqueeze(0).expand(len(requests), -1)
                            logq = self.readout.log_probs(residual, angles).float()
                        else:
                            lam = calibration["lambda_sar"] if selected_arm == "sar" else calibration["lambda_random_gate"]
                            logq = contextual_log_probs(self.readout, residual, direction, weights, lam).float()
                        probs = logq.exp()
                        if not torch.isfinite(logq).all() or float((probs.sum(-1) - 1).abs().max()) > 2e-6:
                            raise RuntimeError("Invalid or nonnormalized exact teacher probabilities")
                        for i, request in enumerate(requests):
                            if not bool(active[i]): continue
                            if kl_selected(self.generation_seed, request["prompt_id"], step, self.kl_stride):
                                kl = (probs[i] * (logq[i] - clean_logp[i])).sum()
                                kl_events[i].append({"position": step, "KL_q_p0": max(0.0, float(kl))})
                                entropy = -(clean_logp[i].exp() * clean_logp[i]).sum()
                                entropy_events[i].append({"position": step, "clean_entropy": float(entropy)})
                                if stats is not None:
                                    a_events[i].append({"position": step, "a": float(stats["a"][i])})
                                    b_events[i].append({"position": step, "directional_student_CE_surrogate_b": float(stats["b"][i])})
                                    ratio = float(stats["r"][i])
                                    r_events[i].append({"position": step, "r": ratio if np.isfinite(ratio) else None,
                                        "valid": bool(torch.isfinite(stats["a"][i]) & torch.isfinite(stats["b"][i])
                                            & (stats["a"][i] > calibration["a_floor"]) & (stats["b"][i] >= 0))})
                                    w_events[i].append({"position": step, "w": float(weights[i])})
                            token = int(torch.multinomial(probs[i], 1, generator=rngs[i]).item())
                            clean_nll[i].append(float(-clean_logp[i, token]))
                            generated[i].append(token)
                            if token in self.eos: active[i] = False
                        if not bool(active.any()) or step + 1 == max_new_tokens: break
                        pad = self.tokenizer.pad_token_id
                        if pad is None: pad = self.tokenizer.eos_token_id
                        chosen = torch.full((len(requests),), pad, dtype=torch.long, device=device)
                        for i in range(len(requests)):
                            if generated[i]: chosen[i] = generated[i][-1]
                        session.advance(chosen, active)
                    special = set(self.tokenizer.all_special_ids)
                    result = []
                    for i, request in enumerate(requests):
                        visible = [token for token in generated[i] if token not in special]
                        text = self.tokenizer.decode(generated[i], skip_special_tokens=True,
                                                     clean_up_tokenization_spaces=False)
                        recovered = list(self.tokenizer.encode(text, add_special_tokens=False))
                        result.append({"prompt_id": request["prompt_id"], "seed": int(request["seed"]),
                            "arm": selected_arm, "response": text, "raw_token_ids": generated[i],
                            "visible_token_count": len(visible), "eos_terminated": bool(generated[i] and generated[i][-1] in self.eos),
                            "truncated": len(generated[i]) == max_new_tokens and generated[i][-1] not in self.eos,
                            "roundtrip_equal": visible == recovered, "KL_samples": kl_events[i],
                            "a_samples": a_events[i], "b_samples": b_events[i], "r_samples": r_events[i],
                            "w_samples": w_events[i], "clean_entropy_samples": entropy_events[i],
                            "clean_teacher_NLL_token_samples": clean_nll[i],
                            "model_identity": {"teacher": config.model, "revision": config.revision},
                            "frozen_E1_receipt": frozen["receipt_sha256"],
                            "sar_calibration_receipt": sha256_file(calibration_path) if calibration_path.is_file() else None})
                    return result

            sampler = SarSampler(adapter.model, adapter.tokenizer, engine, frozen["L"],
                                 frozen["strength"], config.kl_stride, config.generation_seed)
        requests = []
        for row in expected_rows:
            requests.append({"prompt_id": str(row["prompt_id"]), "prompt_ids":
                __import__("klrd_rs.data", fromlist=["prompt_ids"]).prompt_ids(adapter.tokenizer, row["prompt"]),
                "seed": generation_seed(config.generation_seed, 0, str(row["prompt_id"]), "sar-v1-common")})
        batch_records = sampler.generate_arm(requests, arm, max_new_tokens=config.max_new_tokens)
        for row, record in zip(expected_rows, batch_records):
            record["prompt"] = row["prompt"]
            records_by_id[str(record["prompt_id"])] = record
        atomic_jsonl(batch_path, batch_records)
        atomic_json(marker_path, {"sha256": sha256_file(batch_path), "prompt_ids": expected_ids,
                                  "identity": stable_digest(identity)})
        _log_progress("Teacher SAR generation", batch_index + 1, total_batches,
                      f"batch complete; {min(start + len(expected_rows), len(rows))}/{len(rows)} responses",
                      started_at=generation_started, completed_before=cached_batches)
    if "adapter" in locals():
        del sampler, engine, adapter
        gc.collect(); torch.cuda.empty_cache()
    ordered = [records_by_id[str(row["prompt_id"])] for row in rows]
    response_path = generation_dir / "responses.jsonl"
    atomic_jsonl(response_path, ordered)
    receipt = {"status": "GENERATION_COMPLETE", "arm": arm, "responses": len(ordered),
               "identity": identity, "responses_sha256": sha256_file(response_path),
               "prompt_ids_sha256": stable_digest([row["prompt_id"] for row in ordered])}
    atomic_json(generation_dir / "complete.json", receipt)
    _commit_stage_identity(generation_dir, identity)
    return receipt


def _describe(values: Any) -> dict[str, Any]:
    import numpy as np
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"count": 0}
    quantiles = np.quantile(x, [0, .25, .5, .75, .9, .95, .99, 1])
    return {"count": int(len(x)), "mean": float(np.mean(x)), "std": float(np.std(x)),
            "min": float(quantiles[0]), "q25": float(quantiles[1]), "median": float(quantiles[2]),
            "q75": float(quantiles[3]), "q90": float(quantiles[4]), "q95": float(quantiles[5]),
            "q99": float(quantiles[6]), "max": float(quantiles[7])}


def _evaluate_contextual_kl(readout: Any, residuals: Any, directions: Any, weights: Any,
                            strength: float, device: Any, chunk: int = 4) -> list[float]:
    import torch
    result = []
    n_keys, n_contexts = directions.shape[0], len(residuals)
    for key_index in range(n_keys):
        direction = torch.as_tensor(directions[key_index], device=device, dtype=readout.weight.dtype)
        for start in range(0, n_contexts, chunk):
            residual = torch.as_tensor(residuals[start:start + chunk], device=device, dtype=readout.weight.dtype)
            weight = torch.as_tensor(weights[key_index, start:start + chunk], device=device, dtype=readout.weight.dtype)
            clean = readout.log_probs(residual)
            from sar_core import contextual_log_probs
            marked = contextual_log_probs(readout, residual, direction, weight, strength)
            kl = (marked.exp() * (marked - clean)).sum(-1)
            if not bool(torch.isfinite(kl).all()) or float(kl.min()) < -1e-6:
                raise ValueError("Invalid KL(q||p0) during SAR calibration")
            result.extend(kl.clamp_min(0).double().cpu().tolist())
    return result


def run_calibration(repo_root: str | Path, output: str | Path) -> dict[str, Any]:
    """Calibrate the SAR lambda against the frozen E1 contexts."""
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    frozen, residuals, calibration_keys, source_identity = _calibration_artifacts(root)
    import numpy as np
    import torch
    from klrd_rs.e2.config import E2Config
    from klrd_rs.e2.sampler import E2ModelAdapter
    from klrd_rs.math import choose_lambda
    from sar_core import context_strength, directional_statistics, fit_gate_reference

    calibration_dir = out / "calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    identity = {"source": source_identity, "source_commit": inspect_source(root)["source_commit"],
        "calibration_keys": len(calibration_keys),
        "calibration_contexts": len(residuals), "mean_KL_target": .005, "p99_KL_max": .05,
        "lambda_max": 2.0, "sar_method": "contextual_rotation_gate_v1"}
    if identity["source_commit"] is None:
        raise ValueError("KLRD_RS_SOURCE_COMMIT_UNRESOLVED: refuse to calibrate without pinning checkout")
    reusable = _stage_identity(calibration_dir, identity)
    calibration_path = calibration_dir / "calibration.json"
    distribution_path = calibration_dir / "private_distribution.npz"
    if reusable and calibration_path.is_file() and distribution_path.is_file():
        try:
            cached = _load_verified_calibration(out)
            if _resume_identity(cached.get("identity")) == _resume_identity(identity):
                _log_progress("SAR calibration", detail="reused verified result")
                return cached
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            pass

    if not torch.cuda.is_available():
        raise RuntimeError("GPU_UNAVAILABLE: calibration requires the frozen Qwen FP32 readout; no CPU substitute")
    _log_progress("SAR calibration", detail="loading frozen Qwen readout")
    adapter = E2ModelAdapter(E2Config())
    readout = adapter.readout(frozen["P"], frozen["Q"])
    readout_hash = _verify_teacher_readout(root, adapter, readout)
    _log_progress("SAR calibration", detail="readout ready; computing 32-key context statistics")
    directions_np = np.asarray([frozen["L"] @ key for key in calibration_keys], dtype=np.float64)
    all_a, all_b = [], []
    contexts_started = time.monotonic()
    for direction_index, direction in enumerate(directions_np, 1):
        per_a, per_b = [], []
        for start in range(0, len(residuals), 4):
            rows = torch.as_tensor(residuals[start:start + 4], device=readout.weight.device,
                                   dtype=readout.weight.dtype)
            direction_tensor = torch.as_tensor(direction, device=rows.device, dtype=rows.dtype)
            stats = directional_statistics(readout, rows, direction_tensor)
            per_a.extend(stats["a"].double().cpu().tolist())
            per_b.extend(stats["b"].double().cpu().tolist())
        all_a.append(per_a); all_b.append(per_b)
        _log_progress("SAR calibration context statistics", direction_index, len(directions_np),
                      "key complete", started_at=contexts_started)
    a_values, b_values = np.asarray(all_a), np.asarray(all_b)
    reference = fit_gate_reference(a_values.reshape(-1), b_values.reshape(-1))
    weights = np.asarray(context_strength(a_values, b_values, reference["r_ref"], reference["a_floor"]))

    def calibrate(gate_weights):
        trace = []
        search_started = time.monotonic()
        def evaluate(value):
            values = _evaluate_contextual_kl(readout, residuals, directions_np, gate_weights,
                                             value, readout.weight.device, chunk=4)
            x = np.asarray(values, dtype=np.float64)
            trace.append({"lambda": float(value), "mean_KL_q_p0": float(x.mean()),
                          "p99_KL_q_p0": float(np.quantile(x, .99))})
            _log_progress("SAR lambda search", len(trace), 24, (
                f"lambda={value:.6g}, mean KL={x.mean():.6g}, p99 KL={np.quantile(x, .99):.6g}"),
                started_at=search_started)
            return values
        value, search_trace = choose_lambda(evaluate, target=.005, p99_max=.05,
                                            max_lambda=2.0, iterations=24)
        final = trace[-1]
        return float(value), search_trace, final

    sar_lambda, sar_trace, sar_kl = calibrate(weights)
    result = {
        "schema": "radioactive_sar.calibration.v1", "status": "FROZEN",
        "identity": identity,
        "source": source_identity, "e1_config": frozen["e1_config"],
        "calibration_key_count": int(len(calibration_keys)),
        "calibration_context_count": int(len(residuals)),
        "loaded_readout_sha256": readout_hash,
        "valid_context_key_pairs": int(reference["valid_count"]),
        "invalid_context_key_pairs": int(reference["invalid_count"]),
        "r_ref": reference["r_ref"], "a_floor": reference["a_floor"],
        "weight_clamp": [0.5, 2.0], "gate_definition": "w=clamp((b/a)/r_ref,0.5,2.0); invalid w=1",
        "a": _describe(a_values), "b": _describe(b_values),
        "r": _describe(np.divide(b_values, a_values, out=np.full_like(b_values, np.nan), where=a_values > reference["a_floor"])),
        "w": _describe(weights),
        "lambda_sar": sar_lambda, "sar_KL": sar_kl, "sar_search_trace": sar_trace,
        "KL_direction": "KL(q||p0)", "mean_KL_target": 0.005, "p99_KL_max": 0.05,
        "policy": "SAR is a teacher-only logit-space allocation hypothesis; no student detectability tuning.",
    }
    _write_npz(distribution_path, a=a_values, b=b_values, w_sar=weights)
    result["private_distribution_sha256"] = sha256_file(distribution_path)
    atomic_json(calibration_path, result)
    result["calibration_sha256"] = sha256_file(calibration_dir / "calibration.json")
    atomic_json(calibration_dir / "calibration.receipt.json", result)
    _commit_stage_identity(calibration_dir, identity)
    del adapter, readout
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result


def _load_projected_carrier(output: str | Path) -> tuple[dict[str, Any], Any]:
    import numpy as np
    directory = Path(output) / "psar_calibration"
    result_path, carrier_path = directory / "calibration.json", directory / "carrier.npz"
    if not result_path.is_file() or not carrier_path.is_file():
        raise ValueError("PSAR_CALIBRATION_REQUIRED: run --mode psar-calibrate first")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status") != "FROZEN":
        raise ValueError("PSAR_CALIBRATION_NOT_FROZEN")
    with np.load(carrier_path, allow_pickle=False) as saved:
        carrier = saved["H"].copy()
    if carrier.ndim != 2 or not np.isfinite(carrier).all():
        raise ValueError("PSAR_CARRIER_INVALID")
    return result, carrier


def run_psar_calibration(repo_root: str | Path, output: str | Path) -> dict[str, Any]:
    """Build the closed-form P-SAR carrier and calibrate one common lambda."""
    import numpy as np
    import torch
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    frozen, residuals, calibration_keys, source_identity = _calibration_artifacts(root)
    if len(residuals) != 128 or len(calibration_keys) != 32:
        raise ValueError(f"PSAR_E1_INPUT_SHAPE_MISMATCH: contexts={len(residuals)}, keys={len(calibration_keys)}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU_UNAVAILABLE: P-SAR carrier calibration uses the frozen Qwen readout")
    from klrd_rs.e2.config import E2Config
    from klrd_rs.e2.sampler import E2ModelAdapter
    from psar_core import build_projected_carrier, full_vocabulary_kl, projected_validation_metrics
    from psar_core import choose_feasible_lambda

    directory = out / "psar_calibration"
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"method": "projected_sar_v1", "teacher_model": E2Config().model,
        "teacher_revision": E2Config().revision, "frozen_receipt": frozen["receipt_sha256"],
        "build_contexts": 96, "validation_contexts": 32, "calibration_keys": 32,
        "carrier_max_tokens": 2048, "mean_KL_target": .005, "p99_KL_max": .05}
    reusable = _stage_identity(directory, identity)
    result_path, carrier_path = directory / "calibration.json", directory / "carrier.npz"
    if reusable and result_path.is_file() and carrier_path.is_file():
        try:
            cached = json.loads(result_path.read_text(encoding="utf-8"))
            with np.load(carrier_path, allow_pickle=False) as saved:
                cached_h = saved["H"]
            if (cached.get("status") == "FROZEN" and cached.get("identity") == identity
                    and cached_h.shape == (cached["carrier"]["vocab_size"], 32)
                    and np.isfinite(cached_h).all()):
                _log_progress("P-SAR calibration", detail="reused existing projected carrier and lambda")
                return cached
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass

    _log_progress("P-SAR calibration", detail="loading frozen Qwen readout; contexts 1-96 build H, 97-128 validate")
    adapter = E2ModelAdapter(E2Config())
    readout = adapter.readout(frozen["P"], frozen["Q"])
    _verify_teacher_readout(root, adapter, readout)
    if adapter.tokenizer.chat_template != frozen["chat_template"]:
        raise ValueError("PSAR_TEACHER_CHAT_TEMPLATE_MISMATCH")
    carrier_stage_started: dict[str, float] = {}

    def log_carrier_progress(stage: str, current: int, total: int) -> None:
        started_at = carrier_stage_started.setdefault(stage, time.monotonic())
        _log_progress(f"P-SAR {stage}", current, total,
                      "scanning vocabulary" if stage == "token eligibility" else None,
                      started_at=started_at)

    _log_progress("P-SAR carrier", detail="scanning teacher vocabulary and projecting 96 E1 contexts")
    carrier, carrier_info = build_projected_carrier(readout, residuals[:96], frozen["L"],
        adapter.tokenizer, build_contexts=96, max_tokens=2048,
        progress_callback=log_carrier_progress)
    _log_progress("P-SAR carrier", detail=(f"built H [{carrier.shape[0]}, {carrier.shape[1]}] from "
        f"{carrier_info['selected_token_count']} eligible whole-word tokens"))
    calibration_trace = []
    calibration_started = time.monotonic()

    def evaluate(value: float) -> list[float]:
        values = full_vocabulary_kl(readout, residuals[:96], carrier, calibration_keys, value)
        array = np.asarray(values, dtype=np.float64)
        calibration_trace.append({"lambda": float(value), "mean_KL_q_p0": float(array.mean()),
                                  "p99_KL_q_p0": float(np.quantile(array, .99))})
        _log_progress("P-SAR lambda calibration", len(calibration_trace), 25,
            f"lambda={value:.6g}, mean KL={array.mean():.6g}, p99 KL={np.quantile(array, .99):.6g}",
            started_at=calibration_started)
        return values

    try:
        strength, search_trace = choose_feasible_lambda(evaluate, target=.005, p99_max=.05,
                                                        max_lambda=2.0, iterations=24)
    except ValueError as exc:
        failure = {"status": "CALIBRATION_FAILED", "identity": identity,
            "reason": str(exc), "lambda_trace": calibration_trace,
            "carrier": {key: value for key, value in carrier_info.items() if key != "selected_token_ids"}}
        _write_npz(carrier_path, H=carrier, selected_token_ids=np.asarray(carrier_info["selected_token_ids"], dtype=np.int64))
        atomic_json(result_path, failure)
        _commit_stage_identity(directory, identity)
        run_psar_report(out)
        del adapter, readout
        gc.collect(); torch.cuda.empty_cache()
        raise RuntimeError(f"PSAR_CALIBRATION_FAILED: {exc}; details saved to {result_path}") from exc

    # Re-evaluate once for per-pair KL metrics at the frozen common strength.
    pooled_kl = np.asarray(full_vocabulary_kl(readout, residuals[:96], carrier, calibration_keys, strength),
                           dtype=np.float64)
    validation_metrics = projected_validation_metrics(readout, residuals[96:], carrier, frozen["L"],
        frozen["bank"][0], strength)
    alignment = ("NONPOSITIVE_ALIGNMENT" if validation_metrics["weighted_correlation"] <= 0
                 or validation_metrics["signal_retention"] <= 0 else "POSITIVE_ALIGNMENT")
    result = {"schema": "projected_sar.calibration.v1", "status": "FROZEN", "identity": identity,
        "carrier": {key: value for key, value in carrier_info.items() if key != "selected_token_ids"},
        "carrier_artifact": "psar_calibration/carrier.npz", "lambda_psar": float(strength),
        "calibration_KL_q_p0": {"count": int(len(pooled_kl)), "mean": float(pooled_kl.mean()),
            "p99": float(np.quantile(pooled_kl, .99)), "mean_target": .005, "p99_max": .05},
        "lambda_search_trace": search_trace,
        "heldout_projection": {**validation_metrics, "alignment_status": alignment,
            "interpretation": "Reported diagnostics only; no coefficient, token set, or lambda was tuned on held-out contexts."}}
    _write_npz(carrier_path, H=carrier, selected_token_ids=np.asarray(carrier_info["selected_token_ids"], dtype=np.int64))
    atomic_json(result_path, result)
    _commit_stage_identity(directory, identity)
    _log_progress("P-SAR calibration", detail=(f"lambda={strength:.7g}; KL mean={pooled_kl.mean():.6g}, "
        f"p99={np.quantile(pooled_kl, .99):.6g}; holdout alignment={alignment}"))
    del adapter, readout
    gc.collect(); torch.cuda.empty_cache()
    return result


def run_psar_generation(repo_root: str | Path, output: str | Path,
                       train_prompts_path: str | Path | None = None,
                       eval_prompts_path: str | Path | None = None) -> dict[str, Any]:
    """Generate the new 2,200-response teacher cohort with the P-SAR logit carrier."""
    import torch
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    frozen = load_frozen_source(root)
    calibration, carrier = _load_projected_carrier(out)
    from klrd_rs.e2.config import E2Config
    from klrd_rs.e2.cohort import generation_seed
    from klrd_rs.e2.sampler import CachedSession, E2ModelAdapter
    from klrd_rs.data import prompt_ids

    cohorts = prepare_cohorts(root, out, train_prompts_path, eval_prompts_path)
    rows = cohorts["train"] + cohorts["validation"]
    if len(cohorts["train"]) != 2000 or len(cohorts["validation"]) != 200:
        raise ValueError("PSAR_COHORT_SIZE_MISMATCH: expected 2,000 train and 200 validation prompts")
    config = E2Config()
    manifest = json.loads((out / "cohorts" / "manifest.json").read_text(encoding="utf-8"))
    identity = {"method": "projected_sar_v1", "arm": "sar", "source_commit": inspect_source(root)["source_commit"],
        "frozen_receipt": frozen["receipt_sha256"], "lambda_psar": calibration["lambda_psar"],
        "train_validation_sha256": stable_digest({"train": manifest["train_rows_sha256"],
            "validation": manifest["validation_rows_sha256"]}),
        "sampling": {"temperature": config.tau, "top_p": 1.0, "top_k": 0,
            "max_new_tokens": 512, "batch_size": config.batch_size,
            "generation_seed": config.generation_seed, "seed_protocol": "sar-v1-common"}}
    if identity["source_commit"] is None:
        raise ValueError("KLRD_RS_SOURCE_COMMIT_UNRESOLVED")
    generation_dir = out / "generation" / "sar"
    generation_dir.mkdir(parents=True, exist_ok=True)
    _stage_identity(generation_dir, identity)
    marker_digests = _stage_marker_digests(generation_dir, identity)
    identity_digest = stable_digest(identity)
    records = {}
    total_batches = (len(rows) + config.batch_size - 1) // config.batch_size
    reused_batches = 0
    started = time.monotonic()
    for start in range(0, len(rows), config.batch_size):
        number = start // config.batch_size
        batch_rows = rows[start:start + config.batch_size]
        ids = [str(row["prompt_id"]) for row in batch_rows]
        batch_path = generation_dir / f"batch_{number:05d}.jsonl"
        marker_path = batch_path.with_suffix(".complete.json")
        _log_progress("P-SAR teacher generation", number, total_batches, "batch started",
                      started_at=started, completed_before=reused_batches)
        cached = _reusable_jsonl_batch(batch_path, marker_path, ids, marker_digests,
            identity_digest, arm="sar", expected_prompts=[row["prompt"] for row in batch_rows])
        if cached is not None:
            records.update({str(row["prompt_id"]): row for row in cached})
            reused_batches += 1
            _log_progress("P-SAR teacher generation", number + 1, total_batches, "verified batch reused",
                          started_at=started, completed_before=reused_batches)
            continue
        if "adapter" not in locals():
            if not torch.cuda.is_available():
                raise RuntimeError("GPU_UNAVAILABLE: P-SAR teacher generation requires the frozen Qwen GPU")
            adapter = E2ModelAdapter(config)
            readout = adapter.readout(frozen["P"], frozen["Q"])
            _verify_teacher_readout(root, adapter, readout)
            if adapter.tokenizer.chat_template != frozen["chat_template"]:
                raise ValueError("PSAR_TEACHER_CHAT_TEMPLATE_MISMATCH")
            h = torch.as_tensor(carrier, device=readout.weight.device, dtype=readout.weight.dtype)
            key = torch.as_tensor(frozen["bank"][0], device=readout.weight.device, dtype=readout.weight.dtype)
            if h.shape != (readout.weight.shape[0], frozen["L"].shape[0]):
                raise ValueError("PSAR_CARRIER_DOES_NOT_MATCH_TEACHER_VOCABULARY")
            signal = h @ key
            eos_ids = getattr(adapter.model.generation_config, "eos_token_id", None)
            eos = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [] if eos_ids is None else [eos_ids])
            if adapter.tokenizer.eos_token_id is not None:
                eos.add(int(adapter.tokenizer.eos_token_id))
            if not eos:
                raise ValueError("PSAR_NO_TEACHER_EOS_ID")
        requests = [{"prompt_id": str(row["prompt_id"]),
            "prompt_ids": prompt_ids(adapter.tokenizer, row["prompt"]),
            "seed": generation_seed(config.generation_seed, 0, str(row["prompt_id"]), "sar-v1-common")}
            for row in batch_rows]
        session = CachedSession(adapter.model, adapter.tokenizer, [request["prompt_ids"] for request in requests])
        device = readout.weight.device
        generators = [torch.Generator(device=device).manual_seed(request["seed"]) for request in requests]
        active = torch.ones(len(requests), device=device, dtype=torch.bool)
        generated = [[] for _ in requests]
        pad = adapter.tokenizer.pad_token_id
        if pad is None:
            pad = adapter.tokenizer.eos_token_id
        for step in range(config.max_new_tokens):
            clean_logp = readout.log_probs(session.residual).float()
            marked_logp = torch.log_softmax(clean_logp + float(calibration["lambda_psar"]) * signal[None, :], dim=-1)
            probabilities = marked_logp.exp()
            if not torch.isfinite(marked_logp).all() or float((probabilities.sum(-1) - 1).abs().max()) > 2e-6:
                raise RuntimeError("PSAR_INVALID_OR_UNNORMALIZED_MARKED_PROBABILITIES")
            chosen = torch.full((len(requests),), int(pad), device=device, dtype=torch.long)
            for index in range(len(requests)):
                if not bool(active[index]):
                    continue
                token_id = int(torch.multinomial(probabilities[index], 1, generator=generators[index]).item())
                generated[index].append(token_id)
                chosen[index] = token_id
                if token_id in eos:
                    active[index] = False
            if not bool(active.any()) or step + 1 == config.max_new_tokens:
                break
            session.advance(chosen, active)
        special = set(adapter.tokenizer.all_special_ids)
        batch_result = []
        for row, request, token_ids in zip(batch_rows, requests, generated):
            text = adapter.tokenizer.decode(token_ids, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
            visible = [token for token in token_ids if token not in special]
            recovered = list(adapter.tokenizer.encode(text, add_special_tokens=False))
            batch_result.append({"prompt_id": request["prompt_id"], "arm": "sar", "prompt": row["prompt"],
                "response": text, "raw_token_ids": token_ids, "seed": request["seed"],
                "visible_token_count": len(visible), "eos_terminated": bool(token_ids and token_ids[-1] in eos),
                "truncated": len(token_ids) == config.max_new_tokens and token_ids[-1] not in eos,
                "roundtrip_equal": visible == recovered, "model_identity": {"teacher": config.model, "revision": config.revision},
                "sampling": identity["sampling"], "carrier": "projected_vocabulary_logit_adjustment"})
        atomic_jsonl(batch_path, batch_result)
        atomic_json(marker_path, {"sha256": sha256_file(batch_path), "prompt_ids": ids,
                                  "identity": identity_digest})
        records.update({str(row["prompt_id"]): row for row in batch_result})
        _log_progress("P-SAR teacher generation", number + 1, total_batches,
            f"batch complete; {min(start + len(batch_rows), len(rows))}/{len(rows)} responses",
            started_at=started, completed_before=reused_batches)
    if "adapter" in locals():
        del adapter, readout, session, h, key, signal
        gc.collect(); torch.cuda.empty_cache()
    ordered = [records[str(row["prompt_id"])] for row in rows]
    response_path = generation_dir / "responses.jsonl"
    atomic_jsonl(response_path, ordered)
    receipt = {"status": "GENERATION_COMPLETE", "arm": "sar", "method": "projected_sar_v1",
        "responses": len(ordered), "identity": identity, "responses_sha256": sha256_file(response_path)}
    atomic_json(generation_dir / "complete.json", receipt)
    _commit_stage_identity(generation_dir, identity)
    return receipt


def run_psar_teacher_verification(repo_root: str | Path, output: str | Path) -> dict[str, Any]:
    """Text-only replay of 1,000 P-SAR teacher train responses plus the fixed-key gate."""
    import numpy as np
    import torch
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    generation_dir = out / "generation" / "sar"
    receipt_path = generation_dir / "complete.json"
    if not receipt_path.is_file():
        raise ValueError("PSAR_TEACHER_GENERATION_REQUIRED")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("status") != "GENERATION_COMPLETE" or receipt.get("method") != "projected_sar_v1"
            or receipt.get("responses") != 2200):
        raise ValueError("PSAR_TEACHER_GENERATION_INCOMPLETE")
    rows = _load_teacher_verification_rows(out, limit=1000)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU_UNAVAILABLE: P-SAR teacher text verification requires the frozen Qwen GPU")
    _ensure_klrd_import(root)
    from klrd_rs.e2.config import E2Config
    from klrd_rs.e2.sampler import E2ModelAdapter
    from klrd_rs.e2.verifier import SphericalBlackBoxVerifier
    from klrd_rs.e2.analysis import wrong_indices
    from klrd_rs.e2.utility import text_quality

    frozen = load_frozen_source(root)
    adapter = E2ModelAdapter(E2Config())
    readout = adapter.readout(frozen["P"], frozen["Q"])
    _verify_teacher_readout(root, adapter, readout)
    verifier = SphericalBlackBoxVerifier(adapter.model, adapter.tokenizer, readout, frozen["L"], chunk_size=64)
    vectors, token_counts = [], []
    started = time.monotonic()
    batches = (len(rows) + 7) // 8
    for number, start in enumerate(range(0, len(rows), 8)):
        values, counts = verifier.score_text_batch(rows[start:start + 8])
        vectors.extend(values); token_counts.extend(counts)
        _log_progress("P-SAR teacher text verification", number + 1, batches,
            f"scored {min(start + 8, len(rows))}/{len(rows)} responses", started_at=started)
    vectors = np.asarray(vectors, dtype=np.float64)
    token_counts = np.asarray(token_counts, dtype=np.int64)
    table = aggregate_sar_scores(rows, vectors, frozen["bank"], key_indices=[0] + list(wrong_indices(0)),
                                 token_counts=token_counts, repo_root=root)
    generation_rows = {str(row["prompt_id"]): row for row in read_jsonl(generation_dir / "responses.jsonl")}
    quality_rows = []
    for row in rows:
        generated = generation_rows[str(row["prompt_id"])]
        quality_rows.append(text_quality({"response": row["response"],
            "native_visible_tokens": generated["visible_token_count"],
            "eos_terminated": generated["eos_terminated"], "max_length_truncated": generated["truncated"],
            "roundtrip_equal": generated["roundtrip_equal"]}))
    correct = next(item for item in table["groups"] if item["Q"] == 1000 and item["key_role"] == "correct")
    quality = {"responses": len(quality_rows),
        "truncated_count": sum(bool(item["truncated"]) for item in quality_rows),
        "eos_count": sum(bool(item["EOS"]) for item in quality_rows),
        "repetition_loop_count": sum(bool(item["loop"]) for item in quality_rows),
        "roundtrip_mismatch_count": sum(not bool(item["roundtrip"]) for item in quality_rows),
        "mean_repeated4_fraction": float(np.mean([item["repeated4"] for item in quality_rows]))}
    result = {"status": "TEACHER_VERIFICATION_COMPLETE", "method": "projected_sar_v1",
        "responses": len(rows), "selection": "first 1,000 train cohort prompts in saved order",
        "protocol": "SphericalBlackBoxVerifier.score_text_batch((prompt,response)); clean Qwen text replay",
        "correct_key": "frozen bank[0]", "wrong_key_indices": list(wrong_indices(0)),
        "eligible_tokens": int(token_counts.sum()), "scores": table, "quality": quality,
        "q1000_gate": {"alpha": .01, "p_value": correct["p_value"], "passed": correct["p_value"] <= .01}}
    score_dir = out / "scores" / "teacher_sar"
    atomic_json(score_dir / "summary.json", result)
    atomic_json(score_dir / "group_scores.json", table["groups"])
    _log_progress("P-SAR teacher gate", detail=("PASS" if result["q1000_gate"]["passed"] else
        f"FAIL: Q=1000 p={correct['p_value']:.7g} > .01"))
    del verifier, adapter, readout
    gc.collect(); torch.cuda.empty_cache()
    if not result["q1000_gate"]["passed"]:
        run_psar_report(out)
        raise RuntimeError(f"PSAR_TEACHER_GATE_FAILED: Q=1000 p={correct['p_value']:.7g} > .01; stopping before SFT")
    return result


def run_psar_report(output: str | Path) -> dict[str, Any]:
    """Write the compact P-SAR pilot report; it also supports teacher-gate no-go."""
    out = Path(output).resolve()

    def read(path: Path) -> dict[str, Any] | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
        except (OSError, ValueError, TypeError):
            return None

    calibration = read(out / "psar_calibration" / "calibration.json")
    teacher = read(out / "scores" / "teacher_sar" / "summary.json")
    student = read(out / "scores" / "sar" / "summary.json")
    sft = read(out / "sft" / "sar" / "metrics.json")
    teacher_scores = (_summarize_fingerprint(teacher.get("scores", {}), (20, 50, 100, 1000))
                      if teacher and teacher.get("scores") else None)
    student_scores = (_summarize_fingerprint(student.get("scores", {}), (20, 50, 100, 1000))
                      if student and student.get("scores") else None)
    gate_passed = bool(teacher and teacher.get("q1000_gate", {}).get("passed"))
    if teacher and not gate_passed:
        status = "TEACHER_GATE_FAILED"
    elif student_scores:
        status = "COMPLETE"
    elif gate_passed:
        status = "TEACHER_VERIFIED_SFT_PENDING"
    elif calibration and calibration.get("status") == "CALIBRATION_FAILED":
        status = "CALIBRATION_FAILED"
    else:
        status = "INCOMPLETE"
    result = {"schema": "projected_sar.report.v1", "status": status,
        "method": "Projected SAR: closed-form context-probability-weighted vocabulary carrier; logit-only sampling",
        "calibration": calibration, "teacher": teacher_scores,
        "teacher_quality": teacher.get("quality") if teacher else None,
        "teacher_gate": teacher.get("q1000_gate") if teacher else None,
        "student_heldout": student_scores,
        "student_responses": student.get("student_responses") if student else None,
        "sft": ({"mean_train_CE": sft.get("mean_train_CE"),
                 "mean_validation_CE": sft.get("mean_validation_CE"),
                 "train_examples": sft.get("train_examples"),
                 "validation_examples": sft.get("validation_examples")} if sft else None),
        "sar_v1_reference": {"teacher_Q1000_p_value": 2.89e-33,
            "student_Q1000_p_value": .1828, "student_train_Q200_p_value": .2375}}
    report_dir = out / "report"
    atomic_json(report_dir / "summary.json", result)
    lines = ["# Projected SAR pilot report", "", f"Status: **{status}**", "",
        "## Projection and calibration", ""]
    if calibration:
        metrics = calibration.get("heldout_projection", {})
        kl = calibration.get("calibration_KL_q_p0", {})
        lines += [f"lambda: `{calibration.get('lambda_psar')}`; calibration KL mean/p99: "
            f"`{kl.get('mean')}` / `{kl.get('p99')}`; held-out 32-context KL mean/p99: "
            f"`{metrics.get('expected_kl_mean')}` / `{metrics.get('expected_kl_p99')}`.",
            f"Held-out weighted correlation: `{metrics.get('weighted_correlation')}`; "
            f"signal retention: `{metrics.get('signal_retention')}`; energy retention: `{metrics.get('energy_retention')}`; "
            f"expected KLRD key-score shift: `{metrics.get('expected_key_score_shift_mean')}`.",
            f"Projected alignment status: **{metrics.get('alignment_status', 'not measured')}**.", ""]
    else:
        lines += ["Calibration/carrier result is not available.", ""]
    lines += ["## Teacher and student fingerprint", "",
        "| Dataset | Q | Correct-key p (median group) | -log10(p) | Cosine | Eligible tokens | Detection @.01 | @.0001 | Wrong-key @.01 | @.0001 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, section in (("P-SAR teacher, train", teacher_scores), ("P-SAR student, held-out", student_scores)):
        if not section:
            continue
        for item in section["budgets"]:
            correct, wrong = item["correct_key"], item["wrong_keys"]
            row = item.get("correct_group")
            p = row["p_value"] if row else correct.get("p_value_median")
            neglog = row["minus_log10_p"] if row else correct.get("minus_log10_p_median")
            cosine = row["cosine"] if row else correct.get("cosine_median")
            tokens = row["eligible_tokens"] if row else correct.get("eligible_tokens_median")
            lines.append(f"| {name} | {item['Q']} | {p:.8g} | {neglog:.5f} | {cosine:.8g} | {tokens:.0f} | "
                f"{correct['detection_fraction_alpha_0_01']:.3f} | {correct['detection_fraction_alpha_0_0001']:.3f} | "
                f"{wrong['detection_fraction_alpha_0_01']:.3f} | {wrong['detection_fraction_alpha_0_0001']:.3f} |")
    if teacher and teacher.get("quality"):
        quality = teacher["quality"]
        lines += ["", "Teacher text quality over the verified 1,000 responses: "
            f"truncated={quality['truncated_count']}, EOS={quality['eos_count']}, "
            f"repetition loops={quality['repetition_loop_count']}, "
            f"roundtrip mismatches={quality['roundtrip_mismatch_count']}."]
    lines += ["", "## SAR-V1 reference", "",
        "| Result | Q=1000 p-value |", "|---|---:|",
        f"| SAR-V1 teacher | {2.89e-33:.3g} |", f"| SAR-V1 student | {.1828:.4g} |",
        f"| SAR-V1 student training prompts, Q=200 | {.2375:.4g} |", "",
        "## Interpretation", "",
        "P-SAR uses one common KL-calibrated lambda and the frozen E1 key/geometry. The teacher Q=1000 gate must pass alpha=0.01 before the launcher proceeds to SFT.",
        "A teacher detection result does not imply the student learned the carrier; student held-out verification is reported separately.", ""]
    path = report_dir / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return result
