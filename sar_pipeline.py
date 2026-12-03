"""Filesystem, cohort and run-integrity helpers for the SAR experiment."""

from __future__ import annotations

import hashlib
import json
import os
import gc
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


def verify_run_identity(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    if previous != current:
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
        if previous != manifest:
            raise ValueError("COHORT_IDENTITY_CHANGED: use a new output directory; existing cohorts are immutable")
        for name, expected in (("train.jsonl", manifest["train_rows_sha256"]),
                               ("train_validation.jsonl", manifest["validation_rows_sha256"]),
                               ("evaluation.jsonl", manifest["evaluation_rows_sha256"])):
            path = cohort_dir / name
            if not path.is_file() or stable_digest(read_jsonl(path)) != expected:
                raise ValueError(f"COHORT_CHECKSUM_MISMATCH: {path}")
        return {"train": training, "validation": validation, "evaluation": evaluation}
    cohort_dir.mkdir(parents=True, exist_ok=True)
    atomic_jsonl(cohort_dir / "train.jsonl", training)
    atomic_jsonl(cohort_dir / "train_validation.jsonl", validation)
    atomic_jsonl(cohort_dir / "evaluation.jsonl", evaluation)
    atomic_json(cohort_dir / "manifest.json", manifest)
    return {"train": training, "validation": validation, "evaluation": evaluation}


def _stage_identity(directory: Path, identity: dict) -> None:
    path = directory / "identity.json"
    if path.exists():
        verify_run_identity(json.loads(path.read_text(encoding="utf-8")), identity)
    atomic_json(path, identity)


def load_latest_sft_checkpoint(checkpoint_root: str | Path, identity: dict) -> tuple[Path, dict] | None:
    """Verify all committed resume checkpoints and return the highest serial."""
    root = Path(checkpoint_root)
    if not root.exists(): return None
    # An uncommitted atomic-directory temp is never a candidate checkpoint.
    # Keep it for inspection and resume from the highest verified commit.
    candidates = []
    for path in sorted(root.glob("resume_*")):
        complete = path / "complete.json"
        if not complete.is_file(): raise ValueError(f"INCOMPLETE_CHECKPOINT_REQUIRES_INSPECTION: {path}")
        meta = json.loads(complete.read_text(encoding="utf-8"))
        if meta.get("identity") != identity:
            raise ValueError(f"CHECKPOINT_IDENTITY_MISMATCH: {path}")
        actual = {file.relative_to(path).as_posix(): sha256_file(file)
                  for file in sorted(path.rglob("*")) if file.is_file() and file.name != "complete.json"}
        if actual != meta.get("files"):
            raise ValueError(f"CHECKPOINT_CHECKSUM_MISMATCH: {path}")
        candidates.append((int(meta["serial"]), path, meta))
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


def run_sft(repo_root: str | Path, output: str | Path, arm: str, max_sequence_length: int = 4096) -> dict[str, Any]:
    import random
    import torch
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    if arm not in ("clean", "klrd", "sar", "random_gate"):
        raise ValueError("UNKNOWN_ARM: expected clean, klrd, sar, or random_gate")
    if not torch.cuda.is_available(): raise RuntimeError("GPU_UNAVAILABLE: student SFT requires the server GPU")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model

    train_rows, validation_rows = _load_training_rows(out, arm)
    profile = _student_profile(root)
    model_id = profile["model_id"]
    revision_lock_path = out / "provenance" / "student_model.json"
    revision_lock = json.loads(revision_lock_path.read_text(encoding="utf-8")) if revision_lock_path.is_file() else None
    requested_revision = revision_lock["revision"] if revision_lock else profile["revision"]
    seed = 2026120303
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed)
    os.environ["HF_HUB_OFFLINE"] = "1"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=requested_revision,
                                              trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=requested_revision,
        torch_dtype=torch.float32, attn_implementation="sdpa", trust_remote_code=False,
        local_files_only=True).to("cuda")
    resolved_revision = getattr(model.config, "_commit_hash", None) or tokenizer.init_kwargs.get("_commit_hash")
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
                              "train": [{"prompt_id": r["prompt_id"], "response": r["response"]} for r in train_rows],
                              "validation": [{"prompt_id": r["prompt_id"], "response": r["response"]} for r in validation_rows]})
    sft_dir = out / "sft" / arm
    sft_dir.mkdir(parents=True, exist_ok=True)
    source_commit = _git_head(root)
    if source_commit is None: raise ValueError("KLRD_RS_SOURCE_COMMIT_UNRESOLVED: refuse to start SFT without pinning checkout")
    identity = {"arm": arm, "base_model": model_id, "resolved_revision": resolved_revision,
                "klrd_rs_source_commit": source_commit,
                "seed": seed, "lora": {"r": 16, "alpha": 32, "dropout": 0.0,
                    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
                "loss": "response-only standard next-token cross entropy", "objective_excludes_teacher_logits": True,
                "source_data_sha256": base_sha, "max_sequence_length": max_sequence_length,
                "code_sha256": sha256_file(Path(__file__)),
                "cli_sha256": sha256_file(Path(__file__).with_name("main_radioactive_sar.py"))}
    _stage_identity(sft_dir, identity)
    completion = sft_dir / "complete.json"
    if completion.exists():
        result = json.loads(completion.read_text(encoding="utf-8"))
        if result.get("identity") != identity or not _adapter_manifest_matches(_adapter_directory(sft_dir, result), result):
            raise ValueError("SFT_COMPLETION_CHECKSUM_MISMATCH")
        return result
    model.requires_grad_(False)
    lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                "gate_proj", "up_proj", "down_proj"])
    checkpoint_root = sft_dir / "checkpoints"
    checkpoint = load_latest_sft_checkpoint(checkpoint_root, identity)
    if checkpoint:
        checkpoint_path, progress = checkpoint
        model = PeftModel.from_pretrained(model, str(checkpoint_path / "adapter"), is_trainable=True)
    else:
        checkpoint_path = None
        model = get_peft_model(model, lora_config)
        progress = {"serial": 0, "cursor": 0, "global_step": 0,
                    "order": list(range(len(encoded_train))), "train_losses": [],
                    "best_validation_CE": None, "best_checkpoint_serial": None}
        random.Random(seed).shuffle(progress["order"])
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise RuntimeError("SFT_TRAINABLE_PARAMETER_POLICY_VIOLATION: only LoRA matrices may train")
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise RuntimeError("SFT_BASE_MUST_REMAIN_FP32")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW([parameter for _, parameter in trainable], lr=1e-5, weight_decay=0.0)
    if checkpoint_path is not None:
        runtime = torch.load(checkpoint_path / "runtime.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(runtime["optimizer"])
        random.setstate(runtime["python_rng"]); torch.set_rng_state(runtime["torch_rng"])
        torch.cuda.set_rng_state_all(runtime["cuda_rng"])
    model.train()
    order = progress["order"]
    for start in range(int(progress["cursor"]), len(order), 16):
        batch_ids = order[start:start + 16]
        optimizer.zero_grad(set_to_none=True)
        for index in batch_ids:
            example = encoded_train[index]
            ids = torch.tensor([example["input_ids"]], dtype=torch.long, device="cuda")
            labels = torch.tensor([example["labels"]], dtype=torch.long, device="cuda")
            mask = torch.ones_like(ids)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
            if not torch.isfinite(loss): raise RuntimeError("NONFINITE_RESPONSE_CE")
            progress["train_losses"].append(float(loss.detach()))
            (loss / len(batch_ids)).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0, error_if_nonfinite=True)
        if not torch.isfinite(grad_norm) or float(grad_norm) == 0: raise RuntimeError("SFT_LORA_GRADIENT_INVALID")
        optimizer.step()
        progress["global_step"] += 1
        progress["cursor"] = start + len(batch_ids)
        if progress["global_step"] % 25 == 0 or progress["cursor"] == len(order):
            model.eval()
            checkpoint_val_losses = []
            with torch.inference_mode():
                for example in encoded_val:
                    ids = torch.tensor([example["input_ids"]], dtype=torch.long, device="cuda")
                    labels = torch.tensor([example["labels"]], dtype=torch.long, device="cuda")
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        value = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                                      use_cache=False).loss
                    checkpoint_val_losses.append(float(value))
            checkpoint_val = sum(checkpoint_val_losses) / len(checkpoint_val_losses)
            next_serial = int(progress["serial"]) + 1
            if progress["best_validation_CE"] is None or checkpoint_val < progress["best_validation_CE"]:
                progress["best_validation_CE"] = checkpoint_val
                progress["best_checkpoint_serial"] = next_serial
            model.train()
            checkpoint_path = save_sft_checkpoint(root, checkpoint_root, model, optimizer, progress, identity)
    best_serial = progress.get("best_checkpoint_serial")
    if best_serial is None: raise RuntimeError("SFT_BEST_VALIDATION_CHECKPOINT_MISSING")
    adapter_dir = checkpoint_root / f"resume_{int(best_serial):08d}" / "adapter"
    if not adapter_dir.is_dir(): raise RuntimeError("SFT_BEST_VALIDATION_ADAPTER_MISSING")
    tokenizer.save_pretrained(sft_dir / "tokenizer")
    adapter_file = adapter_dir / "adapter_model.safetensors"
    result = {"status": "SFT_COMPLETE", "arm": arm, "identity": identity,
        "adapter_sha256": sha256_file(adapter_file), "adapter_files": _directory_manifest(adapter_dir),
        "adapter_path": str(adapter_dir),
        "train_examples": len(train_rows), "validation_examples": len(validation_rows),
        "optimizer_steps": int(progress["global_step"]),
        "mean_train_CE": sum(progress["train_losses"]) / len(progress["train_losses"]),
        "mean_validation_CE": float(progress["best_validation_CE"]),
        "validation_response_tokens": sum(sum(label != -100 for label in row["labels"]) for row in encoded_val),
        "objective": "text-only response-token CE; teacher logits/KL/key/rotation are never loaded in this stage",
        "precision": "FP32 base and LoRA master weights; BF16 autocast", "resolved_revision": resolved_revision}
    atomic_json(sft_dir / "metrics.json", result)
    atomic_json(completion, result)
    del model, tokenizer, optimizer
    gc.collect(); torch.cuda.empty_cache()
    return result


def _run_student_generation(root: Path, out: Path, arm: str, prompts: list[dict], sft_identity: dict,
                            sft_result: dict, batch_size: int = 8) -> tuple[list[dict], dict]:
    import random
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from klrd_rs.e2.cohort import generation_seed

    profile = _student_profile(root)
    model_id, revision = profile["model_id"], sft_result["resolved_revision"]
    student_dir = out / "student_eval" / arm
    student_dir.mkdir(parents=True, exist_ok=True)
    identity = {"arm": arm, "adapter_sha256": sft_result["adapter_sha256"],
        "eval_ids_sha256": stable_digest([row["prompt_id"] for row in prompts]),
        "eval_prompts_sha256": sha256_file(out / "cohorts" / "evaluation.jsonl"),
        "model": model_id, "revision": revision,
        "klrd_rs_source_commit": _git_head(root),
        "sar_source_sha256": sha256_file(Path(__file__)),
        "cli_sha256": sha256_file(Path(__file__).with_name("main_radioactive_sar.py")),
        "sampling": {"temperature": .8, "top_p": 1., "top_k": 0, "max_new_tokens": 512}}
    _stage_identity(student_dir, identity)
    records = {}
    for start in range(0, len(prompts), batch_size):
        number = start // batch_size
        path, marker = student_dir / f"batch_{number:05d}.jsonl", student_dir / f"batch_{number:05d}.complete.json"
        batch = prompts[start:start + batch_size]
        ids = [str(row["prompt_id"]) for row in batch]
        if path.exists() or marker.exists():
            if not path.is_file() or not marker.is_file(): raise ValueError(f"INCOMPLETE_STUDENT_BATCH: {path}")
            saved = json.loads(marker.read_text(encoding="utf-8"))
            batch_rows = read_jsonl(path)
            if (saved.get("sha256") != sha256_file(path) or saved.get("prompt_ids") != ids
                    or saved.get("identity") != stable_digest(identity)):
                raise ValueError(f"STUDENT_BATCH_CHECKSUM_OR_ID_MISMATCH: {path}")
            records.update({str(row["prompt_id"]): row for row in batch_rows})
            continue
        if "model" not in locals():
            os.environ["HF_HUB_OFFLINE"] = "1"
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True,
                                                       trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True,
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
    if "model" in locals():
        del model, tokenizer
        gc.collect(); torch.cuda.empty_cache()
    ordered = [records[str(row["prompt_id"])] for row in prompts]
    response_path = student_dir / "responses.jsonl"
    atomic_jsonl(response_path, ordered)
    receipt = {"status": "STUDENT_GENERATION_COMPLETE", "identity": identity,
               "count": len(ordered), "responses_sha256": sha256_file(response_path)}
    atomic_json(student_dir / "complete.json", receipt)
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
    os.environ["HF_HUB_OFFLINE"] = "1"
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
        "sar_source_sha256": sha256_file(Path(__file__)),
        "cli_sha256": sha256_file(Path(__file__).with_name("main_radioactive_sar.py")),
        "verifier": "KLRD SphericalBlackBoxVerifier; text-only Qwen retokenization"}
    _stage_identity(score_dir, score_identity)
    vectors, token_counts = [], []
    for start in range(0, len(student_rows), 8):
        number = start // 8
        path, marker = score_dir / f"batch_{number:05d}.npz", score_dir / f"batch_{number:05d}.complete.json"
        rows = student_rows[start:start + 8]
        ids = [row["prompt_id"] for row in rows]
        if path.exists() or marker.exists():
            if not path.is_file() or not marker.is_file(): raise ValueError(f"INCOMPLETE_SCORE_BATCH: {path}")
            check = json.loads(marker.read_text(encoding="utf-8"))
            if (check.get("sha256") != sha256_file(path) or check.get("prompt_ids") != ids
                    or check.get("identity") != stable_digest(score_identity)):
                raise ValueError(f"SCORE_BATCH_CHECKSUM_OR_ID_MISMATCH: {path}")
            with np.load(path, allow_pickle=False) as cache:
                values, counts = cache["vectors"], cache["eligible_tokens"]
        else:
            values, counts = verifier.score_text_batch(rows)
            _write_npz(path, vectors=values, eligible_tokens=counts, prompt_ids=np.asarray(ids, dtype=str))
            atomic_json(marker, {"sha256": sha256_file(path), "prompt_ids": ids,
                                 "identity": stable_digest(score_identity)})
        vectors.extend(values); token_counts.extend(counts)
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
    del verifier, teacher_adapter, readout
    gc.collect(); torch.cuda.empty_cache()
    return result


def run_report(output: str | Path, repo_root: str | Path | None = None) -> dict[str, Any]:
    import numpy as np
    _ensure_klrd_import(repo_root)
    from klrd_rs.e2.utility import text_quality
    out = Path(output).resolve()
    arms = ("clean", "klrd", "sar", "random_gate")
    summaries = {}
    for arm in arms:
        item = {"arm": arm}
        generation_path = out / "generation" / arm / "responses.jsonl"
        if generation_path.is_file():
            generation_receipt_path = out / "generation" / arm / "complete.json"
            if not generation_receipt_path.is_file(): raise ValueError(f"REPORT_INCOMPLETE_GENERATION: {arm}")
            generation_receipt = json.loads(generation_receipt_path.read_text(encoding="utf-8"))
            generation_identity_path = out / "generation" / arm / "identity.json"
            generation_identity = json.loads(generation_identity_path.read_text(encoding="utf-8")) if generation_identity_path.is_file() else None
            if (generation_receipt.get("status") != "GENERATION_COMPLETE" or generation_receipt.get("arm") != arm
                    or generation_receipt.get("identity") != generation_identity
                    or generation_receipt.get("responses_sha256") != sha256_file(generation_path)):
                raise ValueError(f"REPORT_GENERATION_RECEIPT_MISMATCH: {arm}")
            rows = read_jsonl(generation_path)
            kls = [sample["KL_q_p0"] for row in rows for sample in row.get("KL_samples", [])]
            weights = [sample["w"] for row in rows for sample in row.get("w_samples", [])]
            nll = [value for row in rows for value in row.get("clean_teacher_NLL_token_samples", [])]
            entropy = [sample["clean_entropy"] for row in rows for sample in row.get("clean_entropy_samples", [])]
            item["teacher_utility"] = {"responses": len(rows),
                "mean_visible_tokens": float(np.mean([row.get("visible_token_count", 0) for row in rows])) if rows else 0.,
                "median_visible_tokens": float(np.median([row.get("visible_token_count", 0) for row in rows])) if rows else 0.,
                "eos_count": sum(bool(row.get("eos_terminated")) for row in rows),
                "truncated_count": sum(bool(row.get("truncated")) for row in rows),
                "roundtrip_mismatch_count": sum(not bool(row.get("roundtrip_equal")) for row in rows),
                "empty_response_count": sum(not row.get("response", "").strip() for row in rows),
                "very_short_under5_tokens_count": sum(int(row.get("visible_token_count", 0)) < 5 for row in rows),
                "severe_repetition_count": sum(text_quality({"response": row.get("response", ""),
                    "native_visible_tokens": row.get("visible_token_count", 0),
                    "eos_terminated": row.get("eos_terminated", False),
                    "max_length_truncated": row.get("truncated", False),
                    "roundtrip_equal": row.get("roundtrip_equal", False)})["loop"] for row in rows),
                "visited_prefix_KL_q_p0_mean": float(np.mean(kls)) if kls else None,
                "visited_prefix_KL_q_p0_p99": float(np.quantile(kls, .99)) if kls else None,
                "visited_prefix_KL_samples": len(kls),
                "clean_teacher_NLL_per_generated_token": float(np.mean(nll)) if nll else None,
                "mean_clean_entropy_on_logged_steps": float(np.mean(entropy)) if entropy else None,
                "mean_gate_weight_on_logged_steps": float(np.mean(weights)) if weights else None}
        else: item["teacher_utility"] = {"status": "MISSING_STAGE"}
        training_path = out / "sft" / arm / "metrics.json"
        if training_path.is_file():
            metrics = json.loads(training_path.read_text(encoding="utf-8"))
            completion_path = out / "sft" / arm / "complete.json"
            if not completion_path.is_file() or json.loads(completion_path.read_text(encoding="utf-8")) != metrics:
                raise ValueError(f"REPORT_SFT_RECEIPT_MISMATCH: {arm}")
            if not _adapter_manifest_matches(_adapter_directory(out / "sft" / arm, metrics), metrics):
                raise ValueError(f"REPORT_SFT_ADAPTER_CHECKSUM_MISMATCH: {arm}")
            item["student_utility"] = {"mean_validation_CE": metrics["mean_validation_CE"],
                "mean_train_CE": metrics["mean_train_CE"], "student_revision": metrics["resolved_revision"]}
        else: item["student_utility"] = {"status": "MISSING_STAGE"}
        evaluation_path = out / "scores" / arm / "summary.json"
        if evaluation_path.is_file():
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
            completion_path = out / "scores" / arm / "complete.json"
            if not completion_path.is_file(): raise ValueError(f"REPORT_INCOMPLETE_EVALUATION: {arm}")
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            if (completion.get("status") != "EVALUATION_COMPLETE"
                    or completion.get("identity") != evaluation.get("scoring_identity")
                    or completion.get("summary_sha256") != sha256_file(evaluation_path)):
                raise ValueError(f"REPORT_EVALUATION_RECEIPT_MISMATCH: {arm}")
            evaluation_summary = evaluation["scores"]["summary"]
            item["student_fingerprint"] = evaluation_summary
            item["student_generation_utility"] = evaluation.get("student_utility", {"status": "MISSING"})
        else: item["student_fingerprint"] = {"status": "MISSING_STAGE"}
        summaries[arm] = item
    calibration_path = out / "calibration" / "calibration.json"
    result = {"schema": "radioactive_sar.report.v1", "status": "REPORT_COMPILED",
        "interpretation": "Descriptive fixed-checkpoint results; alpha is the key-randomization null level, not a universal fixed-key FPR or population TPR.",
        "calibration": _load_verified_calibration(out) if calibration_path.is_file() else {"status": "MISSING_STAGE"},
        "arms": summaries}
    report_dir = out / "report"
    atomic_json(report_dir / "summary.json", result)
    lines = ["# SAR V1 experiment report", "",
        "Results are descriptive for the evaluated checkpoints. Spherical p-values use KLRD's key-randomization null; they are not a guarantee for every fixed key.", "",
        "SAR's context allocation is a teacher-only logit-space hypothesis. Text-only Llama SFT may not preserve that signal.", "",
        "| Arm | Teacher mean/p99 visited KL | Student validation CE | Q=100 correct-key detection @ .01 | Wrong-key detections @ .01 |", "|---|---:|---:|---:|---:|"]
    for arm, value in summaries.items():
        teacher = value["teacher_utility"]
        kl = (f"{teacher.get('visited_prefix_KL_q_p0_mean')} / {teacher.get('visited_prefix_KL_q_p0_p99')}"
              if teacher.get("status") != "MISSING_STAGE" else "missing")
        ce = value["student_utility"].get("mean_validation_CE", "missing")
        fp = value["student_fingerprint"]
        q100 = next((row for row in fp if row.get("Q") == 100 and row.get("alpha") == .01 and row.get("key_role") == "correct"), None) if isinstance(fp, list) else None
        wrong = [row for row in fp if row.get("Q") == 100 and row.get("alpha") == .01 and row.get("key_role") == "wrong"] if isinstance(fp, list) else []
        lines.append(f"| {arm} | {kl} | {ce} | {q100.get('detections', 'missing') if q100 else 'missing'} / {q100.get('groups', '—') if q100 else '—'} | {sum(row.get('detections', 0) for row in wrong)} / {sum(row.get('groups', 0) for row in wrong)} |")
    lines += ["", "No claim of SAR superiority is made unless teacher utility is comparable and disjoint-group student results support it while clean/wrong-key controls remain appropriate.", ""]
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
    source_commit = inspect_source(root)["source_commit"]
    if source_commit is None: raise ValueError("KLRD_RS_SOURCE_COMMIT_UNRESOLVED: run inspect on a valid Git checkout")
    identity = {"arm": arm, "source_commit": source_commit, "frozen_receipt_sha256": frozen["receipt_sha256"],
                "calibration_sha256": sha256_file(calibration_path) if requires_sar_calibration(arm) else None,
                "cohort_manifest_sha256":
                    sha256_file(out / "cohorts" / "manifest.json"),
                "sar_source_sha256": {name: sha256_file(Path(__file__).with_name(name))
                    for name in ("sar_core.py", "sar_pipeline.py")},
                "cli_sha256": sha256_file(Path(__file__).with_name("main_radioactive_sar.py")),
                "sampling": {"tau": config.tau, "top_p": 1.0, "top_k": 0,
                             "max_new_tokens": 512, "kl_stride": config.kl_stride}}
    generation_dir = out / "generation" / arm
    generation_dir.mkdir(parents=True, exist_ok=True)
    _stage_identity(generation_dir, identity)
    records_by_id = {}
    batch_size = max(1, min(2, config.batch_size))
    for start in range(0, len(rows), batch_size):
        batch_index = start // batch_size
        batch_path = generation_dir / f"batch_{batch_index:05d}.jsonl"
        marker_path = batch_path.with_suffix(".complete.json")
        expected_rows = rows[start:start + batch_size]
        expected_ids = [str(row["prompt_id"]) for row in expected_rows]
        if batch_path.exists() or marker_path.exists():
            if not batch_path.is_file() or not marker_path.is_file():
                raise ValueError(f"INCOMPLETE_GENERATION_BATCH: {batch_path}")
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            saved_rows = read_jsonl(batch_path)
            if (marker.get("sha256") != sha256_file(batch_path) or marker.get("prompt_ids") != expected_ids
                    or marker.get("identity") != stable_digest(identity)):
                raise ValueError(f"GENERATION_BATCH_CHECKSUM_OR_ID_MISMATCH: {batch_path}")
            for row in saved_rows: records_by_id[str(row["prompt_id"])] = row
            continue

        # Load E2's clean FP32 model only after all cohort and receipt checks passed.
        if "sampler" not in locals():
            os.environ["HF_HUB_OFFLINE"] = "1"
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
    """Calibrate SAR and randomized-gate lambdas against the frozen E1 contexts."""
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
        "sar_core_sha256": sha256_file(Path(__file__).with_name("sar_core.py")),
        "sar_pipeline_sha256": sha256_file(Path(__file__)),
        "cli_sha256": sha256_file(Path(__file__).with_name("main_radioactive_sar.py")),
        "calibration_keys": len(calibration_keys),
        "calibration_contexts": len(residuals), "mean_KL_target": .005, "p99_KL_max": .05,
        "random_gate_seed": 2026120301, "lambda_max": 2.0}
    if identity["source_commit"] is None:
        raise ValueError("KLRD_RS_SOURCE_COMMIT_UNRESOLVED: refuse to calibrate without pinning checkout")
    identity_path = calibration_dir / "identity.json"
    if identity_path.exists():
        verify_run_identity(json.loads(identity_path.read_text(encoding="utf-8")), identity)
    atomic_json(identity_path, identity)
    calibration_path = calibration_dir / "calibration.json"
    distribution_path = calibration_dir / "private_distribution.npz"
    if calibration_path.exists() or distribution_path.exists():
        if not calibration_path.is_file() or not distribution_path.is_file():
            raise ValueError("INCOMPLETE_CALIBRATION_ARTIFACTS: preserve them for inspection; use a new run folder")
        cached = _load_verified_calibration(out)
        if cached.get("identity") != identity:
            raise ValueError("CALIBRATION_CHECKSUM_OR_IDENTITY_MISMATCH")
        return cached

    if not torch.cuda.is_available():
        raise RuntimeError("GPU_UNAVAILABLE: calibration requires the frozen Qwen FP32 readout; no CPU substitute")
    os.environ["HF_HUB_OFFLINE"] = "1"
    adapter = E2ModelAdapter(E2Config())
    readout = adapter.readout(frozen["P"], frozen["Q"])
    readout_hash = _verify_teacher_readout(root, adapter, readout)
    directions_np = np.asarray([frozen["L"] @ key for key in calibration_keys], dtype=np.float64)
    all_a, all_b = [], []
    for direction in directions_np:
        per_a, per_b = [], []
        for start in range(0, len(residuals), 4):
            rows = torch.as_tensor(residuals[start:start + 4], device=readout.weight.device,
                                   dtype=readout.weight.dtype)
            direction_tensor = torch.as_tensor(direction, device=rows.device, dtype=rows.dtype)
            stats = directional_statistics(readout, rows, direction_tensor)
            per_a.extend(stats["a"].double().cpu().tolist())
            per_b.extend(stats["b"].double().cpu().tolist())
        all_a.append(per_a); all_b.append(per_b)
    a_values, b_values = np.asarray(all_a), np.asarray(all_b)
    reference = fit_gate_reference(a_values.reshape(-1), b_values.reshape(-1))
    weights = np.asarray(context_strength(a_values, b_values, reference["r_ref"], reference["a_floor"]))
    random_values = np.random.default_rng(2026120301).choice(weights.reshape(-1), size=weights.size, replace=True).reshape(weights.shape)

    def calibrate(gate_weights):
        trace = []
        def evaluate(value):
            values = _evaluate_contextual_kl(readout, residuals, directions_np, gate_weights,
                                             value, readout.weight.device, chunk=4)
            x = np.asarray(values, dtype=np.float64)
            trace.append({"lambda": float(value), "mean_KL_q_p0": float(x.mean()),
                          "p99_KL_q_p0": float(np.quantile(x, .99))})
            return values
        value, search_trace = choose_lambda(evaluate, target=.005, p99_max=.05,
                                            max_lambda=2.0, iterations=24)
        final = trace[-1]
        return float(value), search_trace, final

    sar_lambda, sar_trace, sar_kl = calibrate(weights)
    random_lambda, random_trace, random_kl = calibrate(random_values)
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
        "w": _describe(weights), "random_gate_w": _describe(random_values),
        "lambda_sar": sar_lambda, "sar_KL": sar_kl, "sar_search_trace": sar_trace,
        "lambda_random_gate": random_lambda, "random_gate_KL": random_kl,
        "random_gate_search_trace": random_trace,
        "KL_direction": "KL(q||p0)", "mean_KL_target": 0.005, "p99_KL_max": 0.05,
        "random_gate_seed": 2026120301,
        "policy": "SAR is a teacher-only logit-space allocation hypothesis; no student detectability tuning.",
    }
    _write_npz(distribution_path, a=a_values, b=b_values, w_sar=weights,
               w_random_gate=random_values)
    result["private_distribution_sha256"] = sha256_file(distribution_path)
    atomic_json(calibration_path, result)
    result["calibration_sha256"] = sha256_file(calibration_dir / "calibration.json")
    atomic_json(calibration_dir / "calibration.receipt.json", result)
    del adapter, readout
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result
