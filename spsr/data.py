"""Frozen SPSR cohort selection reusing SAR's existing prompt loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sar_pipeline import (atomic_json, atomic_jsonl, prepare_cohorts, read_jsonl,
                         sha256_file, stable_digest, _load_e1_calibration_prompts,
                         _id_aliases, _prompt_key, validate_prompt_splits,
                         load_verified_cohorts)


def prepare_spsr_cohorts(repo_root: str | Path, output: str | Path,
                         train_prompts_path: str | Path | None = None,
                         eval_prompts_path: str | Path | None = None,
                         calibration_count: int = 512) -> dict[str, list[dict[str, Any]]]:
    root, out = Path(repo_root).resolve(), Path(output).resolve()
    # A new carrier run imports the already frozen cohort files from its SPSR
    # source experiment. They are independently verified here, so a server
    # without the original private KLRD bundle can still run the continuation.
    cohort_dir = out / "cohorts"
    calibration_path = cohort_dir / "spsr_calibration.jsonl"
    calibration_manifest_path = cohort_dir / "spsr_calibration_manifest.json"
    if (cohort_dir / "manifest.json").is_file() and calibration_path.is_file() and calibration_manifest_path.is_file():
        train, validation, evaluation = load_verified_cohorts(out)
        calibration = read_jsonl(calibration_path)
        manifest = json.loads(calibration_manifest_path.read_text(encoding="utf-8"))
        if (len(calibration) != int(calibration_count)
                or manifest.get("count") != len(calibration)
                or manifest.get("calibration_rows_sha256") != stable_digest(calibration)
                or manifest.get("cohort_manifest_sha256") != sha256_file(cohort_dir / "manifest.json")):
            raise ValueError("SPSR_IMPORTED_CALIBRATION_COHORT_RECEIPT_MISMATCH")
        audit = validate_prompt_splits(train, validation, evaluation, calibration)
        if manifest.get("disjoint_audit") != audit:
            raise ValueError("SPSR_IMPORTED_COHORT_DISJOINT_AUDIT_MISMATCH")
        return {"train": train, "validation": validation, "evaluation": evaluation,
                "spsr_calibration": calibration}
    cohorts = prepare_cohorts(root, out, train_prompts_path, eval_prompts_path)
    selection_path = root / "experiment3_rs" / "run_001" / "private" / "full_selection.json"
    selection_receipt = root / "experiment3_rs" / "run_001" / "provenance" / "data_selection.json"
    if not selection_path.is_file() or not selection_receipt.is_file():
        raise ValueError("SPSR_E3_SELECTION_REQUIRED_FOR_DISJOINT_CALIBRATION")
    receipt = json.loads(selection_receipt.read_text(encoding="utf-8"))
    source_hash = sha256_file(selection_path)
    if receipt.get("selection_sha256") != source_hash:
        raise ValueError("SPSR_E3_SELECTION_RECEIPT_MISMATCH")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    e1_calibration, _ = _load_e1_calibration_prompts(root)
    occupied = cohorts["train"] + cohorts["validation"] + cohorts["evaluation"] + e1_calibration
    used_ids = {alias for row in occupied for alias in _id_aliases(row.get("prompt_id", ""))}
    used_text = {_prompt_key(row["prompt"], normalized=True) for row in occupied}
    calibration = []
    for row in selection.get("train", []):
        aliases = _id_aliases(row.get("prompt_id", ""))
        normalized = _prompt_key(row.get("prompt", ""), normalized=True)
        if not row.get("prompt") or aliases & used_ids or normalized in used_text:
            continue
        item = {"prompt_id": str(row["prompt_id"]), "prompt": row["prompt"], "split": "calibration"}
        calibration.append(item)
        used_ids.update(aliases)
        used_text.add(normalized)
        if len(calibration) == calibration_count:
            break
    if len(calibration) != calibration_count:
        raise ValueError(f"SPSR_CALIBRATION_PROMPT_COUNT: expected {calibration_count}, found {len(calibration)}")
    validate_prompt_splits(cohorts["train"], cohorts["validation"], cohorts["evaluation"], calibration)
    directory = out / "cohorts"
    path = directory / "spsr_calibration.jsonl"
    manifest = {"status": "FROZEN", "count": len(calibration),
        "source": "unused prompts from frozen E3 train selection",
        "source_sha256": source_hash,
        "calibration_rows_sha256": stable_digest(calibration),
        "excluded_e1_calibration_prompt_count": len(e1_calibration),
        "cohort_manifest_sha256": sha256_file(directory / "manifest.json"),
        "disjoint_audit": validate_prompt_splits(cohorts["train"], cohorts["validation"],
                                                  cohorts["evaluation"], calibration)}
    if not path.is_file() or not (directory / "spsr_calibration_manifest.json").is_file():
        atomic_jsonl(path, calibration)
        atomic_json(directory / "spsr_calibration_manifest.json", manifest)
    else:
        saved = json.loads((directory / "spsr_calibration_manifest.json").read_text(encoding="utf-8"))
        if saved != manifest or stable_digest(read_jsonl(path)) != manifest["calibration_rows_sha256"]:
            atomic_jsonl(path, calibration)
            atomic_json(directory / "spsr_calibration_manifest.json", manifest)
    cohorts["spsr_calibration"] = calibration
    return cohorts
