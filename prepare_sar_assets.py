#!/usr/bin/env python3
"""Copy the receipt-pinned KLRD-RS runtime data into this standalone SAR folder.

Run on a machine that has the original KLRD_RS checkout:
    python prepare_sar_assets.py --source-root /path/to/KLRD_RS

The generated portable_bundle is intentionally ignored by Git because it
contains private/derived prompt artifacts. Transfer the whole SAR folder,
including portable_bundle, to the server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
BUNDLE_ROOT = PROJECT_ROOT / "portable_bundle"
PINNED_SOURCE_COMMIT = "b343334444aecce04d5af7db3640721ea34f6b23"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def git_head(root: Path) -> str | None:
    git_entry = root / ".git"
    if git_entry.is_dir(): git_dir = git_entry
    elif git_entry.is_file():
        match = re.match(r"gitdir:\s*(.+)", git_entry.read_text(encoding="utf-8").strip(), re.I)
        if not match: return None
        path = Path(match.group(1))
        git_dir = (root / path).resolve() if not path.is_absolute() else path.resolve()
    else: return None
    head = (git_dir / "HEAD").read_text(encoding="ascii").strip()
    if re.fullmatch(r"[0-9a-f]{40,64}", head, re.I): return head.lower()
    if not head.startswith("ref: "): return None
    ref = head[5:]
    ref_path = git_dir / ref
    if ref_path.is_file():
        value = ref_path.read_text(encoding="ascii").strip().lower()
        return value if re.fullmatch(r"[0-9a-f]{40,64}", value) else None
    packed = git_dir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="ascii").splitlines():
            if line.endswith(" " + ref):
                value = line.split(" ", 1)[0].lower()
                return value if re.fullmatch(r"[0-9a-f]{40,64}", value) else None
    return None


def copy_checked(source: Path, destination: Path, expected_sha: str | None = None) -> str:
    if not source.is_file(): raise FileNotFoundError(f"Missing required SAR asset: {source}")
    actual = sha256(source)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"SOURCE_ASSET_CHECKSUM_MISMATCH: {source}")
    if destination.exists():
        if not destination.is_file() or sha256(destination) != actual:
            raise ValueError(f"REFUSING_TO_OVERWRITE_CHANGED_BUNDLE_FILE: {destination}")
        return actual
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if sha256(destination) != actual: raise IOError(f"COPY_CHECKSUM_MISMATCH: {destination}")
    return actual


def vendor_manifest() -> dict[str, Any]:
    path = PROJECT_ROOT / "klrd_rs" / "VENDORED_SOURCE.json"
    if not path.is_file(): raise FileNotFoundError(f"Vendored KLRD provenance file missing: {path}")
    return read_json(path)


def prepare(source_root: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    if git_head(source_root) != PINNED_SOURCE_COMMIT:
        raise ValueError(f"KLRD_RS_COMMIT_MISMATCH: expected {PINNED_SOURCE_COMMIT} at {source_root}")

    vendor = vendor_manifest()
    if vendor.get("source_commit") != PINNED_SOURCE_COMMIT:
        raise ValueError("VENDORED_SOURCE_COMMIT_MISMATCH")
    vendor_root = PROJECT_ROOT / "klrd_rs"
    for relative, expected in vendor.get("python_files", {}).items():
        upstream, bundled = source_root / "klrd_rs" / relative, vendor_root / relative
        if sha256(upstream) != expected or sha256(bundled) != expected:
            raise ValueError(f"VENDORED_KLRD_SOURCE_CHANGED: {relative}")

    receipt_path = source_root / "e2_inputs_v2" / "source_receipt.json"
    anchor_text = (vendor_root / "e2" / "anchor.py").read_text(encoding="utf-8")
    receipt_match = re.search(r"RECEIPT_SHA256\s*=\s*['\"]([0-9a-f]{64})['\"]", anchor_text)
    if not receipt_match or sha256(receipt_path) != receipt_match.group(1):
        raise ValueError("FROZEN_E1_SOURCE_RECEIPT_MISMATCH")
    receipt = read_json(receipt_path)
    copied: dict[str, str] = {}
    for relative, metadata in receipt.get("files", {}).items():
        expected = metadata.get("sha256")
        copied[relative] = copy_checked(source_root / relative, BUNDLE_ROOT / relative, expected)
    copied["e2_inputs_v2/source_receipt.json"] = copy_checked(receipt_path, BUNDLE_ROOT / "e2_inputs_v2/source_receipt.json")

    input_manifest_path = source_root / "experiment1_rs_continuation" / "provenance" / "input_manifest.json"
    input_manifest = read_json(input_manifest_path)
    selection_sha = input_manifest.get("files", {}).get("calibration_selection.json", {}).get("sha256")
    calibration_selection = "inputs/calibration_selection.json"
    copied[calibration_selection] = copy_checked(source_root / calibration_selection,
        BUNDLE_ROOT / calibration_selection, selection_sha)

    additions = [
        "experiment1_rs_continuation/provenance/calibration_partitions.json",
        "experiment1_rs_continuation/provenance/strength_contexts.json",
        "experiment1_rs_continuation/private/cache/contexts_strength.npz",
        "experiment1_rs_continuation/private/cache/contexts_strength.complete.json",
        "continuation_inputs/manifest.json",
        "continuation_inputs/historical_run_manifest.json",
        "experiment1_rs_continuation/numerical/fp64_diagnostic.json",
        "experiment2_rs/run_012/private/prompts.jsonl",
        "experiment2_rs/run_012/provenance/prompt_manifest.json",
        "experiment3_rs/run_001/private/full_selection.json",
        "experiment3_rs/run_001/provenance/data_selection.json",
    ]
    for relative in additions:
        copied[relative] = copy_checked(source_root / relative, BUNDLE_ROOT / relative)

    calibration_manifest = read_json(BUNDLE_ROOT / "experiment1_rs_continuation" / "provenance" / "input_manifest.json")
    if copied[calibration_selection] != calibration_manifest["files"]["calibration_selection.json"]["sha256"]:
        raise ValueError("COPIED_CALIBRATION_SELECTION_RECEIPT_MISMATCH")
    e2_manifest_path = BUNDLE_ROOT / "experiment2_rs/run_012/provenance/prompt_manifest.json"
    if copied["experiment2_rs/run_012/private/prompts.jsonl"] != read_json(e2_manifest_path)["private_prompts_sha256"]:
        raise ValueError("COPIED_E2_PROMPT_RECEIPT_MISMATCH")
    e3_manifest_path = BUNDLE_ROOT / "experiment3_rs/run_001/provenance/data_selection.json"
    if copied["experiment3_rs/run_001/private/full_selection.json"] != read_json(e3_manifest_path)["selection_sha256"]:
        raise ValueError("COPIED_E3_SELECTION_RECEIPT_MISMATCH")

    bundle_manifest = {"schema": "sar.portable_assets.v1", "klrd_rs_source_commit": PINNED_SOURCE_COMMIT,
        "source_receipt_sha256": sha256(BUNDLE_ROOT / "e2_inputs_v2/source_receipt.json"),
        "files": copied}
    manifest_path = BUNDLE_ROOT / "sar_portable_assets.json"
    manifest_path.write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"status": "PORTABLE_ASSETS_READY", "bundle": str(BUNDLE_ROOT),
            "files": len(copied), "bytes": sum((BUNDLE_ROOT / name).stat().st_size for name in copied)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the SAR-only frozen artifact bundle from local KLRD-RS")
    parser.add_argument("--source-root", type=Path, default=PROJECT_ROOT.parent / "KLRD_RS",
        help="local KLRD_RS checkout at the pinned source commit; used only to prepare the bundle")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
