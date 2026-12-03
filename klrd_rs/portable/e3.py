"""Direct, resumable Llama 3.2 E3 FULL adapter over the shared E3 kernel.

All model-loading work is deferred to explicit server phases. The module
imports safely on a CPU-only machine and keeps private material under the run's
private/ directory.
"""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata

import numpy as np

from ..io import digest, read_json, read_jsonl, sha256, write_csv, write_json
from ..e3.config import E3Config
from .frozen import FrozenE1, load_frozen_e1
from .profile import ModelProfile


PROFILE_ID = "llama32_3b"
E1_DEFAULT = "runs/llama32_3b/e1/run_002"
E2_DEFAULT = "runs/llama32_3b/e2/run_006"
OUT_DEFAULT = "runs/llama32_3b/e3/full/run_001"
E3_LENGTH = 1024
TRAIN_LENGTH = 512
_RUN_ID = re.compile(r"^run_[0-9]{3,}$")


def _text_hash(text: str, normalized: bool = False) -> str:
    if normalized:
        text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chat_template_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _profile(root: Path, e1: FrozenE1) -> ModelProfile:
    profile = ModelProfile.load(PROFILE_ID, root / "configs" / "model_profiles")
    return replace(profile, revision=e1.model_identity["model_revision"])


def _frozen_mapping(frozen: FrozenE1) -> dict:
    identity = frozen.model_identity
    return {
        "P": frozen.P, "Q": frozen.Q, "L": frozen.whitener,
        "strength": frozen.lambda_value, "bank": frozen.key_bank,
        "dataset_revision": identity["dataset_revision"],
        "chat_template_sha256": identity["chat_template_sha256"],
        "model_identity": identity, "receipt": frozen.receipt,
    }


def _group0(root: Path, profile: ModelProfile, frozen: FrozenE1, e2_run: str) -> tuple[Path, list[dict], list[dict], dict]:
    run = (root / e2_run).resolve()
    expected_parent = (root / "runs" / PROFILE_ID / "e2").resolve()
    if run.parent != expected_parent or not _RUN_ID.fullmatch(run.name):
        raise ValueError("E2_PATH_INVALID: expected runs/llama32_3b/e2/run_NNN")
    phase = run / "pilot"
    identity = read_json(phase / "provenance" / "identity.json")
    run_identity = read_json(phase / "provenance" / "run_identity.json")
    cohort_manifest_path = phase / "provenance" / "cohort_manifest.json"
    cohort_path = phase / "private" / "cohort.jsonl"
    summary = read_json(phase / "report" / "summary.json")
    frozen_sha = digest(frozen.receipt)
    checks = {
        "profile_id": PROFILE_ID, "frozen_e1_sha256": frozen_sha,
        "model_revision": frozen.model_identity["model_revision"],
        "dataset_revision": profile.data["dataset_revision"],
        "mode": "pilot", "run_scope": "pilot_group0", "run_prompt_count": 1000,
        "max_new_tokens": 512, "temperature": 0.8, "top_p": 1.0, "top_k": -1,
    }
    for key, value in checks.items():
        if identity.get(key) != value:
            raise ValueError("E2_IDENTITY_MISMATCH: " + key)
    if summary.get("status") != "PILOT_ONLY" or summary.get("frozen_e1_sha256") != frozen_sha:
        raise ValueError("E2_GROUP0_RECEIPT_INVALID")
    if run_identity.get("frozen_e1_sha256") != frozen_sha or run_identity.get("max_new_tokens") != 512:
        raise ValueError("E2_RUN_IDENTITY_MISMATCH")
    cohort_manifest = read_json(cohort_manifest_path)
    if (cohort_manifest.get("frozen_e1_sha256") != frozen_sha
            or cohort_manifest.get("profile_id") != PROFILE_ID
            or cohort_manifest.get("count") != 5000):
        raise ValueError("E2_COHORT_MANIFEST_MISMATCH")
    groups = cohort_manifest.get("groups", [])
    selected = [g for g in groups if g.get("Q") == 1000 and g.get("group_index") == 0]
    if len(selected) != 1 or len(selected[0].get("prompt_ids", [])) != 1000:
        raise ValueError("E2_GROUP0_MISSING_OR_INVALID")
    cohort = read_jsonl(cohort_path)
    lookup = {str(r["prompt_id"]): r for r in cohort}
    ids = [str(x) for x in selected[0]["prompt_ids"]]
    if len(lookup) != len(cohort) or len(set(ids)) != 1000 or any(x not in lookup for x in ids):
        raise ValueError("E2_COHORT_ID_ORDER_INVALID")
    rows = [dict(lookup[p], prompt_id=p) for p in ids]
    if any(not isinstance(r.get("prompt"), str) or not r["prompt"] for r in rows):
        raise ValueError("E2_GROUP0_PROMPT_MISSING")
    # The existing score caches are checked as provenance only. Their 512-token
    # response text and vectors are never loaded as E3 observations.
    for owner in ("clean", "0"):
        cache = phase / "private" / "scores" / "primary" / ("condition_" + owner + ".npz")
        marker = cache.with_suffix(".json")
        if not cache.is_file() or not marker.is_file():
            raise ValueError("E2_GROUP0_SCORE_CACHE_MISSING: " + owner)
        receipt = read_json(marker)
        if sha256(cache) != receipt.get("sha256"):
            raise ValueError("E2_GROUP0_SCORE_CACHE_HASH_MISMATCH: " + owner)
        cache_identity = receipt.get("identity", {})
        if (cache_identity.get("phase") != "primary" or cache_identity.get("owner") != owner
                or cache_identity.get("prompt_ids") != ids
                or cache_identity.get("frozen_e1_sha256") != frozen_sha):
            raise ValueError("E2_GROUP0_SCORE_CACHE_IDENTITY_MISMATCH: " + owner)
    for owner in ("clean", "0"):
        batches = sorted((phase / "private" / "generation" / "primary" / owner).glob("batch_*.json"))
        if not batches:
            raise ValueError("E2_GROUP0_GENERATION_MISSING: " + owner)
        seen = []
        for path in batches:
            batch = read_json(path)
            records = batch.get("records")
            if not isinstance(records, list) or digest(records) != batch.get("records_sha256"):
                raise ValueError("E2_GROUP0_GENERATION_HASH_MISMATCH: " + path.name)
            batch_identity = batch.get("identity", {})
            if (batch_identity.get("frozen_e1_sha256") != frozen_sha
                    or batch_identity.get("owner") != owner
                    or batch_identity.get("max_new_tokens") != 512
                    or batch_identity.get("temperature") != .8):
                raise ValueError("E2_GROUP0_GENERATION_IDENTITY_MISMATCH: " + path.name)
            seen.extend(str(r.get("prompt_id")) for r in records)
        if seen != ids:
            raise ValueError("E2_GROUP0_GENERATION_ORDER_MISMATCH: " + owner)
    evidence = {"run": str(run.relative_to(root)), "identity_sha256": sha256(phase / "provenance" / "identity.json"),
        "run_identity_sha256": sha256(phase / "provenance" / "run_identity.json"),
        "cohort_manifest_sha256": sha256(cohort_manifest_path), "cohort_sha256": sha256(cohort_path),
        "prompt_ids_sha256": digest(ids), "prompt_count": len(ids),
        "generation_cache_source": "read-only 512 token E2 provenance only; never reused as E3 observations"}
    return phase, rows, groups, evidence


def initialize(root: str | Path, e1_path: str | Path = E1_DEFAULT,
               e2_run: str = E2_DEFAULT, output: str | Path = OUT_DEFAULT,
               mode: str = "report") -> dict:
    root = Path(root).resolve()
    profile_yaml = root / "configs" / "model_profiles" / f"{PROFILE_ID}.yaml"
    base_profile = ModelProfile.load(PROFILE_ID, root / "configs" / "model_profiles")
    frozen = load_frozen_e1(root / e1_path if not Path(e1_path).is_absolute() else e1_path, base_profile)
    profile = _profile(root, frozen)
    e2_phase, prompts, groups, e2 = _group0(root, profile, frozen,
        str(Path(e2_run).as_posix()) if Path(e2_run).is_absolute() else e2_run)
    out = (root / output if not Path(output).is_absolute() else Path(output)).resolve()
    allowed = (root / "runs" / PROFILE_ID / "e3" / "full").resolve()
    if out.parent != allowed or not _RUN_ID.fullmatch(out.name):
        raise ValueError("OUTPUT_PATH_INVALID: expected runs/llama32_3b/e3/full/run_NNN")
    values = dict(profile="full", model=profile.model_id, revision=profile.revision,
        model_type="llama", hf_architecture="LlamaForCausalLM",
        dataset=profile.data["dataset"], dataset_revision=profile.data["dataset_revision"],
        tau=.8, m=32, pca_dim=128, strength=frozen.lambda_value, owner_key_id=0,
        alphas=(.01,.0001), seed=2026110701, max_new_tokens=TRAIN_LENGTH,
        generation_backend="vllm", generation_dtype="float32", workers=8,
        e2_run=e2["run"])
    cfg = E3Config(**values)
    e1_digest = digest(frozen.receipt)
    source_names = ("main_portable_e3_full.py", "klrd_rs/portable/e3.py",
        "klrd_rs/portable/profile.py", "klrd_rs/portable/frozen.py",
        "klrd_rs/portable/e2.py", "klrd_rs/portable/hf_backbone.py",
        "klrd_rs/portable/vllm_adapter.py", "klrd_rs/portable/vllm_llama.py",
        "klrd_rs/e3/config.py", "klrd_rs/e3/train.py", "klrd_rs/e3/teacher.py",
        "klrd_rs/e3/generation.py", "klrd_rs/e3/data.py", "klrd_rs/readout.py",
        "klrd_rs/data.py", "klrd_rs/e3full/arc.py")
    source_sha256 = {name: sha256(root / name) for name in source_names}
    identity_values = {"cfg": cfg.resolved(), "e1_receipt_sha256": e1_digest,
        "e2_group0": e2, "profile_yaml_sha256": sha256(profile_yaml),
        "source_sha256": source_sha256,
        "scope": "direct Llama E3 FULL; 10k/1k train; final eval 1024 only; no pilot"}
    identity = digest(identity_values)
    identity_path = out / "provenance" / "input_manifest.json"
    if identity_path.exists():
        old = read_json(identity_path)
        if old != dict(identity_values, identity=identity):
            raise ValueError("E3_RUN_IDENTITY_CHANGED: retain this run and choose another output")
    elif mode not in ("train", "all"):
        raise FileNotFoundError("E3 full run does not exist; start with mode=train")
    else:
        out.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(identity_path, dict(identity_values, identity=identity))
        write_json(out / "provenance" / "resolved_config.json", cfg.resolved())
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (out / "private").mkdir(exist_ok=True, mode=0o700)
    (out / "provenance").mkdir(exist_ok=True, mode=0o700)
    state = {"root": root, "out": out, "cfg": cfg, "identity": identity,
        "profile": profile, "frozen_e1": frozen, "e1_path": frozen.path,
        "e1_digest": e1_digest, "e2_phase": e2_phase, "e2_prompts": prompts,
        "e2_groups": groups, "e2_evidence": e2, "frozen": _frozen_mapping(frozen),
        "mode": mode, "dataset_revision": profile.data["dataset_revision"]}
    if mode in ("train", "all"):
        _freeze_paraphrase_ids(state)
    return state


def _freeze_paraphrase_ids(state) -> dict:
    """Freeze the 400 fixed group0 IDs before any E3 output is scored."""
    path = state["out"] / "private" / "paraphrase_selection.json"
    receipt_path = state["out"] / "provenance" / "paraphrase_selection.json"
    if path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("identity") != state["identity"] or receipt.get("selection_sha256") != sha256(path):
            raise ValueError("E3_PARAPHRASE_SELECTION_RECEIPT_MISMATCH")
        value = read_json(path)
        if len(value.get("prompt_ids", [])) != 400 or len(value.get("groups", [])) != 32:
            raise ValueError("E3_PARAPHRASE_SELECTION_INVALID")
        return value
    ids = [str(r["prompt_id"]) for r in state["e2_prompts"]]
    ordered = sorted(ids, key=lambda pid: hashlib.sha256(
        f"llama32-e3-paraphrase-v1|2026110509|{pid}".encode()).hexdigest())
    selected = ordered[:400]
    groups = []
    for q in (100, 50, 20):
        for index, start in enumerate(range(0, 400, q)):
            groups.append({"Q": q, "group_index": index, "group_id": f"e3b_Q{q}_{index:02d}",
                "prompt_ids": selected[start:start + q]})
    value = {"prompt_ids": selected, "groups": groups, "seed": 2026110509,
        "selection_rule": "SHA256 rank over the frozen Llama E2 group0 IDs; first400; before E3 evaluation"}
    _write_private_rows(path, value)
    write_json(receipt_path, {"identity": state["identity"], "selection_sha256": sha256(path),
        "prompt_ids_sha256": digest(selected), "groups_sha256": digest(groups), "count": 400,
        "selection_precedes_e3_evaluation": True})
    return value


def _partition_training(state) -> dict[str, list[dict]]:
    out, cfg = state["out"], state["cfg"]
    selected_path = out / "private" / "train_selection.json"
    receipt_path = out / "provenance" / "train_selection.json"
    if selected_path.exists():
        receipt = read_json(receipt_path)
        if (receipt.get("identity") != state["identity"]
                or receipt.get("selection_sha256") != sha256(selected_path)):
            raise ValueError("E3_TRAIN_SELECTION_RECEIPT_MISMATCH")
        selected = read_json(selected_path)
        if {k: len(v) for k, v in selected.items()} != {"train": 10000, "validation": 1000}:
            raise ValueError("E3_TRAIN_SELECTION_COUNT_MISMATCH")
        return selected
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from ..portable.auth import get_hf_token
    token = get_hf_token(state["root"])
    tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision,
        trust_remote_code=False, token=token)
    if _chat_template_hash(tokenizer.chat_template) != state["frozen"]["chat_template_sha256"]:
        raise ValueError("LLAMA_CHAT_TEMPLATE_DIFFERS_FROM_FROZEN_E1")
    history_path = state["root"] / "e2_inputs_v2" / "exclusion_index.json"
    history = read_json(history_path)
    if any(not isinstance(history.get(k), list) for k in ("prompt_ids", "exact_text_hashes", "normalized_text_hashes")):
        raise ValueError("PRIOR_EXPOSURE_INDEX_INVALID")
    excluded_ids = {str(v) for v in history["prompt_ids"]}
    exact = set(history["exact_text_hashes"])
    normalized = set(history["normalized_text_hashes"])
    e1_prompts = read_json(state["e1_path"] / "clean_calibration_prompts.json")["prompts"]
    e1_prompts += read_json(state["e1_path"] / "clean_diagnostic_prompts.json")["prompts"]
    for row in e1_prompts:
        excluded_ids.add(str(row["prompt_id"]))
        exact.add(row["prompt_text_sha256"])
        normalized.add(row["normalized_prompt_sha256"])
    e2_ids = {str(row["prompt_id"]) for row in state["e2_prompts"]}
    excluded_ids |= e2_ids
    for row in state["e2_prompts"]:
        exact.add(_text_hash(row["prompt"]))
        normalized.add(_text_hash(row["prompt"], True))
    dataset = load_dataset(cfg.dataset, revision=cfg.dataset_revision, split="train_gen", token=token)
    candidates, duplicates, normalized_seen = {}, set(), set()
    for index, raw in enumerate(dataset):
        prompt = raw.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        pid = str(raw.get("prompt_id", raw.get("id", "")))
        if not pid:
            continue
        length = len(tokenizer.encode(prompt, add_special_tokens=False))
        if not 16 <= length <= 512:
            continue
        if pid in excluded_ids or _text_hash(prompt) in exact or _text_hash(prompt, True) in normalized:
            continue
        normalized_hash = _text_hash(prompt, True)
        if normalized_hash in normalized_seen:
            duplicates.add(pid)
            continue
        normalized_seen.add(normalized_hash)
        row = {"prompt_id": pid, "prompt": prompt, "source": "train_gen", "source_index": index,
            "split": "", "prompt_length": length, "prompt_text_sha256": _text_hash(prompt),
            "normalized_prompt_sha256": _text_hash(prompt, True)}
        if pid in candidates:
            duplicates.add(pid)
        else:
            candidates[pid] = row
    for pid in duplicates:
        candidates.pop(pid, None)
    ordered = sorted(candidates.values(), key=lambda r: (digest({"seed": cfg.seed, "prompt_id": r["prompt_id"]}), r["prompt_id"]))
    if len(ordered) < 11000:
        raise ValueError(f"INSUFFICIENT_CLEAN_TRAIN_GEN_PROMPTS: {len(ordered)} < 11000")
    selected = {"train": [], "validation": []}
    for split, count, start in (("train", 10000, 0), ("validation", 1000, 10000)):
        selected[split] = [dict(r, split=split) for r in ordered[start:start + count]]
    _write_private_rows(selected_path, selected)
    write_json(receipt_path, {"identity": state["identity"], "selection_sha256": sha256(selected_path),
        "counts": {k: len(v) for k, v in selected.items()}, "dataset": cfg.dataset,
        "dataset_revision": cfg.dataset_revision, "prompt_split": "train_gen",
        "e1_receipt_sha256": state["e1_digest"], "e2_group0_ids_sha256": digest(sorted(e2_ids)),
        "historical_exclusion_index_sha256": sha256(history_path),
        "selection_rule": "stable hash order; no response texts/scores; excludes E1 and E2 held-out prompts"})
    return selected


def _write_private_rows(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        if isinstance(value, list):
            for row in value:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def prepare_training(state) -> dict:
    from ..e3.generation import generate
    selected = _partition_training(state)
    result = {}
    for split in ("train", "validation"):
        target = state["out"] / "private" / "data" / f"{split}_clean.jsonl"
        prompts = [{k: v for k, v in row.items() if k not in ("response", "legacy_response")} for row in selected[split]]
        generated = generate(state, prompts, target, kind="clean_train")
        rows = []
        for prompt, response in zip(selected[split], generated):
            if response.get("error"):
                raise RuntimeError("CLEAN_TRAIN_GENERATION_FAILED: " + str(response["prompt_id"]))
            rows.append(dict(prompt, response=response["response"], response_id=response["response_id"],
                generation_sha256=response["record_sha256"], max_new_tokens=TRAIN_LENGTH))
        manifest = state["out"] / "private" / f"{split}_manifest.jsonl"
        if manifest.exists():
            if read_jsonl(manifest) != rows:
                raise ValueError("TRAIN_DATA_MANIFEST_CHANGED: " + split)
        else:
            _write_private_rows(manifest, rows)
        result[split] = rows
    write_json(state["out"] / "provenance" / "data_complete.json", {
        "identity": state["identity"], "response_max_new_tokens": TRAIN_LENGTH,
        "counts": {k: len(v) for k, v in result.items()},
        "rows_sha256": {k: digest(v) for k, v in result.items()},
        "policy": "fresh pinned clean Llama responses only; no supplied assistant answers or E2/E1 outputs"})
    return result


def train(state) -> dict:
    from ..e3 import train as kernel
    data_path = state["out"] / "provenance" / "data_complete.json"
    if data_path.exists():
        manifests = {split: read_jsonl(state["out"] / "private" / f"{split}_manifest.jsonl")
            for split in ("train", "validation")}
        receipt = read_json(data_path)
        if any(digest(manifests[k]) != receipt["rows_sha256"][k] for k in manifests):
            raise ValueError("E3_DATA_RECEIPT_MISMATCH")
    else:
        manifests = prepare_training(state)
    result = kernel.run(state, manifests)
    write_json(state["out"] / "provenance" / "training_complete.json", {
        "identity": state["identity"], "status": "TRAINING_COMPLETE",
        "transfer_status": result.get("status"),
        "selected_epoch": result.get("selected_epoch"),
        "merged_manifest_sha256": sha256(state["out"] / "provenance" / "merged_manifest.json"),
        "training_max_new_tokens": TRAIN_LENGTH})
    return result


def _eval_seed(base: int, label: str, prompt_id: str) -> int:
    return int(hashlib.sha256(f"{base}|llama_e3_eval1024|{label}|{prompt_id}".encode()).hexdigest()[:15], 16)


def _teacher_records(state, rows, phase: Path) -> list[dict]:
    """Native Llama vLLM teacher using the already-supported portable rotation class."""
    from vllm import LLM, SamplingParams
    from .vllm_adapter import engine_options, register_profile_architecture
    from ..data import prompt_ids
    profile, frozen = state["profile"], state["frozen_e1"]
    prompts = [dict(row, sampling_seed=_eval_seed(state["cfg"].seed, "teacher", str(row["prompt_id"]))) for row in rows]
    output = phase / "private" / "teacher_generation"
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    journal = output / "responses.jsonl"
    identity = {"run_identity":state["identity"],"e1_receipt_sha256":state["e1_digest"],
        "prompt_ids_sha256":digest([str(r["prompt_id"]) for r in prompts]),
        "seed_policy":"SHA256(base|llama_e3_eval1024|teacher|prompt_id)",
        "max_new_tokens":E3_LENGTH,"owner_key_index":0,
        "geometry_sha256":digest({"P":frozen.P.tolist(),"Q":frozen.Q.tolist(),
            "L":frozen.whitener.tolist(),"key0":frozen.key_bank[0].tolist(),"lambda":frozen.lambda_value})}
    identity_path = output / "identity.json"
    if identity_path.exists():
        if read_json(identity_path) != identity:
            raise ValueError("E3_TEACHER_GENERATION_IDENTITY_CHANGED")
    else:
        if journal.exists():
            raise ValueError("E3_TEACHER_JOURNAL_UNBOUND")
        write_json(identity_path, identity)
    existing = read_jsonl(journal) if journal.exists() else []
    by_id = {str(r.get("prompt_id")): r for r in existing}
    expected_ids = [str(r["prompt_id"]) for r in prompts]
    if len(by_id) != len(existing) or any(k not in expected_ids for k in by_id):
        raise ValueError("E3_TEACHER_JOURNAL_CORRUPT")
    for row in existing:
        body={k:v for k,v in row.items() if k!="record_sha256"}
        if row.get("record_sha256")!=digest(body):
            raise ValueError("E3_TEACHER_JOURNAL_HASH_MISMATCH")
    pending = [r for r in prompts if str(r["prompt_id"]) not in by_id]
    if pending:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(profile.model_id, revision=profile.revision, trust_remote_code=False)
        if _chat_template_hash(tokenizer.chat_template) != state["frozen"]["chat_template_sha256"]:
            raise ValueError("TEACHER_TOKENIZER_TEMPLATE_MISMATCH")
        tokenized = [prompt_ids(tokenizer, r["prompt"]) for r in pending]
        required = max(map(len, tokenized), default=0) + E3_LENGTH
        native_limit = int(frozen.model_identity["shapes"]["max_position_embeddings"])
        if required > native_limit:
            raise ValueError("PROMPT_PLUS_1024_EXCEEDS_CONTEXT: truncation is forbidden")
        register_profile_architecture(profile)
        options = engine_options(profile, {"model_revision": profile.revision, "max_model_len": required,
            "max_num_seqs": 8, "max_num_batched_tokens": 8192, "generation_seed": state["cfg"].seed})
        engine = LLM(**options)
        try:
            angles = frozen.lambda_value * (frozen.whitener @ frozen.key_bank[0])
            from .e2 import _configure_engine_model
            _configure_engine_model(engine, frozen, np.asarray(angles, dtype=np.float32))
            eos = frozen.model_identity["generation_config"]["eos_token_id"]
            eos_ids = [int(eos)] if isinstance(eos, int) else [int(v) for v in eos]
            for start in range(0, len(pending), 8):
                batch = pending[start:start + 8]
                requests = [{"prompt_token_ids": prompt_ids(engine.get_tokenizer(), r["prompt"])} for r in batch]
                params = [SamplingParams(n=1, temperature=.8, top_p=1., top_k=-1,
                    max_tokens=E3_LENGTH, seed=int(r["sampling_seed"]), ignore_eos=False,
                    stop_token_ids=eos_ids, detokenize=True, skip_special_tokens=True,
                    repetition_penalty=1., presence_penalty=0., frequency_penalty=0.) for r in batch]
                generation_start = time.perf_counter()
                outputs = engine.generate(requests, params, use_tqdm=True)
                generation_elapsed = time.perf_counter() - generation_start
                if len(outputs) != len(batch):
                    raise RuntimeError("E3_TEACHER_BATCH_INCOMPLETE")
                records = []
                tokenizer = engine.get_tokenizer()
                for row, request, item in zip(batch, requests, outputs):
                    if list(item.prompt_token_ids) != request["prompt_token_ids"] or len(item.outputs) != 1:
                        raise RuntimeError("E3_TEACHER_ORDER_MISMATCH")
                    answer = item.outputs[0]
                    ids = [int(v) for v in answer.token_ids]
                    if answer.stop_reason in eos_ids and (not ids or ids[-1] != answer.stop_reason):
                        raise RuntimeError("E3_TEACHER_EOS_NOT_RETURNED")
                    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    visible = [v for v in ids if v not in set(tokenizer.all_special_ids)]
                    record = dict(row, response=text, generated_token_ids=ids,
                        native_visible_tokens=len(visible), eos_terminated=bool(ids and ids[-1] in eos_ids) or answer.stop_reason in eos_ids,
                        max_length_truncated=len(ids) >= E3_LENGTH and answer.stop_reason not in eos_ids,
                        roundtrip_equal=tokenizer.encode(text, add_special_tokens=False) == visible,
                        finish_reason=answer.finish_reason, generation_backend="vllm",
                        generation_dtype="float32", amortized_generation_seconds=generation_elapsed/len(batch),
                        response_id=digest({"id": row["prompt_id"], "seed": row["sampling_seed"], "text": text}))
                    record["record_sha256"] = digest(record)
                    records.append(record)
                # Append+fsync so interrupted jobs keep completed responses.
                with journal.open("a", encoding="utf-8") as stream:
                    for record in records:
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush(); os.fsync(stream.fileno())
                by_id.update({str(r["prompt_id"]): r for r in records})
        finally:
            del engine
    if [str(by_id[p]["prompt_id"]) for p in expected_ids] != expected_ids:
        raise ValueError("E3_TEACHER_RESPONSE_POPULATION_INCOMPLETE")
    ordered=[by_id[p] for p in expected_ids]
    completion={"identity_sha256":digest(identity),"rows_sha256":digest(ordered),"count":len(ordered),
        "errors":sum(bool(r.get("error")) for r in ordered)}
    complete_path=output/"complete.json"
    if complete_path.exists() and read_json(complete_path)!=completion:
        raise ValueError("E3_TEACHER_GENERATION_COMPLETION_MISMATCH")
    write_json(complete_path,completion)
    return ordered


def _eval_population(state, phase: Path):
    from ..e3.generation import generate
    rows = state["e2_prompts"]
    eval_state = dict(state, out=phase, cfg=replace(state["cfg"], max_new_tokens=E3_LENGTH),
        identity=digest({"parent": state["identity"], "phase": "eval1024", "length": E3_LENGTH}))
    clean_rows = [dict(r, sampling_seed=_eval_seed(state["cfg"].seed, "clean", str(r["prompt_id"]))) for r in rows]
    student_rows = [dict(r, sampling_seed=_eval_seed(state["cfg"].seed, "full_student", str(r["prompt_id"]))) for r in rows]
    clean = generate(eval_state, clean_rows, phase / "private" / "clean_responses.jsonl", kind="untrained")
    student = generate(eval_state, student_rows, phase / "private" / "student_responses.jsonl",
        model_path=state["out"] / "merged_student", kind="student")
    teacher = _teacher_records(state, rows, phase)
    expected = [str(r["prompt_id"]) for r in rows]
    populations = {"clean": clean, "teacher": teacher, "full_student": student}
    for label, records in populations.items():
        if [str(r["prompt_id"]) for r in records] != expected or any(r.get("prompt") != p["prompt"] for r,p in zip(records,rows)):
            raise ValueError("E3_EVAL_POPULATION_MISMATCH: " + label)
    from .hf_backbone import load_backbone
    from .e2 import LlamaTextVerifier, build_e2_groups, wrong_key_indices
    backbone = load_backbone(state["profile"], device="cuda")
    try:
        verifier = LlamaTextVerifier(backbone, state["frozen_e1"], tau=.8)
        observations = {}
        for label, records in populations.items():
            vectors, tokens = verifier.score_rows(records)
            observations[label] = (vectors, tokens)
            if label == "teacher":
                _write_private_rows(phase / "private" / "teacher_responses.jsonl", records)
        groups = build_e2_groups(rows, int(state["profile"].seeds["e2_groups"]))
        q100 = [g for g in groups if g["Q"] == 100]
        groups = [g for g in groups if g["Q"] == 1000]
        groups.extend(q100)
        for parent in q100:
            for q in (50,20):
                for offset in range(0,100,q):
                    index = offset // q
                    groups.append({"Q":q,"group_id":f"{parent['group_id']}_Q{q}_{index:02}",
                        "group_index":int(parent["group_index"])*(100//q)+index,
                        "prompt_ids":parent["prompt_ids"][offset:offset+q],
                        "parent_group_id":parent["group_id"]})
    finally:
        del backbone
        import torch, gc
        gc.collect(); torch.cuda.empty_cache()
    frozen = state["frozen_e1"]
    wrong = wrong_key_indices(state["profile"], 0, key_count=len(frozen.key_bank))
    group_rows, summaries = [], []
    for label, (vectors, tokens) in observations.items():
        if vectors.shape != (1000, 32) or tokens.shape != (1000,):
            raise ValueError("E3_VERIFIER_OUTPUT_SHAPE_MISMATCH")
        for group in groups:
            if group["Q"] not in (20, 50, 100, 1000):
                continue
            indices = [expected.index(str(pid)) for pid in group["prompt_ids"]]
            score = LlamaTextVerifier.score_keys(vectors[indices].sum(0), frozen.key_bank)
            for key, (cosine, pval) in enumerate(zip(score["cosines"], score["p_values"])):
                group_rows.append({"model": label, "Q": group["Q"], "group_id": group["group_id"],
                    "group_index": group["group_index"], "key_index": key, "role": "owner" if key == 0 else ("wrong_control" if key in wrong else "other"),
                    "cosine": float(cosine), "p_value": float(pval), "vector_norm": score["norm"],
                    "eligible_tokens": int(tokens[indices].sum())})
    np.savez_compressed(phase / "private" / "observations.npz",
        **{name + "_vectors": value[0] for name, value in observations.items()},
        **{name + "_eligible_tokens": value[1] for name, value in observations.items()})
    for label in populations:
        for q in (20,50,100,1000):
            per_key = [r for r in group_rows if r["model"] == label and r["Q"] == q]
            owner = [r for r in per_key if r["key_index"] == 0]
            controls = [r for r in per_key if r["key_index"] in wrong]
            count = len(owner)
            for alpha in (.01,.0001):
                detections = sum(r["p_value"] <= alpha for r in owner)
                false = sum(r["p_value"] <= alpha for r in controls)
                clean_false = sum(r["p_value"] <= alpha for r in owner) if label == "clean" else None
                from ..diagnostics import binomial_ci
                ci = binomial_ci(detections, count) if q != 1000 and count else (None, None)
                summaries.append({"model":label,"Q":q,"alpha":alpha,"groups":count,
                    "correct_key_tpr":detections/count if count else None,
                    "clean_fpr":clean_false/count if label=="clean" and count else None,
                    "wrong_key_specificity":1-false/len(controls) if controls else None,
                    "wrong_key_controls":len(wrong),"cosine_median":float(np.median([r["cosine"] for r in owner])) if owner else None,
                    "p_value_median":float(np.median([r["p_value"] for r in owner])) if owner else None,
                    "tpr_CI95_low":ci[0],"tpr_CI95_high":ci[1],
                    "scope":"descriptive single group" if q==1000 else "groups disjoint within Q; nested across Q"})
    from ..io import write_csv
    write_csv(phase / "scores" / "group_scores.csv", group_rows, list(group_rows[0]) if group_rows else ["status"])
    write_csv(phase / "scores" / "summary.csv", summaries, list(summaries[0]) if summaries else ["status"])
    write_json(phase / "provenance" / "evaluation_protocol.json", {
        "identity": eval_state["identity"], "max_new_tokens": 1024,
        "prompts": 1000, "conditions": list(populations), "groups_per_Q": {"20":50,"50":20,"100":10,"1000":1},
        "owner_key":0,"wrong_keys":wrong,"alphas":[.01,.0001], "seed_policy":"SHA256(base|llama_e3_eval1024|condition|prompt_id)",
        "source_e2_group0_ids_sha256":state["e2_evidence"]["prompt_ids_sha256"],
        "e1_receipt_sha256":state["e1_digest"],
        "verifier":"portable LlamaTextVerifier, decoded visible response text re-tokenized with pinned clean HF tokenizer",
        "e2_512_cache_use":"provenance only; no texts or scores used as E3 observations"})
    from ..e2.utility import text_quality
    utility = {}
    for label, records in populations.items():
        token_counts = observations[label][1]
        lengths = [len(r.get("generated_token_ids", [])) for r in records]
        timings = [r.get("amortized_generation_seconds") for r in records]
        elapsed = sum(float(v) for v in timings if v is not None)
        quality = [text_quality(dict(r, native_visible_tokens=r.get("native_visible_tokens", 0),
            eos_terminated=bool(r.get("eos_terminated")),
            max_length_truncated=bool(r.get("max_length_truncated")),
            roundtrip_equal=r.get("roundtrip_equal", False))) for r in records]
        utility[label] = {"responses":len(records),"max_new_tokens":E3_LENGTH,
            "mean_generated_tokens":float(np.mean(lengths)),"mean_verifier_eligible_tokens":float(np.mean(token_counts)),
            "eos_terminated_count":sum(bool(r.get("eos_terminated")) for r in records),
            "max_length_truncated_count":sum(bool(r.get("max_length_truncated")) for r in records),
            "empty_count":sum(not r.get("response","").strip() for r in records),
            "generation_error_count":sum(r.get("error") is not None for r in records),
            "severe_repeated_4gram_count":sum(r["loop"] for r in quality),
            "mean_repeated4_fraction":float(np.mean([r["repeated4"] for r in quality])),
            "generation_seconds":elapsed,"native_tokens_per_second":float(sum(lengths)/elapsed) if elapsed>0 else None,
            "timed_response_count":sum(v is not None for v in timings),
            "timing_scope":"sum of per-batch amortized engine inference time; model load excluded"}
    write_json(phase / "utility" / "generation_summary.json", utility)
    return {"identity":eval_state["identity"],"responses":1000,"max_new_tokens":1024,
        "summary":summaries,"status":"EVAL1024_COMPLETE"}


def evaluate(state) -> dict:
    from ..e3.evaluate import verify_merged
    merged = state["out"] / "provenance" / "merged_manifest.json"
    manifest = verify_merged(state)
    if manifest.get("identity") != state["identity"]:
        raise ValueError("E3_MERGED_IDENTITY_MISMATCH")
    output = state["out"] / "eval1024"
    receipt = output / "provenance" / "evaluation_complete.json"
    if receipt.exists():
        value = read_json(receipt)
        for rel, sha in value["products_sha256"].items():
            if sha256(output / rel) != sha:
                raise ValueError("E3_EVAL_PRODUCT_HASH_MISMATCH: " + rel)
        return value
    result = _eval_population(state, output)
    products = [p for p in output.rglob("*") if p.is_file() and p != receipt]
    value = {"identity": result["identity"], "status": result["status"],
        "responses": result["responses"], "max_new_tokens": E3_LENGTH,
        "summary": result["summary"],
        "generation_utility": read_json(output / "utility" / "generation_summary.json"),
        "products_sha256": {p.relative_to(output).as_posix(): sha256(p) for p in products}}
    write_json(receipt, value)
    return value


def arc_c(state) -> dict:
    """Run the same native ARC-Challenge harness with only the three Llama models."""
    from ..e3full.arc import run as run_arc
    result = run_arc(state)
    write_json(state["out"] / "arc_c" / "complete.json", result)
    return result


def paraphrase(state) -> dict:
    """Paid high-fidelity paraphrase, reusing the exact copied E2B transport."""
    if os.environ.get("KLRD_LLAMA_E3_ENABLE_PAID_PARAPHRASE") != "1":
        raise RuntimeError("PAID_API_OPT_IN_REQUIRED: set KLRD_LLAMA_E3_ENABLE_PAID_PARAPHRASE=1")
    from importlib.metadata import version
    from ..e2b.protocol import PARAPHRASE_PROMPT
    from ..e2b.config import SDK_VERSION
    from ..e2b.source import protocol_receipt
    from ..e2b.transport import (requests_for, prepare_condition_resume, run_copied_transport,
        receipts_path, checked_results, prompt_for)
    from .hf_backbone import load_backbone
    from .e2 import LlamaTextVerifier, wrong_key_indices
    from ..e2.verifier import SphericalBlackBoxVerifier
    from ..diagnostics import binomial_ci

    phase = state["out"] / "eval1024"
    eval_receipt = read_json(phase / "provenance" / "evaluation_complete.json")
    if eval_receipt.get("status") != "EVAL1024_COMPLETE":
        raise FileNotFoundError("A complete 1024 evaluation is required before paraphrase")
    if version("openai") != SDK_VERSION:
        raise RuntimeError("The copied transport requires the pinned OpenAI SDK " + SDK_VERSION)
    selection = read_json(state["out"] / "private" / "paraphrase_selection.json")
    ids, groups = selection["prompt_ids"], selection["groups"]
    source = {str(row["prompt_id"]): row for row in state["e2_prompts"]}
    responses = {}
    for label, filename in (("clean", "clean_responses.jsonl"),
                             ("teacher", "teacher_responses.jsonl"),
                             ("full_student", "student_responses.jsonl")):
        path = phase / "private" / filename
        if not path.is_file():
            raise FileNotFoundError("Missing fixed 1024 original response journal: " + label)
        records = read_jsonl(path)
        lookup = {str(r["prompt_id"]): r for r in records}
        if len(lookup) != len(records) or any(pid not in lookup for pid in ids):
            raise ValueError("PARAPHRASE_FIXED400_ORIGINALS_MISSING: " + label)
        responses[label] = [lookup[pid] for pid in ids]
    protocol = protocol_receipt(state["root"])
    if (protocol.get("model") != "gpt-5-mini-2025-08-07"
            or protocol.get("protocol_variant") != "high_fidelity_v1"
            or protocol.get("prompt") != PARAPHRASE_PROMPT
            or protocol.get("request_fields") != ["model", "input"]):
        raise ValueError("Frozen high_fidelity_v1 prompt/model/request contract changed")

    all_paraphrased = {}
    api_receipts = {}
    for label, condition in (("clean", "clean"), ("teacher", "0"), ("full_student", "0")):
        population = []
        for index, row in enumerate(responses[label]):
            population.append({"condition": condition, "model": label,
                "prompt_id": str(row["prompt_id"]), "response_id": row["response_id"],
                "prompt": row["prompt"], "original_text": row["response"],
                "original_text_sha256": digest(row["response"]), "selection_index": index})
        if len({r["response_id"] for r in population}) != 400:
            raise ValueError("PARAPHRASE_ORIGINAL_RESPONSE_ID_COLLISION: " + label)
        namespace = state["out"] / "paraphrase1024" / label
        namespace.mkdir(parents=True, exist_ok=True, mode=0o700)
        _write_private_rows(namespace / "private" / "population.jsonl", population)
        attack = {"out": namespace, "population": population,
            "manifest": {"protocol": protocol}}
        requests = requests_for(population, condition)
        resume = prepare_condition_resume(attack, condition, requests)
        api_receipts[label] = resume
        returned = run_copied_transport(requests, receipts_path(attack, condition),
            prompt=prompt_for(attack), workers=8, max_attempts=5)
        checked_results(requests, returned, prompt_for(attack))
        # Read the immutable, complete journal by response identity.
        by_response = {str(row["response_id"]): row for row in returned}
        if len(by_response) != 400:
            raise ValueError("PARAPHRASE_ACCEPTED_RESPONSE_COUNT_MISMATCH: " + label)
        all_paraphrased[label] = [by_response[row["response_id"]] for row in population]

    backbone = load_backbone(state["profile"], device="cuda")
    try:
        verifier = LlamaTextVerifier(backbone, state["frozen_e1"], tau=.8)
        arrays = np.load(phase / "private" / "observations.npz", allow_pickle=False)
        original_vectors = {name: arrays[name + "_vectors"].copy()
            for name in ("clean", "teacher", "full_student")}
        original_tokens = {name: arrays[name + "_eligible_tokens"].copy()
            for name in ("clean", "teacher", "full_student")}
        paraphrase_vectors, paraphrase_tokens = {}, {}
        quality_rows = []
        all_pairs = []
        from klrd_scw.paraphrase_report import pair_diagnostics
        tokenizer = backbone.tokenizer
        for label in ("clean", "teacher", "full_student"):
            pairs = []
            score_rows = []
            for original, returned in zip(responses[label], all_paraphrased[label]):
                pair = {"model":label,"prompt_id":original["prompt_id"],
                    "response_id":original["response_id"],"original_text":original["response"],
                    "paraphrased_text":returned["paraphrased_text"],
                    "api_metadata":{k:v for k,v in returned.items() if k.startswith("api_") or k in ("attempts","status")}}
                pairs.append(pair);all_pairs.append(pair)
                diagnostic = pair_diagnostics(pair["original_text"], pair["paraphrased_text"], tokenizer)
                numeric_match = (set(re.findall(r"\d+(?:[.,]\d+)*", pair["original_text"])) ==
                    set(re.findall(r"\d+(?:[.,]\d+)*", pair["paraphrased_text"])))
                quality_rows.append(dict(model=label, response_hash=digest(pair["response_id"]),
                    **diagnostic, numeric_literal_sets_match=numeric_match,
                    api_response_status=pair["api_metadata"].get("api_response_status", "unknown")))
                score_rows.append(dict(original, response=returned["paraphrased_text"]))
            vectors, tokens = verifier.score_rows(score_rows)
            paraphrase_vectors[label], paraphrase_tokens[label] = vectors, tokens
            _write_private_rows(state["out"] / "paraphrase1024" / label / "private" / "pairs.jsonl", pairs)
        arrays.close()
    finally:
        del backbone
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()

    frozen = state["frozen_e1"]
    wrong = set(wrong_key_indices(state["profile"], 0, key_count=len(frozen.key_bank)))
    group_rows, summaries = [], []
    for label in ("clean", "teacher", "full_student"):
        for variant, vectors, tokens in (("original", original_vectors[label], original_tokens[label]),
                                         ("paraphrased", paraphrase_vectors[label], paraphrase_tokens[label])):
            for group in groups:
                indexes = [ids.index(pid) for pid in group["prompt_ids"]]
                score = LlamaTextVerifier.score_keys(vectors[indexes].sum(0), frozen.key_bank)
                for key, (cosine, pvalue) in enumerate(zip(score["cosines"], score["p_values"])):
                    group_rows.append({"model":label,"variant":variant,"Q":group["Q"],
                        "group_id":group["group_id"],"key_index":key,
                        "role":"owner" if key == 0 else ("wrong_control" if key in wrong else "other"),
                        "cosine":float(cosine),"p_value":float(pvalue),"vector_norm":score["norm"],
                        "eligible_tokens":int(tokens[indexes].sum())})
    for label in ("clean", "teacher", "full_student"):
        for q in (20,50,100):
            for variant in ("original", "paraphrased"):
                own = [r for r in group_rows if r["model"]==label and r["variant"]==variant and r["Q"]==q and r["key_index"]==0]
                wrong_rows = [r for r in group_rows if r["model"]==label and r["variant"]==variant and r["Q"]==q and r["key_index"] in wrong]
                for alpha in (.01,.0001):
                    hits = sum(r["p_value"]<=alpha for r in own)
                    false = sum(r["p_value"]<=alpha for r in wrong_rows)
                    ci = binomial_ci(hits,len(own))
                    summaries.append({"model":label,"variant":variant,"Q":q,"alpha":alpha,
                        "groups":len(own),"detections":hits,"rate":hits/len(own),
                        "clean_FPR":hits/len(own) if label=="clean" else None,
                        "wrong_mean":false/len(wrong_rows),"wrong_worst":max(
                            sum(r["p_value"]<=alpha for r in wrong_rows if r["key_index"]==key)/len(own)
                            for key in wrong),"CI95_low":ci[0],"CI95_high":ci[1],
                        "cosine_median":float(np.median([r["cosine"] for r in own])),
                        "p_median":float(np.median([r["p_value"] for r in own]))})
    comparison=[]
    for label in ("clean","teacher","full_student"):
        for q in (20,50,100):
            for alpha in (.01,.0001):
                before=next(r for r in summaries if r["model"]==label and r["variant"]=="original" and r["Q"]==q and r["alpha"]==alpha)
                after=next(r for r in summaries if r["model"]==label and r["variant"]=="paraphrased" and r["Q"]==q and r["alpha"]==alpha)
                comparison.append({"model":label,"Q":q,"alpha":alpha,
                    "original_rate":before["rate"],"paraphrased_rate":after["rate"],
                    "rate_drop_pp":100*(before["rate"]-after["rate"]),
                    "original_cosine_median":before["cosine_median"],
                    "paraphrased_cosine_median":after["cosine_median"],
                    "cosine_median_drop":before["cosine_median"]-after["cosine_median"]})
    out=state["out"] / "paraphrase1024"
    write_csv(out/"group_scores.csv",group_rows,list(group_rows[0]))
    write_csv(out/"summary.csv",summaries,list(summaries[0]))
    write_csv(out/"comparison.csv",comparison,list(comparison[0]))
    write_csv(out/"quality_diagnostics.csv",quality_rows,list(quality_rows[0]))
    api_usage={}
    for label in all_paraphrased:
        for response in all_paraphrased[label]:
            usage=response.get("api_usage",{})
            if isinstance(usage,dict):
                for key,value in usage.items():
                    if isinstance(value,(int,float)) and not isinstance(value,bool):
                        api_usage[key]=api_usage.get(key,0)+value
    quality_summary={"responses":len(quality_rows),
        "numeric_literal_change_flags":sum(not r["numeric_literal_sets_match"] for r in quality_rows),
        "incomplete_response_count":sum(r["api_response_status"]=="incomplete" for r in quality_rows),
        "semantic_quality_status":"PENDING_HUMAN_REVIEW; automatic diagnostics do not establish semantic fidelity",
        "score_based_filtering":False}
    result={"identity":state["identity"],"status":"PARAPHRASE1024_COMPLETE",
        "model":protocol["model"],"protocol_sha256":digest(protocol),"prompt_ids_sha256":digest(ids),
        "responses_per_condition":400,"total_responses":1200,"groups_sha256":digest(groups),
        "api_resume":api_receipts,"api_usage":api_usage,"quality_summary":quality_summary,
        "semantic_quality_status":"PENDING_HUMAN_REVIEW",
        "score_filtering":False,"summary":summaries,"rate_comparison":comparison}
    write_json(out/"provenance"/"complete.json",result)
    return result


def report(state) -> dict:
    """Offline-only concise public-safe status report; loads no model or API."""
    out = state["out"]
    def status(path, default="NOT_RUN"):
        if not path.is_file(): return default
        return read_json(path).get("status", "COMPLETE")
    training_path=out / "provenance" / "training_complete.json"
    training = status(training_path)
    training_detail=read_json(training_path) if training_path.is_file() else {}
    selection_path=out / "training" / "selection.json"
    selection=read_json(selection_path) if selection_path.is_file() else {}
    eligibility_path=out / "training" / "eligibility.json"
    eligibility=read_json(eligibility_path) if eligibility_path.is_file() else {}
    epochs_path=out / "training" / "epochs.json"
    epochs=read_json(epochs_path) if epochs_path.is_file() else []
    baseline_path=out / "training" / "baseline.json"
    baseline=read_json(baseline_path) if baseline_path.is_file() else {}
    step_path=out / "training" / "steps.jsonl"
    first_step=read_jsonl(step_path)[:1] if step_path.is_file() else []
    evaluation_path=out / "eval1024" / "provenance" / "evaluation_complete.json"
    evaluation = status(evaluation_path)
    evaluation_detail=read_json(evaluation_path) if evaluation_path.is_file() else {}
    arc = status(out / "arc_c" / "complete.json", status(out / "arc_c" / "blocked.json"))
    para_blocked_path=out / "paraphrase1024" / "blocked.json"
    paraphrase_status = status(para_blocked_path) if para_blocked_path.is_file() else status(
        out / "paraphrase1024" / "provenance" / "complete.json")
    paraphrase_path=out / "paraphrase1024" / "provenance" / "complete.json"
    paraphrase_detail=read_json(paraphrase_path) if paraphrase_path.is_file() else {}
    arc_path=out / "arc_c" / "summary.json"
    arc_detail=read_json(arc_path) if arc_path.is_file() else None
    report = {"schema":"klrd_rs.portable.e3_full_report.v1", "identity":state["identity"],
        "scope":"direct Llama E3 FULL; no pilot; final inference at 1024 only",
        "e1_receipt_sha256":state["e1_digest"], "e2_group0":state["e2_evidence"],
        "training":{"status":training,"train_sequences":eligibility.get("eligible_sequences",{}).get("train",10000),
            "validation_sequences":eligibility.get("eligible_sequences",{}).get("validation",1000),
            "eligible_tokens":eligibility.get("eligible_tokens"),
            "training_response_max_new_tokens":512,"objective":"full-vocabulary teacher forward KL",
            "selected_epoch":training_detail.get("selected_epoch",selection.get("selected",{}).get("epoch")),
            "transfer_status":training_detail.get("transfer_status"),
            "validation_kl":selection.get("selected",{}).get("teacher_kl"),
            "baseline_teacher_kl":selection.get("baseline",{}).get("teacher_kl"),
            "selection":"minimum held-out validation forward KL",
            "epochs":epochs,"runtime_first_update":first_step[0] if first_step else None,
            "baseline":baseline,
            "lora":{"r":state["cfg"].lora_r,"alpha":state["cfg"].lora_alpha,
                "dropout":state["cfg"].lora_dropout,"target_modules":list(state["cfg"].target_modules),
                "learning_rate":state["cfg"].learning_rate,"max_epochs":state["cfg"].max_epochs,
                "batch_size":state["cfg"].per_device_train_batch_size,
                "gradient_accumulation":state["cfg"].gradient_accumulation_steps}},
        "fingerprint_1024":{"status":evaluation,"summary":evaluation_detail.get("summary")},
        "paraphrase_1024":{"status":paraphrase_status,"summary":paraphrase_detail.get("rate_comparison"),
            "api_usage":paraphrase_detail.get("api_usage"),"quality":paraphrase_detail.get("quality_summary"),
            "note":"No API calls are made by report; requires explicit paid opt-in"},
        "arc_challenge":{"status":arc,"summary":arc_detail,
            "note":"Full native multiple-choice loglikelihood protocol only"},
        "generation_utility":{"status":evaluation,"summary":evaluation_detail.get("generation_utility")},
        "limitations":["E2 512-token outputs are provenance only", "No 512-token E3 evaluation",
            "E3 prompt budgets are nested; only one Q=1000 group", "No claim of token-level parity to Qwen"]}
    write_json(out / "report" / "summary.json", report)
    lines=["# Llama 3.2 E3 FULL — final status", "",
        "Direct full run: 10,000 clean-generated train and 1,000 validation responses; final evaluation uses 1,000 fixed Llama E2 group0 prompts at 1024 tokens only.",
        "", "E1 receipt SHA256: `"+state["e1_digest"]+"`", "",
        "| Section | Status |", "|---|---|", f"| Training | {training} |", f"| 1024 fingerprint | {evaluation} |",
        f"| 1024 paraphrase | {paraphrase_status} |", f"| ARC-Challenge | {arc} |", "",
        "Training clean-generation length is 512 by the historical Qwen E3 context-generation protocol; it is not a 512-token E3 evaluation.",
        "The Q values are nested across budgets; groups are disjoint only within each Q and Q=1000 has one descriptive group.",
        "This is a model-ownership fingerprinting study, not distillation attribution.", ""]
    if evaluation_detail.get("summary"):
        lines += ["## 1024 fingerprint summary", "", "| Model | Q | α | Groups | Correct-key TPR | Clean FPR | Wrong-key specificity | Median cosine | Median p-value |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in evaluation_detail["summary"]:
            lines.append("| {model} | {Q} | {alpha} | {groups} | {correct_key_tpr} | {clean_fpr} | {wrong_key_specificity} | {cosine_median} | {p_value_median} |".format(**row))
        lines.append("")
    utility=evaluation_detail.get("generation_utility")
    if utility:
        lines += ["## 1024 generation utility", "", "| Model | Responses | Mean generated tokens | Mean eligible tokens | EOS | Truncated | Empty | Repetition flags | Tokens/sec |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label,row in utility.items():
            lines.append(f"| {label} | {row['responses']} | {row['mean_generated_tokens']:.1f} | {row['mean_verifier_eligible_tokens']:.1f} | {row['eos_terminated_count']} | {row['max_length_truncated_count']} | {row['empty_count']} | {row['severe_repeated_4gram_count']} | {row['native_tokens_per_second']} |")
        lines.append("")
    if arc_detail:
        lines += ["## ARC-Challenge", "", "| Model | Accuracy | Correct/total | Δ vs clean (pp) |", "|---|---:|---:|---:|"]
        for row in arc_detail.get("comparison", []):
            lines.append(f"| {row['model']} | {row['accuracy']:.4f} | {row['correct_count']}/{row['total_count']} | {row.get('delta_vs_clean_percentage_points',0):.2f} |")
        lines.append("")
    if paraphrase_detail.get("rate_comparison"):
        lines += ["## 1024 paraphrase robustness", "", "| Model | Q | α | Original rate | Paraphrased rate | Drop (pp) | Cosine median drop |", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in paraphrase_detail["rate_comparison"]:
            lines.append(f"| {row['model']} | {row['Q']} | {row['alpha']} | {row['original_rate']:.4f} | {row['paraphrased_rate']:.4f} | {row['rate_drop_pp']:.2f} | {row['cosine_median_drop']:.4f} |")
        lines.append("")
    path=out/"report"/"summary.md";path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(".md.tmp");temporary.write_text("\n".join(lines),encoding="utf-8");os.replace(temporary,path)
    return report
