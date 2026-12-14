"""Small, self-contained GPU microbenchmark for SPSR teacher generation."""

from __future__ import annotations

import gc
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import inference
from .inference import SPSRDecoder, build_vllm_backend, load_teacher
from .pipeline import load_config


MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
PROMPTS = (
    "Explain why the sky appears blue during the day, using a simple analogy.",
    "Write a short Python function that checks whether a string is a palindrome.",
    "What are three practical ways a small city can reduce household food waste?",
    "Describe the difference between correlation and causation with an example.",
    "Suggest a two-day itinerary for visiting Kyoto that includes history and food.",
    "How does a lithium-ion battery store and release energy? Keep the explanation accessible.",
    "Draft a polite email asking a colleague to review a project proposal by Friday.",
    "A farmer has 18 apples and packs them equally into 6 boxes. Explain the result step by step.",
)
PROMPT_IDS = tuple(f"benchmark-{index + 1:02d}" for index in range(len(PROMPTS)))
SEED = 2026121401
KEY_SEED = 2026121402
BETA = 1.1845
BLOCK_SIZE = 32
CANDIDATE_COUNT = 8
MAX_NEW_TOKENS = 512
INFERENCE_BATCH_SIZE = 32
WARMUP_PROMPTS = 1
VLLM_GPU_MEMORY_UTILIZATION = 0.45


def make_synthetic_carrier(hidden_size: int, seed: int = KEY_SEED) -> dict[str, np.ndarray]:
    """Return deterministic, synthetic 32-D geometry and a Rademacher key."""
    if hidden_size < 32:
        raise ValueError("SPSR_BENCHMARK_HIDDEN_SIZE_MUST_BE_AT_LEAST_32")
    rng = np.random.default_rng(int(seed))
    gaussian = rng.standard_normal((hidden_size, 32))
    basis, _ = np.linalg.qr(gaussian, mode="reduced")
    for column in range(basis.shape[1]):
        pivot = int(np.argmax(np.abs(basis[:, column])))
        if basis[pivot, column] < 0:
            basis[:, column] *= -1.0
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=32)
    key = signs / np.sqrt(32.0)
    return {"basis": basis.astype(np.float64),
            "whitening": np.eye(32, dtype=np.float64),
            "feature_mean": np.zeros(hidden_size, dtype=np.float64),
            "key": key.astype(np.float64)}


def summarize_measurement(rows: list[dict[str, Any]], elapsed_seconds: float,
                          peak_allocated_bytes: int, peak_reserved_bytes: int,
                          stage_times: dict[str, float] | None = None) -> dict[str, Any]:
    response_count = len(rows)
    generated = sum(int(row.get("generated_token_count", 0)) for row in rows)
    visible = sum(int(row.get("visible_token_count", 0)) for row in rows)
    elapsed = float(elapsed_seconds)
    stage = {name: float((stage_times or {}).get(name, 0.0)) for name in
             ("candidate_generation", "feature_extraction", "candidate_selection")}
    return {"status": "OK", "response_count": response_count,
        "total_inference_seconds": elapsed,
        "mean_seconds_per_response": elapsed / response_count if response_count else None,
        "generated_output_tokens": generated, "visible_output_tokens": visible,
        "tokens_per_second": generated / elapsed if elapsed > 0 else None,
        "peak_gpu_memory_gb": int(peak_reserved_bytes) / 1e9,
        "peak_gpu_memory_allocated_gb": int(peak_allocated_bytes) / 1e9,
        "spsr_stage_seconds": stage}


def slowdown_percent(measured_seconds: float, clean_seconds: float) -> float | None:
    if clean_seconds <= 0:
        return None
    return (float(measured_seconds) / float(clean_seconds) - 1.0) * 100.0


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def _profile_spsr(decoder: SPSRDecoder, backend) :
    """Time the three SPSR stages around the real decoder implementation."""
    timings = {"candidate_generation": 0.0, "feature_extraction": 0.0,
               "candidate_selection": 0.0}

    def timed(stage: str, function):
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            result = function(*args, **kwargs)
            timings[stage] += time.perf_counter() - start
            return result
        return wrapped

    originals = []

    def patch(obj, name: str, stage: str) -> None:
        original = getattr(obj, name)
        originals.append((obj, name, original))
        setattr(obj, name, timed(stage, original))

    if backend is None:
        patch(inference, "_sample_candidates_batch", "candidate_generation")
    else:
        patch(backend, "generate_token_ids", "candidate_generation")
    patch(decoder.extractor, "standalone_continuation_features", "feature_extraction")
    patch(decoder, "_project_and_score", "candidate_selection")
    patch(inference, "select_candidate", "candidate_selection")
    try:
        yield timings
    finally:
        for obj, name, original in reversed(originals):
            setattr(obj, name, original)


def _requests(count: int) -> list[dict[str, Any]]:
    return [{"prompt": PROMPTS[index], "prompt_id": PROMPT_IDS[index],
             "seed": int(SEED)} for index in range(count)]


def _run_one(decoder: SPSRDecoder, beta: float, backend, label: str) -> dict[str, Any]:
    warmup_rows = _requests(WARMUP_PROMPTS)
    measured_rows = _requests(len(PROMPTS))
    _sync_cuda()
    try:
        decoder.generate_batch(warmup_rows, beta=beta,
                               inference_batch_size=INFERENCE_BATCH_SIZE)
        _sync_cuda()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        stage_times = None
        _sync_cuda()
        started = time.perf_counter()
        if beta == 0.0:
            rows = decoder.generate_batch(measured_rows, beta=0.0,
                                          inference_batch_size=INFERENCE_BATCH_SIZE)
        else:
            with _profile_spsr(decoder, backend) as stage_times:
                rows = decoder.generate_batch(measured_rows, beta=beta,
                                              inference_batch_size=INFERENCE_BATCH_SIZE)
        _sync_cuda()
        elapsed = time.perf_counter() - started
        allocated = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        reserved = int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0
        return summarize_measurement(rows, elapsed, allocated, reserved, stage_times)
    except Exception as exc:
        _sync_cuda()
        return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}


def _decoder(model, tokenizer, carrier, beta: float, backend=None) -> SPSRDecoder:
    return SPSRDecoder(model, tokenizer, carrier, carrier["key"], beta,
        block_size=BLOCK_SIZE, max_response_tokens=MAX_NEW_TOKENS,
        microbatch=128, inference_batch_size=INFERENCE_BATCH_SIZE,
        generation_backend=backend)


def _print_table(results: dict[str, dict[str, Any]]) -> None:
    clean_names = {"transformers": "clean_transformers", "vllm": "clean_vllm"}
    columns = ("Config", "Status", "Total s", "s/response", "Tokens/s", "Peak GB",
               "Slower %", "Candidate s", "Features s", "Selection s", "Error")
    rows = []
    order = ("clean_transformers", "spsr_transformers", "clean_vllm", "spsr_vllm")
    for name in order:
        value = results[name]
        backend = "vllm" if name.endswith("vllm") else "transformers"
        clean = results.get(clean_names[backend], {})
        status = value.get("status", "ERROR")
        metric = lambda key: (f"{value[key]:.3f}" if value.get(key) is not None else "n/a")
        slowdown = (slowdown_percent(value.get("total_inference_seconds", 0.0),
                    clean.get("total_inference_seconds", 0.0)) if name.startswith("spsr_")
                    and status == "OK" and clean.get("status") == "OK" else None)
        stage = value.get("spsr_stage_seconds", {})
        rows.append((name, status, metric("total_inference_seconds"),
            metric("mean_seconds_per_response"), metric("tokens_per_second"),
            metric("peak_gpu_memory_gb"), f"{slowdown:.1f}" if slowdown is not None else "n/a",
            f"{stage.get('candidate_generation', 0.0):.3f}" if status == "OK" and name.startswith("spsr_") else "n/a",
            f"{stage.get('feature_extraction', 0.0):.3f}" if status == "OK" and name.startswith("spsr_") else "n/a",
            f"{stage.get('candidate_selection', 0.0):.3f}" if status == "OK" and name.startswith("spsr_") else "n/a",
            value.get("error", "")))
    widths = [max(len(str(cell)) for cell in [columns[index], *(row[index] for row in rows)])
              for index in range(len(columns))]
    render = lambda cells: " | ".join(str(cell).ljust(widths[index]) for index, cell in enumerate(cells))
    print(render(columns))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(render(row))


def run_benchmark(output: str | Path | None = None) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("SPSR_BENCHMARK_REQUIRES_CUDA")
    config = load_config()
    if config["teacher"]["model_id"] != MODEL_ID or config["teacher"]["revision"] != MODEL_REVISION:
        raise ValueError("SPSR_BENCHMARK_TEACHER_CONFIG_MISMATCH")
    model, tokenizer, revision = load_teacher(config)
    carrier = make_synthetic_carrier(int(model.config.hidden_size))
    print(f"[SPSR benchmark] Teacher={MODEL_ID}@{revision}; prompts={len(PROMPTS)}; "
          f"beta={BETA}; candidates={CANDIDATE_COUNT}; block={BLOCK_SIZE}; max_tokens={MAX_NEW_TOKENS}",
          flush=True)

    results: dict[str, dict[str, Any]] = {}
    for name, beta in (("clean_transformers", 0.0), ("spsr_transformers", BETA)):
        print(f"[SPSR benchmark] Warming up {name} ({WARMUP_PROMPTS} prompt)", flush=True)
        decoder = _decoder(model, tokenizer, carrier, beta)
        results[name] = _run_one(decoder, beta, None, name)
        print(f"[SPSR benchmark] {name}: {results[name].get('status')}", flush=True)

    vllm_backend, vllm_error = build_vllm_backend(MODEL_ID, revision,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION, max_model_len=4096)
    if vllm_backend is None:
        error = f"vLLM initialization failed: {vllm_error}"
        results["clean_vllm"] = {"status": "ERROR", "error": error}
        results["spsr_vllm"] = {"status": "ERROR", "error": error}
        print(f"[SPSR benchmark] {error}; vLLM cases will be marked ERROR (no fallback)", flush=True)
    else:
        for name, beta in (("clean_vllm", 0.0), ("spsr_vllm", BETA)):
            print(f"[SPSR benchmark] Warming up {name} ({WARMUP_PROMPTS} prompt)", flush=True)
            decoder = _decoder(model, tokenizer, carrier, beta, vllm_backend)
            results[name] = _run_one(decoder, beta, vllm_backend, name)
            print(f"[SPSR benchmark] {name}: {results[name].get('status')}" +
                  (f" — {results[name]['error']}" if results[name].get("error") else ""),
                  flush=True)

    for name in ("spsr_transformers", "spsr_vllm"):
        clean_name = "clean_transformers" if name.endswith("transformers") else "clean_vllm"
        result, clean = results[name], results[clean_name]
        if result.get("status") == "OK" and clean.get("status") == "OK":
            result["slower_than_clean_percent"] = slowdown_percent(
                result["total_inference_seconds"], clean["total_inference_seconds"])

    output_path = (Path(output) if output else Path(__file__).resolve().parents[1] /
                   "radioactive_sar_runs" / "spsr_inference_benchmark" / "benchmark_results.json")
    report = {"schema": "spsr.teacher_inference_benchmark.v1",
        "status": "COMPLETE" if all(value.get("status") == "OK" for value in results.values()) else "PARTIAL",
        "model": {"id": MODEL_ID, "revision": revision},
        "synthetic_carrier": {"dimension": 32, "hidden_size": int(model.config.hidden_size),
            "key_seed": KEY_SEED, "beta": BETA, "calibration": False},
        "sampling": {"temperature": 1.0, "top_p": 1.0, "candidate_count": CANDIDATE_COUNT,
            "block_size": BLOCK_SIZE, "max_new_tokens": MAX_NEW_TOKENS,
            "inference_batch_size": INFERENCE_BATCH_SIZE, "seed": SEED},
        "prompts": [{"prompt_id": prompt_id, "prompt": prompt}
                    for prompt_id, prompt in zip(PROMPT_IDS, PROMPTS)],
        "warmup_prompts_per_configuration": WARMUP_PROMPTS,
        "vllm": {"requested": True, "gpu_memory_utilization": VLLM_GPU_MEMORY_UTILIZATION,
            "max_model_len": 4096, "fallback": False, "initialization_error": vllm_error},
        "gpu_memory_measurement": "torch.cuda peak allocated/reserved bytes; reserved is reported as peak_gpu_memory_gb",
        "results": results, "output": str(output_path.resolve())}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"\nResults saved to: {output_path}")
    _print_table(results)
    del vllm_backend, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main() -> int:
    try:
        run_benchmark()
        return 0
    except Exception as exc:
        output_path = Path(__file__).resolve().parents[1] / "radioactive_sar_runs" / \
            "spsr_inference_benchmark" / "benchmark_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = {"schema": "spsr.teacher_inference_benchmark.v1", "status": "ERROR",
                  "error": f"{type(exc).__name__}: {exc}", "results": {}}
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[SPSR benchmark] ERROR: {report['error']}", flush=True)
        print(f"[SPSR benchmark] Partial error report: {output_path}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
