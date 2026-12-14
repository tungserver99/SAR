"""Frozen-model loading, clean candidate sampling and text-only feature scoring."""

from __future__ import annotations

import hashlib
import inspect
import sys
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

from .carrier import transform_features
from .feature_extractor import MiddleLayerFeatureExtractor, partition_blocks
from .generator import select_candidate


def deterministic_seed(seed: int, *parts: Any) -> int:
    payload = "|".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7FFFFFFF


def chat_prompt_ids(tokenizer, prompt: str) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise ValueError("SPSR_CHAT_TEMPLATE_OUTPUT_MISSING_INPUT_IDS")
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, tuple):
        encoded = list(encoded)
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError("SPSR_CHAT_TEMPLATE_EXPECTED_ONE_PROMPT")
        encoded = encoded[0]
    try:
        return [int(token) for token in encoded]
    except (TypeError, ValueError) as exc:
        raise ValueError("SPSR_CHAT_TEMPLATE_OUTPUT_INVALID_INPUT_IDS") from exc


def teacher_inference_dtype(bf16_supported: bool | None = None) -> torch.dtype:
    """Choose BF16 when the active accelerator supports it, otherwise FP16."""
    if bf16_supported is None:
        bf16_supported = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    return torch.bfloat16 if bf16_supported else torch.float16


def _legacy_cache(cache):
    if hasattr(cache, "to_legacy_cache"):
        return cache.to_legacy_cache()
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return tuple((layer.keys, layer.values) for layer in layers
                     if getattr(layer, "keys", None) is not None and
                     getattr(layer, "values", None) is not None)
    return tuple(cache)


def _cache_object(cache):
    """Convert expanded legacy tensor views to the Cache API used by Transformers 5.x."""
    if not isinstance(cache, tuple):
        return cache
    try:
        from transformers.cache_utils import DynamicCache
        converter = getattr(DynamicCache, "from_legacy_cache", None)
        if converter is not None:
            try:
                return converter(cache)
            except (AttributeError, TypeError, ValueError):
                pass
        try:
            return DynamicCache(ddp_cache_data=cache)
        except TypeError:
            return cache
    except (ImportError, TypeError, ValueError):
        return cache


def _output_cache(output):
    cache = getattr(output, "cache", None)
    if cache is None:
        cache = getattr(output, "past_key_values", None)
    if cache is None:
        raise RuntimeError("SPSR_MODEL_OUTPUT_MISSING_KV_CACHE")
    return cache


def _repeat_cache_view(cache, count: int):
    """Expand a single-row KV cache as zero-copy candidate views."""
    result = []
    for key, value in _legacy_cache(cache):
        if key.shape[0] != 1 or value.shape[0] != 1:
            raise ValueError("SPSR_OPTIMIZED_CACHE_EXPECTS_SINGLE_PROMPT")
        result.append((key.expand(int(count), *key.shape[1:]),
                       value.expand(int(count), *value.shape[1:])))
    return tuple(result)


def _select_cache_row(cache, index: int):
    """Materialize only the selected candidate's cache for the next block."""
    return tuple((key[index:index + 1].contiguous(), value[index:index + 1].contiguous())
                 for key, value in _legacy_cache(cache))


def load_teacher(config: dict[str, Any]):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("SPSR_REQUIRES_CUDA_FOR_TEACHER_INFERENCE")
    model_id, revision = config["teacher"]["model_id"], config["teacher"]["revision"]
    print(f"[SPSR benchmark] Loading tokenizer {model_id}@{revision}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    dtype = teacher_inference_dtype()
    print(f"[SPSR benchmark] Loading model weights with {dtype}; this may download several GB",
          flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
        torch_dtype=dtype, attn_implementation="sdpa", trust_remote_code=False)
    print("[SPSR benchmark] Weights loaded on host; moving model to CUDA", flush=True)
    model = model.to("cuda").eval()
    print("[SPSR benchmark] Model is on CUDA; freezing weights", flush=True)
    model.requires_grad_(False)
    resolved = getattr(model.config, "_commit_hash", None)
    if resolved and resolved != revision:
        raise ValueError("SPSR_TEACHER_REVISION_MISMATCH")
    return model, tokenizer, resolved or revision


def load_student(model_id: str, revision: str, lora_adapter: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("SPSR_REQUIRES_CUDA_FOR_STUDENT_INFERENCE")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=False).to("cuda").eval()
    if lora_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_adapter, is_trainable=False).eval()
    model.requires_grad_(False)
    return model, tokenizer


class VLLMGenerationBackend:
    """Token-ID generation adapter; feature extraction remains in Transformers."""

    def __init__(self, llm, sampling_params_cls, lora_request=None):
        self.llm = llm
        self.sampling_params_cls = sampling_params_cls
        self.lora_request = lora_request

    def generate_token_ids(self, prefixes: list[list[int]], seeds: list[int], max_tokens: int,
                           temperature: float = 1.0, top_p: float = 1.0) -> list[list[int]]:
        if not prefixes or len(prefixes) != len(seeds):
            raise ValueError("SPSR_VLLM_REQUEST_SHAPE_INVALID")
        prompts = [{"prompt_token_ids": list(map(int, prefix))} for prefix in prefixes]
        parameters = [self.sampling_params_cls(temperature=float(temperature), top_p=float(top_p),
            max_tokens=int(max_tokens), n=1, seed=int(seed), detokenize=False)
            for seed in seeds]
        outputs = self.llm.generate(prompts, parameters, lora_request=self.lora_request, use_tqdm=False)
        if len(outputs) != len(prefixes):
            raise RuntimeError("SPSR_VLLM_OUTPUT_COUNT_MISMATCH")
        result = []
        for request in outputs:
            completions = getattr(request, "outputs", None)
            if not isinstance(completions, list) or len(completions) != 1:
                raise RuntimeError("SPSR_VLLM_EXPECTED_ONE_COMPLETION_PER_REQUEST")
            result.append([int(token) for token in completions[0].token_ids])
        return result


def build_vllm_backend(model_id: str, revision: str, gpu_memory_utilization: float = 0.45,
                       max_model_len: int = 8192, lora_adapter: str | None = None
                       ) -> tuple[VLLMGenerationBackend | None, str | None]:
    """Try initializing vLLM and return a concise fallback reason on any init failure."""
    try:
        from vllm import LLM, SamplingParams
        options = {"model": model_id, "revision": revision, "dtype": "bfloat16",
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": int(max_model_len), "enable_prefix_caching": True,
            "trust_remote_code": False}
        if lora_adapter:
            options.update({"enable_lora": True, "max_lora_rank": 128})
        llm = LLM(**options)
        request = None
        if lora_adapter:
            from vllm.lora.request import LoRARequest
            request = LoRARequest("spsr_student", 1, str(lora_adapter))
        return VLLMGenerationBackend(llm, SamplingParams, request), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _sample_candidates(model, tokenizer, prefix_ids: list[int], count: int, max_tokens: int,
                       seed: int, temperature: float = 1.0, top_p: float = 1.0,
                       return_logps: bool = True) -> tuple[list[list[int]], list[float | None]]:
    if count < 1 or max_tokens < 1:
        raise ValueError("SPSR_GENERATION_SHAPE_INVALID")
    device = next(model.parameters()).device
    prompt = torch.as_tensor(prefix_ids, device=device, dtype=torch.long).reshape(1, -1)
    # `generate` expands a batch of one by `num_return_sequences` internally.
    input_ids = prompt.contiguous()
    attention_mask = torch.ones_like(input_ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("SPSR_TOKENIZER_NEEDS_PAD_OR_EOS")
    eos_id = tokenizer.eos_token_id
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask,
            do_sample=True, num_beams=1, num_return_sequences=count,
            max_new_tokens=max_tokens, temperature=temperature, top_p=top_p,
            pad_token_id=int(pad_id), eos_token_id=eos_id,
            use_cache=True, return_dict_in_generate=True, output_scores=return_logps)
    raw = outputs.sequences[:, input_ids.shape[1]:].detach()
    logps: list[float | None] = [None] * raw.shape[0]
    if return_logps and outputs.scores:
        alive = torch.ones(raw.shape[0], device=raw.device, dtype=torch.bool)
        totals = torch.zeros(raw.shape[0], device=raw.device, dtype=torch.float32)
        for position, logits in enumerate(outputs.scores):
            token = raw[:, position]
            valid = alive & ((token != int(pad_id)) | (eos_id is not None and int(pad_id) == int(eos_id)))
            totals += torch.log_softmax(logits.float(), dim=-1).gather(1, token[:, None]).squeeze(1) * valid
            if eos_id is not None:
                alive &= token != int(eos_id)
            else:
                alive &= token != int(pad_id)
        logps = totals.detach().cpu().tolist()
    sequences = raw.cpu().tolist()
    candidates = []
    for raw_tokens in sequences:
        tokens = []
        for token in map(int, raw_tokens):
            if token == int(pad_id) and token != eos_id:
                break
            tokens.append(token)
            if eos_id is not None and token == int(eos_id):
                break
        candidates.append(tokens)
    del outputs
    return candidates, logps


def _sample_candidates_batch(model, tokenizer, prefixes: list[list[int]], seeds: list[int],
                             max_tokens: int, temperature: float = 1.0, top_p: float = 1.0,
                             return_logps: bool = False) -> tuple[list[list[int]], list[float | None]]:
    """Sample one continuation per left-padded request, keeping row order stable."""
    if not prefixes or len(prefixes) != len(seeds) or max_tokens < 1:
        raise ValueError("SPSR_GENERATION_BATCH_SHAPE_INVALID")
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("SPSR_TOKENIZER_NEEDS_PAD_OR_EOS")
    width = max(map(len, prefixes))
    if width < 1:
        raise ValueError("SPSR_EMPTY_PROMPT_PREFIX")
    ids = torch.full((len(prefixes), width), int(pad_id), device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, tokens in enumerate(prefixes):
        if tokens:
            ids[row, width - len(tokens):] = torch.as_tensor(tokens, device=device, dtype=torch.long)
            mask[row, width - len(tokens):] = 1
    # A single request-order-derived RNG stream is stable for a fixed microbatch and protocol.
    rng_seed = deterministic_seed(0, "spsr-batch-rng-v1", *map(int, seeds))
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(rng_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(rng_seed)
        outputs = model.generate(input_ids=ids, attention_mask=mask,
            do_sample=True, num_beams=1, num_return_sequences=1,
            max_new_tokens=max_tokens, temperature=temperature, top_p=top_p,
            pad_token_id=int(pad_id), eos_token_id=eos_id, use_cache=True,
            return_dict_in_generate=True, output_scores=return_logps)
    raw = outputs.sequences[:, width:].detach()
    logps: list[float | None] = [None] * len(prefixes)
    if return_logps and outputs.scores:
        alive = torch.ones(raw.shape[0], device=raw.device, dtype=torch.bool)
        totals = torch.zeros(raw.shape[0], device=raw.device, dtype=torch.float32)
        for step, logits in enumerate(outputs.scores):
            token = raw[:, step]
            valid = alive & ((token != int(pad_id)) | (eos_id is not None and int(pad_id) == int(eos_id)))
            totals += torch.log_softmax(logits.float(), dim=-1).gather(1, token[:, None]).squeeze(1) * valid
            if eos_id is not None:
                alive &= token != int(eos_id)
            elif int(pad_id) != int(eos_id or -1):
                alive &= token != int(pad_id)
        logps = totals.detach().cpu().tolist()
    sequences = raw.cpu().tolist()
    candidates = []
    for row in sequences:
        tokens = []
        for token in map(int, row):
            if token == int(pad_id) and token != eos_id:
                break
            tokens.append(token)
            if eos_id is not None and token == int(eos_id):
                break
        candidates.append(tokens)
    del outputs
    return candidates, logps


def _decode_row(tokenizer, tokens: list[int], prompt: str, prompt_id: str,
                elapsed: float, sampling: dict[str, Any], logp: float | None) -> dict[str, Any]:
    special = set(tokenizer.all_special_ids)
    visible = [token for token in tokens if token not in special]
    response = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    roundtrip = list(tokenizer.encode(response, add_special_tokens=False))
    eos = tokenizer.eos_token_id
    row = {"prompt_id": str(prompt_id), "prompt": prompt, "response": response,
        "generated_token_count": len(tokens), "visible_token_count": len(visible),
        "eos_terminated": bool(tokens and eos is not None and tokens[-1] == eos),
        "truncated": len(tokens) >= int(sampling["max_new_tokens"]) and not
            (tokens and eos is not None and tokens[-1] == eos),
        "roundtrip_equal": visible == roundtrip, "elapsed_seconds": elapsed,
        "sampling": sampling}
    if logp is not None:
        row["clean_model_logp_sum"] = logp
    return row


def _chunks_with_oom_fallback(items: list[Any], requested: int, operation):
    """Run chunks and halve only after a CUDA OOM; successful earlier chunks remain local."""
    size = max(1, int(requested))
    outputs = []
    cursor = 0
    while cursor < len(items):
        chunk = items[cursor:cursor + size]
        try:
            outputs.extend(operation(chunk))
            cursor += len(chunk)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or size <= 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            new_size = max(1, size // 2)
            print(f"[SAR] SPSR CUDA OOM: retrying inference chunk at {new_size} requests (was {size})",
                  file=sys.stderr, flush=True)
            size = new_size
    return outputs


def clean_natural_response(model, tokenizer, prefix_ids: list[int], max_tokens: int, seed: int,
                           generation_backend: VLLMGenerationBackend | None = None) -> list[int]:
    if generation_backend is not None:
        return generation_backend.generate_token_ids([prefix_ids], [seed], max_tokens,
            temperature=1.0, top_p=1.0)[0]
    candidates, _ = _sample_candidates(model, tokenizer, prefix_ids, 1, max_tokens, seed,
                                       return_logps=False)
    return candidates[0]


class SPSRDecoder:
    def __init__(self, model, tokenizer, carrier: dict[str, Any], key: np.ndarray,
                 beta: float, block_size: int = 32, max_response_tokens: int = 512,
                 microbatch: int = 128, inference_batch_size: int = 32,
                 generation_backend: VLLMGenerationBackend | None = None):
        self.model, self.tokenizer = model, tokenizer
        self.carrier, self.key = carrier, np.asarray(key, dtype=np.float64)
        self.beta, self.block_size = float(beta), int(block_size)
        self.max_response_tokens, self.microbatch = int(max_response_tokens), int(microbatch)
        self.inference_batch_size = max(1, int(inference_batch_size))
        self.generation_backend = generation_backend
        self.top_p = 1.0
        self.extractor = MiddleLayerFeatureExtractor(model, tokenizer, microbatch=microbatch)
        if self.key.shape != (carrier["basis"].shape[1],):
            raise ValueError("SPSR_PRIVATE_KEY_DIMENSION_MISMATCH")
        device = next(model.parameters()).device
        self.basis_tensor = torch.as_tensor(carrier["basis"], dtype=torch.float32, device=device)
        self.whitening_tensor = torch.as_tensor(carrier["whitening"], dtype=torch.float32, device=device)
        self.feature_mean_tensor = torch.as_tensor(carrier["feature_mean"], dtype=torch.float32, device=device)
        self.key_tensor = torch.as_tensor(self.key, dtype=torch.float32, device=device)

    def _project_and_score(self, features: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
        centered = features.to(device=self.basis_tensor.device, dtype=torch.float32) - self.feature_mean_tensor
        projected = (centered @ self.basis_tensor) @ self.whitening_tensor.T
        scores = projected @ self.key_tensor
        scores = scores.masked_fill(~valid.to(device=scores.device, dtype=torch.bool), 0.0)
        return scores.detach().cpu().numpy()

    @torch.inference_mode()
    def generate(self, prompt: str, prompt_id: str, seed: int, beta: float | None = None) -> dict[str, Any]:
        active_beta = self.beta if beta is None else float(beta)
        if active_beta == 0.0:
            return self.generate_batch([{"prompt": prompt, "prompt_id": prompt_id, "seed": seed}], beta=0.0)[0]
        prompt_ids = chat_prompt_ids(self.tokenizer, prompt)
        generated: list[int] = []
        block_rng = np.random.default_rng(deterministic_seed(seed, prompt_id, "selection"))
        block_count = 0
        started = __import__("time").monotonic()
        while len(generated) < self.max_response_tokens:
            remaining = self.max_response_tokens - len(generated)
            limit = min(self.block_size, remaining)
            prefix = prompt_ids + generated
            candidates, _ = _sample_candidates(self.model, self.tokenizer, prefix,
                count=8, max_tokens=limit,
                seed=deterministic_seed(seed, prompt_id, "block", block_count), return_logps=False)
            if active_beta == 0.0:
                chosen = int(block_rng.integers(len(candidates)))
            else:
                prefixes = [prefix] * len(candidates)
                standalone, valid = self.extractor.standalone_continuation_features(
                    prefixes, candidates, return_device=True)
                scores = self._project_and_score(standalone, valid)
                chosen = select_candidate(scores, active_beta, block_rng)
            selected = candidates[chosen]
            generated.extend(selected)
            block_count += 1
            if not selected or (self.tokenizer.eos_token_id is not None and
                                int(self.tokenizer.eos_token_id) in selected):
                break
        visible = [token for token in generated if token not in set(self.tokenizer.all_special_ids)]
        response = self.tokenizer.decode(generated, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
        roundtrip = list(self.tokenizer.encode(response, add_special_tokens=False))
        token_count = len(visible)
        return {"prompt_id": str(prompt_id), "prompt": prompt, "response": response,
            "generated_token_count": len(generated), "visible_token_count": token_count,
            "block_count": block_count, "eos_terminated": bool(generated and
                self.tokenizer.eos_token_id is not None and generated[-1] == self.tokenizer.eos_token_id),
            "truncated": len(generated) >= self.max_response_tokens and not (generated and
                self.tokenizer.eos_token_id is not None and generated[-1] == self.tokenizer.eos_token_id),
            "roundtrip_equal": visible == roundtrip,
            "elapsed_seconds": __import__("time").monotonic() - started,
            "sampling": {"candidate_count": 8, "block_size": self.block_size,
                         "temperature": 1.0, "top_p": 1.0, "beta": active_beta}}

    @torch.inference_mode()
    def generate_batch(self, requests: list[dict[str, Any]], beta: float | None = None,
                       inference_batch_size: int | None = None) -> list[dict[str, Any]]:
        """Blockwise batched SPSR generation with per-request stopping and ordering."""
        active_beta = self.beta if beta is None else float(beta)
        if not requests:
            return []
        import time
        requested = max(1, int(inference_batch_size or self.microbatch))
        started = [time.monotonic() for _ in requests]
        prefixes = [chat_prompt_ids(self.tokenizer, str(r["prompt"])) for r in requests]
        if active_beta == 0.0:
            # Clean text is independent of the carrier: decode once with KV cache,
            # without candidate expansion, middle-layer extraction, or selection.
            def sample_clean_chunk(indices):
                prompts = [prefixes[index] for index in indices]
                seeds = [deterministic_seed(int(requests[index]["seed"]), requests[index]["prompt_id"],
                                            "direct-clean") for index in indices]
                if self.generation_backend is not None:
                    tokens = self.generation_backend.generate_token_ids(prompts, seeds,
                        self.max_response_tokens, temperature=1.0, top_p=1.0)
                else:
                    tokens, _ = _sample_candidates_batch(self.model, self.tokenizer, prompts, seeds,
                        self.max_response_tokens, temperature=1.0, top_p=1.0, return_logps=False)
                return [(index, token_ids) for index, token_ids in zip(indices, tokens)]
            clean_rows = _chunks_with_oom_fallback(list(range(len(requests))), requested,
                                                    sample_clean_chunk)
            by_index = {index: tokens for index, tokens in clean_rows}
            rows = []
            for index, request in enumerate(requests):
                sampling = {"candidate_count": 1, "temperature": 1.0, "top_p": 1.0,
                    "beta": 0.0, "max_new_tokens": self.max_response_tokens,
                    "inference_implementation": "spsr_direct_clean_v1",
                    "rng_protocol": "spsr-batch-rng-v1; deterministic request seeds, ordered inference chunks",
                    "configured_inference_batch_size": requested}
                row = _decode_row(self.tokenizer, by_index[index], str(request["prompt"]),
                    str(request["prompt_id"]), time.monotonic() - started[index], sampling, None)
                row["block_count"] = 1
                rows.append(row)
            return rows
        generated = [[] for _ in requests]
        blocks = [0] * len(requests)
        done = [False] * len(requests)
        logps = [0.0] * len(requests)
        selectors = [np.random.default_rng(deterministic_seed(int(r["seed"]), r["prompt_id"], "selection"))
                     for r in requests]
        while any(not value for value in done):
            active = [i for i in range(len(requests)) if not done[i]]
            if not active:
                break
            limits = [min(self.block_size, self.max_response_tokens - len(generated[i])) for i in active]
            valid_active = [i for i, limit in zip(active, limits) if limit > 0]
            if not valid_active:
                break
            outputs = []
            # Each chunk has a stable ordering; retry smaller chunks on CUDA OOM.
            def sample_chunk(indices):
                max_block = max(min(self.block_size, self.max_response_tokens - len(generated[i])) for i in indices)
                candidate_count = 1 if active_beta == 0.0 else 8
                tasks = [(i, candidate) for i in indices for candidate in range(candidate_count)]
                def sample_candidate_chunk(candidate_tasks):
                    owners, choices = zip(*candidate_tasks)
                    candidate_prefixes = [prefixes[i] + generated[i] for i in owners]
                    seeds = [deterministic_seed(int(requests[i]["seed"]), requests[i]["prompt_id"],
                        "beta-zero-block" if active_beta == 0.0 else "marked-candidate",
                        blocks[i], candidate) for i, candidate in candidate_tasks]
                    if self.generation_backend is not None:
                        candidates = self.generation_backend.generate_token_ids(candidate_prefixes,
                            seeds, max_block, temperature=1.0, top_p=1.0)
                        candidate_logps = [None] * len(candidates)
                    else:
                        candidates, candidate_logps = _sample_candidates_batch(self.model, self.tokenizer,
                            candidate_prefixes, seeds, max_block, temperature=1.0, top_p=1.0,
                            return_logps=False)
                    return list(zip(owners, choices, candidates, candidate_logps))
                sampled_candidates = _chunks_with_oom_fallback(tasks, requested, sample_candidate_chunk)
                by_owner: dict[int, list[tuple[list[int], float | None]]] = {i: [] for i in indices}
                for owner, _choice, candidate, logp in sampled_candidates:
                    by_owner[owner].append((candidate, logp))
                grouped = []
                for i in indices:
                    values = by_owner[i]
                    grouped.append((i, [item[0] for item in values], [item[1] for item in values]))
                return grouped
            prompts_per_chunk = max(1, requested // (1 if active_beta == 0.0 else 8))
            outputs = []
            for offset in range(0, len(valid_active), prompts_per_chunk):
                outputs.extend(sample_chunk(valid_active[offset:offset + prompts_per_chunk]))
            flat_for_features = [candidate for _, candidate_rows, _ in outputs
                                 for candidate in candidate_rows] if active_beta != 0.0 else []
            if flat_for_features:
                feature_vectors, feature_valid = self.extractor.standalone_continuation_features(
                    [prefixes[i] + generated[i] for i, candidates, _ in outputs for _candidate in candidates],
                    flat_for_features, return_device=True)
                projected = self._project_and_score(feature_vectors, feature_valid)
            feature_cursor = 0
            for i, candidate_rows, candidate_logps in outputs:
                limit = min(self.block_size, self.max_response_tokens - len(generated[i]))
                if active_beta == 0.0:
                    chosen = 0
                else:
                    scores = projected[feature_cursor:feature_cursor + len(candidate_rows)]
                    feature_cursor += len(candidate_rows)
                    chosen = select_candidate(scores, active_beta, selectors[i])
                selected = candidate_rows[chosen][:limit]
                generated[i].extend(selected)
                if candidate_logps[chosen] is not None:
                    logps[i] += float(candidate_logps[chosen])
                blocks[i] += 1
                eos = self.tokenizer.eos_token_id
                if not selected or (eos is not None and int(eos) in selected) or len(generated[i]) >= self.max_response_tokens:
                    done[i] = True
        rows = []
        for i, request in enumerate(requests):
            tokens = generated[i]
            candidate_count = 1 if active_beta == 0.0 else 8
            sampling = {"candidate_count": candidate_count, "block_size": self.block_size,
                "temperature": 1.0, "top_p": 1.0, "beta": 0.0,
                "inference_implementation": "spsr_batched_beta_zero_v1" if active_beta == 0.0 else "spsr_batched_marked_v1",
                "rng_protocol": "spsr-batch-rng-v1; deterministic request seeds, order-stable microbatches",
                "max_new_tokens": self.max_response_tokens,
                "configured_inference_batch_size": requested}
            sampling["beta"] = active_beta
            row = _decode_row(self.tokenizer, tokens, str(request["prompt"]),
                str(request["prompt_id"]), time.monotonic() - started[i], sampling,
                logps[i] if active_beta != 0.0 else None)
            row["block_count"] = blocks[i]
            rows.append(row)
        return rows


class OptimizedSPSRDecoder(SPSRDecoder):
    """SPSR decoder that prefills once and branches candidate KV views per block."""

    def __init__(self, *args, candidate_count: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_count = int(candidate_count)
        if self.candidate_count != 8:
            raise ValueError("SPSR_OPTIMIZED_CANDIDATE_COUNT_MUST_BE_8")

    @staticmethod
    def _model_step(model, token_ids, cache, attention_mask, position_ids, cache_position):
        cache_keyword = getattr(model, "_spsr_cache_keyword", None)
        if cache_keyword is None:
            try:
                parameters = inspect.signature(model.forward).parameters
                cache_keyword = "cache" if "cache" in parameters else "past_key_values"
            except (AttributeError, TypeError, ValueError):
                cache_keyword = "past_key_values"
            try:
                model._spsr_cache_keyword = cache_keyword
            except Exception:
                pass
        model_cache = _cache_object(cache) if cache_keyword == "cache" else cache
        options = {"input_ids": token_ids, cache_keyword: model_cache,
            "attention_mask": attention_mask, "position_ids": position_ids, "use_cache": True}
        try:
            return model(**options, cache_position=cache_position)
        except TypeError as exc:
            if "cache_position" not in str(exc):
                raise
            return model(**options)

    @torch.inference_mode()
    def generate_candidates_with_cache(self, base_cache, next_logits: torch.Tensor,
                                       base_attention_mask: torch.Tensor, max_tokens: int,
                                       seed: int):
        """Sample eight continuations in parallel and return each final KV state."""
        count = self.candidate_count
        device = next_logits.device
        cache = _repeat_cache_view(base_cache, count)
        logits = next_logits.expand(count, -1)
        past_length = int(base_attention_mask.shape[-1])
        masks = base_attention_mask.expand(count, -1)
        candidates: list[list[int]] = [[] for _ in range(count)]
        sampled_steps = []
        eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        pad = int(pad if pad is not None else (eos if eos is not None else 0))
        finished = torch.zeros(count, dtype=torch.bool, device=device)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] \
            if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            for _ in range(int(max_tokens)):
                probabilities = torch.softmax(logits.float(), dim=-1)
                if self.top_p < 1.0:
                    sorted_probs, sorted_indices = probabilities.sort(descending=True, dim=-1)
                    remove = sorted_probs.cumsum(dim=-1) - sorted_probs > self.top_p
                    sorted_probs.masked_fill_(remove, 0.0)
                    filtered = torch.zeros_like(probabilities).scatter(1, sorted_indices, sorted_probs)
                    probabilities = filtered / filtered.sum(dim=-1, keepdim=True)
                sampled = torch.multinomial(probabilities, num_samples=1).squeeze(1)
                sampled = torch.where(finished, torch.full_like(sampled, pad), sampled)
                active = ~finished
                sampled_steps.append(sampled)
                if eos is not None:
                    finished |= active & sampled.eq(int(eos))
                masks = torch.cat((masks, active.to(dtype=masks.dtype).unsqueeze(1)), dim=1)
                positions = (masks.cumsum(dim=-1) - 1)[:, -1:]
                token_ids = sampled.unsqueeze(1)
                cache_position = torch.arange(past_length, past_length + 1,
                                              device=device, dtype=torch.long)
                output = self._model_step(self.model, token_ids, cache, masks, positions,
                                          cache_position)
                cache = _legacy_cache(_output_cache(output))
                logits = output.logits[:, -1, :]
                past_length += 1
        generated = torch.stack(sampled_steps, dim=1).cpu().tolist() if sampled_steps else [[] for _ in range(count)]
        for row, tokens in enumerate(generated):
            for token in tokens:
                if eos is not None and int(token) == int(eos):
                    candidates[row].append(int(token))
                    break
                candidates[row].append(int(token))
        return candidates, cache, logits, masks

    @torch.inference_mode()
    def generate(self, prompt: str, prompt_id: str, seed: int,
                 beta: float | None = None) -> dict[str, Any]:
        import time
        active_beta = self.beta if beta is None else float(beta)
        if active_beta == 0.0:
            return super().generate_batch([{"prompt": prompt, "prompt_id": prompt_id,
                "seed": seed}], beta=0.0)[0]
        started = time.monotonic()
        device = next(self.model.parameters()).device
        prompt_ids = chat_prompt_ids(self.tokenizer, prompt)
        input_ids = torch.as_tensor(prompt_ids, device=device, dtype=torch.long).reshape(1, -1)
        attention_mask = torch.ones_like(input_ids)
        output = self.model(input_ids=input_ids, attention_mask=attention_mask,
                            use_cache=True, return_dict=True)
        base_cache = _legacy_cache(_output_cache(output))
        next_logits = output.logits[:, -1, :]
        generated: list[int] = []
        block_rng = np.random.default_rng(deterministic_seed(seed, prompt_id, "selection"))
        block_count = 0
        while len(generated) < self.max_response_tokens:
            limit = min(self.block_size, self.max_response_tokens - len(generated))
            candidates, candidate_cache, candidate_logits, candidate_masks = \
                self.generate_candidates_with_cache(base_cache, next_logits, attention_mask,
                    limit, deterministic_seed(seed, prompt_id, "block", block_count))
            prefixes = [prompt_ids + generated] * len(candidates)
            features, valid = self.extractor.standalone_continuation_features(
                prefixes, candidates, return_device=True)
            scores = self._project_and_score(features, valid)
            chosen = select_candidate(scores, active_beta, block_rng)
            selected = candidates[chosen]
            generated.extend(selected)
            block_count += 1
            if not selected or (self.tokenizer.eos_token_id is not None and
                                int(self.tokenizer.eos_token_id) in selected):
                break
            base_cache = _select_cache_row(candidate_cache, chosen)
            next_logits = candidate_logits[chosen:chosen + 1]
            attention_mask = candidate_masks[chosen:chosen + 1]
        special_ids = set(getattr(self.tokenizer, "all_special_ids", []))
        visible = [token for token in generated if token not in special_ids]
        response = self.tokenizer.decode(generated, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
        roundtrip = list(self.tokenizer.encode(response, add_special_tokens=False))
        eos = self.tokenizer.eos_token_id
        return {"prompt_id": str(prompt_id), "prompt": prompt, "response": response,
            "generated_token_count": len(generated), "visible_token_count": len(visible),
            "block_count": block_count, "eos_terminated": bool(generated and eos is not None and generated[-1] == eos),
            "truncated": len(generated) >= self.max_response_tokens and not
                (generated and eos is not None and generated[-1] == eos),
            "roundtrip_equal": visible == roundtrip,
            "elapsed_seconds": time.monotonic() - started,
            "sampling": {"candidate_count": self.candidate_count, "block_size": self.block_size,
                "temperature": 1.0, "top_p": 1.0, "beta": active_beta,
                "inference_implementation": "spsr_shared_prefix_kv_v1"}}

    @torch.inference_mode()
    def generate_batch(self, requests: list[dict[str, Any]], beta: float | None = None,
                       inference_batch_size: int | None = None) -> list[dict[str, Any]]:
        active_beta = self.beta if beta is None else float(beta)
        return [self.generate(str(row["prompt"]), str(row["prompt_id"]),
                    int(row["seed"]), beta=active_beta) for row in requests]


@torch.inference_mode()
def generate_student_response(model, tokenizer, prompt: str, prompt_id: str,
                              seed: int, max_tokens: int = 512,
                              temperature: float = .8, top_p: float = 1.0) -> dict[str, Any]:
    import time
    started = time.monotonic()
    prefix = chat_prompt_ids(tokenizer, prompt)
    candidates, logps = _sample_candidates(model, tokenizer, prefix, 1, max_tokens,
        deterministic_seed(seed, prompt_id, "student"), temperature=temperature, top_p=top_p)
    tokens = candidates[0]
    visible = [token for token in tokens if token not in set(tokenizer.all_special_ids)]
    response = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    roundtrip = list(tokenizer.encode(response, add_special_tokens=False))
    eos = tokenizer.eos_token_id
    return {"prompt_id": str(prompt_id), "prompt": prompt, "response": response,
        "generated_token_count": len(tokens), "visible_token_count": len(visible),
        "eos_terminated": bool(tokens and eos is not None and tokens[-1] == eos),
        "truncated": len(tokens) == max_tokens and not (tokens and eos is not None and tokens[-1] == eos),
        "roundtrip_equal": visible == roundtrip, "elapsed_seconds": time.monotonic() - started,
        "sampling": {"temperature": temperature,
        "top_p": top_p, "max_new_tokens": max_tokens}, "clean_model_logp_sum": logps[0]}


@torch.inference_mode()
def generate_student_responses_batch(model, tokenizer, prompts: list[dict[str, Any]],
                                     seed: int, max_tokens: int = 512,
                                     temperature: float = .8, top_p: float = 1.0,
                                     inference_batch_size: int = 16,
                                     generation_backend: VLLMGenerationBackend | None = None) -> list[dict[str, Any]]:
    """Generate one response per prompt with left-padded batched inference."""
    import time
    starts = time.monotonic()
    requests = [{"prompt": str(row["prompt"]), "prompt_id": str(row["prompt_id"]),
        "prefix": chat_prompt_ids(tokenizer, str(row["prompt"])),
        "seed": deterministic_seed(seed, row["prompt_id"], "student")} for row in prompts]
    def sample_chunk(chunk):
        if generation_backend is not None:
            candidates = generation_backend.generate_token_ids([item["prefix"] for item in chunk],
                [item["seed"] for item in chunk], max_tokens,
                temperature=temperature, top_p=top_p)
            logps = [None] * len(candidates)
        else:
            candidates, logps = _sample_candidates_batch(model, tokenizer,
                [item["prefix"] for item in chunk], [item["seed"] for item in chunk], max_tokens,
                temperature=temperature, top_p=top_p, return_logps=False)
        return [(item, tokens, logp) for item, tokens, logp in zip(chunk, candidates, logps)]
    sampled = _chunks_with_oom_fallback(requests, inference_batch_size, sample_chunk)
    if len(sampled) != len(requests):
        raise RuntimeError("SPSR_STUDENT_BATCH_OUTPUT_COUNT_MISMATCH")
    rows = []
    for item, tokens, logp in sampled:
        row = _decode_row(tokenizer, tokens, item["prompt"], item["prompt_id"],
            time.monotonic() - starts, {"temperature": temperature, "top_p": top_p,
            "max_new_tokens": max_tokens, "inference_implementation": "spsr_batched_student_v1",
            "generation_backend": "vllm" if generation_backend is not None else "transformers_hf",
            "rng_protocol": "spsr-batch-rng-v1; deterministic request seeds, order-stable microbatches",
            "configured_inference_batch_size": int(inference_batch_size)}, logp)
        rows.append(row)
    return rows


@torch.inference_mode()
def response_features(extractor: MiddleLayerFeatureExtractor, tokenizer, responses: list[str],
                      carrier: dict[str, Any], block_size: int = 32) -> tuple[np.ndarray, list[bool], list[int]]:
    token_rows = [list(map(int, tokenizer.encode(text, add_special_tokens=False))) for text in responses]
    blocks = [partition_blocks(tokens, block_size) for tokens in token_rows]
    flat = [block for row in blocks for block in row]
    if not flat:
        dimension = carrier["basis"].shape[1]
        return np.zeros((len(responses), dimension), dtype=np.float64), [not bool(x) for x in token_rows], [0] * len(responses)
    features, valid = extractor.standalone_block_features(flat)
    projected = transform_features(features.numpy(), carrier)
    projected[~valid.numpy()] = 0.0
    result, cursor, empty, counts = [], 0, [], []
    for token_row, row_blocks in zip(token_rows, blocks):
        count = len(row_blocks)
        if count:
            result.append(projected[cursor:cursor + count].mean(axis=0))
            cursor += count
        else:
            result.append(np.zeros(carrier["basis"].shape[1], dtype=np.float64))
        empty.append(not bool(token_row))
        counts.append(len(token_row))
    return np.asarray(result, dtype=np.float64), empty, counts


@torch.inference_mode()
def raw_response_block_features(extractor: MiddleLayerFeatureExtractor, tokenizer,
                                responses: list[str], block_size: int = 32
                                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[bool], list[int]]:
    """Extract carrier-independent block vectors, validity and response offsets."""
    token_rows = [list(map(int, tokenizer.encode(text, add_special_tokens=False))) for text in responses]
    blocks = [partition_blocks(tokens, block_size) for tokens in token_rows]
    flat = [block for row in blocks for block in row]
    if flat:
        features, valid = extractor.standalone_block_features(flat)
        feature_rows = features.detach().float().cpu().numpy()
        valid_rows = valid.detach().bool().cpu().numpy()
    else:
        feature_rows = np.zeros((0, int(extractor.model.config.hidden_size)), dtype=np.float32)
        valid_rows = np.zeros((0,), dtype=np.bool_)
    offsets = [0]
    for row_blocks in blocks:
        offsets.append(offsets[-1] + len(row_blocks))
    return (feature_rows, valid_rows, np.asarray(offsets, dtype=np.int64),
            [not bool(tokens) for tokens in token_rows], [len(tokens) for tokens in token_rows])
