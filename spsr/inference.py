"""Frozen-model loading, clean candidate sampling and text-only feature scoring."""

from __future__ import annotations

import hashlib
import math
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


def load_teacher(config: dict[str, Any]):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("SPSR_REQUIRES_CUDA_FOR_TEACHER_INFERENCE")
    model_id, revision = config["teacher"]["model_id"], config["teacher"]["revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=False).to("cuda").eval()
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


def _sample_candidates(model, tokenizer, prefix_ids: list[int], count: int, max_tokens: int,
                       seed: int, temperature: float = 1.0, top_p: float = 1.0) -> tuple[list[list[int]], list[float]]:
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
            use_cache=True, return_dict_in_generate=True, output_scores=True)
    sequences = outputs.sequences[:, input_ids.shape[1]:].detach().cpu().tolist()
    scores = outputs.scores
    candidates, logps = [], []
    for row, raw_tokens in enumerate(sequences):
        tokens, logp_sum = [], 0.0
        for position, token in enumerate(raw_tokens):
            token = int(token)
            if token == int(pad_id) and token != eos_id:
                break
            tokens.append(token)
            if position < len(scores):
                token_scores = torch.log_softmax(scores[position][row].float(), dim=-1)
                logp_sum += float(token_scores[token].item())
            if eos_id is not None and token == int(eos_id):
                break
        candidates.append(tokens)
        logps.append(logp_sum)
    del outputs, scores
    return candidates, logps


def clean_natural_response(model, tokenizer, prefix_ids: list[int], max_tokens: int, seed: int) -> list[int]:
    candidates, _ = _sample_candidates(model, tokenizer, prefix_ids, 1, max_tokens, seed)
    return candidates[0]


class SPSRDecoder:
    def __init__(self, model, tokenizer, carrier: dict[str, Any], key: np.ndarray,
                 beta: float, block_size: int = 32, max_response_tokens: int = 512,
                 microbatch: int = 8):
        self.model, self.tokenizer = model, tokenizer
        self.carrier, self.key = carrier, np.asarray(key, dtype=np.float64)
        self.beta, self.block_size = float(beta), int(block_size)
        self.max_response_tokens, self.microbatch = int(max_response_tokens), int(microbatch)
        self.extractor = MiddleLayerFeatureExtractor(model, tokenizer, microbatch=microbatch)
        if self.key.shape != (carrier["basis"].shape[1],):
            raise ValueError("SPSR_PRIVATE_KEY_DIMENSION_MISMATCH")

    @torch.inference_mode()
    def generate(self, prompt: str, prompt_id: str, seed: int, beta: float | None = None) -> dict[str, Any]:
        active_beta = self.beta if beta is None else float(beta)
        prompt_ids = chat_prompt_ids(self.tokenizer, prompt)
        generated: list[int] = []
        block_rng = np.random.default_rng(deterministic_seed(seed, prompt_id, "selection"))
        block_count = 0
        clean_logp = 0.0
        started = __import__("time").monotonic()
        while len(generated) < self.max_response_tokens:
            remaining = self.max_response_tokens - len(generated)
            limit = min(self.block_size, remaining)
            prefix = prompt_ids + generated
            candidates, candidate_logps = _sample_candidates(self.model, self.tokenizer, prefix,
                count=8, max_tokens=limit,
                seed=deterministic_seed(seed, prompt_id, "block", block_count))
            if active_beta == 0.0:
                chosen = int(block_rng.integers(len(candidates)))
            else:
                prefixes = [prefix] * len(candidates)
                _, standalone, valid = self.extractor.continuation_views(prefixes, candidates)
                vectors = transform_features(standalone.numpy(), self.carrier)
                scores = vectors @ self.key
                scores[~valid.numpy()] = 0.0
                chosen = select_candidate(scores, active_beta, block_rng)
            selected = candidates[chosen]
            generated.extend(selected)
            clean_logp += candidate_logps[chosen]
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
            "teacher_clean_nll_sum": -clean_logp,
            "teacher_clean_perplexity": math.exp(min(50.0, -clean_logp / max(len(generated), 1))),
            "elapsed_seconds": __import__("time").monotonic() - started,
            "sampling": {"candidate_count": 8, "block_size": self.block_size,
                         "temperature": 1.0, "top_p": 1.0, "beta": active_beta}}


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
