"""Closed-form projected vocabulary carrier for Projected SAR (P-SAR)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def select_top_probability_tokens(candidate_ids: Any, probabilities: Any, max_tokens: int) -> list[int]:
    """Rank CPU probabilities once, with token ID as the deterministic tie break."""
    ids = np.asarray(candidate_ids, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    if ids.ndim != 1 or scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError("PSAR_TOKEN_RANKING_INPUT_INVALID")
    if max_tokens < 1:
        raise ValueError("PSAR_MAX_TOKENS_MUST_BE_POSITIVE")
    order = np.lexsort((ids, -scores))
    return ids[order[:max_tokens]].tolist()


def eligible_word_token_ids(tokenizer: Any, vocab_size: int,
                            progress_callback: Any = None) -> list[int]:
    """Return IDs whose standalone decoded text is a leading-space word."""
    excluded = set(getattr(tokenizer, "all_special_ids", ()))
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        excluded.add(int(eos))
    result = []
    for token_id in range(vocab_size):
        if token_id not in excluded:
            try:
                piece = tokenizer.decode([token_id], skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
            except (TypeError, ValueError, IndexError):
                piece = None
            if isinstance(piece, str) and len(piece) > 1 and piece[0] == " " and piece[1:].isalpha():
                result.append(token_id)
        if progress_callback is not None and ((token_id + 1) % 10000 == 0 or token_id + 1 == vocab_size):
            progress_callback("token eligibility", token_id + 1, vocab_size)
    return result


@torch.inference_mode()
def build_projected_carrier(readout: Any, residuals: Any, whitening: Any, tokenizer: Any,
                            build_contexts: int = 96, max_tokens: int = 2048,
                            progress_callback: Any = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Build H[v] from context probability-weighted, whitened verifier scores."""
    rows = torch.as_tensor(residuals, device=readout.weight.device, dtype=readout.weight.dtype)
    if rows.ndim != 2 or len(rows) < build_contexts or build_contexts < 1:
        raise ValueError("PSAR_BUILD_CONTEXT_SHAPE_INVALID")
    whitening = torch.as_tensor(whitening, device=readout.weight.device, dtype=torch.float64)
    vocab_size = int(readout.weight.shape[0])
    if whitening.ndim != 2 or whitening.shape[0] != whitening.shape[1]:
        raise ValueError("PSAR_WHITENING_SHAPE_INVALID")
    candidates = eligible_word_token_ids(tokenizer, vocab_size, progress_callback)
    if not candidates:
        raise ValueError("PSAR_NO_ELIGIBLE_WORD_TOKENS")
    candidate_ids = torch.tensor(candidates, device=rows.device, dtype=torch.long)
    probability_sum = torch.zeros(len(candidates), device=rows.device, dtype=torch.float64)
    for index in range(build_contexts):
        clean_logp = readout.log_probs(rows[index:index + 1]).reshape(-1)
        probability_sum += clean_logp.exp()[candidate_ids].double()
        if progress_callback is not None and ((index + 1) % 8 == 0 or index + 1 == build_contexts):
            progress_callback("token probability contexts", index + 1, build_contexts)
    mean_probability = probability_sum / build_contexts
    selected = select_top_probability_tokens(candidates, mean_probability.cpu().numpy(), max_tokens)
    selected_ids = torch.tensor(selected, device=rows.device, dtype=torch.long)
    denominator = torch.zeros(len(selected), device=rows.device, dtype=torch.float64)
    numerator = torch.zeros((len(selected), whitening.shape[0]), device=rows.device, dtype=torch.float64)
    for index in range(build_contexts):
        residual = rows[index:index + 1]
        clean_logp = readout.log_probs(residual).reshape(-1)
        probabilities = clean_logp.exp()[selected_ids].double()
        phi = readout.observed(residual, selected_ids).double()
        psi = phi @ whitening.T
        numerator += probabilities[:, None] * psi
        denominator += probabilities
        if progress_callback is not None and ((index + 1) % 8 == 0 or index + 1 == build_contexts):
            progress_callback("carrier contexts", index + 1, build_contexts)
    h = np.zeros((vocab_size, whitening.shape[0]), dtype=np.float32)
    h[np.asarray(selected, dtype=np.int64)] = (numerator / (1.0 + denominator[:, None])).float().cpu().numpy()
    return h, {"vocab_size": vocab_size, "eligible_token_count": len(candidates),
               "selected_token_count": len(selected), "selected_token_ids": selected,
               "build_context_count": build_contexts, "max_tokens": max_tokens}


def apply_projected_adjustment(clean_logp: torch.Tensor, carrier: Any, key: Any,
                               strength: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply logit-only P-SAR adjustment and return marked logp plus g(v)."""
    h = torch.as_tensor(carrier, device=clean_logp.device, dtype=clean_logp.dtype)
    k = torch.as_tensor(key, device=clean_logp.device, dtype=clean_logp.dtype)
    if h.ndim != 2 or k.ndim != 1 or h.shape[1] != k.shape[0] or h.shape[0] != clean_logp.shape[-1]:
        raise ValueError("PSAR_CARRIER_KEY_SHAPE_INVALID")
    signal = h @ k
    return torch.log_softmax(clean_logp + float(strength) * signal, dim=-1), signal


def choose_feasible_lambda(evaluate: Any, target: float = .005, p99_max: float = .05,
                           max_lambda: float = 2.0, iterations: int = 24) -> tuple[float, list[dict[str, float]]]:
    """Choose the largest searched lambda that satisfies both P-SAR KL limits."""
    if target <= 0 or p99_max <= 0 or max_lambda <= 0 or iterations < 1:
        raise ValueError("PSAR_LAMBDA_SEARCH_CONFIG_INVALID")
    trace: list[dict[str, float]] = []

    def measure(value: float) -> tuple[dict[str, float], bool]:
        values = np.asarray(evaluate(value), dtype=np.float64)
        if values.size == 0 or not np.isfinite(values).all() or values.min() < -1e-6:
            raise ValueError("Invalid pooled P-SAR KL")
        values = np.maximum(values, 0.0)
        result = {"lambda": float(value), "mean": float(values.mean()),
                  "p99": float(np.quantile(values, .99))}
        trace.append(result)
        return result, result["mean"] <= target and result["p99"] <= p99_max

    zero, zero_ok = measure(0.0)
    if not zero_ok or zero["mean"] > 1e-7:
        raise ValueError("Zero-strength P-SAR differs from clean readout")
    low, high = 0.0, float(max_lambda)
    for _ in range(iterations):
        middle = (low + high) / 2.0
        _, feasible = measure(middle)
        if feasible:
            low = middle
        else:
            high = middle
    if low <= 0:
        raise ValueError("No positive P-SAR lambda satisfies both KL constraints")
    return low, trace


@torch.inference_mode()
def full_vocabulary_kl(readout: Any, residuals: Any, carrier: Any, keys: Any,
                       strength: float, key_chunk: int = 4) -> list[float]:
    """Measure KL(q||p0) for all context/key pairs without C x V x m tensors."""
    rows = torch.as_tensor(residuals, device=readout.weight.device, dtype=readout.weight.dtype)
    h = torch.as_tensor(carrier, device=rows.device, dtype=readout.weight.dtype)
    bank = torch.as_tensor(keys, device=rows.device, dtype=readout.weight.dtype)
    if rows.ndim != 2 or h.ndim != 2 or h.shape[0] != readout.weight.shape[0]:
        raise ValueError("PSAR_KL_INPUT_SHAPE_INVALID")
    if bank.ndim != 2 or bank.shape[1] != h.shape[1]:
        raise ValueError("PSAR_KL_KEY_SHAPE_INVALID")
    key_signals = h @ bank.T
    values = []
    for residual in rows:
        clean = readout.log_probs(residual.unsqueeze(0)).reshape(-1).float()
        for start in range(0, bank.shape[0], key_chunk):
            logits = clean.unsqueeze(0) + float(strength) * key_signals[:, start:start + key_chunk].T.float()
            marked = torch.log_softmax(logits, dim=-1)
            kl = (marked.exp() * (marked - clean.unsqueeze(0))).sum(-1)
            values.extend(kl.clamp_min(0).double().cpu().tolist())
    return values


@torch.inference_mode()
def projected_validation_metrics(readout: Any, residuals: Any, carrier: Any, whitening: Any,
                                 key: Any, strength: float, token_chunk: int = 4096) -> dict[str, Any]:
    """Assess held-out projected/original scores, key-score shift and full-vocabulary KL."""
    rows = torch.as_tensor(residuals, device=readout.weight.device, dtype=readout.weight.dtype)
    h = torch.as_tensor(carrier, device=rows.device, dtype=readout.weight.dtype)
    k = torch.as_tensor(key, device=rows.device, dtype=torch.float64)
    l = torch.as_tensor(whitening, device=rows.device, dtype=torch.float64)
    if rows.ndim != 2 or h.ndim != 2 or h.shape[0] != readout.weight.shape[0]:
        raise ValueError("PSAR_VALIDATION_INPUT_SHAPE_INVALID")
    if l.shape != (h.shape[1], h.shape[1]) or k.shape != (h.shape[1],):
        raise ValueError("PSAR_VALIDATION_KEY_OR_WHITENING_SHAPE_INVALID")
    h64 = h.double()
    projected = h64 @ k
    original_direction = l.T @ k
    moments = torch.zeros(6, device=rows.device, dtype=torch.float64)
    kl_values, score_shifts = [], []
    vocab_size = h.shape[0]
    for residual in rows:
        clean = readout.log_probs(residual.unsqueeze(0)).reshape(-1).float()
        marked = torch.log_softmax(clean + float(strength) * projected.float(), dim=-1)
        p0, q = clean.exp().double(), marked.exp().double()
        kl_values.append(float((q * (marked.double() - clean.double())).sum().clamp_min(0).cpu()))
        score_sum = torch.zeros((), device=rows.device, dtype=torch.float64)
        for start in range(0, vocab_size, token_chunk):
            stop = min(start + token_chunk, vocab_size)
            token_ids = torch.arange(start, stop, device=rows.device, dtype=torch.long)
            phi = readout.observed(residual.unsqueeze(0), token_ids).double()
            original = phi @ original_direction
            p = p0[start:stop]
            g = projected[start:stop]
            moments += torch.stack((p.sum(), (p * g).sum(), (p * original).sum(),
                (p * g.square()).sum(), (p * original.square()).sum(),
                (p * g * original).sum()))
            score_sum += ((q[start:stop] - p) * original).sum()
        score_shifts.append(float(score_sum.cpu()))
    total = float(moments[0].cpu())
    mean_g, mean_s = float(moments[1].cpu() / total), float(moments[2].cpu() / total)
    energy_g = max(0.0, float(moments[3].cpu() / total - mean_g * mean_g))
    energy_s = max(0.0, float(moments[4].cpu() / total - mean_s * mean_s))
    covariance = float(moments[5].cpu() / total - mean_g * mean_s)
    correlation = covariance / (energy_g * energy_s) ** .5 if energy_g > 0 and energy_s > 0 else 0.0
    return {"context_count": len(rows), "weighted_correlation": correlation,
        "original_score_energy": energy_s, "projected_score_energy": energy_g,
        "signal_retention": covariance / energy_s if energy_s > 0 else 0.0,
        "energy_retention": energy_g / energy_s if energy_s > 0 else 0.0,
        "expected_kl_mean": float(np.mean(kl_values)), "expected_kl_p99": float(np.quantile(kl_values, .99)),
        "expected_key_score_shift_mean": float(np.mean(score_shifts)),
        "expected_key_score_shift_min": float(np.min(score_shifts)),
        "expected_key_score_shift_max": float(np.max(score_shifts)),
        "metric_weighting": "pooled over held-out context/token pairs with clean p0(v|c) weights"}
