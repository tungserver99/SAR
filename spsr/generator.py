"""Finite-candidate exponential resampling used by SPSR."""

from __future__ import annotations

from typing import Any

import numpy as np


def candidate_probabilities(scores: Any, beta: float) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or beta < 0:
        raise ValueError("SPSR_CANDIDATE_SCORES_INVALID")
    logits = beta * values
    logits -= logits.max()
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum()


def candidate_selection_kl(scores: Any, beta: float) -> float:
    probabilities = candidate_probabilities(scores, beta)
    return float(np.sum(probabilities * np.log(probabilities * len(probabilities))))


def calibrate_beta(group_scores: Any, target_kl: float = 0.5,
                   max_beta: float = 128.0, iterations: int = 64) -> tuple[float, list[dict[str, float]]]:
    scores = np.asarray(group_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError("SPSR_BETA_GROUP_SCORE_SHAPE_INVALID")
    if target_kl <= 0 or max_beta <= 0 or iterations < 1:
        raise ValueError("SPSR_BETA_SEARCH_CONFIG_INVALID")

    def mean_kl(beta: float) -> float:
        return float(np.mean([candidate_selection_kl(row, beta) for row in scores]))

    maximum = mean_kl(max_beta)
    if maximum + 1e-9 < target_kl:
        raise ValueError(f"BETA_KL_TARGET_UNATTAINABLE: max={maximum:.8g}, target={target_kl:.8g}")
    low, high = 0.0, max_beta
    trace = []
    for _ in range(iterations):
        middle = (low + high) / 2.0
        value = mean_kl(middle)
        trace.append({"beta": float(middle), "mean_kl": value})
        if value < target_kl:
            low = middle
        else:
            high = middle
    beta = (low + high) / 2.0
    trace.append({"beta": float(beta), "mean_kl": mean_kl(beta)})
    return beta, trace


def select_candidate(scores: Any, beta: float, rng: np.random.Generator) -> int:
    probabilities = candidate_probabilities(scores, beta)
    return int(rng.choice(len(probabilities), p=probabilities))
