"""Exact random-Rademacher tail tests and SPSR query-budget aggregation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np


def exact_rademacher_tail(delta: Any, key: Any, tolerance: float = 1e-12) -> float:
    vector = np.asarray(delta, dtype=np.float64)
    secret = np.asarray(key, dtype=np.float64)
    if vector.ndim != 1 or secret.shape != vector.shape or not len(vector):
        raise ValueError("SPSR_KEY_VECTOR_SHAPE_INVALID")
    if not np.isfinite(vector).all() or not np.isfinite(secret).all():
        raise ValueError("SPSR_NONFINITE_KEY_TEST_INPUT")
    if abs(float(np.linalg.norm(secret)) - 1.0) > 1e-8:
        raise ValueError("SPSR_KEY_MUST_HAVE_UNIT_NORM")
    magnitude = 1.0 / np.sqrt(len(secret))
    if not np.allclose(np.abs(secret), magnitude, atol=1e-10, rtol=1e-10):
        raise ValueError("SPSR_KEY_MUST_BE_RADEMACHER")
    dimension = len(vector)
    split = dimension // 2
    signs_a = _rademacher_signs(split)
    signs_b = _rademacher_signs(dimension - split)
    scale = 1.0 / np.sqrt(dimension)
    left = (signs_a @ vector[:split]) * scale
    right = np.sort((signs_b @ vector[split:]) * scale)
    observed = float(secret @ vector)
    eps = tolerance * max(1.0, abs(observed), float(np.abs(vector).sum()) * scale)
    first_indices = np.searchsorted(right, observed - eps - left, side="left")
    exceedances = int(np.sum(len(right) - first_indices, dtype=np.int64))
    return max(2.0 ** -dimension, exceedances / float(2 ** dimension))


@lru_cache(maxsize=2)
def _rademacher_signs(dimension: int) -> np.ndarray:
    if dimension == 0:
        return np.zeros((1, 0), dtype=np.float64)
    numbers = np.arange(2 ** dimension, dtype=np.uint32)[:, None]
    bits = (numbers >> np.arange(dimension, dtype=np.uint32)) & 1
    return (bits.astype(np.float64) * 2.0) - 1.0


def aggregate_query_groups(features: Any, references: Any, key: Any,
                           budgets: tuple[int, ...] = (10, 20, 50, 100, 200, 500, 1000),
                           seed: int = 2026121001) -> dict[str, Any]:
    values = np.asarray(features, dtype=np.float64)
    baseline = np.asarray(references, dtype=np.float64)
    secret = np.asarray(key, dtype=np.float64)
    if values.ndim != 2 or baseline.shape != values.shape or values.shape[1] != len(secret):
        raise ValueError("SPSR_EVALUATION_FEATURE_SHAPE_MISMATCH")
    if not np.isfinite(values).all() or not np.isfinite(baseline).all():
        raise ValueError("SPSR_NONFINITE_EVALUATION_FEATURE")
    differences = values - baseline
    groups, summaries = [], []
    for budget in budgets:
        if budget < 1 or len(values) % budget:
            raise ValueError(f"SPSR_QUERY_BUDGET_DOES_NOT_DIVIDE_COHORT: Q={budget}, N={len(values)}")
        order = np.random.default_rng(seed + budget).permutation(len(values))
        scores = []
        for group_index, start in enumerate(range(0, len(order), budget)):
            selected = order[start:start + budget]
            delta = differences[selected].mean(axis=0)
            directional = float(secret @ delta)
            norm = float(np.linalg.norm(delta))
            p_value = exact_rademacher_tail(delta, secret)
            bits = float(np.mean(np.sign(delta) == np.sign(secret)))
            row = {"Q": int(budget), "group_index": group_index,
                   "responses": int(budget), "directional_score": directional,
                   "cosine": directional / norm if norm else 0.0,
                   "bit_accuracy": bits, "p_value": p_value,
                   "minus_log10_p": float(-np.log10(p_value)),
                   "mean_shift": delta.tolist()}
            groups.append(row)
            scores.append(directional)
        p_values = [row["p_value"] for row in groups if row["Q"] == budget]
        summaries.append({"Q": int(budget), "independent_groups": len(scores),
            "detection_fraction_p_le_1e_4": float(np.mean(np.asarray(p_values) <= 1e-4)),
            "directional_score_mean": float(np.mean(scores)),
            "cosine_mean": float(np.mean([row["cosine"] for row in groups if row["Q"] == budget])),
            "bit_accuracy_mean": float(np.mean([row["bit_accuracy"] for row in groups if row["Q"] == budget])),
            "mean_feature_shift": np.mean([row["mean_shift"] for row in groups if row["Q"] == budget], axis=0).tolist()})
    return {"groups": groups, "summary": summaries}


def roc_auc(positive_scores: Any, negative_scores: Any) -> float | None:
    positive = np.asarray(positive_scores, dtype=np.float64)
    negative = np.asarray(negative_scores, dtype=np.float64)
    if len(positive) < 2 or len(negative) < 2:
        return None
    comparisons = positive[:, None] - negative[None, :]
    return float((np.count_nonzero(comparisons > 0) + .5 * np.count_nonzero(comparisons == 0)) /
                 comparisons.size)


def compare_populations(populations: dict[str, Any], references: Any, key: Any,
                        budgets: tuple[int, ...] = (10, 20, 50, 100, 200, 500, 1000),
                        seed: int = 2026121001) -> dict[str, Any]:
    results = {name: aggregate_query_groups(values, references, key, budgets, seed)
               for name, values in populations.items()}
    comparisons = []
    clean_name = "clean_qwen"
    marked_name = "marked_qwen"
    clean_student_name = "clean_distilled_llama"
    marked_student_name = "spsr_distilled_llama"
    for budget in budgets:
        def directions(name: str) -> list[float]:
            if name not in results:
                return []
            return [row["directional_score"] for row in results[name]["groups"] if row["Q"] == budget]
        teacher_auc = roc_auc(directions(marked_name), directions(clean_name))
        student_auc = roc_auc(directions(marked_student_name),
                              directions("original_llama") + directions(clean_student_name))
        comparisons.append({"Q": int(budget), "teacher_marked_vs_clean_auc": teacher_auc,
            "student_spsr_vs_original_and_clean_distilled_auc": student_auc,
            "clean_qwen_empirical_fpr_at_1e_4": _detection_fraction(results, clean_name, budget),
            "original_llama_empirical_fpr_at_1e_4": _detection_fraction(results, "original_llama", budget),
            "clean_distilled_llama_empirical_fpr_at_1e_4": _detection_fraction(results, clean_student_name, budget),
            "student_negative_control_empirical_fpr_at_1e_4": _combined_detection_fraction(
                results, ("original_llama", clean_student_name), budget),
            "marked_qwen_tpr_at_1e_4": _detection_fraction(results, marked_name, budget),
            "spsr_distilled_llama_tpr_at_1e_4": _detection_fraction(results, marked_student_name, budget)})
    return {"populations": results, "comparisons": comparisons}


def _detection_fraction(results: dict[str, Any], name: str, budget: int) -> float | None:
    if name not in results:
        return None
    rows = [row for row in results[name]["groups"] if row["Q"] == budget]
    return float(np.mean([row["p_value"] <= 1e-4 for row in rows])) if rows else None


def _combined_detection_fraction(results: dict[str, Any], names: tuple[str, ...], budget: int) -> float | None:
    rows = [row for name in names if name in results
            for row in results[name]["groups"] if row["Q"] == budget]
    return float(np.mean([row["p_value"] <= 1e-4 for row in rows])) if rows else None
