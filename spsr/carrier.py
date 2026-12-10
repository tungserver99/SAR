"""Within-prefix Stable PCA and whitening for SPSR."""

from __future__ import annotations

from typing import Any

import numpy as np


def fit_stable_subspace(view_a: Any, view_b: Any, valid: Any = None,
                        dimension: int = 32, epsilon: float = 1e-5) -> dict[str, Any]:
    a = np.asarray(view_a, dtype=np.float64)
    b = np.asarray(view_b, dtype=np.float64)
    if a.ndim != 3 or b.shape != a.shape or a.shape[2] < dimension:
        raise ValueError("SPSR_PAIRED_FEATURE_SHAPE_INVALID")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or dimension < 1 or epsilon <= 0:
        raise ValueError("SPSR_PAIRED_FEATURES_OR_CONFIG_INVALID")
    mask = np.ones(a.shape[:2], dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if mask.shape != a.shape[:2] or not mask.any():
        raise ValueError("SPSR_VALID_PAIR_MASK_INVALID")
    counts = mask.sum(axis=1, keepdims=True)
    mean_a = (a * mask[..., None]).sum(axis=1, keepdims=True) / np.maximum(counts[..., None], 1)
    mean_b = (b * mask[..., None]).sum(axis=1, keepdims=True) / np.maximum(counts[..., None], 1)
    residual_a = (a - mean_a) * mask[..., None]
    residual_b = (b - mean_b) * mask[..., None]
    flat_a, flat_b = residual_a[mask], residual_b[mask]
    n = len(flat_a)
    stable_covariance = (flat_a.T @ flat_b + flat_b.T @ flat_a) / (2.0 * n)
    stable_covariance = (stable_covariance + stable_covariance.T) / 2.0
    stable_values, stable_vectors = np.linalg.eigh(stable_covariance)
    positive = np.flatnonzero(stable_values > max(float(stable_values[-1]) * 1e-12, 1e-14))
    if len(positive) < dimension:
        raise ValueError(f"FEWER_THAN_{dimension}_POSITIVE_EIGENVALUES: found {len(positive)}")
    selected = positive[-dimension:][::-1]
    eigenvalues = stable_values[selected]
    basis = stable_vectors[:, selected]
    for column in range(basis.shape[1]):
        pivot = int(np.argmax(np.abs(basis[:, column])))
        if basis[pivot, column] < 0:
            basis[:, column] *= -1.0
    projected = flat_b @ basis
    covariance = projected.T @ projected / n
    covariance = (covariance + covariance.T) / 2.0
    cov_values, cov_vectors = np.linalg.eigh(covariance)
    if np.any(cov_values < -1e-10):
        raise ValueError("SPSR_PROJECTED_COVARIANCE_NOT_PSD")
    whitening = (cov_vectors * (1.0 / np.sqrt(np.maximum(cov_values, 0.0) + epsilon))) @ cov_vectors.T
    whitened_cov = whitening @ covariance @ whitening
    whitening_error = float(np.linalg.norm(whitened_cov - np.eye(dimension), ord="fro"))
    feature_mean = b[mask].mean(axis=0)
    return {"basis": basis, "whitening": whitening, "feature_mean": feature_mean,
            "stable_eigenvalues": eigenvalues, "stable_covariance": stable_covariance,
            "projected_covariance_eigenvalues": cov_values, "epsilon": float(epsilon),
            "valid_pairs": int(n), "group_count": int(a.shape[0]),
            "whitening_error_fro": whitening_error}


def transform_features(features: Any, carrier: dict[str, Any]) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    basis = np.asarray(carrier["basis"], dtype=np.float64)
    whitening = np.asarray(carrier["whitening"], dtype=np.float64)
    mean = np.asarray(carrier["feature_mean"], dtype=np.float64)
    if values.shape[-1] != basis.shape[0] or whitening.shape != (basis.shape[1], basis.shape[1]):
        raise ValueError("SPSR_FEATURE_CARRIER_SHAPE_MISMATCH")
    return ((values - mean) @ basis) @ whitening.T
