"""Analytic SAR gates built on the frozen KLRD RotationReadout API."""

from __future__ import annotations

import math
from typing import Any

import torch


def directional_statistics(readout: Any, residual: torch.Tensor, direction: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return the centered directional score and Fisher moments a, b, r.

    ``direction`` may be one vector shared by all rows or a separate vector
    per residual row. No [batch, vocab, m] intermediate is materialized.
    """
    z0, rp, rq, inv = readout.components(residual)
    direction = torch.as_tensor(direction, device=rp.device, dtype=rp.dtype)
    if direction.ndim == 1:
        if direction.shape[0] != rp.shape[-1]:
            raise ValueError("direction dimension does not match readout rank")
        direction = direction.unsqueeze(0).expand(rp.shape[0], -1)
    elif direction.shape != rp.shape:
        raise ValueError("direction must have shape [rank] or [batch, rank]")

    raw = inv * ((rp * direction) @ readout.wq.T - (rq * direction) @ readout.wp.T)
    p0 = torch.softmax(z0, dim=-1)
    score = raw - (p0 * raw).sum(dim=-1, keepdim=True)
    a = (p0 * score.square()).sum(dim=-1)
    b = (p0.square() * score.square()).sum(dim=-1)
    r = torch.full_like(a, float("nan"))
    positive = torch.isfinite(a) & (a > 0) & torch.isfinite(b)
    r[positive] = b[positive] / a[positive]
    return {"p0": p0, "score": score, "a": a, "b": b, "r": r}


def fit_gate_reference(a_values: Any, b_values: Any) -> dict[str, float | int]:
    """Freeze a_floor and r_ref from calibration-only moments; fail closed."""
    a = torch.as_tensor(a_values, dtype=torch.float64).reshape(-1)
    b = torch.as_tensor(b_values, dtype=torch.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("a and b calibration arrays must have equal shape")
    positive = a[torch.isfinite(a) & (a > 0)]
    if positive.numel() == 0:
        raise ValueError("INSUFFICIENT_VALID_CALIBRATION: no positive finite a values")
    a_floor = max(1e-12, 1e-6 * float(torch.quantile(positive, 0.5)))
    valid = torch.isfinite(a) & torch.isfinite(b) & (a > a_floor) & (b >= 0)
    if not bool(valid.any()):
        raise ValueError("INSUFFICIENT_VALID_CALIBRATION: no contexts pass a_floor")
    ratios = b[valid] / a[valid]
    ratios = ratios[torch.isfinite(ratios) & (ratios >= 0)]
    if ratios.numel() == 0:
        raise ValueError("INSUFFICIENT_VALID_CALIBRATION: no finite nonnegative b/a values")
    r_ref = float(torch.quantile(ratios, 0.5))
    if not math.isfinite(r_ref) or r_ref <= 0:
        raise ValueError("INSUFFICIENT_VALID_CALIBRATION: r_ref must be finite and positive")
    return {"a_floor": a_floor, "r_ref": r_ref, "valid_count": int(ratios.numel()),
            "invalid_count": int(a.numel() - ratios.numel())}


def context_strength(a: Any, b: Any, r_ref: float, a_floor: float) -> Any:
    """Compute clamped w=b/a/r_ref, using w=1 for invalid contexts."""
    tensor_input = isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor)
    device = a.device if isinstance(a, torch.Tensor) else (b.device if isinstance(b, torch.Tensor) else None)
    aa = torch.as_tensor(a, dtype=torch.float64, device=device)
    bb = torch.as_tensor(b, dtype=torch.float64, device=device)
    if aa.shape != bb.shape:
        raise ValueError("a and b must have equal shape")
    if not math.isfinite(r_ref) or r_ref <= 0 or not math.isfinite(a_floor) or a_floor < 0:
        raise ValueError("r_ref must be positive and a_floor must be nonnegative")
    valid = torch.isfinite(aa) & torch.isfinite(bb) & (aa > a_floor) & (bb >= 0)
    weights = torch.ones_like(aa)
    weights[valid] = (bb[valid] / aa[valid] / r_ref).clamp(0.5, 2.0)
    if tensor_input:
        return weights.to(dtype=a.dtype if isinstance(a, torch.Tensor) and a.is_floating_point() else torch.float64)
    result = weights.cpu().numpy()
    return float(result) if result.ndim == 0 else result


def contextual_log_probs(readout: Any, residual: torch.Tensor, direction: torch.Tensor,
                         weights: torch.Tensor, strength: float) -> torch.Tensor:
    """Apply row-wise SAR angles through the exact KLRD readout."""
    direction = torch.as_tensor(direction, device=residual.device, dtype=residual.dtype)
    weights = torch.as_tensor(weights, device=residual.device, dtype=residual.dtype).reshape(-1)
    if weights.numel() != residual.shape[0]:
        raise ValueError("one gate weight is required for each residual row")
    if direction.ndim == 1:
        direction = direction.unsqueeze(0).expand(residual.shape[0], -1)
    if direction.shape[0] != residual.shape[0]:
        raise ValueError("one direction is required for each residual row")
    angles = float(strength) * weights.unsqueeze(-1) * direction
    return readout.log_probs(residual, angles)
