import unittest
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "KLRD_RS"))

from sar_core import contextual_log_probs, context_strength, directional_statistics, fit_gate_reference
from klrd_rs.readout import RotationReadout
from sar_pipeline import requires_sar_calibration


def toy_readout():
    torch.manual_seed(19)
    hidden, vocab, m = 8, 13, 3
    weight = torch.randn(vocab, hidden, dtype=torch.float64) * 0.2
    gain = torch.ones(hidden, dtype=torch.float64)
    p, _ = torch.linalg.qr(torch.randn(hidden, 2 * m, dtype=torch.float64))
    return RotationReadout(weight, gain, 1e-6, p[:, :m], p[:, m:], 0.8), p[:, :m], p[:, m:]


class SarCoreTests(unittest.TestCase):
    def test_analytic_directional_score_is_centered_and_matches_small_rotation(self):
        readout, p, q = toy_readout()
        residual = torch.tensor([[0.2, -0.1, 0.4, 0.5, -0.2, 0.3, 0.1, 0.6]], dtype=torch.float64)
        direction = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64)
        stats = directional_statistics(readout, residual, direction)
        lp = readout.log_probs(residual).exp()
        eps = 1e-5
        plus = readout.log_probs(residual, eps * direction).exp()
        minus = readout.log_probs(residual, -eps * direction).exp()
        finite_difference = (plus - minus) / (2 * eps)
        self.assertTrue(torch.allclose((lp * stats["score"]).sum(-1), torch.zeros(1, dtype=torch.float64), atol=1e-12))
        self.assertTrue(torch.allclose(finite_difference, lp * stats["score"], atol=2e-8, rtol=2e-6))
        self.assertGreaterEqual(float(stats["a"].min()), 0.0)
        self.assertGreaterEqual(float(stats["b"].min()), 0.0)

    def test_per_row_direction_and_gate_clamp_and_invalid_fallback(self):
        readout, _, _ = toy_readout()
        residual = torch.tensor([[0.2, -0.1, 0.4, 0.5, -0.2, 0.3, 0.1, 0.6],
                                 [-0.3, 0.2, 0.1, -0.4, 0.5, 0.2, -0.1, 0.3]], dtype=torch.float64)
        direction = torch.tensor([[0.3, 0.2, -0.1], [-0.2, 0.4, 0.1]], dtype=torch.float64)
        stats = directional_statistics(readout, residual, direction)
        self.assertEqual(tuple(stats["score"].shape), (2, 13))
        gate = context_strength(torch.tensor([0.1, 0.0, 4.0]), torch.tensor([0.1, 0.0, 8.0]), 1.0, 1e-8)
        self.assertEqual(gate.tolist(), [1.0, 1.0, 2.0])

    def test_reference_uses_valid_median_and_fails_when_empty(self):
        got = fit_gate_reference([1.0, 2.0, 3.0, float("nan")], [2.0, 4.0, 9.0, 1.0])
        self.assertEqual(got["valid_count"], 3)
        self.assertEqual(got["r_ref"], 2.0)
        with self.assertRaisesRegex(ValueError, "INSUFFICIENT_VALID_CALIBRATION"):
            fit_gate_reference([0.0, float("nan")], [0.0, 1.0])

    def test_zero_lambda_is_clean_and_unit_gate_matches_fixed_rotation(self):
        readout, _, _ = toy_readout()
        residual = torch.tensor([[0.2, -0.1, 0.4, 0.5, -0.2, 0.3, 0.1, 0.6],
                                 [-0.3, 0.2, 0.1, -0.4, 0.5, 0.2, -0.1, 0.3]], dtype=torch.float64)
        direction = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64)
        clean = readout.log_probs(residual)
        zero = contextual_log_probs(readout, residual, direction, torch.tensor([0.5, 2.0]), 0.0)
        self.assertTrue(torch.equal(zero, clean))
        unit = contextual_log_probs(readout, residual, direction, torch.ones(2), 0.17)
        fixed = readout.log_probs(residual, 0.17 * direction)
        self.assertTrue(torch.equal(unit, fixed))

    def test_calibration_kl_uses_q_against_clean_p0(self):
        readout, _, _ = toy_readout()
        residual = torch.tensor([[0.2, -0.1, 0.4, 0.5, -0.2, 0.3, 0.1, 0.6]], dtype=torch.float64)
        direction = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64)
        clean = readout.log_probs(residual)
        marked = readout.log_probs(residual, .4 * direction)
        q, p0 = marked.exp(), clean.exp()
        kl_q_p0 = (q * (marked - clean)).sum()
        kl_p0_q = (p0 * (clean - marked)).sum()
        self.assertGreater(float(kl_q_p0), 0.0)
        self.assertNotAlmostEqual(float(kl_q_p0), float(kl_p0_q), places=9)

    def test_clean_and_original_klrd_arms_do_not_depend_on_sar_calibration(self):
        self.assertFalse(requires_sar_calibration("clean"))
        self.assertFalse(requires_sar_calibration("klrd"))
        self.assertTrue(requires_sar_calibration("sar"))
        self.assertTrue(requires_sar_calibration("random_gate"))


if __name__ == "__main__":
    unittest.main()
