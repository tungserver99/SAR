import math
import unittest
from types import SimpleNamespace

import torch

from psar_core import (apply_projected_adjustment, build_projected_carrier,
                       eligible_word_token_ids, full_vocabulary_kl,
                       projected_validation_metrics, choose_feasible_lambda,
                       select_top_probability_tokens)
from main_radioactive_sar import build_parser


class TokenizerStub:
    all_special_ids = [0]
    eos_token_id = 0
    pieces = ["<eos>", " alpha", "beta", " gamma!", " café", " 世界", " ", " delta"]

    def decode(self, ids, **kwargs):
        return self.pieces[ids[0]]


class TinyReadout:
    def __init__(self):
        self.weight = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32, shape=(8, 2))
        self.logits = torch.tensor([0.0, 2.0, 1.0, 0.0, .5, .2, 0.0, -.5])

    def log_probs(self, residual):
        return torch.log_softmax(self.logits, dim=-1).unsqueeze(0)

    def observed(self, residual, targets):
        token_ids = torch.as_tensor(targets, dtype=torch.float32).reshape(-1)
        return torch.stack((token_ids + residual.reshape(-1)[0], torch.ones_like(token_ids)), dim=-1)


class ProjectedSarCoreTests(unittest.TestCase):
    def test_token_probability_ranking_is_stable_and_caps_selected_vocabulary(self):
        selected = select_top_probability_tokens([9, 3, 7, 2], [0.8, 0.8, 0.1, 0.4], 3)
        self.assertEqual(selected, [3, 9, 2])

    def test_lambda_can_be_limited_by_p99_before_mean_reaches_95_percent_target(self):
        base = [0.0038] * 98 + [0.055, 0.055]
        strength, trace = choose_feasible_lambda(
            lambda value: [item * value * value for item in base],
            target=0.005, p99_max=0.05, max_lambda=2.0, iterations=24)
        values = [item * strength * strength for item in base]
        self.assertGreater(strength, 0)
        self.assertLessEqual(sum(values) / len(values), 0.005)
        self.assertLessEqual(__import__("numpy").quantile(values, .99), 0.05)
        self.assertLess(sum(values) / len(values), 0.95 * 0.005)
        self.assertTrue(trace)

    def test_psar_cli_modes_are_available(self):
        for mode in ("psar-calibrate", "psar-generate", "psar-verify-teacher", "psar-report"):
            args = build_parser().parse_args(["--mode", mode, "--output", "radioactive_sar_runs/psar_pilot_001"])
            self.assertEqual(args.mode, mode)

    def test_projected_launcher_runs_only_new_psar_pilot_in_required_order(self):
        root = __import__("pathlib").Path(__file__).resolve().parent.parent
        launcher = (root / "run_projected_sar.sh").read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", launcher)
        self.assertIn("psar_pilot_001", launcher)
        modes = ["psar-calibrate", "psar-generate", "psar-verify-teacher", "--mode sft --arm sar",
                 "--mode evaluate --arm sar", "psar-report"]
        positions = [launcher.index(value) for value in modes]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("--mode calibrate", launcher)
        self.assertNotIn("--mode generate --arm sar", launcher)

    def test_selects_only_space_prefixed_unicode_letter_tokens(self):
        self.assertEqual(eligible_word_token_ids(TokenizerStub(), vocab_size=8), [1, 4, 5, 7])

    def test_carrier_uses_probability_weighted_whitened_observed_scores(self):
        tokenizer = TokenizerStub()
        readout = TinyReadout()
        contexts = torch.tensor([[0.0], [2.0]])
        whitening = torch.eye(2)
        progress = []
        carrier, metadata = build_projected_carrier(readout, contexts, whitening, tokenizer,
                                                     build_contexts=2, max_tokens=2,
                                                     progress_callback=lambda *item: progress.append(item))
        probabilities = torch.softmax(readout.logits, dim=-1)
        chosen = metadata["selected_token_ids"]
        self.assertEqual(len(chosen), 2)
        for token_id in chosen:
            p = probabilities[token_id].item()
            expected = (p * ((token_id + 0) + (token_id + 2)) / (1 + 2 * p),
                        2 * p / (1 + 2 * p))
            self.assertAlmostEqual(float(carrier[token_id, 0]), expected[0], places=5)
            self.assertAlmostEqual(float(carrier[token_id, 1]), expected[1], places=5)
        excluded = set(range(8)) - set(chosen)
        self.assertTrue(all(not carrier[token_id].any() for token_id in excluded))
        self.assertEqual({item[0] for item in progress},
                         {"token eligibility", "token probability contexts", "carrier contexts"})
        self.assertTrue(all(item[1] == item[2] for item in progress))

    def test_logit_adjustment_matches_log_softmax_of_clean_plus_projected_signal(self):
        clean = torch.log_softmax(torch.tensor([[1.0, -.5, 0.0]]), dim=-1)
        carrier = torch.tensor([[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0]])
        key = torch.tensor([.5, -.25])
        marked, signal = apply_projected_adjustment(clean, carrier, key, .2)
        expected_signal = carrier @ key
        expected = torch.log_softmax(clean + .2 * expected_signal, dim=-1)
        self.assertTrue(torch.allclose(signal, expected_signal))
        self.assertTrue(torch.allclose(marked, expected))
        self.assertAlmostEqual(float(marked.exp().sum()), 1.0, places=6)

    def test_full_vocab_kl_and_holdout_metrics_run_in_chunks_on_cpu(self):
        readout = TinyReadout()
        contexts = torch.tensor([[0.0], [2.0]])
        carrier = torch.zeros((8, 2), dtype=torch.float32)
        keys = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        kl = full_vocabulary_kl(readout, contexts, carrier, keys, 0.0, key_chunk=1)
        self.assertEqual(len(kl), 4)
        self.assertTrue(all(abs(value) < 1e-7 for value in kl))
        metrics = projected_validation_metrics(readout, contexts, carrier, torch.eye(2),
                                              keys[0], 0.0, token_chunk=3)
        self.assertEqual(metrics["context_count"], 2)
        self.assertAlmostEqual(metrics["expected_kl_mean"], 0.0, places=7)
        self.assertAlmostEqual(metrics["expected_key_score_shift_mean"], 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
