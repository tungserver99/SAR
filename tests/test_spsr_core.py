import itertools
import unittest

import numpy as np
import torch

from spsr.carrier import fit_stable_subspace, transform_features
from spsr.feature_extractor import mean_pool, partition_blocks
from spsr.generator import calibrate_beta, candidate_probabilities, select_candidate
from spsr.inference import (_sample_candidates, chat_prompt_ids,
                            generate_student_response, response_features)
from spsr.statistics import aggregate_query_groups, exact_rademacher_tail


class SPSRCoreTests(unittest.TestCase):
    def test_mean_pool_obeys_explicit_continuation_mask_and_empty_rows(self):
        hidden = torch.tensor([[[90.0, 90.0], [1.0, 3.0], [3.0, 5.0]],
                               [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]])
        mask = torch.tensor([[False, True, True], [False, False, False]])
        pooled, counts = mean_pool(hidden, mask)
        self.assertTrue(torch.allclose(pooled[0], torch.tensor([2.0, 4.0])))
        self.assertTrue(torch.equal(pooled[1], torch.zeros(2)))
        self.assertEqual(counts.tolist(), [2, 0])

    def test_response_partition_keeps_nonempty_final_partial_block(self):
        self.assertEqual(partition_blocks(list(range(70)), block_size=32),
                         [list(range(32)), list(range(32, 64)), list(range(64, 70))])
        self.assertEqual(partition_blocks([], block_size=32), [])

    def test_stable_subspace_centers_views_within_group_and_whitens(self):
        rng = np.random.default_rng(4)
        group_shift = rng.normal(size=(5, 1, 6)) * 20
        stable_signal = rng.normal(size=(5, 8, 3))
        projection = rng.normal(size=(6, 3))
        view_a = group_shift + stable_signal @ projection.T + rng.normal(size=(5, 8, 6)) * 1e-3
        view_b = group_shift + stable_signal @ projection.T + rng.normal(size=(5, 8, 6)) * 1e-3
        result = fit_stable_subspace(view_a, view_b, dimension=3, epsilon=1e-8)
        self.assertEqual(result["basis"].shape, (6, 3))
        self.assertEqual(result["whitening"].shape, (3, 3))
        self.assertTrue(np.all(result["stable_eigenvalues"] > 0))
        self.assertLess(result["whitening_error_fro"], 1e-5)
        transformed = transform_features(view_b.reshape(-1, 6), result)
        self.assertEqual(transformed.shape, (40, 3))
        self.assertTrue(np.isfinite(transformed).all())

    def test_stable_subspace_fails_if_positive_rank_is_below_dimension(self):
        view = np.ones((4, 8, 5), dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "FEWER_THAN_3_POSITIVE_EIGENVALUES"):
            fit_stable_subspace(view, view, dimension=3)

    def test_exact_rademacher_tail_matches_brute_force_and_includes_ties(self):
        delta = np.array([1.0, -2.0, 0.5, 0.25])
        key = np.array([1.0, -1.0, 1.0, -1.0]) / 2.0
        observed = float(key @ delta)
        sums = [float((np.asarray(signs) / 2.0) @ delta)
                for signs in itertools.product((-1.0, 1.0), repeat=4)]
        expected = sum(value >= observed - 1e-12 for value in sums) / len(sums)
        self.assertAlmostEqual(exact_rademacher_tail(delta, key), expected)
        self.assertEqual(exact_rademacher_tail(np.zeros(32), np.ones(32) / np.sqrt(32)), 1.0)
        self.assertGreaterEqual(exact_rademacher_tail(delta, key), 2.0 ** -32)

    def test_query_budgets_use_equal_response_means_and_disjoint_groups(self):
        key = np.array([1.0, -1.0, 1.0, -1.0]) / 2
        features = np.arange(160, dtype=np.float64).reshape(40, 4) / 100
        references = np.zeros_like(features)
        result = aggregate_query_groups(features, references, key, budgets=(10, 20), seed=11)
        self.assertEqual([item["independent_groups"] for item in result["summary"]], [4, 2])
        self.assertEqual(len([item for item in result["groups"] if item["Q"] == 20]), 2)
        self.assertEqual(len(result["groups"][0]["mean_shift"]), 4)

    def test_candidate_beta_zero_is_uniform_and_beta_calibration_hits_budget(self):
        rng = np.random.default_rng(7)
        self.assertTrue(np.allclose(candidate_probabilities(np.zeros(8), 0.0), np.full(8, 1 / 8)))
        self.assertIn(select_candidate(np.zeros(8), 0.0, rng), range(8))
        beta, trace = calibrate_beta(np.tile(np.linspace(-1, 1, 8), (20, 1)), target_kl=0.5)
        self.assertGreater(beta, 0)
        self.assertAlmostEqual(trace[-1]["mean_kl"], 0.5, places=6)

    def test_candidate_beta_calibration_fails_when_budget_is_unattainable(self):
        with self.assertRaisesRegex(ValueError, "BETA_KL_TARGET_UNATTAINABLE"):
            calibrate_beta(np.zeros((5, 8)), target_kl=0.5)

    def test_student_generation_stops_at_eos_and_reports_visible_text_roundtrip(self):
        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 2
            all_special_ids = [2]

            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return [1, 3]

            def decode(self, tokens, skip_special_tokens, clean_up_tokenization_spaces):
                return "answer" if 5 in tokens else ""

            def encode(self, text, add_special_tokens):
                return [5] if text else []

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def generate(self, input_ids, **kwargs):
                continuation = torch.tensor([[5, 2, 2]], dtype=torch.long, device=input_ids.device)
                sequences = torch.cat([input_ids, continuation], dim=1)
                scores = (torch.zeros((1, 8), device=input_ids.device),) * 2
                return type("Generated", (), {"sequences": sequences, "scores": scores})()

        row = generate_student_response(Model(), Tokenizer(), "prompt", "p1", 12, max_tokens=8)
        self.assertEqual(row["response"], "answer")
        self.assertEqual(row["generated_token_count"], 2)
        self.assertTrue(row["eos_terminated"])
        self.assertTrue(row["roundtrip_equal"])

    def test_chat_prompt_ids_accepts_transformers_mapping_output(self):
        class Tokenizer:
            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return {"input_ids": [[101, 202, 303]]}

        self.assertEqual(chat_prompt_ids(Tokenizer(), "hello"), [101, 202, 303])

    def test_candidate_sampling_returns_count_sequences_for_one_prompt(self):
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 2

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.received_batch_size = None

            def generate(self, input_ids, attention_mask, num_return_sequences, **kwargs):
                self.received_batch_size = input_ids.shape[0]
                rows = input_ids.repeat_interleave(num_return_sequences, dim=0)
                token = torch.full((len(rows), 1), 5, dtype=torch.long, device=rows.device)
                sequences = torch.cat([rows, token], dim=1)
                scores = (torch.zeros((len(rows), 8), device=rows.device),)
                return type("Generated", (), {"sequences": sequences, "scores": scores})()

        model = Model()
        candidates, _ = _sample_candidates(model, Tokenizer(), [1, 3], count=8,
            max_tokens=1, seed=17)
        self.assertEqual(model.received_batch_size, 1)
        self.assertEqual(len(candidates), 8)

    def test_response_scoring_retokenizes_text_and_includes_partial_blocks(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return [int(piece) for piece in text.split()] if text else []

        class Extractor:
            def standalone_block_features(self, blocks):
                values = torch.tensor([[float(sum(block)), float(len(block))] for block in blocks])
                return values, torch.ones(len(blocks), dtype=torch.bool)

        carrier = {"basis": np.eye(2), "whitening": np.eye(2), "feature_mean": np.zeros(2)}
        features, empty, counts = response_features(Extractor(), Tokenizer(),
            ["1 2 3", ""], carrier, block_size=2)
        self.assertTrue(np.allclose(features[0], [3.0, 1.5]))
        self.assertTrue(np.allclose(features[1], [0.0, 0.0]))
        self.assertEqual(empty, [False, True])
        self.assertEqual(counts, [3, 0])


if __name__ == "__main__":
    unittest.main()
