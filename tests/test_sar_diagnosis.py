import math
import unittest

from main_radioactive_sar import build_parser
from sar_pipeline import (_diagnosis_conclusion, _response_ce_metrics,
                          _response_token_cross_entropy, _select_diagnostic_student_prompts,
                          _summarize_fingerprint)


class SarDiagnosisTests(unittest.TestCase):
    def test_diagnose_cli_mode_is_available(self):
        args = build_parser().parse_args(["--mode", "diagnose", "--output", "radioactive_sar_runs/pilot_001"])
        self.assertEqual(args.mode, "diagnose")

    def test_selects_first_train_prompts_without_teacher_response_text(self):
        rows = [{"prompt_id": f"p{i}", "prompt": f"question {i}", "response": f"teacher {i}"}
                for i in range(205)]
        selected = _select_diagnostic_student_prompts(rows)
        self.assertEqual(len(selected), 200)
        self.assertEqual(selected[0], {"prompt_id": "p0", "prompt": "question 0"})
        self.assertEqual(selected[-1]["prompt_id"], "p199")
        self.assertTrue(all("response" not in row for row in selected))

    def test_fingerprint_summary_reports_key_detection_and_wrong_controls(self):
        groups = [
            {"Q": 20, "key_role": "correct", "p_value": .001, "minus_log10_p": 3.0,
             "cosine": .4, "eligible_tokens": 90},
            {"Q": 20, "key_role": "correct", "p_value": .2, "minus_log10_p": .699,
             "cosine": .1, "eligible_tokens": 110},
            {"Q": 20, "key_role": "wrong", "p_value": .8, "minus_log10_p": .097,
             "cosine": -.2, "eligible_tokens": 90, "key_index": 1},
            {"Q": 20, "key_role": "wrong", "p_value": .9, "minus_log10_p": .046,
             "cosine": -.1, "eligible_tokens": 110, "key_index": 2},
        ]
        report = _summarize_fingerprint({"groups": groups}, budgets=(20,))
        q20 = report["budgets"][0]
        self.assertEqual(q20["correct_key"]["detections_alpha_0_01"], 1)
        self.assertEqual(q20["correct_key"]["detection_fraction_alpha_0_01"], .5)
        self.assertEqual(q20["correct_key"]["eligible_tokens_median"], 100)
        self.assertEqual(q20["wrong_keys"]["detection_fraction_alpha_0_01"], 0)

    def test_response_ce_metrics_are_token_weighted_and_report_perplexity(self):
        metrics = _response_ce_metrics(loss_sum=12.0, token_count=4)
        self.assertEqual(metrics["mean_token_ce"], 3.0)
        self.assertAlmostEqual(metrics["perplexity"], math.exp(3.0))
        self.assertEqual(metrics["tokens"], 4)

    def test_response_ce_scores_only_shifted_response_tokens(self):
        import torch
        from types import SimpleNamespace

        class FixedLogitModel:
            def eval(self):
                return self

            def __call__(self, input_ids, **kwargs):
                logits = torch.zeros((1, 4, 4), dtype=torch.float32, device=input_ids.device)
                logits[0, 1, 2] = math.log(3.0)
                logits[0, 2, 3] = math.log(3.0)
                return SimpleNamespace(logits=logits)

        result = _response_token_cross_entropy(FixedLogitModel(),
            [{"input_ids": [0, 1, 2, 3], "labels": [-100, -100, 2, 3]}], device="cpu")
        self.assertEqual(result["tokens"], 2)
        self.assertAlmostEqual(result["mean_token_ce"], math.log(2.0), places=6)

    def test_diagnosis_conclusion_distinguishes_train_reproduction_from_generalization(self):
        result = _diagnosis_conclusion(training_p_value=.001, heldout_p_value=.2, ce_improvement=.15)
        self.assertEqual(result["fingerprint_pattern"], "TRAIN_DETECTED_HELDOUT_NOT_DETECTED")
        self.assertIn("do not establish", result["limitations"])


if __name__ == "__main__":
    unittest.main()
