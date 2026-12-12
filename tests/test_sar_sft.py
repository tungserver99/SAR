import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from sar_pipeline import (aggregate_sar_scores, atomic_json, load_latest_sft_checkpoint,
                          response_only_labels, sha256_file, _load_verified_calibration,
                          _sft_tokenized_example, _sft_training_parameters,
                          _deterministic_sft_order, _resume_identity)


class SarSftTests(unittest.TestCase):
    def test_sft_parameters_keep_legacy_defaults_and_derive_r128_e3_steps(self):
        legacy = _sft_training_parameters(2000, 4096)
        self.assertEqual(legacy["lora_rank"], 16)
        self.assertEqual(legacy["lora_alpha"], 32)
        self.assertEqual(legacy["learning_rate"], 1e-5)
        self.assertEqual(legacy["effective_batch_size"], 16)
        self.assertEqual(legacy["total_optimizer_steps"], 125)

        configured = _sft_training_parameters(2000, 4096, {
            "epochs": 3, "lora_rank": 128, "lora_alpha": 128, "lora_dropout": 0.05,
            "learning_rate": 1e-4, "effective_batch_size": 8, "optimizer": "AdamW",
            "weight_decay": 0, "gradient_checkpointing": True, "autocast": "bfloat16",
            "total_optimizer_steps": 750})
        self.assertEqual(configured["total_optimizer_steps"], 750)
        self.assertEqual(configured["epochs"], 3)

    def test_sft_epoch_order_is_deterministic_and_shuffles_each_epoch(self):
        first = _deterministic_sft_order(32, epochs=3, seed=123)
        second = _deterministic_sft_order(32, epochs=3, seed=123)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 96)
        self.assertEqual(set(first[:32]), set(range(32)))
        self.assertEqual(set(first[32:64]), set(range(32)))
        self.assertNotEqual(first[:32], first[32:64])

    def test_legacy_default_sft_identity_remains_compatible_after_parameterization(self):
        old = {"arm": "clean", "base_model": "llama", "resolved_revision": "a" * 40,
            "klrd_rs_source_commit": "b" * 40, "seed": 2026120303,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.0,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
            "loss": "response-only standard next-token cross entropy",
            "objective_excludes_teacher_logits": True, "source_data_sha256": "c" * 64,
            "max_sequence_length": 4096, "teacher_responses_sha256": "d" * 64,
            "training_protocol": "text_only_lora_response_ce_v1"}
        params = _sft_training_parameters(2000, 4096)
        new = dict(old, training_hyperparameters=params,
            training_protocol="text_only_lora_response_ce_v2")
        self.assertEqual(_resume_identity(old), _resume_identity(new))

    def test_response_only_labels_mask_prompt_and_keep_assistant_eos(self):
        example = response_only_labels([11, 12, 13], [11, 12, 13, 21, 22, 2])
        self.assertEqual(example["input_ids"], [11, 12, 13, 21, 22, 2])
        self.assertEqual(example["labels"], [-100, -100, -100, 21, 22, 2])

    def test_rejects_chat_template_prefix_mismatch_instead_of_training_wrong_mask(self):
        with self.assertRaisesRegex(ValueError, "CHAT_TEMPLATE_PREFIX_MISMATCH"):
            response_only_labels([11, 12], [11, 99, 21])

    def test_sft_tokenizer_mapping_encoding_is_supported(self):
        class MappingTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                if messages[-1]["role"] == "assistant":
                    return {"input_ids": [1, 2, 3, 4]}
                return {"input_ids": [1, 2]}
        encoded = _sft_tokenized_example(MappingTokenizer(),
            {"prompt_id": "p1", "prompt": "question", "response": "answer"})
        self.assertEqual(encoded["labels"], [-100, -100, 3, 4])

    def test_saved_calibration_must_match_receipt_and_distribution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "calibration"
            root.mkdir()
            distribution = root / "private_distribution.npz"
            distribution.write_bytes(b"toy calibration distribution")
            result = {"status": "FROZEN", "private_distribution_sha256": sha256_file(distribution),
                      "identity": {"lambda": 0.1}}
            calibration = root / "calibration.json"
            atomic_json(calibration, result)
            atomic_json(root / "calibration.receipt.json",
                        dict(result, calibration_sha256=sha256_file(calibration)))
            self.assertEqual(_load_verified_calibration(Path(directory)), result)
            atomic_json(calibration, dict(result, lambda_sar=0.2))
            with self.assertRaisesRegex(ValueError, "CALIBRATION_CHECKSUM_OR_RECEIPT_MISMATCH"):
                _load_verified_calibration(Path(directory))

    def test_zero_group_vectors_report_p_one_and_no_detection(self):
        vectors = np.zeros((40, 3), dtype=np.float64)
        keys = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        rows = [{"prompt_id": f"p{i}"} for i in range(40)]
        report = aggregate_sar_scores(rows, vectors, keys, budgets=(20,))
        self.assertEqual(len(report["groups"]), 2)
        self.assertTrue(all(item["p_value"] == 1.0 for item in report["groups"]))
        self.assertEqual(report["summary"][0]["detections"], 0)

    def test_checkpoint_loader_ignores_incomplete_or_changed_checkpoints_and_returns_latest_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(load_latest_sft_checkpoint(root, {"arm": "sar"}))
            checkpoint = root / "resume_00000001"
            checkpoint.mkdir()
            (checkpoint / "runtime.pt").write_bytes(b"state")
            from sar_pipeline import sha256_file
            meta = {"identity": {"arm": "sar"}, "files": {"runtime.pt": sha256_file(checkpoint / "runtime.pt")}, "cursor": 16, "serial": 1}
            (checkpoint / "complete.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(load_latest_sft_checkpoint(root, {"arm": "sar"})[1]["cursor"], 16)
            self.assertIsNone(load_latest_sft_checkpoint(root, {"arm": "clean"}))
            (root / "resume_00000002").mkdir()
            self.assertEqual(load_latest_sft_checkpoint(root, {"arm": "sar"})[0], checkpoint)


if __name__ == "__main__":
    unittest.main()
