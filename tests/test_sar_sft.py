import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from sar_pipeline import (aggregate_sar_scores, atomic_json, load_latest_sft_checkpoint,
                          response_only_labels, sha256_file, _load_verified_calibration,
                          _sft_tokenized_example)


class SarSftTests(unittest.TestCase):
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
