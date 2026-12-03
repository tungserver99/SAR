import json
import tempfile
import unittest
from pathlib import Path

from sar_pipeline import atomic_json, validate_prompt_splits, verify_run_identity


class SarCohortTests(unittest.TestCase):
    def test_rejects_overlapping_ids_and_normalized_prompt_text(self):
        train = [{"prompt_id": "tr-1", "prompt": "What is 2 + 2?"}]
        valid = [{"prompt_id": "va-1", "prompt": "  WHAT   IS 2 + 2? "}]
        with self.assertRaisesRegex(ValueError, "COHORT_OVERLAP"):
            validate_prompt_splits(train, valid, [])
        with self.assertRaisesRegex(ValueError, "COHORT_OVERLAP"):
            validate_prompt_splits(train, [{"prompt_id": "tr-1", "prompt": "Different"}], [])
        with self.assertRaisesRegex(ValueError, "COHORT_OVERLAP"):
            validate_prompt_splits([{"prompt_id": "train_gen:shared", "prompt": "One"}],
                                   [{"prompt_id": "shared", "prompt": "Two"}], [])

    def test_resume_identity_rejects_changed_configuration(self):
        with self.assertRaisesRegex(ValueError, "RUN_IDENTITY_CHANGED"):
            verify_run_identity({"arm": "sar", "lambda": 0.2}, {"arm": "sar", "lambda": 0.3})
        self.assertTrue(verify_run_identity({"arm": "sar"}, {"arm": "sar"}))

    def test_atomic_json_does_not_leave_partial_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            atomic_json(path, {"count": 2})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"count": 2})
            self.assertFalse(path.with_name(path.name + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
