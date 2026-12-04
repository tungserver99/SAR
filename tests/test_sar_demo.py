import json
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from klrd_rs.e2.config import E2Config
from main_radioactive_sar import build_parser
from sar_pipeline import (_commit_stage_identity, _reusable_jsonl_batch, _stage_identity, _stage_marker_digests,
                          _log_progress, _teacher_generation_batch_size, atomic_json,
                          _resolve_student_revision, load_latest_sft_checkpoint, run_report,
                          _load_teacher_verification_rows, _write_teacher_review_zip,
                          sha256_file, stable_digest)


class SarDemoTests(unittest.TestCase):
    def test_cli_accepts_verify_teacher_mode(self):
        args = build_parser().parse_args(["--mode", "verify-teacher", "--output", "radioactive_sar_runs/pilot_001"])
        self.assertEqual(args.mode, "verify-teacher")
        self.assertIsNone(args.arm)

    def test_teacher_verification_joins_first_train_cohort_rows_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "cohorts").mkdir()
            (out / "generation" / "sar").mkdir(parents=True)
            (out / "cohorts" / "train.jsonl").write_text(
                '{"prompt_id":"p2","prompt":"second prompt"}\n'
                '{"prompt_id":"p1","prompt":"first prompt"}\n'
                '{"prompt_id":"p3","prompt":"third prompt"}\n', encoding="utf-8")
            (out / "generation" / "sar" / "responses.jsonl").write_text(
                '{"prompt_id":"p1","response":"response one"}\n'
                '{"prompt_id":"p3","prompt":"third prompt","response":"response three"}\n'
                '{"prompt_id":"p2","response":"response two"}\n', encoding="utf-8")

            rows = _load_teacher_verification_rows(out, limit=2)

            self.assertEqual([row["prompt_id"] for row in rows], ["p2", "p1"])
            self.assertEqual([row["prompt"] for row in rows], ["second prompt", "first prompt"])
            self.assertEqual([row["response"] for row in rows], ["response two", "response one"])

    def test_teacher_review_zip_contains_teacher_and_student_summaries_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = (
                "scores/sar/summary.json", "scores/sar/group_scores.json",
                "scores/teacher_sar/summary.json", "scores/teacher_sar/group_scores.json",
                "scores/teacher_sar/summary.md", "generation/sar/responses.jsonl",
                "sft/sar/checkpoint/adapter_model.safetensors",
            )
            for relative in files:
                path = root / "radioactive_sar_runs" / "pilot_001" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")

            archive = _write_teacher_review_zip(root / "radioactive_sar_runs" / "pilot_001",
                                                archive_path=root / "SAR_pilot_001_review.zip")

            import zipfile
            with zipfile.ZipFile(archive) as review:
                names = set(review.namelist())
            self.assertIn("radioactive_sar_runs/pilot_001/scores/sar/summary.json", names)
            self.assertIn("radioactive_sar_runs/pilot_001/scores/teacher_sar/summary.md", names)
            self.assertNotIn("radioactive_sar_runs/pilot_001/generation/sar/responses.jsonl", names)
            self.assertFalse(any("adapter_model" in name for name in names))

    def test_student_revision_falls_back_to_hugging_face_snapshot_sha(self):
        revision = "a" * 40
        cached_config = Path("cache") / "models--meta-llama--Llama-3.2-3B-Instruct" / "snapshots" / revision / "config.json"
        model = SimpleNamespace(config=SimpleNamespace(_commit_hash=None))
        tokenizer = SimpleNamespace(init_kwargs={})
        with patch("huggingface_hub.try_to_load_from_cache", return_value=str(cached_config)):
            self.assertEqual(_resolve_student_revision(
                "meta-llama/Llama-3.2-3B-Instruct", None, model, tokenizer), revision)

    def test_teacher_generation_uses_configured_batch_size(self):
        self.assertEqual(E2Config().batch_size, 8)
        self.assertEqual(_teacher_generation_batch_size(E2Config()), 8)

    def test_progress_log_includes_eta_from_completed_steps(self):
        output = io.StringIO()
        with patch("time.monotonic", return_value=160), redirect_stderr(output):
            _log_progress("Teacher SAR generation", 2, 5, "batch complete", started_at=100)
        self.assertEqual(output.getvalue(),
            "[SAR] Teacher SAR generation 2/5: batch complete | elapsed 1m00s, ETA ~1m30s\n")

    def test_launcher_runs_only_the_sar_pipeline(self):
        root = Path(__file__).resolve().parent.parent
        launcher = (root / "run_radioactive_sar.sh").read_text(encoding="utf-8")
        self.assertNotIn('for ARM in clean klrd sar random_gate', launcher)
        self.assertNotIn('--arm "$ARM"', launcher)
        self.assertEqual(launcher.count("--arm sar"), 3)
        self.assertIn("radioactive_sar_runs/pilot_001", launcher)

    def test_stage_identity_resumes_after_source_edit_but_detects_science_change(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            initial = {"model_revision": "teacher-sha", "cohort_sha256": "cohort", "code_sha256": "old"}
            self.assertTrue(_stage_identity(stage, initial))
            edited = dict(initial, code_sha256="new")
            self.assertTrue(_stage_identity(stage, edited))
            changed_input = dict(edited, cohort_sha256="different")
            self.assertFalse(_stage_identity(stage, changed_input))
            self.assertFalse(_stage_identity(stage, changed_input))
            _commit_stage_identity(stage, changed_input)
            self.assertTrue(_stage_identity(stage, changed_input))

    def test_existing_pilot_identity_from_previous_code_resumes(self):
        old = {"source": {"teacher_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1"},
               "source_commit": "klrd-commit", "sar_core_sha256": "old", "sar_pipeline_sha256": "old",
               "cli_sha256": "old", "calibration_keys": 32, "calibration_contexts": 128,
               "mean_KL_target": .005, "p99_KL_max": .05, "random_gate_seed": 2026120301,
               "lambda_max": 2.0}
        current = {key: value for key, value in old.items()
                   if key not in {"sar_core_sha256", "sar_pipeline_sha256", "cli_sha256", "random_gate_seed"}}
        current["sar_method"] = "contextual_rotation_gate_v1"
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            (stage / "identity.json").write_text(json.dumps(old), encoding="utf-8")
            self.assertTrue(_stage_identity(stage, current))

    def test_incomplete_sft_checkpoint_is_skipped_for_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoints = Path(directory)
            (checkpoints / "resume_00000001").mkdir()
            self.assertIsNone(load_latest_sft_checkpoint(checkpoints, {"arm": "sar"}))

    def test_completed_batch_is_reused_and_partial_batch_is_regenerated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.jsonl"
            marker = Path(directory) / "batch.complete.json"
            path.write_text('{"prompt_id":"p1","arm":"sar"}\n', encoding="utf-8")
            self.assertIsNone(_reusable_jsonl_batch(path, marker, ["p1"], {"current"}, "current", "sar"))
            marker.write_text(json.dumps({"sha256": sha256_file(path), "prompt_ids": ["p1"]}), encoding="utf-8")
            self.assertIsNone(_reusable_jsonl_batch(path, marker, ["p1"], {"current"}, "current", "sar"))
            marker.write_text(json.dumps({"sha256": sha256_file(path), "prompt_ids": ["p1"],
                                          "identity": "foreign-identity"}), encoding="utf-8")
            self.assertIsNone(_reusable_jsonl_batch(path, marker, ["p1"], {"current"}, "current", "sar"))
            marker.write_text(json.dumps({"sha256": sha256_file(path), "prompt_ids": ["p1"],
                                          "identity": "legacy-identity"}), encoding="utf-8")
            self.assertIsNotNone(_reusable_jsonl_batch(path, marker, ["p1"],
                {"legacy-identity", "current"}, "current", "sar"))

    def test_report_accepts_only_sar_and_lists_all_q_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            result = run_report(out)
            self.assertEqual(set(result["arms"]), {"sar"})
            self.assertEqual(result["arms"]["sar"]["student_group_scores"], [])
            self.assertEqual(result["status"], "REPORT_INCOMPLETE")
            report = (out / "report" / "summary.md").read_text(encoding="utf-8")
            for q in (20, 50, 100, 1000):
                self.assertIn(f"| {q} | 0 | pending |", report)
            self.assertTrue((out / "report" / "summary.md").is_file())

    def test_calibration_skips_random_gate_search(self):
        source = (Path(__file__).resolve().parent.parent / "sar_pipeline.py").read_text(encoding="utf-8")
        calibration = source[source.index("def run_calibration("):]
        self.assertNotIn("lambda_random_gate", calibration)
        self.assertNotIn("random_values", calibration)


if __name__ == "__main__":
    unittest.main()
