import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from main_radioactive_sar import run_cli, resolve_repo_root, validate_output_path
from sar_pipeline import VENDORED_KLRD_RS_COMMIT, _ensure_klrd_import, sha256_file, verify_portable_bundle
from klrd_rs.e2.config import E2Config


class SarCliTests(unittest.TestCase):
    def test_hugging_face_loading_is_cache_first_with_explicit_offline_opt_in(self):
        sar_root = Path(__file__).resolve().parent.parent
        runtime_files = [sar_root / "sar_pipeline.py", sar_root / "klrd_rs" / "model.py",
                         sar_root / "klrd_rs" / "e2" / "sampler.py"]
        runtime = "\n".join(path.read_text(encoding="utf-8") for path in runtime_files)
        readme = (sar_root / "README.md").read_text(encoding="utf-8")

        self.assertNotIn('os.environ["HF_HUB_OFFLINE"] = "1"', runtime)
        self.assertNotIn("local_files_only=True", runtime)
        self.assertEqual(E2Config().revision, "aa8e72537993ba99e69dfaafa59ed015b17504d1")
        self.assertIn("HF_HUB_OFFLINE=1", readme)
        self.assertIn("cache-first", readme)
        self.assertIn('atomic_json(revision_lock_path, lock)', runtime_files[0].read_text(encoding="utf-8"))

    def test_runtime_resolves_only_sar_local_vendored_code_and_bundle(self):
        sar_root = Path(__file__).resolve().parent.parent
        self.assertEqual(resolve_repo_root(None), sar_root / "portable_bundle")
        self.assertEqual(_ensure_klrd_import(), sar_root)

    def test_portable_bundle_manifest_is_self_contained_and_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset = root / "receipt.json"
            asset.write_text("{}", encoding="utf-8")
            (root / "e2_inputs_v2").mkdir()
            receipt = root / "e2_inputs_v2" / "source_receipt.json"
            receipt.write_text("frozen", encoding="utf-8")
            manifest = {"schema": "sar.portable_assets.v1",
                "klrd_rs_source_commit": VENDORED_KLRD_RS_COMMIT,
                "source_receipt_sha256": sha256_file(receipt),
                "files": {"receipt.json": sha256_file(asset)}}
            (root / "sar_portable_assets.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(verify_portable_bundle(root)["status"], "PASS")
            asset.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SAR_PORTABLE_BUNDLE_CHECKSUM_MISMATCH"):
                verify_portable_bundle(root)

    def test_inspect_reports_missing_artifacts_without_loading_models(self):
        allowed_root = Path(__file__).resolve().parent.parent / "radioactive_sar_runs"
        allowed_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=allowed_root) as directory:
            root = Path(directory) / "source"
            output = Path(directory) / "run"
            root.mkdir()
            stream = io.StringIO()
            errors = io.StringIO()
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(errors):
                code = run_cli(["--mode", "inspect", "--repo-root", str(root), "--output", str(output)])
            self.assertEqual(code, 0)
            self.assertIn('"model_loaded": false', stream.getvalue())
            self.assertIn("[SAR] inspect: started", errors.getvalue())
            self.assertIn("[SAR] inspect: completed in", errors.getvalue())
            self.assertTrue((output / "provenance" / "inspect.json").is_file())

    def test_strict_inspect_fails_closed_on_missing_frozen_artifacts(self):
        allowed_root = Path(__file__).resolve().parent.parent / "radioactive_sar_runs"
        allowed_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=allowed_root) as directory:
            root = Path(directory) / "source"
            output = Path(directory) / "run"
            root.mkdir()
            stream = io.StringIO()
            with contextlib.redirect_stderr(stream):
                code = run_cli(["--mode", "inspect", "--strict", "--repo-root", str(root), "--output", str(output)])
            self.assertEqual(code, 2)
            self.assertIn("BLOCKED_MISSING_OR_CHANGED_ARTIFACT", stream.getvalue())

    def test_output_guard_allows_only_new_radioactive_run_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "KLRD_RS"
            allowed = Path(__file__).resolve().parent.parent / "radioactive_sar_runs" / "pilot_001"
            self.assertEqual(validate_output_path(root, allowed), allowed.resolve())
            with self.assertRaisesRegex(ValueError, "UNSAFE_OUTPUT_PATH"):
                validate_output_path(root, root / "experiment1_rs_continuation")


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
