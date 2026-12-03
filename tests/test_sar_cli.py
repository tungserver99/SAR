import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from main_radioactive_sar import run_cli, validate_output_path


class SarCliTests(unittest.TestCase):
    def test_inspect_reports_missing_artifacts_without_loading_models(self):
        allowed_root = Path(__file__).resolve().parent.parent / "radioactive_sar_runs"
        allowed_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=allowed_root) as directory:
            root = Path(directory) / "source"
            output = Path(directory) / "run"
            root.mkdir()
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = run_cli(["--mode", "inspect", "--repo-root", str(root), "--output", str(output)])
            self.assertEqual(code, 0)
            self.assertIn('"model_loaded": false', stream.getvalue())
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
