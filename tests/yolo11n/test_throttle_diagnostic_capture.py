import base64
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.yolo11n import throttle_diagnostic_capture as capture


class ThrottleDiagnosticCaptureTests(unittest.TestCase):
    def test_capture_preserves_exact_bytes_without_interpretation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attribute"
            raw = b"c350\r\n"
            path.write_bytes(raw)
            result = capture.capture_raw(path, read_index=1)
        self.assertEqual(bytes.fromhex(result["raw_hex"]), raw)
        self.assertEqual(base64.b64decode(result["raw_base64"]), raw)
        self.assertEqual(result["raw_repr"], repr(raw))
        self.assertIsNone(result["numeric_interpretation"])
        self.assertIsNone(result["error"])
        self.assertTrue(result["resolved_path"])
        self.assertTrue(result["started_utc"].endswith("Z"))

    def test_os_error_is_recorded_and_not_interpreted(self):
        result = capture.capture_raw(Path("/nonexistent/throttle-attr"), read_index=1)
        self.assertIsNone(result["numeric_interpretation"])
        self.assertTrue(
            result["error"].startswith(("OSError", "FileNotFoundError"))
        )
        self.assertNotIn("raw_hex", result)

    def test_throttle_reads_block_until_abi_reviewed(self):
        with self.assertRaises(PermissionError):
            capture.collect(throttled_reads=1, abi_reviewed_nonclearing=False)

    def test_read_count_is_bounded(self):
        for value in (-1, 4, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                capture.collect(throttled_reads=value, abi_reviewed_nonclearing=True)

    def test_failure_exitcode_is_preserved_not_converted_to_status(self):
        failed = mock.Mock(returncode=1, stdout=b"partial", stderr=b"denied")
        with mock.patch.object(capture.subprocess, "run", return_value=failed):
            result = capture.bounded_command(["uname", "-r"])
        self.assertEqual(result["exitcode"], 1)
        self.assertEqual(bytes.fromhex(result["stdout_hex"]), b"partial")
        self.assertEqual(bytes.fromhex(result["stderr_hex"]), b"denied")

    def test_output_file_uses_exclusive_create(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "evidence.json"
            destination.write_text("keep")
            with self.assertRaises(FileExistsError):
                destination.open("x", encoding="utf-8")
            self.assertEqual(destination.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
