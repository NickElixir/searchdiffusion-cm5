"""Synthetic launcher policies; does not load models or spawn workers."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

P = Path(__file__).resolve().parents[2] / "scripts/yolo11n/host_fp32_screen_launcher.py"
SPEC = importlib.util.spec_from_file_location("host_launcher", P)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    def test_export_default_budget_and_capture_override(self):
        self.assertEqual(launcher.OUTPUT_LIMIT, 256 * 1024**2)
        self.assertEqual(launcher.CAPTURE_OUTPUT_LIMIT, 512 * 1024**2)
        proc = Mock(pid=4321)
        proc.poll.return_value = None
        proc.wait.return_value = -15
        with patch.object(launcher, "process_tree_rss", return_value=1), \
             patch.object(launcher, "tree_bytes",
                          return_value=launcher.CAPTURE_OUTPUT_LIMIT + 1), \
             patch.object(launcher, "terminate_group") as stop:
            result = launcher.supervise(
                proc, Path("/not-accessed"), timeout=600, interval=0,
                output_limit=launcher.CAPTURE_OUTPUT_LIMIT)
        stop.assert_called_once_with(proc)
        self.assertEqual(result["reason"], "output_limit")

    def test_execute_requires_explicit_future_approval(self):
        with patch.dict(launcher.os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "not separately approved"):
                launcher.main(["--root", "/never-created", "--execute-export"])

    def test_rss_abort_terminates_only_owned_child(self):
        proc = Mock(pid=4321)
        proc.poll.side_effect = [None]
        proc.wait.return_value = -15
        with patch.object(launcher, "process_tree_rss", return_value=launcher.RSS_LIMIT), \
             patch.object(launcher, "terminate_group") as stop:
            result = launcher.supervise(proc, Path("/not-accessed"))
        stop.assert_called_once_with(proc)
        self.assertEqual(result["reason"], "rss_limit")
        self.assertEqual(result["exit"], -15)

    def test_deadline_abort(self):
        proc = Mock(pid=4321)
        proc.poll.return_value = None
        proc.wait.return_value = -15
        with patch.object(launcher, "process_tree_rss", return_value=1), \
             patch.object(launcher, "terminate_group") as stop, \
             patch.object(launcher.time, "monotonic", side_effect=[0, 301, 301]):
            result = launcher.supervise(proc, Path("/not-accessed"))
        stop.assert_called_once_with(proc)
        self.assertEqual(result["reason"], "deadline")

    def test_disk_abort(self):
        proc = Mock(pid=4321)
        proc.poll.return_value = None
        proc.wait.return_value = -15
        with patch.object(launcher, "process_tree_rss", return_value=1), \
             patch.object(launcher, "tree_bytes", return_value=0), \
             patch.object(launcher.shutil, "disk_usage", return_value=SimpleNamespace(free=0)), \
             patch.object(launcher, "terminate_group") as stop:
            result = launcher.supervise(proc, Path("/not-accessed"))
        stop.assert_called_once_with(proc)
        self.assertEqual(result["reason"], "free_space")
