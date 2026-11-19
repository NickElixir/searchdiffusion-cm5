"""Non-destructive synthetic tests; no checkpoint, inference or export."""
import importlib.util
from pathlib import Path
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

PATH = Path(__file__).resolve().parents[2] / "scripts/yolo11n/host_fp32_export_screen.py"
SPEC = importlib.util.spec_from_file_location("host_screen", PATH)
screen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(screen)


class SyntheticScreenTests(unittest.TestCase):
    def test_letterbox_and_decoder(self):
        image = Image.new("RGB", (10, 20), (0, 0, 0))
        tensor, scale, left, top = screen.letterbox(image)
        self.assertEqual((tensor.shape, scale, left, top), ((3, 640, 640), 32, 160, 0))
        raw = np.zeros((84, 2), dtype=np.float32)
        raw[:4, 0] = [320, 320, 128, 128]
        raw[4, 0] = 0.9
        raw[5, 1] = 0.24
        got = screen.decode(raw, scale, left, top, image.size)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0][2], 0)
        self.assertEqual(got[0][0], [3.0, 8.0, 7.0, 12.0])

    def test_raw_tolerances_and_validation(self):
        ref = np.zeros((1, 84, 2), np.float32)
        candidate = ref.copy()
        candidate[0, 0, 0] = 0.009
        candidate[0, 4, 0] = 0.00009
        self.assertTrue(screen.compare_raw(ref, candidate)["pass"])
        candidate[0, 4, 0] = 0.00011
        self.assertFalse(screen.compare_raw(ref, candidate)["pass"])
        candidate[0, 4, 0] = np.nan
        with self.assertRaises(ValueError):
            screen.compare_raw(ref, candidate)
        with self.assertRaises(ValueError):
            screen.compare_raw(ref, np.zeros((1, 83, 2), np.float32))

    def test_hook_same_model_once_and_restores(self):
        model, tensor = object(), object()
        observed, called = [], []
        def original(m, t):
            called.append((m, t))
            return "mock"
        module = types.SimpleNamespace(torch2onnx=original)
        with screen.capture_export_helper(module, lambda m, t: observed.append((m, t))):
            self.assertEqual(module.torch2onnx(model, tensor), "mock")
            with self.assertRaises(RuntimeError):
                module.torch2onnx(model, tensor)
        self.assertIs(module.torch2onnx, original)
        self.assertEqual(observed, [(model, tensor)])
        self.assertEqual(called, [(model, tensor)])

    def test_hook_restores_on_error(self):
        original = lambda *args: None
        module = types.SimpleNamespace(torch2onnx=original)
        def fail(*args):
            raise ValueError("synthetic")
        with self.assertRaises(ValueError):
            with screen.capture_export_helper(module, fail):
                module.torch2onnx(None, None)
        self.assertIs(module.torch2onnx, original)

    def test_default_dry_run_never_loads(self):
        with patch.object(screen, "execute_screen", side_effect=AssertionError("must not execute")):
            self.assertEqual(screen.main(["--run-root", "/tmp/screen/output/unused"]), 0)

    def test_rejects_unisolated_and_existing_root(self):
        with patch.object(screen, "isolation_evidence", side_effect=RuntimeError("bad namespace")):
            with self.assertRaises(RuntimeError):
                screen.main(["--smoke", "--run-root", "/tmp/screen/output/new"])
        with patch.object(screen, "isolation_evidence", return_value={}), \
             patch.object(screen.Path, "exists", return_value=True):
            with self.assertRaises(FileExistsError):
                screen.main(["--smoke", "--run-root", "/tmp/screen/output/existing"])

    def test_checkpoint_hash_mismatch(self):
        with patch.object(screen, "regular", return_value=Path("/not-opened")), \
             patch.object(screen, "digest", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "checkpoint hash"):
                screen.validate_inputs("/not-opened", "/not-opened")
