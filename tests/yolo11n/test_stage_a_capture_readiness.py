"""End-to-end mocked capture contract; never opens an ONNX Runtime session."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = load("capture_stage_a", ROOT / "scripts/yolo11n/onnx_capture.py")
launcher = load("launcher_stage_a", ROOT / "scripts/yolo11n/host_fp32_screen_launcher.py")
IDENTITY = "a" * 64


class FakeSession:
    calls = 0
    fail_call = None
    raw = np.zeros((1, 84, 8400), dtype=np.float32)
    instances = []

    def __init__(self, model_path, sess_options, providers):
        self.model_path = str(model_path)
        self.options = sess_options
        self.requested_providers = list(providers)
        self.local_calls = 0
        self.feed_values = []
        type(self).instances.append(self)

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_inputs(self):
        return [types.SimpleNamespace(name="images", shape=[1, 3, 640, 640],
                                      type="tensor(float)")]

    def get_outputs(self):
        return [types.SimpleNamespace(name="output0", type="tensor(float)")]

    def run(self, output_names, feeds):
        if output_names is not None or not isinstance(feeds, dict) or set(feeds) != {"images"}:
            raise AssertionError("capture must pass exactly the named images feed")
        tensor = feeds["images"]
        if not isinstance(tensor, np.ndarray) or tensor.dtype != np.float32 \
                or tensor.shape != (1, 3, 640, 640) or not np.isfinite(tensor).all():
            raise AssertionError("capture passed malformed image tensor")
        value = float(tensor[0, 0, 0, 0])
        if self.local_calls < 5:
            if value != 0.0 or np.count_nonzero(tensor):
                raise AssertionError("first five calls must be zero-tensor warmups")
        elif self.local_calls < 8:
            expected = float(np.float32((self.local_calls - 5) / 100.0))
            if value != expected or not np.all(tensor == expected):
                raise AssertionError("external reference input content/order mismatch")
        else:
            expected = float(np.float32((self.local_calls - 8) / 100.0))
            if value != expected or not np.all(tensor == expected):
                raise AssertionError("evaluation input content/order mismatch")
        self.feed_values.append(value)
        self.local_calls += 1
        type(self).calls += 1
        if type(self).fail_call == type(self).calls:
            raise RuntimeError("synthetic mid-evaluation failure")
        return [type(self).raw]


class Runtime:
    __version__ = "mock-runtime"
    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = object()

    class SessionOptions:
        def __init__(self):
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.enable_profiling = True
            self.graph_optimization_level = None

    @staticmethod
    def InferenceSession(model_path, sess_options, providers):
        return FakeSession(model_path, sess_options, providers)


class CaptureReadinessTests(unittest.TestCase):
    def run_mocked_main(self, root, fail_call=None):
        model = root / "model.onnx"
        manifest = root / "manifest.json"
        refs_in = root / "inputs.npz"
        refs_out = root / "outputs.npz"
        images = root / "images"
        images.mkdir()
        model.write_bytes(b"model")
        manifest.write_text("{}")
        image_rows = []
        for i in range(45):
            path = images / f"image-{i}.jpg"
            path.write_bytes(b"image")
            image_rows.append({"path": str(path), "filename": path.name, "sha256": IDENTITY})
        x = [np.full((1, 3, 640, 640), i / 100.0, dtype=np.float32)
             for i in range(3)]
        y = np.zeros((1, 84, 8400), dtype=np.float32)
        np.savez_compressed(refs_in, **{f"image{i}": x[i] for i in range(3)})
        np.savez_compressed(refs_out, **{f"image{i}": y for i in range(3)})
        output = root / "capture"
        classmeta = root / "classes.json"
        classmeta.write_text(json.dumps({"head": {"names": {str(i): f"class-{i}" for i in range(80)}}}))
        helper = root / "shared.py"
        helper.write_text("# protected synthetic helper\n")
        class FakeImage:
            size = (640, 640)
            def __init__(self, value):
                self.value = value
            def convert(self, _mode):
                return self
        class FakeImageContext:
            def __init__(self, image):
                self.image = image
            def __enter__(self):
                return self.image
            def __exit__(self, *_args):
                return False
        pil_image = MagicMock()
        def open_image(path):
            index = int(Path(path).stem.rsplit("-", 1)[1])
            return FakeImageContext(FakeImage(index / 100.0))
        pil_image.open.side_effect = open_image
        fake_pil = types.ModuleType("PIL")
        fake_pil.Image = pil_image
        FakeSession.calls = 0
        FakeSession.fail_call = fail_call
        FakeSession.instances = []
        argv = ["--model", str(model), "--manifest", str(manifest),
                "--images-dir", str(images), "--reference-inputs", str(refs_in),
                "--reference-outputs", str(refs_out), "--screen-helper-sha256", IDENTITY,
                "--output", str(output)]
        patches = [
            patch.object(capture, "validate", return_value=(model, image_rows, output)),
            patch.object(capture, "sha256", return_value=IDENTITY),
            patch.object(capture, "CLASS_METADATA", classmeta),
            patch.object(capture, "CLASS_METADATA_SHA256", IDENTITY),
            patch.object(capture, "MODEL_SHA256", IDENTITY),
            patch.object(capture, "EVAL45_MANIFEST_SHA256", IDENTITY),
            patch.object(capture, "REFERENCE_INPUTS_SHA256", IDENTITY),
            patch.object(capture, "REFERENCE_ORT_SHA256", IDENTITY),
            patch.object(capture, "SCREEN_HELPER", helper),
            patch.object(capture, "letterbox", side_effect=lambda image: (
                np.full((3, 640, 640), image.value, dtype=np.float32), 1.0, 0, 0)),
            patch.dict("sys.modules", {"onnxruntime": Runtime, "PIL": fake_pil}),
            patch.object(capture.np, "save", side_effect=lambda f, a, **kw: f.write(b"npy")),
        ]
        stack = []
        try:
            for p in patches:
                stack.append(p.start())
            code = capture.main(argv)
        except Exception:
            raise
        finally:
            for p in reversed(patches):
                p.stop()
        return code, output, FakeSession.calls, list(FakeSession.instances)

    def test_main_success_executes_53_calls_and_writes_full_capture_json(self):
        with tempfile.TemporaryDirectory() as d:
            code, output, calls, sessions = self.run_mocked_main(Path(d))
            self.assertEqual(code, 0)
            self.assertEqual(calls, 5 + 3 + 45)
            result = json.loads((output / "capture.json").read_text())
            self.assertEqual(result["warmup_calls"], 5)
            self.assertEqual(result["reference_calls"], 3)
            self.assertEqual(result["evaluation_calls"], 45)
            self.assertEqual(len(result["images"]), 45)
            self.assertEqual(len(list(output.glob("raw-*.npy"))), 45)
            self.assertEqual(len(result["reference_checks"]), 3)
            self.assertEqual(result["shared_screen_helper_sha256"], IDENTITY)
            self.assertFalse(result["measured_timing"])
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].requested_providers, ["CPUExecutionProvider"])
            self.assertEqual(sessions[0].options.intra_op_num_threads, 2)
            self.assertEqual(sessions[0].options.inter_op_num_threads, 1)
            self.assertEqual(sessions[0].options.graph_optimization_level,
                             Runtime.GraphOptimizationLevel.ORT_ENABLE_ALL)
            self.assertFalse(sessions[0].options.enable_profiling)
            self.assertEqual(sessions[0].feed_values[:5], [0.0] * 5)
            self.assertEqual(sessions[0].feed_values[5:8],
                             [float(np.float32(i / 100.0)) for i in range(3)])
            self.assertEqual(sessions[0].feed_values[8:],
                             [float(np.float32(i / 100.0)) for i in range(45)])

    def test_main_mid_evaluation_failure_preserves_partial_and_failure_record(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "synthetic mid-evaluation"):
                self.run_mocked_main(Path(d), fail_call=10)
            output = Path(d) / "capture"
            self.assertTrue((output / "raw-00.npy").is_file())
            failure = json.loads((output / "failure.json").read_text())
            self.assertEqual(failure["status"], "FAILED")
            self.assertEqual(failure["exception"], "RuntimeError")

    def test_launcher_capture_argv_environment_packet_and_final_resource_check(self):
        with tempfile.TemporaryDirectory() as d:
            workspace = Path(d)
            (workspace / "results/m4").mkdir(parents=True)
            scripts = workspace / "scripts/yolo11n"
            scripts.mkdir(parents=True)
            runner = scripts / "host_fp32_export_screen.py"
            capture_runner = scripts / "onnx_capture.py"
            helper = scripts / "host_fp32_export_screen.py"
            for p in (runner, capture_runner):
                p.write_text("synthetic")
            (workspace / ".venv/bin").mkdir(parents=True)
            py = workspace / ".venv/bin/python"
            py.write_text("")
            classmeta = workspace / "results/m4/classes.json"
            classmeta.write_text("{}")
            files = []
            for name in ("model.onnx", "manifest.json", "ref-in.npz", "ref-out.npz"):
                p = workspace / name
                p.write_text("input")
                files.append(p)
            images = workspace / "images"
            images.mkdir()
            root = workspace / "results/m4/new-run"
            disk = types.SimpleNamespace(free=8 * 1024**3)
            process = Mock(pid=1234)
            with patch.object(launcher, "WORKSPACE", workspace), \
                 patch.object(launcher, "RUNNER", runner), \
                 patch.object(launcher, "CAPTURE_RUNNER", capture_runner), \
                 patch.object(launcher, "SCREEN_HELPER", helper), \
                 patch.object(launcher, "PYTHON", py), \
                 patch.object(launcher, "sha", return_value="a" * 64), \
                 patch.object(launcher, "mem_available", return_value=8 * 1024**3), \
                 patch.object(launcher.shutil, "disk_usage", return_value=disk), \
                 patch.object(launcher, "tree_bytes", return_value=1), \
                 patch.object(launcher, "process_tree_rss", return_value=1), \
                 patch.object(launcher, "supervise", return_value={
                     "exit": 0, "reason": None, "elapsed_seconds": 1.0,
                     "peak_observed_tree_rss_bytes": 1}), \
                 patch.object(launcher.subprocess, "Popen", return_value=process) as popen:
                code = launcher.main(["--capture-45", "--root", str(root),
                    "--model", str(files[0]), "--manifest", str(files[1]),
                    "--images-dir", str(images), "--reference-inputs", str(files[2]),
                    "--reference-outputs", str(files[3])])
            self.assertEqual(code, 0)
            packet = json.loads((root / "packet.json").read_text())
            self.assertEqual(packet["mode"], "capture-45")
            self.assertEqual(packet["env"]["OMP_NUM_THREADS"], "2")
            self.assertEqual(packet["env"]["MKL_NUM_THREADS"], "2")
            self.assertIn("--screen-helper-sha256", packet["argv"])
            self.assertEqual(packet["capture_input_sha256"][str(helper)], "a" * 64)
            helper_arg = packet["argv"].index("--screen-helper-sha256")
            self.assertEqual(packet["argv"][helper_arg + 1],
                             packet["capture_input_sha256"][str(helper)])
            self.assertEqual(json.loads((root / "launcher-result.json").read_text())
                             ["final_resource_check"]["passed"], True)
            popen.assert_called_once()

    def test_launcher_quantize_static_is_bounded_isolated_and_audited_worker(self):
        with tempfile.TemporaryDirectory() as d:
            workspace = Path(d)
            (workspace / "results/m4").mkdir(parents=True)
            scripts = workspace / "scripts/yolo11n"
            scripts.mkdir(parents=True)
            runner = scripts / "quantize_static_packet.py"
            runner.write_text("synthetic")
            helper = scripts / "host_fp32_export_screen.py"
            helper.write_text("synthetic helper")
            (workspace / ".venv/bin").mkdir(parents=True)
            py = workspace / ".venv/bin/python"
            py.write_text("")
            files = []
            for name in ("model.onnx", "calibration.json", "evaluation.json",
                         "config.json", "classes.json"):
                p = workspace / name
                p.write_text("input")
                files.append(p)
            root = workspace / "results/m4/new-quant-run"
            process = Mock(pid=5678)
            disk = types.SimpleNamespace(free=8 * 1024**3)
            with patch.object(launcher, "WORKSPACE", workspace), \
                 patch.object(launcher, "RUNNER", runner), \
                 patch.object(launcher, "CAPTURE_RUNNER", runner), \
                 patch.object(launcher, "QUANTIZE_RUNNER", runner), \
                 patch.object(launcher, "SCREEN_HELPER", helper), \
                 patch.object(launcher, "SCREEN_HELPER_SHA256", "b" * 64), \
                 patch.object(launcher, "PYTHON", py), \
                 patch.object(launcher, "sha", return_value="b" * 64), \
                 patch.object(launcher, "mem_available", return_value=8 * 1024**3), \
                 patch.object(launcher.shutil, "disk_usage", return_value=disk), \
                 patch.object(launcher, "tree_bytes", return_value=1), \
                 patch.object(launcher, "process_tree_rss", return_value=1), \
                 patch.object(launcher, "supervise", return_value={
                     "exit": 0, "reason": None, "elapsed_seconds": 1.0,
                     "peak_observed_tree_rss_bytes": 1}), \
                 patch.object(launcher.subprocess, "Popen", return_value=process):
                code = launcher.main([
                    "--quantize-static", "--root", str(root), "--model", str(files[0]),
                    "--calibration-manifest", str(files[1]),
                    "--evaluation-manifest", str(files[2]), "--screen-helper", str(helper),
                    "--config", str(files[3]), "--class-metadata", str(files[4])])
            self.assertEqual(code, 0)
            packet_json = json.loads((root / "packet.json").read_text())
            self.assertEqual(packet_json["mode"], "quantize-static")
            self.assertEqual(packet_json["deadline_seconds"], 600)
            self.assertEqual(packet_json["output_limit_bytes"], 512 * 1024**2)
            self.assertEqual(packet_json["tree_rss_limit_bytes"], 2 * 1024**3)
            self.assertEqual(packet_json["network_namespace"], "unshare-net")
            self.assertEqual(packet_json["env"]["YOLO_QUANTIZE_STATIC_GUARDED"], "YES")
            self.assertEqual(packet_json["manifest_sha256"], "b" * 64)
            self.assertIn(str(runner), packet_json["argv"])
            self.assertIn("--run-output", packet_json["argv"])
            self.assertIn("--unshare-net", packet_json["argv"])
            chdir_arg = packet_json["argv"].index("--chdir")
            self.assertEqual(packet_json["argv"][chdir_arg + 1], str(workspace))
            self.assertEqual(packet_json["capture_input_sha256"][str(helper)], "b" * 64)
            final = json.loads((root / "launcher-result.json").read_text())
            self.assertTrue(final["final_resource_check"]["passed"])


if __name__ == "__main__":
    unittest.main()
