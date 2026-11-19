"""Mock-only regression tests for paired raw capture and offline comparison."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = load("paired_capture_test", ROOT / "scripts/yolo11n/onnx_capture.py")
launcher = load("paired_launcher_test", ROOT / "scripts/yolo11n/host_fp32_screen_launcher.py")
analysis = load("paired_analysis_test", ROOT / "scripts/yolo11n/paired45_analyze.py")
_pil_stub = types.ModuleType("PIL")
_pil_stub.Image = MagicMock()
with patch.dict("sys.modules", {"PIL": _pil_stub}):
    decode_helper = load("paired_decode_helper_test",
                         ROOT / "scripts/yolo11n/host_fp32_export_screen.py")

IDENTITY = "a" * 64
BASELINE_SHA = "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d"
CANDIDATE_SHA = "57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65"
MANIFEST_SHA = "d12ef06952c7649e1ecc30ee13ba23f361573a9013c5e208e46657dfdb828d6d"
HELPER_SHA = "579024fb364135a49e5cb2e3c2cc75fa7b456605fb2b2ccbf9897df4094398aa"


class FakeArchive:
    def __init__(self, values):
        self.values = values
        self.files = list(values)
    def __getitem__(self, key):
        return self.values[key]
    def __enter__(self):
        return self
    def __exit__(self, *_args):
        return False


class FakeSession:
    instances = []
    fail_candidate_local_call = None

    def __init__(self, model_path, sess_options, providers):
        self.model_path = str(model_path)
        self.options = sess_options
        self.requested_providers = list(providers)
        self.local_calls = 0
        self.feed_values = []
        self.stage = "int8" if "candidate.onnx" in self.model_path else "fp32"
        type(self).instances.append(self)

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_inputs(self):
        return [types.SimpleNamespace(
            name="images", shape=[1, 3, 640, 640], type="tensor(float)")]

    def get_outputs(self):
        return [types.SimpleNamespace(name="output0", type="tensor(float)")]

    def run(self, output_names, feed):
        if output_names is not None or set(feed) != {"images"}:
            raise AssertionError("session.run must receive output=None and only images feed")
        tensor = feed["images"]
        if (not isinstance(tensor, np.ndarray) or tensor.dtype != np.float32
                or tensor.shape != (1, 3, 640, 640) or not np.isfinite(tensor).all()):
            raise AssertionError("malformed ORT feed")
        value = float(tensor[0, 0, 0, 0])
        if self.local_calls < 5:
            if value != 0.0 or np.count_nonzero(tensor):
                raise AssertionError("warmup must be five exact zero tensors")
        else:
            index = self.local_calls - 5 - (3 if self.stage == "fp32" else 0)
            if self.stage == "fp32" and self.local_calls < 8:
                index = self.local_calls - 5
            expected = float(np.float32(index / 100.0))
            if value != expected or not np.all(tensor == expected):
                raise AssertionError(
                    f"{self.stage} feed order/value mismatch: {self.local_calls} {value} != {expected}")
        if (self.stage == "int8"
                and self.local_calls == type(self).fail_candidate_local_call):
            raise RuntimeError("synthetic candidate mid-evaluation failure")
        self.feed_values.append(value)
        self.local_calls += 1
        return [np.zeros((1, 84, 8400), dtype=np.float32)]


class FakeRuntime:
    __version__ = "mock-onnxruntime"

    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = "ORT_ENABLE_ALL"

    class SessionOptions:
        def __init__(self):
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.enable_profiling = True
            self.graph_optimization_level = None

    @staticmethod
    def InferenceSession(path, sess_options, providers):
        return FakeSession(path, sess_options, providers)


class PairedCaptureTests(unittest.TestCase):
    def test_capture_completion_requires_all_pair_feed_hashes_equal(self):
        fp = [{"index": i, "image_sha256": f"{i:064x}",
               "tensor_sha256": "a" * 64} for i in range(64)]
        iq = [dict(row) for row in fp]
        capture.assert_paired_feed_identities(fp, iq)
        iq[63]["tensor_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "identity mismatch at index 63"):
            capture.assert_paired_feed_identities(fp, iq)

    def fixture(self, root, *, bad_feed=False, count=45, selective=False):
        baseline = root / "baseline.onnx"
        candidate = root / "candidate.onnx"
        manifest = root / "manifest.json"
        inputs = root / "reference-inputs.npz"
        outputs = root / "reference-outputs.npz"
        images = root / "images"
        images.mkdir()
        baseline.write_bytes(b"baseline")
        candidate.write_bytes(b"candidate")
        manifest.write_text("{}")
        rows = []
        for i in range(count):
            path = images / f"image-{i:02d}.jpg"
            path.write_bytes(f"image-{i}".encode())
            row = {"path": str(path), "filename": path.name,
                   "sha256": IDENTITY}
            if selective:
                row.update({"source_id": f"source-{i}", "origin":
                            "coco_2017" if i % 2 == 0 else "openimages_v7"})
            rows.append(row)
        controls_dir = root / "controls"
        controls_dir.mkdir()
        controls = []
        for i in range(3):
            path = controls_dir / f"control-{i:02d}.jpg"
            path.write_bytes(f"control-{i}".encode())
            controls.append({"path": str(path), "filename": path.name,
                             "sha256": IDENTITY})
        refs_in = {f"image{i}": np.full(
            (1, 3, 640, 640), i / 100.0, dtype=np.float32) for i in range(3)}
        refs_out = {f"image{i}": np.zeros(
            (1, 84, 8400), dtype=np.float32) for i in range(3)}
        classes = root / "classes.json"
        classes.write_text(json.dumps({"head": {"names": {
            str(i): f"class-{i}" for i in range(80)}}}))
        helper = root / "frozen-helper.py"
        helper.write_text("# mock helper identity\n")
        output = root / "paired"
        load_calls = []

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
            i = int(Path(path).stem.rsplit("-", 1)[1])
            return FakeImageContext(FakeImage(i / 100.0))
        pil_image.open.side_effect = open_image
        fake_pil = types.ModuleType("PIL")
        fake_pil.Image = pil_image

        FakeSession.instances = []
        FakeSession.fail_candidate_local_call = None

        def np_load(path, allow_pickle=False):
            self.assertFalse(allow_pickle)
            load_calls.append(str(path))
            return FakeArchive(refs_in if "input" in str(path) else refs_out)

        def letterbox(image):
            if bad_feed:
                return np.zeros((3, 640, 639), dtype=np.float32), 1.0, 0, 0
            return np.full((3, 640, 640), image.value, dtype=np.float32), 1.0, 0, 0

        patches = [
            patch.object(capture, "validate",
                         return_value=(baseline, rows, output)),
            patch.object(capture, "sha256", return_value=IDENTITY),
            patch.object(capture, "MODEL_SHA256", IDENTITY),
            patch.object(capture, "INT8_MODEL_SHA256", IDENTITY),
            patch.object(capture, "SELECTIVE_INT8_MODEL_SHA256", IDENTITY),
            patch.object(capture, "SELECTIVE_HOLDOUT64_MANIFEST_SHA256", IDENTITY),
            patch.object(capture, "REFERENCE_CAPTURE_META_SHA256", IDENTITY),
            patch.object(capture, "EVAL45_MANIFEST_SHA256", IDENTITY),
            patch.object(capture, "REFERENCE_INPUTS_SHA256", IDENTITY),
            patch.object(capture, "REFERENCE_ORT_SHA256", IDENTITY),
            patch.object(capture, "CLASS_METADATA", classes),
            patch.object(capture, "CLASS_METADATA_SHA256", IDENTITY),
            patch.object(capture, "frozen_development_controls",
                         return_value=controls),
            patch.object(capture, "SCREEN_HELPER", helper),
            patch.object(capture, "letterbox", side_effect=letterbox),
            patch.object(capture.np, "load", side_effect=np_load),
            patch.object(capture.np, "save",
                         side_effect=lambda stream, _array, **_kw: stream.write(b"mock-npy")),
            patch.dict("sys.modules", {
                "onnxruntime": FakeRuntime, "PIL": fake_pil}),
        ]
        argv = [
            "--model", str(baseline), "--paired-model", str(candidate),
            "--manifest", str(manifest), "--images-dir", str(images),
            "--reference-inputs", str(inputs), "--reference-outputs", str(outputs),
            "--screen-helper-sha256", IDENTITY, "--output", str(output),
        ]
        if selective:
            argv += ["--profile", "selective_holdout64"]
        return {
            "argv": argv, "patches": patches, "output": output,
            "baseline": baseline, "candidate": candidate, "sessions": FakeSession.instances,
            "np_load_calls": load_calls, "refs_in": refs_in, "refs_out": refs_out,
            "controls": controls,
        }

    def run_patched_main(self, fixture):
        started = []
        try:
            for item in fixture["patches"]:
                started.append(item.start())
            return capture.main(fixture["argv"])
        finally:
            for item in reversed(fixture["patches"]):
                item.stop()

    def test_pair_sessions_feeds_options_and_103_call_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self.fixture(Path(tmp))
            self.assertEqual(self.run_patched_main(f), 0)
            result = json.loads((f["output"] / "paired-capture.json").read_text())
            self.assertEqual(result["total_inference_calls"], 103)
            self.assertEqual(result["stages"]["fp32"]["calls"],
                             {"zero_warmup": 5, "external_reference": 3,
                              "evaluation": 45, "total": 53})
            self.assertEqual(result["stages"]["int8"]["calls"],
                             {"zero_warmup": 5, "external_reference": 0,
                              "evaluation": 45, "total": 50})
            self.assertEqual(len(f["sessions"]), 2)
            self.assertIn("baseline.onnx", f["sessions"][0].model_path)
            self.assertIn("candidate.onnx", f["sessions"][1].model_path)
            for session in f["sessions"]:
                self.assertEqual(session.requested_providers, ["CPUExecutionProvider"])
                self.assertEqual(session.options.intra_op_num_threads, 2)
                self.assertEqual(session.options.inter_op_num_threads, 1)
                self.assertEqual(session.options.graph_optimization_level, "ORT_ENABLE_ALL")
                self.assertFalse(session.options.enable_profiling)
            self.assertEqual(f["sessions"][0].local_calls, 53)
            self.assertEqual(f["sessions"][1].local_calls, 50)
            self.assertEqual(f["sessions"][0].feed_values[:5], [0.0] * 5)
            self.assertEqual(f["sessions"][0].feed_values[5:8],
                             [float(np.float32(i / 100.0)) for i in range(3)])
            self.assertEqual(f["sessions"][0].feed_values[8:],
                             [float(np.float32(i / 100.0)) for i in range(45)])
            self.assertEqual(f["sessions"][1].feed_values[:5], [0.0] * 5)
            self.assertEqual(f["sessions"][1].feed_values[5:],
                             [float(np.float32(i / 100.0)) for i in range(45)])
            self.assertEqual(len(f["np_load_calls"]), 2,
                             "INT8 capture must not load FP32 reference archives")
            fp_meta = json.loads((f["output"] / "fp32/capture.json").read_text())
            iq_meta = json.loads((f["output"] / "int8/capture.json").read_text())
            self.assertTrue(fp_meta["external_reference_checks_enabled"])
            self.assertEqual(len(fp_meta["reference_checks"]), 3)
            self.assertFalse(iq_meta["external_reference_checks_enabled"])
            self.assertEqual(iq_meta["reference_checks"], [])
            self.assertEqual(len(list((f["output"] / "fp32").glob("raw-*.npy"))), 45)
            self.assertEqual(len(list((f["output"] / "int8").glob("raw-*.npy"))), 45)

    def test_selective_profile_uses_72_69_calls_and_separate_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self.fixture(Path(tmp), count=64, selective=True)
            self.assertEqual(self.run_patched_main(f), 0)
            result = json.loads((f["output"] / "paired-capture.json").read_text())
            self.assertEqual(result["profile"], "selective_holdout64")
            self.assertEqual(result["total_inference_calls"], 141)
            self.assertEqual(result["stages"]["fp32"]["calls"],
                             {"zero_warmup": 5, "external_reference": 3,
                              "evaluation": 64, "total": 72})
            self.assertEqual(result["stages"]["int8"]["calls"],
                             {"zero_warmup": 5, "external_reference": 0,
                              "evaluation": 64, "total": 69})
            fp, iq = f["sessions"]
            self.assertEqual((fp.local_calls, iq.local_calls), (72, 69))
            self.assertEqual(fp.feed_values[5:8],
                             [float(np.float32(i / 100.0)) for i in range(3)])
            self.assertEqual(fp.feed_values[8:], iq.feed_values[5:])
            self.assertEqual(len(fp.feed_values[8:]), 64)
            self.assertEqual(
                [x["source_id"] for x in result["ordered_images"]],
                [f"source-{i}" for i in range(64)])
            fp_meta = json.loads((f["output"] / "fp32/capture.json").read_text())
            self.assertEqual(len(fp_meta["reference_checks"]), 3)
            self.assertEqual(len(fp_meta["images"]), 64)
            iq_meta = json.loads(
                (f["output"] / "int8/capture.json").read_text())
            self.assertEqual(len(iq_meta["images"]), 64)
            for fp_row, iq_row in zip(fp_meta["images"], iq_meta["images"]):
                self.assertEqual(fp_row["tensor_sha256"], iq_row["tensor_sha256"])
            self.assertEqual(len(f["np_load_calls"]), 2)

    def test_selective_profile_rejects_wrong_candidate_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self.fixture(Path(tmp), count=64, selective=True)
            for item in f["patches"]:
                item.start()
            try:
                with patch.object(capture, "SELECTIVE_INT8_MODEL_SHA256", "f" * 64):
                    with self.assertRaisesRegex(ValueError, "candidate identity"):
                        capture.main(f["argv"])
                self.assertFalse(f["output"].exists())
            finally:
                for item in reversed(f["patches"]):
                    item.stop()

    def test_bad_preprocessor_feed_rejected_before_reference_or_eval_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self.fixture(Path(tmp), bad_feed=True)
            with self.assertRaisesRegex(ValueError, "images feed must be float32"):
                self.run_patched_main(f)
            failure = json.loads((f["output"] / "failure.json").read_text())
            self.assertEqual(failure["stage"], "fp32")
            self.assertEqual(failure["progress_counters"]["warmup_completed"], 5)
            self.assertEqual(failure["progress_counters"]["reference_attempts"], 0)
            self.assertEqual(failure["fp32_raw_files"], 0)
            self.assertEqual(failure["int8_raw_files"], 0)
            self.assertEqual(f["sessions"][0].local_calls, 5)

    def test_candidate_midrun_failure_keeps_completed_fp32_and_partial_int8(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self.fixture(Path(tmp))
            FakeSession.fail_candidate_local_call = 7
            with self.assertRaisesRegex(RuntimeError, "candidate mid-evaluation"):
                self.run_patched_main(f)
            failure = json.loads((f["output"] / "failure.json").read_text())
            self.assertEqual(failure["stage"], "int8")
            self.assertEqual(failure["completed_stages"], ["fp32"])
            self.assertEqual(failure["fp32_raw_files"], 45)
            self.assertEqual(failure["int8_raw_files"], 2)
            self.assertEqual(len(failure["progress_counters"]["evaluation_records"]), 2)
            self.assertTrue((f["output"] / "fp32/capture.json").is_file())
            self.assertTrue((f["output"] / "int8/raw-00.npy").is_file())
            self.assertFalse((f["output"] / "paired-capture.json").exists())

    def test_selective_candidate_failure_preserves_all_fp32_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = self.fixture(Path(tmp), count=64, selective=True)
            FakeSession.fail_candidate_local_call = 7
            with self.assertRaisesRegex(RuntimeError, "candidate mid-evaluation"):
                self.run_patched_main(f)
            failure = json.loads((f["output"] / "failure.json").read_text())
            self.assertEqual(failure["stage"], "int8")
            self.assertEqual(failure["completed_stages"], ["fp32"])
            self.assertEqual(failure["fp32_raw_files"], 64)
            self.assertEqual(failure["int8_raw_files"], 2)
            self.assertTrue((f["output"] / "fp32/capture.json").is_file())
            self.assertFalse((f["output"] / "paired-capture.json").exists())

    def test_launcher_builds_bounded_paired_capture_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "results/m4").mkdir(parents=True)
            scripts = workspace / "scripts/yolo11n"
            scripts.mkdir(parents=True)
            runner = scripts / "onnx_capture.py"
            runner.write_text("capture runner")
            helper = scripts / "host_fp32_export_screen.py"
            helper.write_text("frozen helper")
            (workspace / ".venv/bin").mkdir(parents=True)
            python = workspace / ".venv/bin/python"
            python.write_text("")
            paths = []
            for name in ("fp32.onnx", "candidate.onnx", "manifest.json",
                         "references-input.npz", "references-ort.npz"):
                path = workspace / name
                path.write_text(name)
                paths.append(path)
            image_dir = workspace / "images"
            image_dir.mkdir()
            root = workspace / "results/m4/paired-run"
            classmeta = (workspace /
                         "results/m4/yolo11n-fp32-export-20261116-terra-f931/"
                         "output/attempt/02-original.json")
            classmeta.parent.mkdir(parents=True)
            classmeta.write_text("{}")
            disk = types.SimpleNamespace(free=8 * 1024**3)
            def fake_sha(path):
                path = Path(path)
                if path == paths[0]:
                    return BASELINE_SHA
                if path == paths[1]:
                    return CANDIDATE_SHA
                if path == helper:
                    return HELPER_SHA
                if path == classmeta:
                    return IDENTITY
                return IDENTITY
            with patch.object(launcher, "WORKSPACE", workspace), \
                 patch.object(launcher, "CAPTURE_RUNNER", runner), \
                 patch.object(launcher, "SCREEN_HELPER", helper), \
                 patch.object(launcher, "SCREEN_HELPER_SHA256", HELPER_SHA), \
                 patch.object(launcher, "PAIRED_INT8_MODEL_SHA256", CANDIDATE_SHA), \
                 patch.object(launcher, "PYTHON", python), \
                 patch.object(launcher, "sha", side_effect=fake_sha), \
                 patch.object(launcher, "mem_available", return_value=8 * 1024**3), \
                 patch.object(launcher.shutil, "disk_usage", return_value=disk), \
                 patch.object(launcher, "tree_bytes", return_value=1), \
                 patch.object(launcher, "process_tree_rss", return_value=1), \
                 patch.object(launcher, "supervise", return_value={
                     "exit": 0, "reason": None, "elapsed_seconds": 1.0,
                     "peak_observed_tree_rss_bytes": 1}), \
                 patch.object(launcher.subprocess, "Popen") as popen:
                popen.return_value.pid = 4567
                code = launcher.main([
                    "--paired-45", "--root", str(root), "--model", str(paths[0]),
                    "--paired-model", str(paths[1]), "--manifest", str(paths[2]),
                    "--images-dir", str(image_dir), "--reference-inputs", str(paths[3]),
                    "--reference-outputs", str(paths[4])])
            self.assertEqual(code, 0)
            packet = json.loads((root / "packet.json").read_text())
            self.assertEqual(packet["mode"], "paired-capture-45")
            self.assertEqual(packet["deadline_seconds"], 1200)
            self.assertIn("1200s total", packet["deadline_basis"])
            self.assertEqual(packet["paired_stage_call_budget"]["total_calls"], 103)
            self.assertEqual(packet["output_limit_bytes"], 512 * 1024**2)
            self.assertEqual(packet["tree_rss_limit_bytes"], 2 * 1024**3)
            self.assertEqual(packet["poll_interval_seconds"], 0.1)
            self.assertEqual(packet["network_namespace"], "unshare-net")
            self.assertEqual(packet["capture_input_sha256"][str(paths[1])], CANDIDATE_SHA)
            self.assertIn("--paired-model", packet["argv"])
            self.assertIn(str(paths[1]), packet["argv"])
            self.assertIn("--unshare-net", packet["argv"])


class OfflineAnalysisTests(unittest.TestCase):
    def raw_pair(self):
        fp = np.zeros((1, 84, 8400), dtype=np.float32)
        iq = np.zeros((1, 84, 8400), dtype=np.float32)
        fp[0, :4, 0] = [5, 5, 4, 4]
        iq[0, :4, 0] = [5.2, 5, 4, 4]
        fp[0, 4, 0], fp[0, 5, 0] = 0.9, 0.1
        iq[0, 4, 0], iq[0, 5, 0] = 0.24, 0.26
        return fp, iq

    def test_numeric_components_threshold_crossings_and_class_aware_changes(self):
        fp, iq = self.raw_pair()
        report = analysis.analyze_image(
            fp, iq, {"scale": 1, "left": 0, "top": 0,
                     "image_size": [10, 10]}, decode_helper.decode)
        self.assertEqual(report["raw_tensor"]["boxes_xywh"]["elements"], 4 * 8400)
        self.assertEqual(report["raw_tensor"]["class_scores"]["elements"], 80 * 8400)
        self.assertAlmostEqual(report["raw_tensor"]["boxes_xywh"]["max_abs"], 0.2,
                               places=5)
        argmax = report["raw_tensor"]["class_argmax"]
        self.assertEqual(argmax["changed_anchor_count"], 1)
        self.assertEqual(argmax["transition_histogram_fp32_class_rows_int8_class_columns"][0][1], 1)
        crossings = report["raw_tensor"]["confidence_threshold_crossings_by_class"]
        self.assertEqual(len(crossings), 80)
        self.assertEqual(crossings[0]["crossed_down_below_0_25"], 1)
        self.assertEqual(crossings[1]["crossed_up_to_at_or_above_0_25"], 1)
        post = report["postprocess"]
        self.assertEqual(post["matched_count"], 0)
        self.assertEqual(post["lost_count"], 1)
        self.assertEqual(post["added_count"], 1)
        self.assertEqual(post["per_class"][0]["lost"], 1)
        self.assertEqual(post["per_class"][1]["added"], 1)

    def test_deterministic_match_ties_and_class_aware_rejection(self):
        box = [0.0, 0.0, 2.0, 2.0]
        fp = [(box, 0.8, 3), (box, 0.8, 3), (box, 0.9, 4)]
        iq = [(box, 0.8, 3), (box, 0.8, 3), (box, 0.9, 5)]
        matched, lost, added = analysis.greedy_class_aware_matches(fp, iq)
        self.assertEqual([(row["fp32_index"], row["int8_index"]) for row in matched],
                         [(0, 0), (1, 1)])
        self.assertEqual(lost, [2])
        self.assertEqual(added, [2])

    def test_predeclared_pooled_gate_boundaries_and_undefined(self):
        matched = [{"iou": 0.90, "score_abs_diff": 0.05} for _ in range(95)]
        result = analysis.pooled_research_gate(100, 5, matched)
        self.assertEqual(result["status"], "PASS")
        self.assertAlmostEqual(result["pooled"]["p95_score_abs_error_linear"], 0.05)
        self.assertEqual(analysis.pooled_research_gate(0, 0, matched)["status"],
                         "UNDEFINED")
        self.assertEqual(analysis.pooled_research_gate(10, 0, [])["status"],
                         "UNDEFINED")
        self.assertEqual(analysis.pooled_research_gate(
            100, 6, matched)["status"], "FAIL")

    def test_empty_and_degenerate_boxes_are_explicit_not_silently_matched(self):
        empty = np.zeros((1, 84, 8400), dtype=np.float32)
        result = analysis.analyze_image(
            empty, empty.copy(),
            {"scale": 1, "left": 0, "top": 0, "image_size": [10, 10]},
            decode_helper.decode)
        self.assertEqual(result["postprocess"]["fp32_detection_count"], 0)
        self.assertEqual(result["postprocess"]["matched_count"], 0)
        degenerate = empty.copy()
        degenerate[0, :4, 0] = [5, 5, 0, 2]
        degenerate[0, 4, 0] = 0.8
        result = analysis.analyze_image(
            degenerate, degenerate.copy(),
            {"scale": 1, "left": 0, "top": 0, "image_size": [10, 10]},
            decode_helper.decode)
        self.assertEqual(result["postprocess"]["fp32_degenerate_positive_score_box_indices"], [0])
        self.assertEqual(result["postprocess"]["matched_count"], 0)

    def test_bad_raw_dtype_shape_nonfinite_and_invalid_geometry_rejected(self):
        fp, iq = self.raw_pair()
        geometry = {"scale": 1, "left": 0, "top": 0, "image_size": [10, 10]}
        with self.assertRaisesRegex(ValueError, "shape"):
            analysis.analyze_image(fp[:, :, :10], iq[:, :, :10], geometry, decode_helper.decode)
        with self.assertRaisesRegex(ValueError, "float32"):
            analysis.analyze_image(fp.astype(np.float64), iq, geometry, decode_helper.decode)
        bad = iq.copy()
        bad[0, 4, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            analysis.analyze_image(fp, bad, geometry, decode_helper.decode)
        with self.assertRaisesRegex(ValueError, "geometry"):
            analysis.analyze_image(fp, iq, {**geometry, "scale": 0}, decode_helper.decode)

    def paired_metadata_fixture(self, root, *, int8_tensor_sha="a" * 64,
                                omit_int8_tensor_sha=False):
        pair_root = root / "pair"
        fp_root, iq_root = pair_root / "fp32", pair_root / "int8"
        fp_root.mkdir(parents=True)
        iq_root.mkdir(parents=True)
        fp_images, iq_images, ordered = [], [], []
        for index in range(45):
            filename = f"image-{index:02d}.jpg"
            image_sha = f"{index:064x}"
            fp_raw_name = iq_raw_name = f"raw-{index:02d}.npy"
            (fp_root / fp_raw_name).write_bytes(b"raw-fp32")
            (iq_root / iq_raw_name).write_bytes(b"raw-int8")
            fp_row = {
                "index": index, "filename": filename, "image_sha256": image_sha,
                "tensor_sha256": "a" * 64, "raw_file": fp_raw_name,
                "raw_sha256": "c" * 64,
                "letterbox": {"scale": 1.0, "left": 0, "top": 0,
                              "image_size": [640, 640]},
            }
            iq_row = {
                "index": index, "filename": filename, "image_sha256": image_sha,
                "tensor_sha256": int8_tensor_sha, "raw_file": iq_raw_name,
                "raw_sha256": "c" * 64,
                "letterbox": {"scale": 1.0, "left": 0, "top": 0,
                              "image_size": [640, 640]},
            }
            if omit_int8_tensor_sha:
                iq_row.pop("tensor_sha256")
            fp_images.append(fp_row)
            iq_images.append(iq_row)
            ordered.append({"index": index, "filename": filename,
                            "sha256": image_sha})
        (fp_root / "capture.json").write_text(json.dumps({
            "model_sha256": analysis.BASELINE_SHA256,
            "manifest_sha256": analysis.MANIFEST_SHA256,
            "external_reference_checks_enabled": True,
            "reference_checks": [
                {"comparison": {"pass": True}} for _ in range(3)],
            "images": fp_images,
        }))
        (iq_root / "capture.json").write_text(json.dumps({
            "model_sha256": analysis.INT8_SHA256,
            "manifest_sha256": analysis.MANIFEST_SHA256,
            "external_reference_checks_enabled": False,
            "reference_checks": [],
            "images": iq_images,
        }))
        (pair_root / "paired-capture.json").write_text(json.dumps({
            "status": "CAPTURE_COMPLETE",
            "fp32_model_sha256": analysis.BASELINE_SHA256,
            "candidate_model_sha256": analysis.INT8_SHA256,
            "manifest_sha256": analysis.MANIFEST_SHA256,
            "class_mapping": {str(i): f"class-{i}" for i in range(80)},
            "ordered_images": ordered,
        }))
        return pair_root

    def run_pair_until_first_raw_compare(self, pair_root, output):
        class ReachedRawComparison(Exception):
            pass
        with patch.object(analysis, "sha256", return_value="c" * 64), \
             patch.object(analysis, "load_decode", return_value=decode_helper.decode), \
             patch.object(analysis.np, "load", return_value=np.zeros(
                 (1, 84, 8400), dtype=np.float32)), \
             patch.object(analysis, "analyze_image",
                          side_effect=ReachedRawComparison("valid pair reached comparison")):
            with self.assertRaisesRegex(ReachedRawComparison, "reached comparison"):
                analysis.analyze_pair(pair_root, output)

    def test_pair_analysis_rejects_one_changed_tensor_hash_before_raw_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair_root = self.paired_metadata_fixture(
                root, int8_tensor_sha="b" * 64)
            with patch.object(analysis, "sha256", return_value="c" * 64), \
                 patch.object(analysis, "load_decode", return_value=decode_helper.decode), \
                 patch.object(analysis, "analyze_image") as compare:
                with self.assertRaisesRegex(
                        ValueError, "comparability failure: FP32/INT8 tensor_sha256 mismatch"):
                    analysis.analyze_pair(pair_root, root / "analysis")
            compare.assert_not_called()
            self.assertFalse((root / "analysis").exists())

    def test_pair_analysis_rejects_missing_tensor_hash_before_raw_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair_root = self.paired_metadata_fixture(
                root, omit_int8_tensor_sha=True)
            with patch.object(analysis, "sha256", return_value="c" * 64), \
                 patch.object(analysis, "load_decode", return_value=decode_helper.decode), \
                 patch.object(analysis, "analyze_image") as compare:
                with self.assertRaisesRegex(
                        ValueError, "comparability failure: missing INT8 tensor_sha256"):
                    analysis.analyze_pair(pair_root, root / "analysis")
            compare.assert_not_called()
            self.assertFalse((root / "analysis").exists())

    def test_pair_analysis_rejects_malformed_tensor_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair_root = self.paired_metadata_fixture(
                root, int8_tensor_sha="z" * 64)
            with patch.object(analysis, "sha256", return_value="c" * 64), \
                 patch.object(analysis, "load_decode", return_value=decode_helper.decode), \
                 patch.object(analysis, "analyze_image") as compare:
                with self.assertRaisesRegex(
                        ValueError, "comparability failure: malformed INT8 tensor_sha256"):
                    analysis.analyze_pair(pair_root, root / "analysis")
            compare.assert_not_called()
            self.assertFalse((root / "analysis").exists())

    def test_pair_analysis_continues_for_valid_equal_tensor_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair_root = self.paired_metadata_fixture(root)
            self.run_pair_until_first_raw_compare(pair_root, root / "analysis")

    def test_analyzer_rejects_arbitrary_profile_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair_root = self.paired_metadata_fixture(root)
            pair_path = pair_root / "paired-capture.json"
            metadata = json.loads(pair_path.read_text())
            metadata["profile"] = "another-64-image-profile"
            pair_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "unapproved paired capture profile"):
                analysis.analyze_pair(pair_root, root / "analysis")


if __name__ == "__main__":
    unittest.main()
