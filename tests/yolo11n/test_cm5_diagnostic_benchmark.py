"""Mock-only regressions for the one-block YOLO11n diagnostic runner.

These tests never instantiate real ONNX Runtime, read real model artifacts,
open images through Pillow, contact a device, or execute benchmark scripts.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts/yolo11n/cm5_diagnostic_benchmark.py"
)
SPEC = importlib.util.spec_from_file_location("cm5_diagnostic_benchmark", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
METADATA_FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/cm5_model_names_metadata_fixture.json")
    .read_text(encoding="utf-8")
)
EXPECTED_NAMES = METADATA_FIXTURE["expected_names"]
FP32_NAMES_TEXT = METADATA_FIXTURE["models"]["fp32"]["metadata_value"]
INT8_NAMES_TEXT = METADATA_FIXTURE["models"]["selective_int8"]["metadata_value"]


class FakeClock:
    def __init__(self, events=None):
        self.value = 0
        self.events = events if events is not None else []

    def __call__(self):
        self.value += 1_000_000
        self.events.append("clock")
        return self.value


class FakeImage:
    size = (640, 480)

    def __init__(self, marker):
        self.marker = marker

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def convert(self, mode):
        assert mode == "RGB"
        return self


class FakeHelper:
    class Image:
        @staticmethod
        def open(path):
            marker = int(Path(path).stem.removeprefix("img"))
            return FakeImage(marker)

    @staticmethod
    def letterbox(image):
        return (np.full((3, 640, 640), image.marker / 255.0, np.float32),
                1.0, 0, 0)

    @staticmethod
    def decode(output, scale, left, top, image_size, conf):
        assert output.shape == (84, 8400)
        assert (scale, left, top, image_size, conf) == (1.0, 0, 0, (640, 480), 0.25)
        return []


class FakeSession:
    def __init__(self, events, *, bad_output=False, custom_names=None):
        self.events = events
        self.bad_output = bad_output
        self.custom_names = custom_names
        self.feeds = []
        self.output = np.zeros(runner.OUTPUT_SHAPE, dtype=np.float32)
        if bad_output:
            self.output[0, 0, 0] = np.nan

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_inputs(self):
        return [SimpleNamespace(
            name="images", shape=list(runner.INPUT_SHAPE), type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(
            name="output0", shape=list(runner.OUTPUT_SHAPE), type="tensor(float)")]

    def get_modelmeta(self):
        values = {}
        if self.custom_names is not None:
            values["names"] = self.custom_names
        return SimpleNamespace(custom_metadata_map=values)

    def run(self, output_names, feed):
        self.events.append("run")
        assert output_names == ["output0"]
        assert list(feed) == ["images"]
        value = feed["images"]
        self.feeds.append((value.shape, value.dtype, float(value[0, 0, 0, 0])))
        return [self.output]


class FakeORT:
    __version__ = runner.ORT_VERSION

    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = object()

    def __init__(self, *, bad_output=False, bad_provider=False, fail_load=False):
        self.events = []
        self.sessions = []
        self.options = []
        self.bad_output = bad_output
        self.bad_provider = bad_provider
        self.fail_load = fail_load
        self.custom_names = FP32_NAMES_TEXT

    class _Options:
        def __init__(self):
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.graph_optimization_level = None
            self.enable_profiling = True

    def SessionOptions(self):
        options = self._Options()
        self.options.append(options)
        return options

    def get_available_providers(self):
        return ["CPUExecutionProvider"]

    def InferenceSession(self, _path, *, sess_options, providers):
        self.events.append("construct")
        if self.fail_load:
            raise RuntimeError("synthetic session load failure")
        assert providers == ["CPUExecutionProvider"]
        assert sess_options.intra_op_num_threads == 2
        assert sess_options.inter_op_num_threads == 1
        assert sess_options.graph_optimization_level is self.GraphOptimizationLevel.ORT_ENABLE_ALL
        assert sess_options.enable_profiling is False
        session = FakeSession(
            self.events, bad_output=self.bad_output,
            custom_names=self.custom_names)
        if self.bad_provider:
            session.get_providers = lambda: ["AzureExecutionProvider"]
        self.sessions.append(session)
        return session


def make_case(tmp_path, monkeypatch):
    tmp_path.mkdir(parents=True, exist_ok=True)
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for index in range(runner.EVALUATION_COUNT):
        path = images / f"img{index:02d}.jpg"
        path.write_bytes(f"synthetic-{index}".encode())
        rows.append({"filename": path.name, "sha256": runner.sha256(path)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": rows}), encoding="utf-8")
    fp32 = tmp_path / "fp32.onnx"
    fp32.write_bytes(b"synthetic-fp32")
    candidate = tmp_path / "selective.onnx"
    candidate.write_bytes(b"synthetic-selective")
    metadata = tmp_path / "class-metadata.json"
    metadata.write_text(json.dumps({
        "head": {"names": EXPECTED_NAMES}}),
        encoding="utf-8")
    output = tmp_path / "new-output"
    real_sha = runner.sha256

    def fake_sha(path):
        path = Path(path)
        if path == fp32:
            return runner.FP32_SHA256
        if path == candidate:
            return runner.SELECTIVE_INT8_SHA256
        if path == manifest:
            return runner.MANIFEST_SHA256
        if path == metadata or path == runner.SHARED_HELPER_DEFAULT:
            return (runner.CLASS_METADATA_SHA256 if path == metadata
                    else runner.SHARED_HELPER_SHA256)
        return real_sha(path)

    monkeypatch.setattr(runner, "sha256", fake_sha)
    return {
        "model_fp32": fp32,
        "model_fp32_sha256": runner.FP32_SHA256,
        "model_int8": candidate,
        "model_int8_sha256": runner.SELECTIVE_INT8_SHA256,
        "images_root": images,
        "manifest": manifest,
        "manifest_sha256": runner.MANIFEST_SHA256,
        "helper_path": runner.SHARED_HELPER_DEFAULT,
        "helper_sha256": runner.SHARED_HELPER_SHA256,
        "class_metadata": metadata,
        "output": output,
        "git_revision": "57352659fc13e8337ee3f0af9e0c1c9dbfc64430",
        "git_dirty_state": "dirty",
        "command_argv": ["synthetic-runner", "--mock-only"],
        "ort_module": FakeORT(),
        "helper_module": FakeHelper,
        "clock": FakeClock(),
    }


def test_one_pair_uses_exact_options_warmups_order_and_45_measured_calls(
        tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    ort = kwargs["ort_module"]
    result = runner.run_benchmark(**kwargs)

    assert result["status"] == "COMPLETED_UNREVIEWED"
    assert result["result_label"] == "PERFORMANCE_DIAGNOSTIC_ONLY"
    assert result["quality_disposition"].startswith("selective candidate remains rejected")
    assert result["git_revision"] == "57352659fc13e8337ee3f0af9e0c1c9dbfc64430"
    assert result["git_dirty_state"] == "dirty"
    assert result["command_argv"] == ["synthetic-runner", "--mock-only"]
    assert len(result["runner_sha256"]) == 64
    assert result["total_forward_calls"] == 100
    assert result["completed_stages"] == ["fp32", "selective_int8"]
    assert len(ort.sessions) == 2
    assert [len(session.feeds) for session in ort.sessions] == [50, 50]
    for session in ort.sessions:
        assert all(feed[0] == runner.INPUT_SHAPE for feed in session.feeds)
        assert all(feed[1] == np.float32 for feed in session.feeds)
        assert session.feeds[:5] == [
            (runner.INPUT_SHAPE, np.float32, 0.0)] * 5
    assert (ort.sessions[0].feeds[5:] == ort.sessions[1].feeds[5:])
    assert [record["index"] for record in result["results"]["fp32"]["records"]] == list(range(45))
    assert result["results"]["fp32"]["model_only"]["n"] == 45
    assert result["results"]["fp32"]["model_only"]["mean"] == 1.0
    assert result["results"]["fp32"]["single_image_pipeline"]["n"] == 45
    assert result["results"]["fp32"]["session"]["providers_actual"] == [
        "CPUExecutionProvider"]
    assert result["results"]["fp32"]["session"]["intra_op_threads"] == 2
    assert result["results"]["fp32"]["session"]["inter_op_threads"] == 1
    assert result["results"]["fp32"]["session"]["profiling"] is False
    assert (kwargs["output"] / "fp32-measurements.jsonl").is_file()
    assert (kwargs["output"] / "selective_int8-measurements.jsonl").is_file()


@pytest.mark.parametrize("raw", [FP32_NAMES_TEXT, INT8_NAMES_TEXT])
def test_real_onnx_metadata_literal_names_are_accepted(raw):
    assert runner._parse_class_names(raw, EXPECTED_NAMES, "fixture") == EXPECTED_NAMES


def test_real_onnx_fixture_provenance_is_pinned():
    assert METADATA_FIXTURE["models"]["fp32"]["model_sha256"] == runner.FP32_SHA256
    assert METADATA_FIXTURE["models"]["selective_int8"]["model_sha256"] == (
        runner.SELECTIVE_INT8_SHA256)
    assert METADATA_FIXTURE["models"]["fp32"]["metadata_key"] == "names"
    assert METADATA_FIXTURE["models"]["selective_int8"]["metadata_key"] == "names"
    assert METADATA_FIXTURE["models"]["fp32"]["metadata_value"] == FP32_NAMES_TEXT
    assert METADATA_FIXTURE["models"]["selective_int8"]["metadata_value"] == INT8_NAMES_TEXT


def test_json_and_python_names_lists_are_accepted():
    names = [EXPECTED_NAMES[str(i)] for i in range(80)]
    assert runner._parse_class_names(json.dumps(names), EXPECTED_NAMES, "fixture") == EXPECTED_NAMES
    assert runner._parse_class_names(json.dumps(EXPECTED_NAMES), EXPECTED_NAMES, "fixture") == EXPECTED_NAMES


@pytest.mark.parametrize("raw", [
    '{"0":"person","0":"bicycle"}',
    "{0: 'person', 0: 'bicycle'}",
    "{0: 'person', '0': 'bicycle'}",
    "{True: 'person'}",
    "{False: 'person'}",
    "{-1: 'person'}",
    "{80: 'person'}",
    "{0.0: 'person'}",
    "{'00': 'person'}",
    "{' 0': 'person'}",
    "{'__import__(\"os\").system(\"true\")': 'x'}",
    "[]",
    "not a mapping",
])
def test_bad_literal_or_duplicate_id_is_rejected(raw):
    with pytest.raises(ValueError):
        runner._parse_class_names(raw, EXPECTED_NAMES, "fixture")


def test_python_literal_bool_and_int_string_collision_is_rejected():
    pairs = [f"{i}: {EXPECTED_NAMES[str(i)]!r}" for i in range(80)]
    pairs[0] = f"True: {EXPECTED_NAMES['0']!r}"
    with pytest.raises(ValueError):
        runner._parse_class_names("{" + ", ".join(pairs) + "}", EXPECTED_NAMES, "fixture")
    pairs[0] = f"0: {EXPECTED_NAMES['0']!r}"
    pairs[1] = f"'0': {EXPECTED_NAMES['1']!r}"
    with pytest.raises(ValueError):
        runner._parse_class_names("{" + ", ".join(pairs) + "}", EXPECTED_NAMES, "fixture")


@pytest.mark.parametrize("mapping", [
    {str(i): EXPECTED_NAMES[str(i)] for i in range(79)},
    {str(i): EXPECTED_NAMES[str(i)] for i in range(1, 80)} | {"80": "out-of-range"},
    {**EXPECTED_NAMES, "79": "changed-label"},
    {**EXPECTED_NAMES, "79": ""},
])
def test_missing_noncontiguous_or_changed_names_fail(mapping):
    with pytest.raises(ValueError):
        runner._parse_class_names(json.dumps(mapping), EXPECTED_NAMES, "fixture")


def test_oversized_names_metadata_fails_before_parse():
    with pytest.raises(ValueError, match="64 KiB"):
        runner._parse_class_names(" " * (64 * 1024 + 1), EXPECTED_NAMES, "fixture")


def test_model_run_is_bracketed_by_clock_and_decode_follows_timed_call(
        tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    events = []
    kwargs["clock"] = FakeClock(events)

    class OrderedHelper(FakeHelper):
        class Image:
            @staticmethod
            def open(path):
                events.append("open")
                return FakeImage(int(Path(path).stem.removeprefix("img")))

        @staticmethod
        def letterbox(image):
            events.append("letterbox")
            return FakeHelper.letterbox(image)

        @staticmethod
        def decode(*args, **kwargs):
            events.append("decode")
            return []

    kwargs["helper_module"] = OrderedHelper
    ort = kwargs["ort_module"]
    # Include the same event list in the fake session.
    ort.events = events
    runner.run_benchmark(**kwargs)
    first_eval_run = events.index("run", events.index("open"))
    assert events[first_eval_run - 1] == "clock"
    assert events[first_eval_run + 1] == "clock"
    assert events[first_eval_run - 4:first_eval_run] == [
        "clock", "open", "letterbox", "clock"]
    assert events[first_eval_run + 2:first_eval_run + 4] == [
        "decode", "clock"]


def test_model_hash_mismatch_fails_before_session_construction_and_records_failure(
        tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    real_sha = runner.sha256
    monkeypatch.setattr(
        runner, "sha256",
        lambda path: "0" * 64 if Path(path) == kwargs["model_fp32"]
        else real_sha(path),
    )
    with pytest.raises(ValueError, match="FP32 model hash mismatch"):
        runner.run_benchmark(**kwargs)
    assert kwargs["ort_module"].sessions == []
    failure = json.loads((kwargs["output"] / "failure.json").read_text())
    assert failure["status"] == "FAILED"
    assert failure["stage"] == "preflight"


def test_image_hash_mismatch_fails_before_session_construction(tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    image = kwargs["images_root"] / "img03.jpg"
    image.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="image hash mismatch"):
        runner.run_benchmark(**kwargs)
    assert kwargs["ort_module"].sessions == []


def test_helper_sha_is_pinned_before_helper_import(tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    kwargs["helper_module"] = None
    kwargs["helper_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="helper SHA"):
        runner.run_benchmark(**kwargs)
    assert kwargs["ort_module"].sessions == []


def test_bad_provider_or_output_is_terminal_and_partial_evidence_survives(
        tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    kwargs["ort_module"] = FakeORT(bad_provider=True)
    with pytest.raises(RuntimeError, match="actual providers"):
        runner.run_benchmark(**kwargs)
    failure = json.loads((kwargs["output"] / "failure.json").read_text())
    assert failure["exception_type"] == "RuntimeError"
    assert failure["completed_stages"] == []

    kwargs = make_case(tmp_path / "bad-output", monkeypatch)
    kwargs["ort_module"] = FakeORT(bad_output=True)
    with pytest.raises(ValueError, match="warmup 0 output"):
        runner.run_benchmark(**kwargs)
    assert (kwargs["output"] / "failure.json").is_file()


def test_session_load_failure_is_recorded_without_retry(tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    kwargs["ort_module"] = FakeORT(fail_load=True)
    with pytest.raises(RuntimeError, match="synthetic session load failure"):
        runner.run_benchmark(**kwargs)
    assert kwargs["ort_module"].events.count("construct") == 1
    failure = json.loads((kwargs["output"] / "failure.json").read_text())
    assert failure["completed_stages"] == []


def test_existing_output_is_refused_without_touching_contents(tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    kwargs["output"].mkdir()
    sentinel = kwargs["output"] / "preserve.txt"
    sentinel.write_text("user data", encoding="utf-8")
    with pytest.raises(FileExistsError):
        runner.run_benchmark(**kwargs)
    assert sentinel.read_text(encoding="utf-8") == "user data"
    assert kwargs["ort_module"].sessions == []


def test_statistics_use_linear_p95_and_no_sustained_rate_claim():
    summary = runner.summarize_ms(list(range(45)))
    assert summary["n"] == 45
    assert summary["p95_linear"] == pytest.approx(41.8)
    assert summary["population_stddev"] == pytest.approx(np.std(np.arange(45)))
    assert "not sustained throughput" in summary["rate_label"]
    assert summary["reciprocal_mean_single_call_per_second"] == pytest.approx(
        1000 / 22)
    assert runner.WARMUP_COUNT == 5
    assert runner.EVALUATION_COUNT == 45


def test_actual_frozen_class_metadata_sha_and_80_names_are_pinned_independently():
    expected = (
        "2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36"
    )
    actual_path = (
        Path(__file__).resolve().parents[2]
        / "results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json"
    )
    assert len(expected) == 64
    assert runner.CLASS_METADATA_SHA256 == expected
    assert runner.sha256(actual_path) == expected
    path, digest, names = runner._validate_class_metadata(actual_path)
    assert path == actual_path
    assert digest == expected
    assert len(names) == 80
    assert set(names) == {str(index) for index in range(80)}


def test_manifest_requires_exact_rows_and_candidate_label_is_nonpromotion(
        tmp_path, monkeypatch):
    kwargs = make_case(tmp_path, monkeypatch)
    data = json.loads(kwargs["manifest"].read_text())
    data["images"].pop()
    kwargs["manifest"].write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly 45 images"):
        runner.run_benchmark(**kwargs)
    assert kwargs["ort_module"].sessions == []
