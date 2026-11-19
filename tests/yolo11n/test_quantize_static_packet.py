"""Mocked quantization invocation and load-only audit contracts; no real ORT."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/yolo11n/quantize_static_packet.py"
SPEC = importlib.util.spec_from_file_location("quantize_packet_stage_a", SCRIPT)
packet = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packet)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def value_info(name, dims):
    shape = types.SimpleNamespace(dim=[
        types.SimpleNamespace(dim_value=d, dim_param="") for d in dims])
    return types.SimpleNamespace(
        name=name, type=types.SimpleNamespace(
            tensor_type=types.SimpleNamespace(shape=shape, elem_type=1)))


def node(name, op, inputs, outputs, axis=None):
    attrs = [] if axis is None else [types.SimpleNamespace(name="axis", i=axis)]
    return types.SimpleNamespace(name=name, op_type=op, input=inputs,
                                 output=outputs, attribute=attrs)


def make_model(candidate=False, source_names=None, quantized_count=1,
               single_channel=False):
    source_names = source_names or [f"conv{i}" for i in range(88)]
    source_weights = {
        f"w{i}": np.ones(
            (1 if single_channel and i == 0 else 2, 1, 1, 1),
            dtype=np.float32)
        for i in range(88)}
    inits = [types.SimpleNamespace(name=f"w{i}", data_location=0, external_data=[])
             for i in range(88)]
    nodes = [node(name, "Conv", ["images", f"w{i}"], [f"out{i}"])
             for i, name in enumerate(source_names)]
    arrays = dict(source_weights)
    if candidate:
        inits = []
        arrays["as"] = np.asarray(0.125, dtype=np.float32)
        arrays["az"] = np.asarray(128, dtype=np.uint8)
        inits.extend(types.SimpleNamespace(
            name=value, data_location=0, external_data=[])
            for value in ("as", "az"))
        nodes = [
            node("activation_q", "QuantizeLinear", ["images", "as", "az"], ["aq"]),
            node("activation_dq", "DequantizeLinear", ["aq", "as", "az"], ["adq"]),
        ]
        for i, name in enumerate(source_names):
            if i < quantized_count:
                count = source_weights[f"w{i}"].shape[0]
                qname, sname, zname, dqname = (
                    f"wq{i}", f"ws{i}", f"wz{i}", f"wdq{i}")
                arrays[qname] = np.ones(
                    source_weights[f"w{i}"].shape, dtype=np.int8)
                arrays[sname] = np.full((count,), 0.25, dtype=np.float32)
                arrays[zname] = np.zeros((count,), dtype=np.int8)
                inits.extend(types.SimpleNamespace(
                    name=value, data_location=0, external_data=[])
                    for value in (qname, sname, zname))
                nodes.append(node(
                    f"weight_dq{i}", "DequantizeLinear",
                    [qname, sname, zname], [dqname], axis=0))
                nodes.append(node(name, "Conv", ["adq", dqname], [f"out{i}"]))
            else:
                weight_name = f"w{i}"
                arrays[weight_name] = source_weights[weight_name]
                inits.append(types.SimpleNamespace(
                    name=weight_name, data_location=0, external_data=[]))
                nodes.append(node(
                    name, "Conv", ["adq", weight_name], [f"out{i}"]))
    props = [types.SimpleNamespace(key="names", value=str({i: f"class-{i}" for i in range(80)}))]
    graph = types.SimpleNamespace(
        initializer=inits, node=nodes,
        input=[value_info("images", [1, 3, 640, 640])],
        output=[value_info("output0", [1, 84, 8400])])
    return (types.SimpleNamespace(graph=graph,
        opset_import=[types.SimpleNamespace(domain="", version=17)],
        metadata_props=props), arrays)


class QuantizationRunnerTests(unittest.TestCase):
    def setup_sandbox(self, root, mutate=None, selective=False):
        source = root / "baseline.onnx"
        source.write_bytes(b"fp32 untouched")
        helper = root / "screen.py"
        helper.write_text(
            "import numpy as np\n"
            "def letterbox(image):\n"
            "    value = int(image.path.stem[-2:]) / 64\n"
            "    return np.full((3, 640, 640), value, dtype=np.float32), 1, 0, 0\n")
        config = root / "config.json"
        classes = root / "classes.json"
        mapping = {str(i): f"class-{i}" for i in range(80)}
        classes.write_text(json.dumps({"head": {"names": mapping}}))
        if selective:
            selected_names = [
                f"/model.{i % 23}/selected{i}/Conv" for i in range(63)]
            excluded_names = [
                f"/model.23/detect{i}/Conv" for i in range(25)]
            source_names = selected_names + excluded_names
        else:
            selected_names = excluded_names = None
            source_names = [f"conv{i}" for i in range(88)]
        profile = root / "conv-profile.json"
        profile.write_text(json.dumps({"nodes": [
            {"name": name} for name in source_names]}))
        rows = []
        for i in range(64):
            image = root / f"image-{i:02d}.jpg"
            image.write_bytes(f"image-{i}".encode())
            rows.append({"path": str(image), "sha256": sha(image),
                         "source_id": f"coco_2017:train2017:{i}"})
        calibration = root / "calibration.json"
        calibration.write_text(json.dumps({"images": rows}))
        evaluation = root / "evaluation.json"
        evaluation.write_text(json.dumps([
            {"sha256": "eval-hash-not-real", "filename": "openimages__deadbeefdeadbeef.jpg"}
        ]))
        config_data = {
            "input_sha256": sha(source),
            "format": "QDQ",
            "method": "static MinMax",
            "op_types_to_quantize": ["Conv"],
            "quantized_node_count": 63 if selective else 88,
            "weight_type": "QInt8",
            "activation_type": "QUInt8",
            "per_channel": True,
            "reduce_range": False,
            "extra_options": {
                "ActivationSymmetric": False, "WeightSymmetric": True},
            "quant_pre_process":
                "NONE; preserve source graph and avoid additional fusion/difference",
            "calibration_manifest_sha256": sha(calibration),
            "required_output_contract": {
                "all_80_class_mapping_preserved": True,
                "input_name_shape": ["images", [1, 3, 640, 640]],
                "output_name_shape": ["output0", [1, 84, 8400]],
            },
        }
        if selective:
            config_data.update({
                "quantized_node_names": selected_names,
                "excluded_fp32_node_count": 25,
                "excluded_fp32_node_names": excluded_names,
            })
        config.write_text(json.dumps(config_data))
        output = root / "exclusive-run"

        class FakeTensorProto:
            EXTERNAL = 1

        source_model, _source_arrays = make_model(
            False, source_names=source_names, single_channel=selective)
        candidate_model, arrays = make_model(
            True, source_names=source_names,
            quantized_count=63 if selective else 1,
            single_channel=selective)
        fake_onnx = types.ModuleType("onnx")
        fake_onnx.TensorProto = FakeTensorProto
        checker_calls = []
        fake_onnx.checker = types.SimpleNamespace(
            check_model=lambda model: checker_calls.append(model))
        fake_onnx.load = lambda path, load_external_data=False: (
            candidate_model if str(path).endswith("candidate.onnx") else
            candidate_model if str(path).endswith("yolo11n-int8.onnx") else source_model)
        fake_onnx.numpy_helper = types.SimpleNamespace(to_array=lambda tensor: arrays[tensor.name])

        class ReaderBase:
            pass
        quant_api = types.ModuleType("onnxruntime.quantization")
        quant_api.CalibrationDataReader = ReaderBase
        quant_api.CalibrationMethod = types.SimpleNamespace(MinMax="MinMax")
        quant_api.QuantFormat = types.SimpleNamespace(QDQ="QDQ")
        quant_api.QuantType = types.SimpleNamespace(QInt8="QInt8", QUInt8="QUInt8")
        feed_values = []
        quant_kwargs = {}
        def fake_quantize(input_model, output_model, reader, **kwargs):
            input_model = Path(input_model)
            self.assertEqual(
                input_model.name, "yolo11n-fp32-working-copy.onnx")
            self.assertEqual(input_model.parent.name, "ort-input-stage")
            self.assertEqual(sha(input_model), sha(source))
            self.assertEqual(input_model.read_bytes(), source.read_bytes())
            quant_kwargs.update(kwargs)
            while True:
                feed = reader.get_next()
                if feed is None:
                    break
                tensor = feed["images"]
                self.assertEqual(tensor.shape, (1, 3, 640, 640))
                self.assertEqual(tensor.dtype, np.float32)
                feed_values.append(float(tensor[0, 0, 0, 0]))
                if mutate == "calibration":
                    Path(rows[0]["path"]).write_bytes(b"changed protected image")
            if mutate != "no_output":
                Path(output_model).write_bytes(b"candidate")
        quant_api.quantize_static = fake_quantize
        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.__version__ = "mock-ort"
        fake_ort.__path__ = []
        fake_ort.quantization = quant_api
        class Options:
            def __init__(self):
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.enable_profiling = True
                self.graph_optimization_level = None
        fake_ort.SessionOptions = Options
        fake_ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL="ALL")
        sessions = []
        class Session:
            def __init__(self, path, sess_options, providers):
                self.path, self.options, self.requested = path, sess_options, providers
                self.run_calls = 0
                sessions.append(self)
            def get_providers(self):
                return ["CPUExecutionProvider"]
            def run(self, *_args):
                self.run_calls += 1
                raise AssertionError("load-only audit must never call inference")
        fake_ort.InferenceSession = Session

        class FakeImage:
            def __init__(self, path):
                self.path = Path(path)
            def __enter__(self): return self
            def __exit__(self, *_args): return False
            def convert(self, _mode): return self
        fake_pil = types.ModuleType("PIL")
        fake_pil.Image = types.SimpleNamespace(open=lambda path: FakeImage(path))
        args = types.SimpleNamespace(
            model=str(source), calibration_manifest=str(calibration),
            evaluation_manifest=str(evaluation), screen_helper=str(helper),
            screen_helper_sha256=sha(helper), config=str(config),
            class_metadata=str(classes), run_output=str(output))
        patches = [
            patch.object(packet, "MODEL_SHA256", sha(source)),
            patch.object(packet, "CALIBRATION_SHA256", sha(calibration)),
            patch.object(packet, "EVALUATION_SHA256", sha(evaluation)),
            patch.object(packet, "CLASS_METADATA_SHA256", sha(classes)),
            patch.object(packet, "CONFIG_SHA256", sha(config)),
            patch.object(packet, "CONFIG", config if not selective else root / "unused-legacy-config.json"),
            patch.object(packet, "SELECTIVE_CONFIG", config if selective else root / "unused-selective-config.json"),
            patch.object(packet, "SELECTIVE_CONFIG_SHA256", sha(config) if selective else "unused-selective-hash"),
            patch.object(packet, "CONV_PROFILE", profile),
            patch.object(packet, "CONV_PROFILE_SHA256", sha(profile)),
            patch.object(packet, "SCREEN_HELPER_PATH", helper),
            patch.object(packet, "SCREEN_HELPER_SHA256", sha(helper)),
            patch.object(packet, "EXPECTED_RUN_OUTPUT", output),
            patch.dict("sys.modules", {
                "onnx": fake_onnx, "onnxruntime": fake_ort,
                "onnxruntime.quantization": quant_api, "PIL": fake_pil,
            }),
            patch.dict("os.environ", {"YOLO_QUANTIZE_STATIC_GUARDED": "YES"}),
        ]
        return (args, patches, feed_values, quant_kwargs, sessions, rows,
                output, source, checker_calls, selected_names, excluded_names)

    def test_streams_all_64_with_frozen_quantization_and_load_only_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, patches, feeds, kwargs, sessions, _rows, output, _source, checker_calls, _, _ = \
                self.setup_sandbox(Path(tmp))
            started = []
            try:
                for item in patches:
                    started.append(item.start())
                self.assertEqual(packet.run(args), 0)
            finally:
                for item in reversed(patches):
                    item.stop()
            self.assertEqual(len(feeds), 64)
            self.assertEqual(feeds[0], 0.0)
            self.assertAlmostEqual(feeds[-1], 63 / 64)
            self.assertEqual(kwargs["quant_format"], "QDQ")
            self.assertEqual(kwargs["op_types_to_quantize"], ["Conv"])
            self.assertTrue(kwargs["per_channel"])
            self.assertFalse(kwargs["reduce_range"])
            self.assertEqual(kwargs["weight_type"], "QInt8")
            self.assertEqual(kwargs["activation_type"], "QUInt8")
            self.assertEqual(kwargs["calibrate_method"], "MinMax")
            self.assertEqual(kwargs["extra_options"],
                             {"ActivationSymmetric": False, "WeightSymmetric": True})
            self.assertNotIn("nodes_to_quantize", kwargs)
            self.assertNotIn("nodes_to_exclude", kwargs)
            self.assertEqual(packet.CONFIG_SHA256,
                             "17e4d507477527d9d6658c07aba0d93a6e6c7f12ff13f825e5a06445bdc20e95")
            self.assertEqual(len(sessions), 1)
            self.assertEqual(len(checker_calls), 3)
            opts = sessions[0].options
            self.assertEqual(opts.intra_op_num_threads, 2)
            self.assertEqual(opts.inter_op_num_threads, 1)
            self.assertEqual(opts.graph_optimization_level, "ALL")
            self.assertFalse(opts.enable_profiling)
            self.assertEqual(sessions[0].requested, ["CPUExecutionProvider"])
            self.assertEqual(sessions[0].run_calls, 0)
            audit = json.loads((output / "generation-audit.json").read_text())
            self.assertEqual(audit["calibration_image_count"], 64)
            self.assertEqual(audit["audit"]["conv_nodes"][0]["classification"],
                             "qdq_int8_per_channel")
            self.assertEqual(len(audit["audit"]["fp32_fallback_conv_node_names"]), 87)
            self.assertEqual(audit["audit"]["audit_session"]["run_calls"], 0)
            self.assertEqual(audit["audit"]["class_mapping"], {
                str(i): f"class-{i}" for i in range(80)})
            self.assertTrue((output / "yolo11n-int8.onnx").is_file())
            self.assertEqual(
                sha(output / "ort-input-stage/yolo11n-fp32-working-copy.onnx"),
                sha(_source))
            self.assertEqual(audit["working_copy_sha256"], sha(_source))
            self.assertTrue(audit["working_copy_byte_identical_to_original"])
            self.assertEqual(audit["audit"]["source_opsets"], [["", 17]])

    def test_selective_config_passes_exact_63_25_lists_and_fp32_head_weight_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            (args, patches, feeds, kwargs, sessions, _rows, output, source,
             _checker, selected, excluded) = self.setup_sandbox(
                Path(tmp), selective=True)
            started = []
            try:
                for item in patches:
                    started.append(item.start())
                self.assertEqual(packet.run(args), 0)
            finally:
                for item in reversed(patches):
                    item.stop()
            self.assertEqual(len(feeds), 64)
            self.assertEqual(len(kwargs["nodes_to_quantize"]), 63)
            self.assertEqual(kwargs["nodes_to_quantize"], selected)
            self.assertEqual(len(kwargs["nodes_to_exclude"]), 25)
            self.assertEqual(kwargs["nodes_to_exclude"], excluded)
            self.assertFalse(set(selected) & set(excluded))
            self.assertEqual(set(selected) | set(excluded),
                             {f"/model.{i % 23}/selected{i}/Conv"
                              for i in range(63)} |
                             {f"/model.23/detect{i}/Conv"
                              for i in range(25)})
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].run_calls, 0)
            audit = json.loads((output / "generation-audit.json").read_text())
            result = audit["audit"]
            self.assertEqual(result["conv_classification_counts"], {
                "qdq_int8_per_channel": 63, "fp32_fallback": 25})
            self.assertEqual(
                result["selective_quantization_gate"]["selected_node_count"], 63)
            self.assertTrue(
                result["selective_quantization_gate"]["selected_nodes_all_valid_qdq"])
            self.assertTrue(
                result["selective_quantization_gate"]
                ["excluded_weights_all_bit_identical_fp32"])
            # A shared incoming activation DQ is not a quantized head weight.
            head_row = next(x for x in result["conv_nodes"]
                            if x["source_node"] == excluded[0])
            self.assertTrue(head_row["weight_quantization"]
                            ["activation_qdq_boundary"])
            self.assertFalse(head_row["weight_quantization"]
                             ["weight_qdq_boundary"])
            self.assertTrue(head_row["weight_quantization"]
                            ["weight_preserved_exact"])
            # The first selected Conv has one output channel; one per-channel
            # scale is valid because it exactly covers that channel.
            first = result["conv_nodes"][0]["weight_quantization"]
            self.assertEqual(first["scale_shape"], [1])
            self.assertEqual(first["expected_channel_count"], 1)
            self.assertEqual(result["conv_nodes"][0]["classification"],
                             "qdq_int8_per_channel")
            self.assertTrue(first["activation_quantization"]
                            ["valid_quint8_asymmetric_boundary"])
            self.assertEqual(source.read_bytes(), b"fp32 untouched")

    def test_authoritative_selective_config_hash_and_exact_partition_are_frozen(self):
        path = ROOT / packet.SELECTIVE_CONFIG
        self.assertEqual(
            packet.SELECTIVE_CONFIG_SHA256,
            "df476358818ad49105f30b769d2c152042cea3a147001765b66c62f3dd682f06")
        self.assertEqual(sha(path), packet.SELECTIVE_CONFIG_SHA256)
        config = json.loads(path.read_text())
        profile = json.loads((ROOT /
            "results/m4/yolo11n-selective-prep-20261118-luna-01/conv-partition.json")
            .read_text())
        source_names = (profile["selected_conv_nodes"]
                        + profile["excluded_model23_conv_nodes"])
        plan = packet.validate_quantization_config(
            config, "selective_63_25", source_names)
        self.assertEqual(plan["selected"], config["quantized_node_names"])
        self.assertEqual(len(plan["selected"]), 63)
        self.assertEqual(len(plan["excluded"]), 25)
        self.assertEqual(set(plan["selected"]) | set(plan["excluded"]),
                         set(source_names))
        self.assertFalse(set(plan["selected"]) & set(plan["excluded"]))

    def test_selective_config_rejects_all88_overlap_missing_node_and_wrong_options(self):
        path = ROOT / packet.SELECTIVE_CONFIG
        config = json.loads(path.read_text())
        profile = json.loads((ROOT /
            "results/m4/yolo11n-selective-prep-20261118-luna-01/conv-partition.json")
            .read_text())
        source_names = (profile["selected_conv_nodes"]
                        + profile["excluded_model23_conv_nodes"])
        all88 = dict(config)
        all88["quantized_node_count"] = 88
        all88["quantized_node_names"] = source_names
        with self.assertRaisesRegex(ValueError, "exact disjoint"):
            packet.validate_quantization_config(
                all88, "selective_63_25", source_names)
        overlap = dict(config)
        overlap["excluded_fp32_node_names"] = (
            config["excluded_fp32_node_names"][:-1]
            + [config["quantized_node_names"][0]])
        with self.assertRaisesRegex(ValueError, "exact disjoint"):
            packet.validate_quantization_config(
                overlap, "selective_63_25", source_names)
        missing = dict(config)
        missing["quantized_node_names"] = config["quantized_node_names"][:-1]
        with self.assertRaisesRegex(ValueError, "exact disjoint"):
            packet.validate_quantization_config(
                missing, "selective_63_25", source_names)
        wrong_options = dict(config)
        wrong_options["reduce_range"] = True
        with self.assertRaisesRegex(ValueError, "numerical/IO contract"):
            packet.validate_quantization_config(
                wrong_options, "selective_63_25", source_names)

    def test_selective_audit_rejects_missing_qdq_or_changed_fp32_head_weight(self):
        selected = [f"/model.{i % 23}/selected{i}/Conv" for i in range(63)]
        excluded = [f"/model.23/detect{i}/Conv" for i in range(25)]
        names = selected + excluded
        source, source_arrays = make_model(
            False, source_names=names, single_channel=True)
        fake_onnx = types.SimpleNamespace()
        helper_arrays = {}

        candidate, candidate_arrays = make_model(
            True, source_names=names, quantized_count=63,
            single_channel=True)
        candidate_arrays["w63"][0, 0, 0, 0] = 7.0
        tensors_by_id = {
            id(tensor): source_arrays[tensor.name]
            for tensor in source.graph.initializer}
        tensors_by_id.update({
            id(tensor): candidate_arrays[tensor.name]
            for tensor in candidate.graph.initializer})
        with self.assertRaisesRegex(ValueError, "excluded Conv FP32 weights changed"):
            packet.qdq_conv_profile(
                source, candidate, fake_onnx,
                types.SimpleNamespace(to_array=lambda tensor: tensors_by_id[id(tensor)]),
                selected, excluded)

        candidate, candidate_arrays = make_model(
            True, source_names=names, quantized_count=62,
            single_channel=True)
        tensors_by_id = {
            id(tensor): source_arrays[tensor.name]
            for tensor in source.graph.initializer}
        tensors_by_id.update({
            id(tensor): candidate_arrays[tensor.name]
            for tensor in candidate.graph.initializer})
        with self.assertRaisesRegex(ValueError, "selected Conv nodes lack validated"):
            packet.qdq_conv_profile(
                source, candidate, fake_onnx,
                types.SimpleNamespace(to_array=lambda tensor: tensors_by_id[id(tensor)]),
                selected, excluded)

        candidate, candidate_arrays = make_model(
            True, source_names=names, quantized_count=63,
            single_channel=True)
        tensors_by_id = {
            id(tensor): source_arrays[tensor.name]
            for tensor in source.graph.initializer}
        tensors_by_id.update({
            id(tensor): candidate_arrays[tensor.name]
            for tensor in candidate.graph.initializer})
        next(x for x in candidate.graph.node
             if x.name == "weight_dq0").attribute[0].i = 1
        with self.assertRaisesRegex(ValueError, "selected Conv nodes lack validated"):
            packet.qdq_conv_profile(
                source, candidate, fake_onnx,
                types.SimpleNamespace(to_array=lambda tensor: tensors_by_id[id(tensor)]),
                selected, excluded)

    def test_protected_calibration_hash_change_fails_and_preserves_partial_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, patches, _feeds, _kwargs, _sessions, rows, output, _source, _checker, _, _ = \
                self.setup_sandbox(Path(tmp), mutate="calibration")
            started = []
            try:
                for item in patches:
                    started.append(item.start())
                with self.assertRaisesRegex(RuntimeError, "protected .* changed"):
                    packet.run(args)
            finally:
                for item in reversed(patches):
                    item.stop()
            self.assertTrue((output / "yolo11n-int8.onnx").is_file())
            failure = json.loads((output / "failure.json").read_text())
            self.assertEqual(failure["status"], "FAILED")
            self.assertTrue(failure["candidate_exists"])
            self.assertNotEqual(
                failure["protected_sha256_before"][rows[0]["path"]],
                failure["protected_sha256_at_failure"][rows[0]["path"]])

    def test_working_copy_requires_expected_hash_missing_stage_and_exclusive_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.onnx"
            source.write_bytes(b"unchanged source model")
            stage = root / "stage"
            copy = packet.make_working_copy(source, stage, sha(source))
            self.assertEqual(copy.read_bytes(), source.read_bytes())
            self.assertEqual(sha(copy), sha(source))
            with self.assertRaises(FileExistsError):
                packet.make_working_copy(source, stage, sha(source))
            bad_stage = root / "bad-stage"
            with self.assertRaisesRegex(ValueError, "frozen source hash"):
                packet.make_working_copy(source, bad_stage, "0" * 64)
            self.assertTrue((bad_stage / "yolo11n-fp32-working-copy.onnx").is_file())
            self.assertEqual(
                sha(bad_stage / "yolo11n-fp32-working-copy.onnx"), sha(source))
            with self.assertRaises(FileNotFoundError):
                packet.make_working_copy(source, root / "missing" / "stage", sha(source))
            self.assertEqual(source.read_bytes(), b"unchanged source model")

    def test_quantizer_missing_candidate_fails_without_overwriting_staged_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, patches, _feeds, _kwargs, sessions, _rows, output, source, _checker, _, _ = \
                self.setup_sandbox(Path(tmp), mutate="no_output")
            try:
                for item in patches:
                    item.start()
                with self.assertRaisesRegex(RuntimeError, "did not create"):
                    packet.run(args)
            finally:
                for item in reversed(patches):
                    item.stop()
            failure = json.loads((output / "failure.json").read_text())
            copy = output / "ort-input-stage/yolo11n-fp32-working-copy.onnx"
            self.assertFalse(failure["candidate_exists"])
            self.assertFalse((output / "yolo11n-int8.onnx").exists())
            self.assertEqual(sha(copy), sha(source))
            self.assertEqual(sessions, [])

    def test_existing_run_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, patches, *_rest = self.setup_sandbox(Path(tmp))
            output = Path(args.run_output)
            output.mkdir()
            sentinel = output / "historical.txt"
            sentinel.write_text("preserve")
            try:
                for item in patches:
                    item.start()
                with self.assertRaises(FileExistsError):
                    packet.run(args)
            finally:
                for item in reversed(patches):
                    item.stop()
            self.assertEqual(sentinel.read_text(), "preserve")
            self.assertEqual(sorted(path.name for path in output.iterdir()), ["historical.txt"])

    def test_qdq_profile_reports_fp32_fallback_by_original_node_name(self):
        source, arrays = make_model(False)
        candidate, _candidate_arrays = make_model(False)
        fake_onnx = types.SimpleNamespace()
        helper = types.SimpleNamespace(to_array=lambda tensor: arrays[tensor.name])
        rows = packet.qdq_conv_profile(source, candidate, fake_onnx, helper)
        self.assertEqual(rows[0]["source_node"], "conv0")
        self.assertEqual(rows[0]["classification"], "fp32_fallback")

    def test_model_audit_rejects_external_tensor_data_without_loading_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unsafe.onnx"
            path.write_bytes(b"model metadata only")
            tensor = types.SimpleNamespace(
                name="weights", data_location=1,
                external_data=[types.SimpleNamespace(key="location", value="../escape.bin")])
            fake_model = types.SimpleNamespace(
                graph=types.SimpleNamespace(initializer=[tensor]))
            fake_onnx = types.SimpleNamespace(
                TensorProto=types.SimpleNamespace(EXTERNAL=1),
                load=lambda *_args, **_kwargs: fake_model)
            with self.assertRaisesRegex(ValueError, "external tensor data"):
                packet.safe_model(path, fake_onnx)

    def test_checker_failure_and_non_float_signature_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path, candidate_path, classes_path = (
                root / "source.onnx", root / "candidate.onnx", root / "classes.json")
            source_path.write_bytes(b"source")
            candidate_path.write_bytes(b"candidate")
            classes_path.write_text(json.dumps({"head": {"names": {
                str(i): f"class-{i}" for i in range(80)}}}))
            source, _source_arrays = make_model(False)
            candidate, _candidate_arrays = make_model(False)
            fake_onnx = types.SimpleNamespace(
                TensorProto=types.SimpleNamespace(EXTERNAL=1),
                checker=types.SimpleNamespace(
                    check_model=lambda _model: (_ for _ in ()).throw(
                        ValueError("checker rejected synthetic model"))),
                load=lambda path, **_kwargs: (
                    candidate if str(path).endswith("candidate.onnx") else source))
            with self.assertRaisesRegex(ValueError, "checker rejected"):
                packet.safe_model(source_path, fake_onnx)

            fake_onnx.checker.check_model = lambda _model: None
            candidate.graph.input[0].type.tensor_type.elem_type = 2
            fake_ort = types.SimpleNamespace()
            with self.assertRaisesRegex(ValueError, "input names/shapes changed"):
                packet.audit_candidate(
                    source_path, candidate_path, classes_path, fake_ort,
                    fake_onnx, types.SimpleNamespace(
                        to_array=lambda tensor: np.ones((2, 1, 1, 1), np.float32)))
            candidate.graph.input[0].type.tensor_type.elem_type = 1
            candidate.graph.output[0].type.tensor_type.elem_type = 2
            with self.assertRaisesRegex(ValueError, "output names/shapes changed"):
                packet.audit_candidate(
                    source_path, candidate_path, classes_path, fake_ort,
                    fake_onnx, types.SimpleNamespace(
                        to_array=lambda tensor: np.ones((2, 1, 1, 1), np.float32)))

    def test_clean_subprocess_entrypoint_import_smoke_no_model_or_session(self):
        python = ROOT / ".venv-yolo11-export-20261116-terra-b761/bin/python"
        helper = ROOT / "scripts/yolo11n/host_fp32_export_screen.py"
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": tempfile.gettempdir(),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        result = subprocess.run(
            [str(python), str(SCRIPT), "--validate-imports",
             "--screen-helper", str(helper),
             "--screen-helper-sha256", sha(helper)],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=60,
            check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "IMPORTS_OK")
        self.assertTrue(report["letterbox_callable"])
        self.assertTrue(report["quantize_static_callable"])
        self.assertTrue(report["nodes_to_quantize_supported"])
        self.assertTrue(report["nodes_to_exclude_supported"])
        self.assertFalse(report["model_loaded"])
        self.assertFalse(report["session_created"])
        self.assertEqual(report["inference_calls"], 0)
        self.assertNotIn("PYTHONPATH", env)


if __name__ == "__main__":
    unittest.main()
