"""Synthetic probe-contract tests; no ONNX generation, ORT session or device access."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.m4.m43_conv_kernel_probe import (
    INPUT_SHAPE,
    OUTPUT_SHAPE,
    summarize_quantized_graph,
    validate_pair,
)
from scripts.m4.m43_conv_kernel_remote import (
    exclusive_npz,
    record_actual_session_contract,
    validate_graph_audit,
)


class ProbeTests(unittest.TestCase):
    def test_signed_weight_dynamic_activation_graph_replacement(self):
        class DataType:
            @staticmethod
            def Name(value):
                return {3: "INT8", 2: "UINT8"}.get(value, "FLOAT")

        nodes = [
            SimpleNamespace(op_type="DynamicQuantizeLinear", name="dyn_x",
                            input=["input"], output=["x_q", "x_scale", "x_zero"]),
            SimpleNamespace(op_type="ConvInteger", name="probe_conv_quant",
                            input=["x_q", "weight_quantized", "x_zero", "weight_zero"],
                            output=["conv_i32"]),
            SimpleNamespace(op_type="Cast", name="cast", input=["conv_i32"], output=["cast_y"]),
            SimpleNamespace(op_type="Mul", name="scale", input=["cast_y", "scale"], output=["scaled"]),
            SimpleNamespace(op_type="Reshape", name="bias_reshape", input=["bias", "shape"],
                            output=["reshaped_bias"]),
            SimpleNamespace(op_type="Add", name="bias", input=["scaled", "reshaped_bias"],
                            output=["output"]),
        ]
        model = SimpleNamespace(
            graph=SimpleNamespace(
                node=nodes,
                initializer=[SimpleNamespace(name="weight_quantized", data_type=3),
                             SimpleNamespace(name="weight_zero", data_type=3)],
            ),
            opset_import=[SimpleNamespace(domain="", version=17)],
            ir_version=10,
        )
        onnx = SimpleNamespace(TensorProto=SimpleNamespace(DataType=DataType))
        report = summarize_quantized_graph(model, onnx)
        self.assertTrue(report["replacement_confirmed"])
        self.assertEqual(report["conv_integer_count"], 1)
        self.assertEqual(report["dynamic_quantize_linear_count"], 1)
        self.assertEqual(report["weight_signedness"], {"weight_quantized": "INT8"})
        self.assertEqual(report["activation_zero_points"][0]["dtype"].split()[0], "UINT8")
        self.assertEqual(report["bias_reshape_count"], 1)
        self.assertIn("Add", [node["op_type"] for node in report["bias_and_conversion_path_nodes"]])

    def test_graph_noop_and_wrong_signedness_not_replacement(self):
        class DataType:
            @staticmethod
            def Name(value):
                return {2: "UINT8"}.get(value, "FLOAT")

        model = SimpleNamespace(graph=SimpleNamespace(
            node=[SimpleNamespace(op_type="Conv", name="probe_conv", input=["x", "w", "b"],
                                  output=["y"])],
            initializer=[SimpleNamespace(name="w", data_type=2)],
        ), opset_import=[SimpleNamespace(domain="", version=17)], ir_version=10)
        onnx = SimpleNamespace(TensorProto=SimpleNamespace(DataType=DataType))
        report = summarize_quantized_graph(model, onnx)
        self.assertFalse(report["replacement_confirmed"])
        self.assertEqual(report["conv_integer_count"], 0)

    def test_output_contract_reports_descriptive_error_without_accuracy_claim(self):
        ref = np.zeros(OUTPUT_SHAPE, np.float32)
        candidate = np.ones(OUTPUT_SHAPE, np.float32)
        report = validate_pair(ref, candidate)
        self.assertEqual(report["mae"], 1.)
        self.assertEqual(report["max_absolute_error"], 1.)
        self.assertIsNone(report["numeric_tolerance_claim"])
        with self.assertRaises(ValueError):
            validate_pair(np.zeros((1, 2, 7, 8), np.float32), candidate)
        for bad in (np.full(OUTPUT_SHAPE, np.nan, np.float32),
                    np.full(OUTPUT_SHAPE, np.inf, np.float32)):
            with self.assertRaises(ValueError):
                validate_pair(ref, bad)

    def test_deterministic_input_contract_constants(self):
        self.assertEqual(INPUT_SHAPE, (1, 3, 8, 8))
        self.assertEqual(OUTPUT_SHAPE, (1, 2, 8, 8))

    def test_remote_raw_archive_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.npz"
            digest = exclusive_npz(path, output=np.zeros(OUTPUT_SHAPE, np.float32))
            self.assertEqual(len(digest), 64)
            with np.load(path, allow_pickle=False) as arrays:
                self.assertEqual(arrays["output"].shape, OUTPUT_SHAPE)
            with self.assertRaises(FileExistsError):
                exclusive_npz(path, output=np.ones(OUTPUT_SHAPE, np.float32))

    def test_remote_graph_hash_and_dynamic_wiring_gate(self):
        audit = {
            "candidate_sha256": "candidate",
            "quantized_graph": {
                "replacement_confirmed": True, "conv_integer_count": 1,
                "dynamic_quantize_linear_count": 1,
                "weight_signedness": {"weight_quantized": "INT8"},
                "activation_wiring": [{
                    "dynamic_input_is_model_input": True,
                    "quantized_activation_feeds_conv": True,
                    "activation_zero_point_feeds_conv": True,
                }],
            },
        }
        validate_graph_audit(audit, "candidate")
        for mutated in (
            {**audit, "candidate_sha256": "other"},
            {**audit, "quantized_graph": {**audit["quantized_graph"],
                                           "replacement_confirmed": False}},
            {**audit, "quantized_graph": {**audit["quantized_graph"],
                                           "activation_wiring": []}},
        ):
            with self.assertRaises(ValueError):
                validate_graph_audit(mutated, "candidate")

    def test_remote_actual_session_provider_and_2_1_all_contract(self):
        expected_level = object()
        ort = SimpleNamespace(
            GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=expected_level),
        )
        class Session:
            def __init__(self, providers, intra=2, inter=1, level=expected_level):
                self.providers = providers
                self.options = SimpleNamespace(
                    intra_op_num_threads=intra,
                    inter_op_num_threads=inter,
                    graph_optimization_level=level,
                )
            def get_providers(self):
                return self.providers
            def get_session_options(self):
                return self.options

        exact = record_actual_session_contract(
            Session(["CPUExecutionProvider"]), ort, "candidate",
        )
        self.assertEqual(exact["providers"], ["CPUExecutionProvider"])
        self.assertEqual(exact["options"]["intra_op_threads"], 2)
        self.assertEqual(exact["options"]["inter_op_threads"], 1)
        for session in (
            Session(["AzureExecutionProvider", "CPUExecutionProvider"]),
            Session(["CPUExecutionProvider"], intra=1),
            Session(["CPUExecutionProvider"], inter=2),
            Session(["CPUExecutionProvider"], level=object()),
        ):
            with self.assertRaises(RuntimeError):
                record_actual_session_contract(session, ort, "candidate")


if __name__ == "__main__":
    unittest.main()
