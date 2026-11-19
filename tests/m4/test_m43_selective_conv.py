"""Synthetic, filesystem-temporary tests; no ONNX conversion or ORT session."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from scripts.m4.m43_selective_conv import (
    TARGET_NODE_NAME,
    assert_new_destination,
    assert_same_graph_io,
    audit_selected_node,
    audit_single_node_coverage,
    check_capacity,
    describe_quantizer_api,
    generate_candidate_once,
    select_exact_conv,
    sha256_file,
    write_hash_manifest_exclusive,
)


def value_info(name, shape=(1, 2)):
    dims = [NS(dim_value=value, dim_param="") for value in shape]
    for dim in dims:
        dim.HasField = lambda field, d=dim: field == "dim_value"
    tensor = NS(
        elem_type=1,
        shape=NS(dim=dims),
    )
    return NS(name=name, type=NS(tensor_type=tensor))


def model(nodes, *, outputs=("predictions",), weight=True):
    initializers = [NS(name="weight", data_type=1, dims=[4, 3, 3, 3])] if weight else []
    return NS(graph=NS(
        node=nodes,
        initializer=initializers,
        input=[value_info("images", (1, 3, 640, 640))],
        output=[value_info(name, (1, 2)) for name in outputs],
    ))


def node(name, op, inputs, outputs):
    return NS(name=name, op_type=op, input=list(inputs), output=list(outputs), attribute=[])


class QuantType:
    QInt8 = "QInt8"
    QUInt8 = "QUInt8"


class OnnxTypes:
    class TensorProto:
        class DataType:
            @staticmethod
            def Name(value):
                return {1: "FLOAT", 2: "UINT8", 3: "INT8"}.get(value, "UNKNOWN")


class SelectiveConvTests(unittest.TestCase):
    def setUp(self):
        self.reference = model([
            node(TARGET_NODE_NAME, "Conv", ["images", "weight"], ["backbone"]),
            node("neck", "Relu", ["backbone"], ["predictions"]),
            node("untouched_head", "Einsum", ["images"], ["head"]),
            node("prototype_path", "Conv", ["images", "weight"], ["prototypes"]),
        ], outputs=("predictions", "prototypes"))

    def test_selects_exact_named_conv_with_initializer_and_records_row(self):
        row = select_exact_conv(self.reference)
        self.assertEqual(row["name"], TARGET_NODE_NAME)
        self.assertEqual(row["op_type"], "Conv")
        self.assertEqual(row["weight_initializer"], "weight")
        self.assertEqual(row["weight_shape"], [4, 3, 3, 3])
        self.assertIn("connectivity audit required", row["role_inference"])

    def test_selection_rejects_absent_wrongop_duplicate_and_dynamic_weight(self):
        with self.assertRaises(ValueError):
            select_exact_conv(self.reference, "missing")
        wrong_op = model([node(TARGET_NODE_NAME, "MatMul", ["images", "weight"], ["y"])])
        with self.assertRaises(ValueError):
            select_exact_conv(wrong_op)
        duplicate = model([
            node(TARGET_NODE_NAME, "Conv", ["images", "weight"], ["a"]),
            node(TARGET_NODE_NAME, "Conv", ["images", "weight"], ["b"]),
        ])
        with self.assertRaises(ValueError):
            select_exact_conv(duplicate)
        dynamic = model([node(TARGET_NODE_NAME, "Conv", ["images", "runtime_weight"], ["y"])],
                        weight=False)
        with self.assertRaises(ValueError):
            select_exact_conv(dynamic)

    def test_connectivity_audit_reports_outputs_without_semantic_role_claim(self):
        result = audit_selected_node(self.reference)
        self.assertEqual(result["reachable_graph_outputs"], ["predictions"])
        self.assertFalse(result["reaches_all_graph_outputs"])
        self.assertTrue(result["connectivity_audit_only"])
        self.assertIn("not semantic", result["warning"])

    def test_single_node_coverage_and_public_signature_are_audited(self):
        candidate = model([
            node("dynamic_input_quant", "DynamicQuantizeLinear",
                 ["images"], ["images_q", "scale", "zero"]),
            node("quantized_target", "ConvInteger",
                 ["images_q", "weight_q", "zero"], ["conv_i32"]),
            node("dequantized_target", "Cast", ["conv_i32"], ["backbone"]),
            node("neck", "Relu", ["backbone"], ["predictions"]),
            node("untouched_head", "Einsum", ["images"], ["head"]),
            node("prototype_path", "Conv", ["images", "weight"], ["prototypes"]),
        ], outputs=("predictions", "prototypes"))
        audit = audit_single_node_coverage(self.reference, candidate, OnnxTypes)
        self.assertTrue(audit["exact_single_node_coverage"])
        self.assertEqual(audit["reference_conv_count"], 2)
        self.assertEqual(audit["candidate_conv_integer_count"], 1)
        self.assertEqual(audit["candidate_dynamic_quantize_linear_count"], 1)
        self.assertEqual(audit["public_io_signature"]["inputs"][0]["name"], "images")
        changed = model(candidate.graph.node, outputs=("changed_output",))
        with self.assertRaises(ValueError):
            assert_same_graph_io(self.reference, changed, OnnxTypes)

    def test_quantizer_api_config_records_installed_signature_and_default(self):
        def quantize_dynamic(
            model_input, model_output, op_types_to_quantize=None,
            nodes_to_quantize=None, weight_type=QuantType.QInt8,
            per_channel=False, reduce_range=False,
            extra_options=None,
        ):
            return QuantType.QUInt8

        data = describe_quantizer_api(quantize_dynamic, QuantType)
        config = data["configuration"]
        self.assertEqual(config["op_types_to_quantize"], ["Conv"])
        self.assertEqual(config["nodes_to_quantize"], [TARGET_NODE_NAME])
        self.assertEqual(config["weight_type"], "'QInt8'")
        self.assertEqual(config["activation_type"], "'QUInt8'")
        self.assertFalse(config["per_channel"])
        self.assertFalse(config["reduce_range"])
        self.assertFalse(data["activation_type_resolution"]["api_parameter"])
        self.assertEqual(
            data["activation_type_resolution"]["resolved_type"], "'QUInt8'",
        )

        def unsupported(model_input, model_output):
            return None
        with self.assertRaises(RuntimeError):
            describe_quantizer_api(unsupported, QuantType)

    def test_installed_ort_dynamic_api_source_resolves_quint8_without_keyword(self):
        from onnxruntime.quantization import QuantType as ORTQuantType
        from onnxruntime.quantization import quantize_dynamic

        data = describe_quantizer_api(quantize_dynamic, ORTQuantType)
        self.assertNotIn(
            "activation_type", data["signature"].split("->", maxsplit=1)[0],
        )
        self.assertEqual(
            data["activation_type_resolution"]["resolved_type"],
            repr(ORTQuantType.QUInt8),
        )
        self.assertEqual(data["configuration"]["weight_type"], repr(ORTQuantType.QInt8))
        self.assertFalse(data["configuration"]["per_channel"])
        self.assertFalse(data["configuration"]["reduce_range"])

    def test_capacity_gates_candidate_archive_and_free_space(self):
        result = check_capacity(
            original_bytes=11_452_776,
            free_bytes=2 * 1024**3,
            raw_capture_bytes=100 * 1024**2,
        )
        self.assertEqual(result["candidate_bytes_must_be_strictly_less_than"], 22_905_552)
        with self.assertRaises(RuntimeError):
            check_capacity(original_bytes=100, free_bytes=1, raw_capture_bytes=0)
        with self.assertRaises(RuntimeError):
            check_capacity(original_bytes=100, free_bytes=2 * 1024**3,
                           raw_capture_bytes=1024**3 + 1)

    def test_destination_check_and_hash_manifest_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.onnx"
            source.write_bytes(b"preserved fp32 bytes")
            destination = root / "run" / "artifacts.json"
            destination.parent.mkdir()
            self.assertEqual(assert_new_destination(destination), destination)
            payload = write_hash_manifest_exclusive(
                destination, {"reference_model": source},
            )
            self.assertEqual(payload["artifacts"]["reference_model"]["sha256"],
                             hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(sha256_file(source), payload["artifacts"]["reference_model"]["sha256"])
            self.assertEqual(json.loads(destination.read_text()), payload)
            with self.assertRaises(FileExistsError):
                assert_new_destination(destination)
            with self.assertRaises(FileExistsError):
                write_hash_manifest_exclusive(destination, {"again": source})
            self.assertEqual(source.read_bytes(), b"preserved fp32 bytes")

    def test_candidate_generation_requires_explicit_authorization_before_any_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "reference.onnx"
            source.write_bytes(b"immutable placeholder")
            run_dir = root / "candidate-run"
            with self.assertRaises(PermissionError):
                generate_candidate_once(source, run_dir, authorized=False)
            self.assertFalse(run_dir.exists())
            self.assertEqual(source.read_bytes(), b"immutable placeholder")


if __name__ == "__main__":
    unittest.main()
