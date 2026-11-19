#!/usr/bin/env python3
"""Build and run one deterministic tiny dynamic-Conv compatibility probe."""
from __future__ import annotations

import argparse
import inspect
import hashlib
import json
import platform
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np


SEED = 0
INPUT_SHAPE = (1, 3, 8, 8)
OUTPUT_SHAPE = (1, 2, 8, 8)
WEIGHT_SHAPE = (2, 3, 3, 3)
OPSET = 17


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_npz_exclusive(path, **arrays):
    path = Path(path)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return sha256(path)


def write_json_exclusive(path, payload):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def validate_pair(reference, candidate):
    ref, cand = np.asarray(reference), np.asarray(candidate)
    if ref.shape != OUTPUT_SHAPE or cand.shape != OUTPUT_SHAPE:
        raise ValueError(f"Expected both outputs to have shape {OUTPUT_SHAPE}")
    if ref.dtype != np.float32 or cand.dtype != np.float32:
        raise ValueError("Both Conv outputs must be FP32")
    if not np.isfinite(ref).all() or not np.isfinite(cand).all():
        raise ValueError("Conv output contains nonfinite values")
    delta = np.abs(ref.astype(np.float64) - cand.astype(np.float64))
    return {
        "shape": list(ref.shape),
        "mae": float(delta.mean()),
        "max_absolute_error": float(delta.max()),
        "numeric_tolerance_claim": None,
        "interpretation": "descriptive compatibility result, not accuracy acceptance",
    }


def summarize_quantized_graph(model, onnx):
    counts = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    initializer_types = {
        tensor.name: onnx.TensorProto.DataType.Name(tensor.data_type)
        for tensor in model.graph.initializer
    }
    dql_nodes = [node for node in model.graph.node if node.op_type == "DynamicQuantizeLinear"]
    conv_integer_nodes = [node for node in model.graph.node if node.op_type == "ConvInteger"]
    weight_inputs = sorted({
        node.input[1] for node in conv_integer_nodes if len(node.input) > 1
    })
    weight_signedness = {name: initializer_types.get(name, "not-an-initializer")
                         for name in weight_inputs}
    activation_wiring = []
    for node in dql_nodes:
        for conv_node in conv_integer_nodes:
            activation_wiring.append({
                "dynamic_input_is_model_input": list(node.input) == ["input"],
                "quantized_activation_feeds_conv": (
                    bool(node.output) and bool(conv_node.input)
                    and node.output[0] == conv_node.input[0]
                ),
                "activation_zero_point_feeds_conv": (
                    len(node.output) >= 3 and len(conv_node.input) >= 3
                    and node.output[2] == conv_node.input[2]
                ),
            })
    bias_reshape_nodes = [
        node for node in model.graph.node
        if node.op_type == "Reshape" and any(name == "bias" for name in node.input)
    ]
    reshaped_bias_outputs = {name for node in bias_reshape_nodes for name in node.output}
    bias_add_nodes = [
        node for node in model.graph.node
        if node.op_type == "Add" and any(name in reshaped_bias_outputs for name in node.input)
    ]
    opsets = [{"domain": item.domain, "version": item.version}
              for item in model.opset_import]
    activation_zero_points = []
    for node in dql_nodes:
        if len(node.output) >= 3:
            activation_zero_points.append({
                "node": node.name, "zero_point": node.output[2],
                "dtype": "UINT8 (ORT dynamic activation default QUInt8)",
            })
    relevant_nodes = [
        {"name": node.name, "op_type": node.op_type,
         "inputs": list(node.input), "outputs": list(node.output)}
        for node in model.graph.node
        if node.op_type in {
            "ConvInteger", "DynamicQuantizeLinear", "QuantizeLinear",
            "DequantizeLinear", "Cast", "Mul", "Add", "Reshape",
        }
    ]
    return {
        "operator_counts": dict(sorted(counts.items())),
        "conv_integer_count": len(conv_integer_nodes),
        "dynamic_quantize_linear_count": len(dql_nodes),
        "remaining_float_conv_count": counts.get("Conv", 0),
        "weight_signedness": weight_signedness,
        "activation_zero_points": activation_zero_points,
        "activation_wiring": activation_wiring,
        "bias_reshape_count": len(bias_reshape_nodes),
        "bias_add_count": len(bias_add_nodes),
        "opsets": opsets, "ir_version": model.ir_version,
        "integer_weight_initializers": {
            name: dtype for name, dtype in initializer_types.items()
            if "INT8" in dtype or "UINT8" in dtype
        },
        "bias_and_conversion_path_nodes": relevant_nodes,
        "replacement_confirmed": (
            len(conv_integer_nodes) == 1 and len(dql_nodes) == 1
            and counts.get("Conv", 0) == 0
            and list(weight_signedness.values()) == ["INT8"]
            and len(activation_wiring) == 1
            and all(activation_wiring[0].values())
            and len(bias_reshape_nodes) == 1
            and len(bias_add_nodes) == 1
        ),
    }


def _build_models(output_dir):
    import onnx
    from onnx import numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    rng = np.random.default_rng(SEED)
    weights = rng.normal(0.0, 0.1, size=WEIGHT_SHAPE).astype(np.float32)
    bias = rng.normal(0.0, 0.05, size=(2,)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=INPUT_SHAPE).astype(np.float32)
    inputs = [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, INPUT_SHAPE)]
    outputs = [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, OUTPUT_SHAPE)]
    conv = onnx.helper.make_node(
        "Conv", ["input", "weight", "bias"], ["output"],
        name="probe_conv", pads=[1, 1, 1, 1], strides=[1, 1],
    )
    planned_node = {
        "name": "probe_conv", "op_type": "Conv", "input_shape": list(INPUT_SHAPE),
        "output_shape": list(OUTPUT_SHAPE), "weight_initializer": "weight",
        "weight_shape": list(WEIGHT_SHAPE), "bias_initializer": "bias",
        "kernel_shape": [3, 3], "pads": [1, 1, 1, 1], "strides": [1, 1],
    }
    graph = onnx.helper.make_graph(
        [conv], "m43_tiny_conv", inputs, outputs,
        [numpy_helper.from_array(weights, "weight"), numpy_helper.from_array(bias, "bias")],
    )
    model = onnx.helper.make_model(
        graph, producer_name="m43-kernelprobe", opset_imports=[onnx.helper.make_opsetid("", OPSET)],
    )
    model.ir_version = min(model.ir_version, 10)
    onnx.checker.check_model(model)

    fp32_path = output_dir / "tiny_conv_fp32.onnx"
    candidate_path = output_dir / "tiny_conv_dynamic_qint8.onnx"
    if fp32_path.exists() or candidate_path.exists():
        raise FileExistsError("Probe model destination already exists")
    onnx.save_model(model, fp32_path)
    # One candidate only: one Conv, one signed QInt8 weight configuration.
    quantize_dynamic(
        fp32_path, candidate_path, op_types_to_quantize=["Conv"],
        nodes_to_quantize=["probe_conv"], weight_type=QuantType.QInt8,
        extra_options={"MatMulConstBOnly": True},
    )
    quantized = onnx.load(candidate_path, load_external_data=False)
    onnx.checker.check_model(quantized)
    quantizer_source = Path(inspect.getsourcefile(quantize_dynamic)).resolve()
    return (fp32_path, candidate_path, x, weights, bias, planned_node,
            summarize_quantized_graph(quantized, onnx),
            {"path": str(quantizer_source), "sha256": sha256(quantizer_source)})


def _run_once(model_path, x, ort):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"],
    )
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected providers: {providers}")
    result = session.run(["output"], {"input": x})[0]
    if result.shape != OUTPUT_SHAPE or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("Runtime returned invalid output shape/dtype/finiteness")
    return result, providers


def audit_existing_models(fp32_path, candidate_path):
    """Read-only graph audit of the already-generated synthetic artifacts."""
    import onnx

    fp32 = onnx.load(str(fp32_path), load_external_data=False)
    candidate = onnx.load(str(candidate_path), load_external_data=False)
    onnx.checker.check_model(fp32)
    onnx.checker.check_model(candidate)
    initializers = {item.name: item for item in fp32.graph.initializer}
    source_nodes = []
    for node in fp32.graph.node:
        if node.op_type != "Conv":
            continue
        source_nodes.append({
            "name": node.name, "op_type": node.op_type, "inputs": list(node.input),
            "outputs": list(node.output),
            "initializers": {
                name: ({"dtype": onnx.TensorProto.DataType.Name(initializers[name].data_type),
                        "shape": list(initializers[name].dims)}
                       if name in initializers else None)
                for name in node.input[1:]
            },
            "attributes": {
                attr.name: onnx.helper.get_attribute_value(attr)
                for attr in node.attribute
            },
        })
    return {
        "fp32_sha256": sha256(fp32_path),
        "candidate_sha256": sha256(candidate_path),
        "fp32_opset": [{"domain": x.domain, "version": x.version}
                       for x in fp32.opset_import],
        "fp32_ir_version": fp32.ir_version,
        "fp32_nodes": source_nodes,
        "quantized_graph": summarize_quantized_graph(candidate, onnx),
    }


def audit_existing_to_file(fp32_path, candidate_path, output_path):
    audit = audit_existing_models(fp32_path, candidate_path)
    write_json_exclusive(output_path, audit)
    return audit


def run_probe(output_path):
    import onnxruntime as ort

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "experiment_id": output_dir.name, "seed": SEED,
        "argv": list(sys.argv), "cwd": str(Path.cwd()),
        "input_shape": list(INPUT_SHAPE), "output_shape": list(OUTPUT_SHAPE),
        "weight_shape": list(WEIGHT_SHAPE), "opset": OPSET,
        "provider": "CPUExecutionProvider", "optimization": "ORT_ENABLE_ALL",
        "intra_op_threads": 1, "inter_op_threads": 1,
        "runs_per_model": 1, "timing_or_speedup_claim": None,
        "quantization": {
            "function": "onnxruntime.quantization.quantize_dynamic",
            "op_types_to_quantize": ["Conv"], "nodes_to_quantize": ["probe_conv"],
            "weight_type": "QInt8", "dynamic_activation_type": "QUInt8",
            "extra_options": {"MatMulConstBOnly": True},
        },
        "versions": {
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "onnxruntime": ort.__version__,
        },
    }
    try:
        repo = Path(__file__).resolve().parents[2]
        report["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True,
        ).strip()
        report["git_dirty_state"] = subprocess.check_output(
            ["git", "status", "--short"], cwd=repo, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        report["git_provenance_error"] = f"{type(error).__name__}: {error}"
    report["generator_source_sha256"] = sha256(Path(__file__))
    try:
        (fp32_path, candidate_path, x, weights, bias, planned_node, graph,
         quantizer_source) = _build_models(output_dir)
        report["generated_artifacts"] = {
            name: {"sha256": sha256(path), "bytes": path.stat().st_size}
            for name, path in (("fp32_model", fp32_path), ("candidate_model", candidate_path))
        }
        report["quantized_graph"] = graph
        report["planned_fp32_conv_node"] = planned_node
        report["quantizer_source"] = quantizer_source
        report["input_sha256"] = save_npz_exclusive(output_dir / "input.npz", input=x)
        if not graph["replacement_confirmed"]:
            report.update(status="quantizer_noop_or_unexpected_graph",
                          reason="Expected exactly one ConvInteger and DynamicQuantizeLinear; no runtime attempt")
            write_json_exclusive(output_dir / "probe.json", report)
            return 2
        fp32_output, fp32_providers = _run_once(fp32_path, x, ort)
        report["fp32_actual_providers"] = fp32_providers
        report["fp32_output_sha256"] = save_npz_exclusive(
            output_dir / "fp32_output.npz", output=fp32_output,
        )
        try:
            candidate_output, candidate_providers = _run_once(candidate_path, x, ort)
            report["candidate_actual_providers"] = candidate_providers
            report["candidate_output_sha256"] = save_npz_exclusive(
                output_dir / "candidate_output.npz", output=candidate_output,
            )
            report["comparison"] = validate_pair(fp32_output, candidate_output)
            report["status"] = "host_compatibility_pass"
        except Exception as error:
            report.update(
                status="host_runtime_unsupported_or_failed",
                exception_type=type(error).__name__, exception=str(error),
                traceback=traceback.format_exc(),
            )
        write_json_exclusive(output_dir / "probe.json", report)
        return 0 if report["status"] == "host_compatibility_pass" else 2
    except Exception as error:
        report.update(
            status="host_generation_or_baseline_failed",
            exception_type=type(error).__name__, exception=str(error),
            traceback=traceback.format_exc(),
        )
        write_json_exclusive(output_dir / "probe.json", report)
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-existing", action="store_true")
    parser.add_argument("--fp32-model", type=Path)
    parser.add_argument("--candidate-model", type=Path)
    args = parser.parse_args()
    if args.audit_existing:
        if not args.fp32_model or not args.candidate_model or not args.output:
            parser.error("--audit-existing requires --fp32-model, --candidate-model and --output")
        report = audit_existing_to_file(args.fp32_model, args.candidate_model, args.output)
        print(json.dumps(report, indent=2, default=str))
        return 0 if report["quantized_graph"]["replacement_confirmed"] else 2
    if not args.output:
        parser.error("--output is required unless --audit-existing is used")
    return run_probe(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
