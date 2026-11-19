#!/usr/bin/env python3
"""Pure planning/audit helpers for a single-node dynamic Conv candidate.

This module intentionally performs no model load, quantization, inference,
network operation, or filesystem write at import time.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import argparse
import shutil
import sys
import time
from pathlib import Path


TARGET_NODE_NAME = "/model.0/conv/Conv"
TARGET_OP_TYPE = "Conv"
MAX_RAW_BYTES = 1024**3
MIN_FREE_BYTES = 2 * 1024**3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_exact_conv(model, node_name: str = TARGET_NODE_NAME) -> dict:
    """Select exactly one named Conv whose weight (and optional bias) are constants."""
    initializers = {item.name: item for item in model.graph.initializer}
    selected = [node for node in model.graph.node
                if node.name == node_name and node.op_type == TARGET_OP_TYPE]
    same_name = [node for node in model.graph.node if node.name == node_name]
    if len(selected) != 1 or len(same_name) != 1:
        raise ValueError(
            f"Expected one uniquely named Conv {node_name!r}; "
            f"matching Conv={len(selected)}, same-name nodes={len(same_name)}"
        )
    node = selected[0]
    if len(node.input) < 2 or node.input[1] not in initializers:
        raise ValueError("Selected Conv weight is not a graph initializer")
    attrs = {attr.name: attr.value for attr in node.attribute}
    weight = initializers[node.input[1]]
    bias = initializers.get(node.input[2]) if len(node.input) > 2 else None
    return {
        "name": node.name,
        "op_type": node.op_type,
        "inputs": list(node.input),
        "outputs": list(node.output),
        "weight_initializer": node.input[1],
        "weight_dtype": weight.data_type,
        "weight_shape": list(weight.dims),
        "bias_initializer": node.input[2] if len(node.input) > 2 else None,
        "bias_is_initializer": bias is not None if len(node.input) > 2 else None,
        "attributes": attrs,
        "selection_basis": "exact graph node name + op_type + constant weight initializer",
        "role_inference": "name is only a hypothesis; connectivity audit required",
    }


def _output_reachability(model, source_node):
    """Return graph outputs reachable from source outputs through tensor wiring."""
    consumers = {}
    for node in model.graph.node:
        for tensor in node.input:
            consumers.setdefault(tensor, []).append(node)
    output_names = {item.name for item in model.graph.output}
    reached, queue, visited_nodes = set(), list(source_node.output), set()
    while queue:
        tensor = queue.pop()
        if tensor in output_names:
            reached.add(tensor)
        for node in consumers.get(tensor, ()):
            marker = id(node)
            if marker in visited_nodes:
                continue
            visited_nodes.add(marker)
            queue.extend(node.output)
    return sorted(reached)


def audit_selected_node(model, node_name: str = TARGET_NODE_NAME) -> dict:
    """Audit exact source node and connectivity; never infer roles by naming alone."""
    selected = select_exact_conv(model, node_name)
    node = next(node for node in model.graph.node
                if node.name == node_name and node.op_type == TARGET_OP_TYPE)
    graph_outputs = [item.name for item in model.graph.output]
    reached = _output_reachability(model, node)
    return {
        "selected_node": selected,
        "graph_outputs": graph_outputs,
        "reachable_graph_outputs": reached,
        "reaches_all_graph_outputs": bool(graph_outputs) and set(reached) == set(graph_outputs),
        "connectivity_audit_only": True,
        "warning": (
            "Connectivity identifies downstream graph outputs, not semantic backbone/head/"
            "prototype roles; inspect actual graph structure and reviewed boundary."
        ),
    }


def graph_io_signature(model, onnx) -> dict:
    """Serialize public graph input/output names, element types and symbolic dimensions."""
    def value_info(item):
        tensor = item.type.tensor_type
        dims = []
        for dim in tensor.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            elif dim.HasField("dim_param"):
                dims.append(str(dim.dim_param))
            else:
                dims.append(None)
        return {
            "name": item.name,
            "element_type": onnx.TensorProto.DataType.Name(tensor.elem_type),
            "shape": dims,
        }
    return {
        "inputs": [value_info(item) for item in model.graph.input],
        "outputs": [value_info(item) for item in model.graph.output],
    }


def assert_same_graph_io(reference_model, candidate_model, onnx) -> dict:
    reference = graph_io_signature(reference_model, onnx)
    candidate = graph_io_signature(candidate_model, onnx)
    if reference != candidate:
        raise ValueError("Candidate changed public graph input/output signature")
    return reference


def audit_single_node_coverage(reference_model, candidate_model, onnx,
                               target_name: str = TARGET_NODE_NAME) -> dict:
    """Conservative structural audit of exactly one Conv replacement.

    Names are used to check survival of unrelated graph nodes, but semantic
    graph roles are never inferred from node names.
    """
    target = select_exact_conv(reference_model, target_name)
    ref_nodes = list(reference_model.graph.node)
    cand_nodes = list(candidate_model.graph.node)
    ref_targets = [n for n in ref_nodes if n.name == target_name and n.op_type == "Conv"]
    cand_targets = [n for n in cand_nodes if n.name == target_name]
    ref_non_target = {(n.name, n.op_type) for n in ref_nodes if n is not ref_targets[0]}
    cand_pairs = {(n.name, n.op_type) for n in cand_nodes}
    missing_non_target = sorted(ref_non_target - cand_pairs)
    ref_conv_count = sum(n.op_type == "Conv" for n in ref_nodes)
    cand_conv_count = sum(n.op_type == "Conv" for n in cand_nodes)
    int8_nodes = [n for n in cand_nodes if n.op_type == "ConvInteger"]
    dql_nodes = [n for n in cand_nodes if n.op_type == "DynamicQuantizeLinear"]
    signature = assert_same_graph_io(reference_model, candidate_model, onnx)
    exact_coverage = (
        len(ref_targets) == 1
        and len(cand_targets) == 0
        and ref_conv_count == cand_conv_count + 1
        and len(int8_nodes) == 1
        and len(dql_nodes) == 1
        and not missing_non_target
    )
    return {
        "target": target,
        "reference_conv_count": ref_conv_count,
        "candidate_conv_count": cand_conv_count,
        "candidate_conv_integer_count": len(int8_nodes),
        "candidate_dynamic_quantize_linear_count": len(dql_nodes),
        "missing_non_target_name_op_pairs": missing_non_target,
        "candidate_target_name_remains": bool(cand_targets),
        "public_io_signature": signature,
        "exact_single_node_coverage": exact_coverage,
        "note": "Structural check only; validate generated graph connectivity and EP kernels.",
    }


def describe_quantizer_api(quantize_dynamic, quant_type) -> dict:
    """Capture actual callable signature/defaults and resolved requested config."""
    signature = inspect.signature(quantize_dynamic)
    required = {"op_types_to_quantize", "nodes_to_quantize", "weight_type",
                "per_channel", "reduce_range", "extra_options"}
    missing = sorted(required - set(signature.parameters))
    if missing:
        raise RuntimeError(f"Installed quantize_dynamic API lacks required options: {missing}")
    quint8 = getattr(quant_type, "QUInt8", None)
    qint8 = getattr(quant_type, "QInt8", None)
    source = inspect.getsource(quantize_dynamic)
    activation_parameter = signature.parameters.get("activation_type")
    if activation_parameter is not None:
        if activation_parameter.default != quint8:
            raise RuntimeError("Installed API activation_type default is not QUInt8")
        activation_record = {
            "api_parameter": True,
            "api_default": repr(activation_parameter.default),
        }
    else:
        if "QuantType.QUInt8" not in source:
            raise RuntimeError(
                "API has no activation_type argument and source does not verify QUInt8 default"
            )
        activation_record = {
            "api_parameter": False,
            "resolved_type": repr(quint8),
            "source_evidence": "installed quantize_dynamic source passes QuantType.QUInt8",
        }
    if quint8 is None or qint8 is None:
        raise RuntimeError("Installed API does not expose required QInt8/QUInt8 types")
    return {
        "function": f"{quantize_dynamic.__module__}.{quantize_dynamic.__name__}",
        "signature": str(signature),
        "signature_sha256": hashlib.sha256(str(signature).encode()).hexdigest(),
        "activation_type_resolution": activation_record,
        "quantize_dynamic_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "configuration": {
            "op_types_to_quantize": ["Conv"],
            "nodes_to_quantize": [TARGET_NODE_NAME],
            "weight_type": repr(qint8),
            "activation_type": repr(quint8),
            "activation_type_source": activation_record,
            "per_channel": False,
            "reduce_range": False,
            "extra_options": {"MatMulConstBOnly": True},
        },
    }


def check_capacity(*, original_bytes: int, free_bytes: int,
                   raw_capture_bytes: int) -> dict:
    """Fail closed on artifact, raw archive or filesystem headroom budgets."""
    if type(original_bytes) is not int or original_bytes <= 0:
        raise ValueError("original_bytes must be a positive integer")
    if type(free_bytes) is not int or free_bytes < 0:
        raise ValueError("free_bytes must be a nonnegative integer")
    if type(raw_capture_bytes) is not int or raw_capture_bytes < 0:
        raise ValueError("raw_capture_bytes must be a nonnegative integer")
    candidate_ceiling = 2 * original_bytes
    if free_bytes < MIN_FREE_BYTES:
        raise RuntimeError("BLOCKED: free space is below 2 GiB")
    if raw_capture_bytes > MAX_RAW_BYTES:
        raise RuntimeError("BLOCKED: raw archive estimate exceeds 1 GiB")
    return {
        "candidate_bytes_must_be_strictly_less_than": candidate_ceiling,
        "raw_capture_bytes_estimate": raw_capture_bytes,
        "raw_capture_limit_bytes": MAX_RAW_BYTES,
        "free_bytes": free_bytes,
        "minimum_free_bytes": MIN_FREE_BYTES,
        "candidate_size_enforcement": "post-generation; reject and preserve, never overwrite",
    }


def assert_new_destination(path: Path, *, parent_must_exist: bool = True) -> Path:
    """Read-only preflight for an exclusive run/candidate destination."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if parent_must_exist and not path.parent.is_dir():
        raise FileNotFoundError(f"Destination parent is not an existing directory: {path.parent}")
    return path


def write_hash_manifest_exclusive(manifest_path: Path, artifacts: dict[str, Path]) -> dict:
    """Hash existing regular artifacts and exclusively create a JSON manifest."""
    manifest_path = Path(manifest_path)
    if not artifacts:
        raise ValueError("At least one artifact is required")
    assert_new_destination(manifest_path)
    rows = {}
    for name, artifact in sorted(artifacts.items()):
        artifact = Path(artifact)
        if not artifact.is_file() or artifact.is_symlink():
            raise ValueError(f"Artifact must be a regular nonsymlink file: {artifact}")
        rows[name] = {"path": str(artifact), "bytes": artifact.stat().st_size,
                      "sha256": sha256_file(artifact)}
    payload = {"artifacts": rows}
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return payload


def generate_candidate_once(fp32_model: Path, run_dir: Path, *,
                            authorized: bool = False,
                            node_name: str = TARGET_NODE_NAME,
                            raw_capture_bytes: int = MAX_RAW_BYTES) -> dict:
    """One optional host-side conversion; explicit gate, unique path, no retries.

    This function does not run inference or connect to a device. It must only
    be called after separate reviewer readiness and architect authorization.
    """
    if authorized is not True:
        raise PermissionError("Candidate generation requires separate reviewed authorization")
    fp32_model, run_dir = Path(fp32_model), Path(run_dir)
    if not fp32_model.is_file() or fp32_model.is_symlink():
        raise ValueError("FP32 source must be an existing regular nonsymlink file")
    if run_dir.exists():
        raise FileExistsError(run_dir)
    if not run_dir.parent.is_dir():
        raise FileNotFoundError(f"Run parent must already exist: {run_dir.parent}")
    free_bytes = shutil.disk_usage(run_dir.parent).free
    source_bytes = fp32_model.stat().st_size
    capacity = check_capacity(
        original_bytes=source_bytes, free_bytes=free_bytes,
        raw_capture_bytes=raw_capture_bytes,
    )

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    source_hash_before = sha256_file(fp32_model)
    source_model = onnx.load(str(fp32_model), load_external_data=False)
    onnx.checker.check_model(source_model)
    selection = audit_selected_node(source_model, node_name)
    api = describe_quantizer_api(quantize_dynamic, QuantType)

    # A unique run directory owns every generated artifact. No existing path
    # is touched; on conversion/audit failure, any partial evidence is retained.
    run_dir.mkdir(exist_ok=False)
    candidate_path = run_dir / "candidate_dynamic_conv_qint8.onnx"
    assert_new_destination(candidate_path)
    convert_start = time.perf_counter()
    quantize_dynamic(
        model_input=str(fp32_model),
        model_output=str(candidate_path),
        op_types_to_quantize=["Conv"],
        nodes_to_quantize=[node_name],
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
        extra_options={"MatMulConstBOnly": True},
    )
    conversion_seconds = time.perf_counter() - convert_start
    if not candidate_path.is_file() or candidate_path.is_symlink():
        raise RuntimeError("Quantizer did not produce a regular candidate file")
    candidate_bytes = candidate_path.stat().st_size
    if candidate_bytes >= 2 * source_bytes:
        raise RuntimeError(
            "Candidate exceeds strict <2x source size bound; preserve and review, do not retry"
        )
    candidate_model = onnx.load(str(candidate_path), load_external_data=False)
    onnx.checker.check_model(candidate_model)
    coverage = audit_single_node_coverage(
        source_model, candidate_model, onnx, target_name=node_name,
    )
    source_hash_after = sha256_file(fp32_model)
    if source_hash_after != source_hash_before:
        raise RuntimeError("FP32 source hash changed during candidate generation")
    if not coverage["exact_single_node_coverage"]:
        raise RuntimeError(
            "Generated graph failed exact one-node coverage audit; preserve artifact, no retry"
        )
    source_path = Path(inspect.getsourcefile(quantize_dynamic)).resolve()
    payload = {
        "status": "candidate_generated_structural_audit_pass",
        "scope": "single named Conv candidate only; no inference",
        "fp32_source": {
            "path": str(fp32_model), "sha256": source_hash_before,
            "bytes": source_bytes,
        },
        "candidate": {
            "path": str(candidate_path), "sha256": sha256_file(candidate_path),
            "bytes": candidate_bytes,
        },
        "candidate_max_bytes_exclusive": 2 * source_bytes,
        "selection_audit": selection,
        "coverage_audit": coverage,
        "quantizer_api": api,
        "quantizer_source": {
            "path": str(source_path), "sha256": sha256_file(source_path),
        },
        "conversion_seconds": conversion_seconds,
        "capacity": capacity,
        "data": {
            "calibration": "none; dynamic quantization",
            "evaluation": "not run",
            "seed": 0,
        },
        "runtime_validation": "not run",
        "argv": list(sys.argv),
    }
    with (run_dir / "candidate-prep.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    generate = sub.add_parser("generate", help="one gated host conversion; never runs inference")
    generate.add_argument("--fp32-model", type=Path, required=True)
    generate.add_argument("--run-dir", type=Path, required=True)
    generate.add_argument("--node-name", default=TARGET_NODE_NAME)
    generate.add_argument("--raw-capture-bytes", type=int, default=MAX_RAW_BYTES)
    generate.add_argument("--execute", action="store_true",
                          help="explicitly acknowledge separate reviewer/architect authorization")
    args = parser.parse_args()
    result = generate_candidate_once(
        args.fp32_model, args.run_dir, authorized=args.execute,
        node_name=args.node_name, raw_capture_bytes=args.raw_capture_bytes,
    )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
