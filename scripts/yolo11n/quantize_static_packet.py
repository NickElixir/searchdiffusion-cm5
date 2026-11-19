"""Bounded, single-shot QDQ generation plus static graph/load audit.

This runner is invoked only inside host_fp32_screen_launcher's isolated worker.
It performs calibration inference only as quantize_static consumes the frozen
64-image reader. The post-audit creates a CPU ORT session but never calls run().
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys


MODEL_SHA256 = "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d"
CALIBRATION_SHA256 = "d9edd37531973f82e2e9f9d12971373d2bd88ddd919a6a4d250731ce4af5fbdc"
EVALUATION_SHA256 = "faa339c818273a828cae3dbb111da8085e7b20d8ce9c187fb43caa50868be4c3"
CLASS_METADATA_SHA256 = "2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36"
CONFIG_SHA256 = "17e4d507477527d9d6658c07aba0d93a6e6c7f12ff13f825e5a06445bdc20e95"
SELECTIVE_CONFIG_SHA256 = "df476358818ad49105f30b769d2c152042cea3a147001765b66c62f3dd682f06"
CONV_PROFILE_SHA256 = "aeef9085978e5429599602a377c5d2ffca65fc9ff0491a5542ec740659a8ba74"
SCREEN_HELPER_SHA256 = "579024fb364135a49e5cb2e3c2cc75fa7b456605fb2b2ccbf9897df4094398aa"
EXPECTED_INPUT = ("images", [1, 3, 640, 640], 1)
EXPECTED_OUTPUT = ("output0", [1, 84, 8400], 1)
FLOAT32_TENSOR_TYPE = 1
CLASS_METADATA = Path(
    "results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json")
CONFIG = Path(
    "results/m4/yolo11n-local45-int8-prep-20261118-luna-03/quantization-config.json")
SELECTIVE_CONFIG = Path(
    "results/m4/yolo11n-selective-prep-20261118-luna-01/proposed-quantization-config.json")
CONV_PROFILE = Path(
    "results/m4/yolo11n-local45-int8-prep-20261118-luna-03/conv-node-profile.json")
SCREEN_HELPER_PATH = Path(__file__).with_name("host_fp32_export_screen.py")
EXPECTED_RUN_OUTPUT = Path("/tmp/screen/output/attempt")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exclusive_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def make_working_copy(source_path, stage_dir, expected_sha256):
    """Create an exclusive byte-copy for ORT's sibling shape-inference file."""
    source_path, stage_dir = Path(source_path), Path(stage_dir)
    if source_path.is_symlink() or not source_path.is_file():
        raise ValueError(f"source must be a regular file: {source_path}")
    if stage_dir.exists() or stage_dir.is_symlink():
        raise FileExistsError(f"working-copy stage must be new: {stage_dir}")
    stage_dir.mkdir(mode=0o700)
    source_before = sha256(source_path)
    destination = stage_dir / "yolo11n-fp32-working-copy.onnx"
    with source_path.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    copy_hash = sha256(destination)
    source_after = sha256(source_path)
    if source_after != source_before:
        raise RuntimeError("read-only source changed during working-copy creation")
    if copy_hash != source_before or destination.stat().st_size != source_path.stat().st_size:
        raise ValueError("byte-identical working-copy verification failed")
    if copy_hash != expected_sha256:
        raise ValueError("working-copy SHA-256 does not match frozen source hash")
    return destination


def tensor_signature(value_info):
    shape = []
    for dimension in value_info.type.tensor_type.shape.dim:
        shape.append(dimension.dim_value if dimension.dim_value else dimension.dim_param)
    return value_info.name, shape, value_info.type.tensor_type.elem_type


def load_frozen_helper(path, expected_sha256):
    path = Path(path)
    if (path.is_symlink() or not path.is_file()
            or path.resolve() != SCREEN_HELPER_PATH.resolve()
            or expected_sha256 != SCREEN_HELPER_SHA256
            or sha256(path) != SCREEN_HELPER_SHA256):
        raise ValueError("frozen preprocessing helper path/hash mismatch")
    spec = importlib.util.spec_from_file_location(
        "_searchdiffusion_frozen_yolo11_screen_helper", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen preprocessing helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "letterbox", None)):
        raise ImportError("frozen preprocessing helper has no callable letterbox")
    return module


def validate_imports(helper_path, helper_sha256):
    """Clean-entrypoint smoke: imports only; no model or session construction."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import PIL
    from onnxruntime.quantization import (
        CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
        quantize_static,
    )
    import inspect
    from PIL import Image

    helper = load_frozen_helper(helper_path, helper_sha256)
    return {
        "status": "IMPORTS_OK",
        "helper_path": str(Path(helper_path).resolve()),
        "helper_sha256": sha256(helper_path),
        "letterbox_callable": callable(helper.letterbox),
        "python": sys.version,
        "numpy": np.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "pillow": PIL.__version__,
        "quantize_static_callable": callable(quantize_static),
        "nodes_to_quantize_supported": (
            "nodes_to_quantize" in inspect.signature(quantize_static).parameters),
        "nodes_to_exclude_supported": (
            "nodes_to_exclude" in inspect.signature(quantize_static).parameters),
        "calibration_data_reader_type": CalibrationDataReader.__name__,
        "calibration_method": str(CalibrationMethod.MinMax),
        "quant_format": str(QuantFormat.QDQ),
        "weight_type": str(QuantType.QInt8),
        "activation_type": str(QuantType.QUInt8),
        "model_loaded": False,
        "session_created": False,
        "inference_calls": 0,
    }


def safe_model(path, onnx):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"model must be a regular non-symlink file: {path}")
    model = onnx.load(str(path), load_external_data=False)
    external = []
    for tensor in model.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL or tensor.external_data:
            locations = [entry.value for entry in tensor.external_data
                         if entry.key == "location"]
            external.extend(locations or ["<missing-location>"])
    if external:
        raise ValueError(f"external tensor data is unsupported/rejected: {external[:20]}")
    onnx.checker.check_model(model)
    return model


def exact_class_mapping(model, metadata_path):
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    names = metadata["head"]["names"]
    if set(names) != {str(index) for index in range(80)}:
        raise ValueError("frozen class mapping must have keys 0..79")
    props = {entry.key: entry.value for entry in model.metadata_props}
    if "names" not in props:
        raise ValueError("model ONNX metadata has no names class mapping")
    try:
        onnx_names = ast.literal_eval(props["names"])
    except (ValueError, SyntaxError) as exc:
        raise ValueError("model ONNX names metadata is not a literal mapping") from exc
    normalized = {str(key): value for key, value in onnx_names.items()}
    if normalized != names:
        raise ValueError("ONNX names mapping differs from frozen 80-class JSON")
    return names


def initializer_arrays(model, onnx, numpy_helper):
    return {tensor.name: numpy_helper.to_array(tensor)
            for tensor in model.graph.initializer}


def qdq_conv_profile(source, candidate, onnx, numpy_helper,
                     selected_node_names=None, excluded_node_names=None):
    """Classify named Conv weight QDQ and verify explicitly excluded weights."""
    source_convs = {node.name: node for node in source.graph.node
                    if node.op_type == "Conv"}
    candidate_nodes = {node.name: node for node in candidate.graph.node}
    producers = {out: node for node in candidate.graph.node for out in node.output}
    arrays = initializer_arrays(candidate, onnx, numpy_helper)
    source_arrays = initializer_arrays(source, onnx, numpy_helper)
    result = []
    for name, original in source_convs.items():
        node = candidate_nodes.get(name)
        row = {"source_node": name, "source_weights": original.input[1],
               "candidate_node_present": node is not None,
               "classification": "missing_named_candidate_node"}
        if node is None:
            result.append(row)
            continue
        if node.op_type != "Conv" or len(node.input) < 2:
            row["classification"] = f"unsupported_op_type:{node.op_type}"
            result.append(row)
            continue
        weight_dq = producers.get(node.input[1])
        act_dq = producers.get(node.input[0])
        activation_qdq = bool(
            act_dq and act_dq.op_type == "DequantizeLinear"
            and act_dq.input and producers.get(act_dq.input[0])
            and producers[act_dq.input[0]].op_type == "QuantizeLinear")
        weight_info = {
            "activation_qdq_boundary": activation_qdq,
            "weight_qdq_boundary": bool(
                weight_dq and weight_dq.op_type == "DequantizeLinear"),
        }
        activation_q = (
            producers.get(act_dq.input[0])
            if activation_qdq and act_dq and act_dq.input else None)
        activation_scale = (
            arrays.get(activation_q.input[1])
            if activation_q and len(activation_q.input) >= 3 else None)
        activation_zero = (
            arrays.get(activation_q.input[2])
            if activation_q and len(activation_q.input) >= 3 else None)
        activation_valid = bool(
            activation_qdq and activation_q
            and activation_scale is not None
            and activation_scale.dtype.kind == "f"
            and activation_scale.size == 1
            and all(math.isfinite(float(value)) and float(value) > 0
                    for value in activation_scale.reshape(-1))
            and activation_zero is not None
            and activation_zero.dtype == "uint8"
            and activation_zero.size == 1)
        weight_info["activation_quantization"] = {
            "quantize_node": activation_q.name if activation_q else None,
            "scale_shape": list(activation_scale.shape)
            if activation_scale is not None else None,
            "scale_finite_positive": bool(
                activation_scale is not None and activation_scale.size == 1
                and all(math.isfinite(float(value)) and float(value) > 0
                        for value in activation_scale.reshape(-1))),
            "zero_point_dtype": str(activation_zero.dtype)
            if activation_zero is not None else None,
            "zero_point_shape": list(activation_zero.shape)
            if activation_zero is not None else None,
            "valid_quint8_asymmetric_boundary": activation_valid,
        }
        if weight_dq and weight_dq.op_type == "DequantizeLinear" and len(weight_dq.input) >= 3:
            q_name, scale_name, zp_name = weight_dq.input[:3]
            q = arrays.get(q_name)
            scales = arrays.get(scale_name)
            zero_points = arrays.get(zp_name)
            source_w = source_arrays.get(original.input[1])
            dq_axis = next((attribute.i for attribute in weight_dq.attribute
                            if attribute.name == "axis"), 1)
            weight_info.update({
                "weight_dequantize_node": weight_dq.name,
                "quantized_initializer": q_name,
                "quantized_weight_dtype": str(q.dtype) if q is not None else None,
                "quantized_weight_shape": list(q.shape) if q is not None else None,
                "scale_initializer": scale_name,
                "scale_dtype": str(scales.dtype) if scales is not None else None,
                "scale_shape": list(scales.shape) if scales is not None else None,
                "zero_point_initializer": zp_name,
                "zero_point_dtype": str(zero_points.dtype) if zero_points is not None else None,
                "dq_axis": dq_axis,
                "per_channel_scale_count": int(scales.size) if scales is not None else 0,
                "expected_channel_count": (int(source_w.shape[dq_axis])
                                           if source_w is not None and dq_axis < source_w.ndim
                                           else None),
                "scale_values_finite_positive": bool(
                    scales is not None and scales.size >= 1
                    and all(math.isfinite(float(value)) and float(value) > 0
                            for value in scales.reshape(-1))),
                "zero_points_all_zero": bool(
                    zero_points is not None
                    and all(int(value) == 0 for value in zero_points.reshape(-1))),
            })
            valid_weight = (
                q is not None and q.dtype == "int8"
                and source_w is not None and q.shape == source_w.shape
                and dq_axis == 0
                and scales is not None and scales.ndim == 1 and scales.size >= 1
                and zero_points is not None and zero_points.dtype == "int8"
                and zero_points.ndim == 1
                and all(int(value) == 0 for value in zero_points.reshape(-1))
                and source_w is not None and dq_axis < source_w.ndim
                and scales.size == source_w.shape[dq_axis]
                and zero_points.size == scales.size
                and all(math.isfinite(float(value)) and float(value) > 0
                        for value in scales.reshape(-1)))
        else:
            valid_weight = False
        if (not weight_dq or weight_dq.op_type != "DequantizeLinear"):
            source_w = source_arrays.get(original.input[1])
            candidate_w = arrays.get(node.input[1])
            weight_info.update({
                "fp32_weight_sha256": (
                    hashlib.sha256(source_w.tobytes()).hexdigest()
                    if source_w is not None else None),
                "candidate_weight_sha256": (
                    hashlib.sha256(candidate_w.tobytes()).hexdigest()
                    if candidate_w is not None else None),
                "weight_preserved_exact": bool(
                    source_w is not None and candidate_w is not None
                    and node.input[1] == original.input[1]
                    and source_w.dtype == candidate_w.dtype
                    and source_w.shape == candidate_w.shape
                    and source_w.tobytes() == candidate_w.tobytes()),
            })
        row["weight_quantization"] = weight_info
        row["classification"] = (
            "qdq_int8_per_channel" if valid_weight and activation_valid
            else "unsupported_qdq_weight" if weight_dq
            else "fp32_fallback")
        result.append(row)
    if selected_node_names is not None or excluded_node_names is not None:
        selected = list(selected_node_names or [])
        excluded = list(excluded_node_names or [])
        source_names = set(source_convs)
        if (len(selected) != len(set(selected))
                or len(excluded) != len(set(excluded))
                or set(selected) & set(excluded)
                or set(selected) | set(excluded) != source_names):
            raise ValueError("selected/excluded Conv names must be a disjoint exact source partition")
        by_name = {row["source_node"]: row for row in result}
        bad_selected = [name for name in selected
                        if by_name[name]["classification"] != "qdq_int8_per_channel"]
        if bad_selected:
            raise ValueError(
                f"selected Conv nodes lack validated int8 per-channel weight and activation QDQ: {bad_selected}")
        bad_excluded = [
            name for name in excluded
            if (by_name[name]["classification"] != "fp32_fallback"
                or not by_name[name]["weight_quantization"].get("weight_preserved_exact"))]
        if bad_excluded:
            raise ValueError(
                f"excluded Conv FP32 weights changed or acquired weight QDQ: {bad_excluded}")
    return result


def validate_quantization_config(config, mode, source_conv_names):
    """Accept only the frozen legacy all-88 config or one selective 63/25 plan."""
    if (config.get("input_sha256") != MODEL_SHA256
            or config.get("format") != "QDQ"
            or config.get("method") != "static MinMax"
            or config.get("op_types_to_quantize") != ["Conv"]
            or config.get("weight_type") != "QInt8"
            or config.get("activation_type") != "QUInt8"
            or config.get("per_channel") is not True
            or config.get("reduce_range") is not False
            or config.get("extra_options") != {
                "ActivationSymmetric": False, "WeightSymmetric": True}
            or config.get("quant_pre_process") !=
            "NONE; preserve source graph and avoid additional fusion/difference"
            or config.get("calibration_manifest_sha256") != CALIBRATION_SHA256
            or config.get("required_output_contract", {}).get(
                "input_name_shape") != ["images", [1, 3, 640, 640]]
            or config.get("required_output_contract", {}).get(
                "output_name_shape") != ["output0", [1, 84, 8400]]
            or config.get("required_output_contract", {}).get(
                "all_80_class_mapping_preserved") is not True):
        raise ValueError("quantization config differs from frozen numerical/IO contract")
    source_names = list(source_conv_names)
    if len(source_names) != 88 or len(set(source_names)) != 88:
        raise ValueError("source Conv inventory must contain exact unique 88-node list")
    if mode == "legacy_all88":
        if (config.get("quantized_node_count") != 88
                or "quantized_node_names" in config
                or config.get("excluded_fp32_node_count", 0) != 0):
            raise ValueError("legacy config must remain the frozen all-88 historical config")
        return {"mode": mode, "selected": None, "excluded": None}
    if mode != "selective_63_25":
        raise ValueError(f"unsupported frozen quantization mode: {mode}")
    selected = config.get("quantized_node_names")
    excluded = config.get("excluded_fp32_node_names")
    if (not isinstance(selected, list) or not isinstance(excluded, list)
            or config.get("quantized_node_count") != 63
            or config.get("excluded_fp32_node_count") != 25
            or len(selected) != 63 or len(excluded) != 25
            or len(set(selected)) != len(selected)
            or len(set(excluded)) != len(excluded)
            or set(selected) & set(excluded)
            or set(selected) | set(excluded) != set(source_names)):
        raise ValueError(
            "selective config must be exact disjoint 63-selected/25-excluded partition of frozen 88 Conv nodes")
    if any(not name.startswith("/model.23/") for name in excluded):
        raise ValueError("selective exclusion must be exactly confined to model.23 Detect module")
    if any(name.startswith("/model.23/") for name in selected):
        raise ValueError("selective quantized list must not include model.23 Detect Conv nodes")
    return {"mode": mode, "selected": selected, "excluded": excluded}


def audit_candidate(source_path, candidate_path, metadata_path, ort, onnx,
                    numpy_helper, quantization_plan=None):
    source = safe_model(source_path, onnx)
    candidate = safe_model(candidate_path, onnx)
    source_opsets = [(item.domain, item.version) for item in source.opset_import]
    candidate_opsets = [(item.domain, item.version) for item in candidate.opset_import]
    if source_opsets != candidate_opsets:
        raise ValueError(f"opset changed: {source_opsets} != {candidate_opsets}")
    source_input = [tensor_signature(value) for value in source.graph.input]
    source_output = [tensor_signature(value) for value in source.graph.output]
    candidate_input = [tensor_signature(value) for value in candidate.graph.input]
    candidate_output = [tensor_signature(value) for value in candidate.graph.output]
    if source_input != [EXPECTED_INPUT] or candidate_input != source_input:
        raise ValueError(f"input names/shapes changed: {source_input} / {candidate_input}")
    if source_output != [EXPECTED_OUTPUT] or candidate_output != source_output:
        raise ValueError(f"output names/shapes changed: {source_output} / {candidate_output}")
    expected_classes = exact_class_mapping(source, metadata_path)
    candidate_classes = exact_class_mapping(candidate, metadata_path)
    if candidate_classes != expected_classes:
        raise ValueError("candidate class mapping differs from source class mapping")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_profiling = False
    session = ort.InferenceSession(str(candidate_path), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise RuntimeError(f"unexpected audit execution providers: {providers}")
    plan = quantization_plan or {}
    profile = qdq_conv_profile(
        source, candidate, onnx, numpy_helper,
        selected_node_names=plan.get("selected"),
        excluded_node_names=plan.get("excluded"))
    counts = {}
    for row in profile:
        counts[row["classification"]] = counts.get(row["classification"], 0) + 1
    return {
        "source_opsets": source_opsets,
        "input_signature": candidate_input,
        "output_signature": candidate_output,
        "class_mapping_sha256": sha256(metadata_path),
        "class_mapping": candidate_classes,
        "candidate_metadata_names_identity": True,
        "candidate_initializer_count": len(candidate.graph.initializer),
        "candidate_qdq_node_count": sum(node.op_type in {
            "QuantizeLinear", "DequantizeLinear"} for node in candidate.graph.node),
        "conv_node_count_source": len(profile),
        "conv_classification_counts": counts,
        "quantized_conv_node_names": [
            row["source_node"] for row in profile
            if row["classification"] == "qdq_int8_per_channel"],
        "fp32_fallback_conv_node_names": [
            row["source_node"] for row in profile
            if row["classification"] == "fp32_fallback"],
        "unsupported_or_missing_conv_node_names": [
            row["source_node"] for row in profile
            if row["classification"] not in {
                "qdq_int8_per_channel", "fp32_fallback"}],
        "conv_nodes": profile,
        "audit_session": {
            "loaded": True, "run_calls": 0, "providers": providers,
            "intra_op_threads": 2, "inter_op_threads": 1,
            "graph_optimization_level": "ORT_ENABLE_ALL", "profiling": False,
        },
        "kernel_coverage_claim": False,
        "selective_quantization_gate": {
            "mode": plan.get("mode", "legacy_all88_or_unrestricted_audit"),
            "selected_node_count": len(plan.get("selected") or []),
            "excluded_fp32_weight_node_count": len(plan.get("excluded") or []),
            "selected_nodes_all_valid_qdq": (
                all(next(row for row in profile if row["source_node"] == name)
                    ["classification"] == "qdq_int8_per_channel"
                    for name in plan.get("selected") or [])),
            "excluded_weights_all_bit_identical_fp32": (
                all(next(row for row in profile if row["source_node"] == name)
                    ["weight_quantization"].get("weight_preserved_exact") is True
                    for name in plan.get("excluded") or [])),
            "excluded_activation_dq_boundary_not_counted_as_weight_quantization": True,
        },
    }


def run(args):
    import numpy as np
    import onnx
    from onnx import numpy_helper
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
        quantize_static,
    )
    from PIL import Image

    model, manifest_path, eval_path = map(Path, (
        args.model, args.calibration_manifest, args.evaluation_manifest))
    helper_path, config_path, metadata_path = map(Path, (
        args.screen_helper, args.config, args.class_metadata))
    output = Path(args.run_output)
    if os.environ.get("YOLO_QUANTIZE_STATIC_GUARDED") != "YES":
        raise RuntimeError("quantize-static runner requires bounded launcher mode")
    if output.absolute() != EXPECTED_RUN_OUTPUT.absolute():
        raise ValueError("run output must be the launcher's exclusive sandbox output path")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"run output must be new: {output}")
    if args.screen_helper_sha256 != sha256(helper_path):
        raise ValueError("screen helper hash mismatch before generation")
    if config_path.resolve() == CONFIG.resolve():
        config_mode = "legacy_all88"
        expected_config_hash = CONFIG_SHA256
    elif config_path.resolve() == SELECTIVE_CONFIG.resolve():
        config_mode = "selective_63_25"
        expected_config_hash = SELECTIVE_CONFIG_SHA256
    else:
        raise ValueError("config path is not one of the two explicitly frozen configurations")
    if config_path.is_symlink() or not config_path.is_file() \
            or sha256(config_path) != expected_config_hash:
        raise ValueError("frozen protected config path/hash mismatch")
    for path, expected in (
        (model, MODEL_SHA256), (manifest_path, CALIBRATION_SHA256),
        (eval_path, EVALUATION_SHA256), (metadata_path, CLASS_METADATA_SHA256),
    ):
        if path.is_symlink() or not path.is_file() or sha256(path) != expected:
            raise ValueError(f"frozen protected input mismatch: {path}")
    if helper_path.is_symlink() or not helper_path.is_file():
        raise ValueError("shared preprocessing helper must be regular file")
    helper_module = load_frozen_helper(helper_path, args.screen_helper_sha256)
    if sha256(CONV_PROFILE) != CONV_PROFILE_SHA256:
        raise ValueError("frozen Conv node profile SHA-256 mismatch")
    source = safe_model(model, onnx)
    exact_class_mapping(source, metadata_path)
    source_ops = [(item.domain, item.version) for item in source.opset_import]
    if source_ops != [("", 17)]:
        raise ValueError(f"source opset mismatch: {source_ops}")
    source_conv_names = [node.name for node in source.graph.node
                         if node.op_type == "Conv"]
    frozen_profile = json.loads(CONV_PROFILE.read_text(encoding="utf-8"))
    if (len(source_conv_names) != 88 or len(set(source_conv_names)) != 88
            or [row["name"] for row in frozen_profile["nodes"]] != source_conv_names):
        raise ValueError("source graph differs from exact frozen 88-Conv inventory")
    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    quantization_plan = validate_quantization_config(
        config_data, config_mode, source_conv_names)
    initializer_names = {tensor.name for tensor in source.graph.initializer}
    if any(node.input[1] not in initializer_names for node in source.graph.node
           if node.op_type == "Conv"):
        raise ValueError("one or more frozen Conv weights are not constant initializers")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest.get("images") if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or len(rows) != 64:
        raise ValueError("frozen calibration set must contain exactly 64 rows")
    eval_rows = json.loads(eval_path.read_text(encoding="utf-8"))
    eval_hashes = {row["sha256"] for row in eval_rows}
    import re
    eval_source_ids = {row.get("source_id") for row in eval_rows if row.get("source_id")}
    for row in eval_rows:
        match = re.search(
            r"(?:openimages__|oi_(?:test|validation)_)([0-9a-f]+)$",
            Path(row["filename"]).stem.lower())
        if match:
            eval_source_ids.add("openimages_v7:" + match.group(1))
    sha_seen, id_seen = set(), set()
    for row in rows:
        path = Path(row["path"])
        if path.is_symlink() or not path.is_file() or sha256(path) != row["sha256"]:
            raise ValueError(f"calibration image identity mismatch: {path}")
        if row["sha256"] in eval_hashes or row.get("source_id") in eval_source_ids:
            raise ValueError("calibration/evaluation byte or source-ID overlap")
        if row["sha256"] in sha_seen or row["source_id"] in id_seen:
            raise ValueError("duplicate calibration hash or source ID")
        if not row.get("source_id"):
            raise ValueError("calibration image lacks stable source ID")
        sha_seen.add(row["sha256"])
        id_seen.add(row["source_id"])

    protected_paths = [model, manifest_path, eval_path, helper_path,
                       metadata_path, config_path, CONV_PROFILE,
                       Path(__file__).resolve()]
    protected_paths.extend(Path(row["path"]) for row in rows)
    protected_before = {str(path): sha256(path) for path in protected_paths}
    class FrozenReader(CalibrationDataReader):
        """Yield one image tensor per call; never retain a batch/cache."""
        def __init__(self):
            self.index = 0
        def get_next(self):
            if self.index >= len(rows):
                return None
            row = rows[self.index]
            self.index += 1
            path = Path(row["path"])
            if sha256(path) != row["sha256"]:
                raise ValueError(f"calibration image changed while reading: {path}")
            with Image.open(path) as image:
                tensor, *_ = helper_module.letterbox(image.convert("RGB"))
            return {"images": tensor[None].astype(np.float32, copy=False)}
        def rewind(self):
            self.index = 0

    output.mkdir(mode=0o700)
    stage_dir = output / "ort-input-stage"
    working_copy = None
    candidate = output / "yolo11n-int8.onnx"
    try:
        if candidate.exists() or candidate.is_symlink():
            raise FileExistsError(candidate)
        working_copy = make_working_copy(model, stage_dir, MODEL_SHA256)
        quantize_static(
            str(working_copy), str(candidate), FrozenReader(),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv"],
            per_channel=True,
            reduce_range=False,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
            **({"nodes_to_quantize": quantization_plan["selected"],
                "nodes_to_exclude": quantization_plan["excluded"]}
               if config_mode == "selective_63_25" else {}),
        )
        if sha256(working_copy) != MODEL_SHA256:
            raise RuntimeError("quantizer modified the staged FP32 working copy")
        if candidate.is_symlink() or not candidate.is_file():
            raise RuntimeError("quantizer did not create a regular candidate model")
        # Audit/parity reference is always the protected original, never the staged copy.
        audit = audit_candidate(
            model, candidate, metadata_path, ort, onnx, numpy_helper,
            quantization_plan)
        protected_after = {str(path): sha256(path) for path in protected_paths}
        if protected_after != protected_before:
            raise RuntimeError("protected baseline/config/calibration inputs changed during job")
        exclusive_json(output / "generation-audit.json", {
            "status": "AUDIT_COMPLETE",
            "source_sha256": sha256(model),
            "working_copy_path": str(working_copy),
            "working_copy_sha256": sha256(working_copy),
            "working_copy_bytes": working_copy.stat().st_size,
            "working_copy_byte_identical_to_original": (
                sha256(working_copy) == sha256(model)),
            "ort_shape_inference_scratch_root": str(stage_dir),
            "working_copy_sha256_after_quantizer": sha256(working_copy),
            "stage_files_after_generation": sorted(path.name for path in stage_dir.iterdir()),
            "calibration_manifest_sha256": sha256(manifest_path),
            "evaluation_manifest_sha256": sha256(eval_path),
            "helper_sha256": sha256(helper_path),
            "config_sha256": sha256(config_path),
            "class_metadata_sha256": sha256(metadata_path),
            "protected_sha256_before": protected_before,
            "protected_sha256_after": protected_after,
            "candidate_path": str(candidate),
            "candidate_sha256": sha256(candidate),
            "runtime_version": ort.__version__,
            "quantization": {
                "quant_format": "QDQ", "method": "MinMax",
                "op_types_to_quantize": ["Conv"], "per_channel": True,
                "weight_type": "QInt8", "activation_type": "QUInt8",
                "reduce_range": False,
                "extra_options": {"ActivationSymmetric": False, "WeightSymmetric": True},
                "config_mode": config_mode,
                "config_path": str(config_path),
                "config_sha256": sha256(config_path),
                "nodes_to_quantize": quantization_plan["selected"],
                "nodes_to_exclude": quantization_plan["excluded"],
            },
            "calibration_image_count": len(rows),
            "calibration_tensors_retained": 1,
            "audit": audit,
        })
    except Exception as exc:
        try:
            exclusive_json(output / "failure.json", {
                "status": "FAILED", "exception": type(exc).__name__,
                "message": str(exc), "candidate_exists": candidate.exists(),
                "candidate_sha256": sha256(candidate) if candidate.is_file() else None,
                "working_copy_path": str(working_copy) if working_copy else None,
                "working_copy_sha256": (
                    sha256(working_copy) if working_copy and working_copy.is_file() else None),
                "working_copy_bytes": (
                    working_copy.stat().st_size if working_copy and working_copy.is_file() else None),
                "ort_shape_inference_scratch_root": str(stage_dir),
                "stage_files_at_failure": (
                    sorted(path.name for path in stage_dir.iterdir())
                    if stage_dir.is_dir() else []),
                "original_sha256_at_failure": (
                    sha256(model) if model.is_file() and not model.is_symlink() else None),
                "working_copy_sha256_after_failure": (
                    sha256(working_copy) if working_copy and working_copy.is_file() else None),
                "protected_sha256_before": protected_before,
                "protected_sha256_at_failure": {
                    str(path): sha256(path) for path in protected_paths if path.is_file()},
            })
        except FileExistsError:
            pass
        raise
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-imports", action="store_true",
                        help="clean entrypoint/import smoke only; no model/session")
    parser.add_argument("--model")
    parser.add_argument("--calibration-manifest")
    parser.add_argument("--evaluation-manifest")
    parser.add_argument("--screen-helper")
    parser.add_argument("--screen-helper-sha256")
    parser.add_argument("--config")
    parser.add_argument("--class-metadata")
    parser.add_argument("--run-output")
    args = parser.parse_args(argv)
    if args.validate_imports:
        if not args.screen_helper or not args.screen_helper_sha256:
            parser.error("--validate-imports requires screen-helper and screen-helper-sha256")
        print(json.dumps(validate_imports(
            args.screen_helper, args.screen_helper_sha256), indent=2))
        return 0
    if not all((args.model, args.calibration_manifest, args.evaluation_manifest,
                args.screen_helper, args.screen_helper_sha256, args.config,
                args.class_metadata, args.run_output)):
        parser.error("generation requires model, manifests, helper/hash, config, classes and run-output")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
