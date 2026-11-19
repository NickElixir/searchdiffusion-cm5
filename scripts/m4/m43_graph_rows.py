#!/usr/bin/env python3
"""Read-only ONNX operator/constant-input manifest for M4.3 candidate planning."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def graph_rows(model_path):
    model = onnx.load(str(model_path), load_external_data=False)
    onnx.checker.check_model(model)
    initializers = {item.name: item for item in model.graph.initializer}
    rows = []
    for node in model.graph.node:
        if node.op_type not in ("MatMul", "Conv"):
            continue
        weight_input_index = 1
        weight_name = node.input[weight_input_index] if len(node.input) > weight_input_index else None
        tensor = initializers.get(weight_name)
        attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
        rows.append({
            "op_type": node.op_type, "name": node.name,
            "input_names": list(node.input), "output_names": list(node.output),
            "weight_or_B_input_index": weight_input_index,
            "weight_or_B_input_name": weight_name,
            "weight_or_B_is_initializer": tensor is not None,
            "weight_dtype": onnx.TensorProto.DataType.Name(tensor.data_type) if tensor else None,
            "weight_shape": list(tensor.dims) if tensor else None,
            "bias_input_name": node.input[2] if node.op_type == "Conv" and len(node.input) > 2 else None,
            "bias_is_initializer": (
                node.op_type == "Conv" and len(node.input) > 2 and node.input[2] in initializers
            ),
            "attributes": attrs,
        })
    return {
        "model_sha256": sha256(model_path), "onnx_version": onnx.__version__,
        "ir_version": model.ir_version,
        "opsets": [{"domain": item.domain, "version": item.version} for item in model.opset_import],
        "operator_counts": {
            op: sum(row["op_type"] == op for row in rows) for op in ("MatMul", "Conv")
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = graph_rows(args.model)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")
    print(json.dumps({
        "model_sha256": result["model_sha256"], "operator_counts": result["operator_counts"],
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
