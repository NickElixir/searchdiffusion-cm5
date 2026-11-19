#!/usr/bin/env python3
"""CM5-side tiny Conv runtime probe; requires only NumPy and ONNX Runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import traceback
from pathlib import Path

import numpy as np


EXPECTED_INPUT_SHAPE = (1, 3, 8, 8)
EXPECTED_OUTPUT_SHAPE = (1, 2, 8, 8)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def exclusive_npz(path, **arrays):
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return digest(path)


def exclusive_json(path, payload):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def validate_graph_audit(graph_audit, expected_candidate):
    graph = graph_audit.get("quantized_graph", {})
    wiring = graph.get("activation_wiring", [])
    if (graph_audit.get("candidate_sha256") != expected_candidate
            or graph.get("replacement_confirmed") is not True
            or graph.get("conv_integer_count") != 1
            or graph.get("dynamic_quantize_linear_count") != 1
            or graph.get("weight_signedness") != {"weight_quantized": "INT8"}
            or len(wiring) != 1 or not all(wiring[0].values())):
        raise ValueError("Graph-audit contract does not match selected candidate")
    return graph


def record_actual_session_contract(session, ort, label):
    """Fail closed unless ORT reports the requested provider/options."""
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise RuntimeError(f"{label}: unexpected providers {providers}")
    actual_options = session.get_session_options()
    if (actual_options.intra_op_num_threads != 2
            or actual_options.inter_op_num_threads != 1
            or actual_options.graph_optimization_level
            != ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
        raise RuntimeError(f"{label}: runtime session options differ from requested contract")
    return {
        "providers": providers,
        "options": {
            "intra_op_threads": actual_options.intra_op_num_threads,
            "inter_op_threads": actual_options.inter_op_num_threads,
            "graph_optimization_level": str(actual_options.graph_optimization_level),
        },
    }


def run(args):
    import onnxruntime as ort

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "aborted", "argv": list(sys.argv), "cwd": str(Path.cwd()),
        "seed": 0,
        "runtime": {"python": sys.version, "platform": platform.platform(),
                    "numpy": np.__version__, "onnxruntime": ort.__version__,
                    "device": ort.get_device()},
        "provider": "CPUExecutionProvider",
        "optimization": "ORT_ENABLE_ALL", "intra_op_threads": 2,
        "inter_op_threads": 1,
        "runs_per_model": 1,
        "warmup_runs_per_model": 0,
        "timing_claim": None,
    }
    try:
        for label, path, expected in (
            ("fp32_model", args.fp32, args.expected_fp32),
            ("candidate_model", args.candidate, args.expected_candidate),
            ("input", args.input, args.expected_input),
        ):
            actual = digest(path)
            if actual != expected:
                raise ValueError(f"{label} SHA-256 mismatch: {actual}")
            report.setdefault("input_artifacts_sha256", {})[label] = actual
        graph_audit_hash = digest(args.graph_info)
        if graph_audit_hash != args.expected_graph_info:
            raise ValueError(f"graph audit SHA-256 mismatch: {graph_audit_hash}")
        with Path(args.graph_info).open(encoding="utf-8") as stream:
            graph_audit = json.load(stream)
        validate_graph_audit(graph_audit, args.expected_candidate)
        report["graph_audit_sha256"] = graph_audit_hash
        report["runner_source_sha256"] = digest(Path(__file__))
        with np.load(args.input, allow_pickle=False) as archive:
            if set(archive.files) != {"input"}:
                raise ValueError("Input archive must contain only 'input'")
            x = np.array(archive["input"], copy=True)
        if (x.shape != EXPECTED_INPUT_SHAPE or x.dtype != np.float32
                or not np.isfinite(x).all()):
            raise ValueError("Invalid deterministic input tensor")
        report["input_shape"] = list(x.shape)

        def evaluate(label, model):
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(model), sess_options=options, providers=["CPUExecutionProvider"],
            )
            actual = record_actual_session_contract(session, ort, label)
            actual_providers = actual["providers"]
            report[f"{label}_actual_session_options"] = actual["options"]
            values = session.run(["output"], {"input": x})
            if len(values) != 1:
                raise ValueError(f"{label}: expected one output")
            y = np.asarray(values[0])
            if (y.shape != EXPECTED_OUTPUT_SHAPE or y.dtype != np.float32
                    or not np.isfinite(y).all()):
                raise ValueError(f"{label}: invalid output shape/dtype/finiteness {y.shape}/{y.dtype}")
            report[f"{label}_actual_providers"] = actual_providers
            return y

        fp32 = evaluate("fp32", args.fp32)
        report["fp32_output_sha256"] = exclusive_npz(output / "fp32_output.npz", output=fp32)
        try:
            candidate = evaluate("candidate", args.candidate)
            report["candidate_output_sha256"] = exclusive_npz(
                output / "candidate_output.npz", output=candidate,
            )
            delta = np.abs(fp32.astype(np.float64) - candidate.astype(np.float64))
            report.update(
                status="runtime_compatible_numeric_comparison_recorded",
                comparison={
                    "shape": list(fp32.shape), "mae": float(delta.mean()),
                    "max_absolute_error": float(delta.max()),
                    "tolerance": None,
                    "note": "descriptive only; no universal INT8 accuracy threshold",
                },
            )
        except Exception as error:
            report.update(
                status="candidate_runtime_unsupported_or_failed",
                exception_type=type(error).__name__, exception=str(error),
                traceback=traceback.format_exc(),
            )
            exclusive_json(output / "probe.json", report)
            return 2
        exclusive_json(output / "probe.json", report)
        return 0
    except Exception as error:
        report.update(
            status="probe_failed", exception_type=type(error).__name__,
            exception=str(error), traceback=traceback.format_exc(),
        )
        exclusive_json(output / "probe.json", report)
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fp32", "candidate", "input", "output", "graph-info",
                 "expected-fp32", "expected-candidate", "expected-input",
                 "expected-graph-info"):
        parser.add_argument("--" + name, required=True, type=Path if name in {
            "fp32", "candidate", "input", "output", "graph-info",
        } else str)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
