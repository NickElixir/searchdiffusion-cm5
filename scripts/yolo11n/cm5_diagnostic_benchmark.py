#!/usr/bin/env python3
"""One-shot paired YOLO11n model-only and single-image pipeline diagnostic.

This tool is deliberately not an accuracy evaluator and never quantizes or
profiles. Real ORT execution is intended only under a separately reviewed
external CM5 safety guard. Unit tests inject synthetic ORT/helper objects.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
import re

import numpy as np


FP32_SHA256 = "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d"
SELECTIVE_INT8_SHA256 = (
    "084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c"
)
MANIFEST_SHA256 = "d12ef06952c7649e1ecc30ee13ba23f361573a9013c5e208e46657dfdb828d6d"
CLASS_METADATA_SHA256 = (
    "2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36"
)
SHARED_HELPER_SHA256 = (
    "579024fb364135a49e5cb2e3c2cc75fa7b456605fb2b2ccbf9897df4094398aa"
)
WARMUP_COUNT = 5
EVALUATION_COUNT = 45
INPUT_SHAPE = (1, 3, 640, 640)
OUTPUT_SHAPE = (1, 84, 8400)
ORT_VERSION = "1.31.0"
CLASS_METADATA_DEFAULT = (
    Path(__file__).resolve().parents[2]
    / "results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json"
)
SHARED_HELPER_DEFAULT = Path(__file__).with_name("host_fp32_export_screen.py")


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path, label):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular non-symlink file: {path}")
    return path


def _exclusive_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _load_shared_helper(path, expected_sha256):
    helper_path = _regular_file(path, "shared helper")
    if expected_sha256 != SHARED_HELPER_SHA256:
        raise ValueError("helper SHA argument differs from frozen reviewed helper")
    actual = sha256(helper_path)
    if actual != SHARED_HELPER_SHA256:
        raise ValueError(f"shared helper hash mismatch: {actual}")
    spec = importlib.util.spec_from_file_location(
        "_cm5_diagnostic_shared_screen", helper_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load shared preprocessing/postprocessing helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "letterbox", None)) \
            or not callable(getattr(module, "decode", None)):
        raise ValueError("shared helper lacks letterbox/decode functions")
    return module, actual


def _load_manifest(manifest_path, images_root, expected_sha256):
    manifest_path = _regular_file(manifest_path, "image manifest")
    if expected_sha256 != MANIFEST_SHA256:
        raise ValueError("manifest SHA argument differs from frozen 45-image manifest")
    manifest_digest = sha256(manifest_path)
    if manifest_digest != MANIFEST_SHA256:
        raise ValueError(f"frozen manifest hash mismatch: {manifest_digest}")
    images_root = Path(images_root)
    if images_root.is_symlink() or not images_root.is_dir():
        raise ValueError("images root must be an existing non-symlink directory")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) != EVALUATION_COUNT:
        raise ValueError("manifest must contain exactly 45 images")
    validated = []
    names = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"filename", "sha256"}:
            raise ValueError(f"malformed image manifest row {index}")
        name, expected = row["filename"], row["sha256"]
        if (not isinstance(name, str) or Path(name).name != name
                or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}
                or name in names or not isinstance(expected, str)
                or len(expected) != 64
                or any(c not in "0123456789abcdef" for c in expected)):
            raise ValueError(f"invalid/duplicate image identity at row {index}")
        names.add(name)
        image_path = images_root / name
        if image_path.is_symlink() or not image_path.is_file():
            raise ValueError(f"image missing or symlink at row {index}: {name}")
        observed = sha256(image_path)
        if observed != expected:
            raise ValueError(f"image hash mismatch at row {index}: {name}")
        validated.append({
            "index": index, "filename": name, "path": image_path,
            "image_sha256": expected,
        })
    return manifest_path, manifest_digest, validated


def _validate_class_metadata(path):
    path = _regular_file(path, "class metadata")
    actual = sha256(path)
    if actual != CLASS_METADATA_SHA256:
        raise ValueError(f"class metadata hash mismatch: {actual}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = payload.get("head", {}).get("names") if isinstance(payload, dict) else None
    if (not isinstance(names, dict) or len(names) != 80
            or set(names) != {str(i) for i in range(80)}
            or any(not isinstance(name, str) or not name for name in names.values())):
        raise ValueError("class metadata must contain the exact complete 80-class map")
    return path, actual, names


def _class_names_from_mapping(pairs, label):
    if len(pairs) != 80:
        raise ValueError(f"{label} model metadata must contain exactly 80 classes")
    names = {}
    seen_ids = set()
    for key, value in pairs:
        if isinstance(key, bool):
            raise ValueError(f"{label} model metadata has a boolean class ID")
        if isinstance(key, int):
            class_id = key
        elif isinstance(key, str) and re.fullmatch(r"(?:0|[1-9][0-9]*)", key):
            class_id = int(key)
        else:
            raise ValueError(f"{label} model metadata has a noncanonical class ID")
        if not 0 <= class_id < 80 or class_id in seen_ids:
            raise ValueError(f"{label} model metadata has duplicate/out-of-range class IDs")
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label} model metadata has an invalid class name")
        seen_ids.add(class_id)
        names[str(class_id)] = value
    if seen_ids != set(range(80)) or len(set(names.values())) != 80:
        raise ValueError(f"{label} model metadata class IDs/names are incomplete or duplicated")
    return names


def _parse_class_names(text, expected_names, label):
    """Parse ONNX `names` metadata as bounded JSON or a literal Python dict."""
    if not isinstance(text, str):
        raise ValueError(f"{label} model metadata names are not text")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} model metadata names are not valid UTF-8") from exc
    if len(encoded) > 64 * 1024:
        raise ValueError(f"{label} model metadata names exceed 64 KiB")

    class _ObjectPairs(list):
        pass

    try:
        parsed = json.loads(text, object_pairs_hook=_ObjectPairs)
    except (json.JSONDecodeError, RecursionError):
        try:
            expression = ast.parse(text, mode="eval").body
            if not isinstance(expression, ast.Dict) or len(expression.keys) > 128:
                raise ValueError("metadata must be a literal dictionary")
            pairs = []
            for key_node, value_node in zip(expression.keys, expression.values):
                key = ast.literal_eval(key_node)
                value = ast.literal_eval(value_node)
                pairs.append((key, value))
            # Python considers True == 1; reject booleans explicitly before duplicate
            # identity checks so they cannot alias a numeric class ID.
            seen = []
            for key, _ in pairs:
                if isinstance(key, bool):
                    raise ValueError("boolean class ID")
                if any(type(key) is type(old) and key == old for old in seen):
                    raise ValueError("duplicate class ID")
                seen.append(key)
        except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
            raise ValueError(f"{label} model metadata names are malformed") from exc
    else:
        if isinstance(parsed, _ObjectPairs):
            pairs = parsed
        elif isinstance(parsed, list) and len(parsed) == 80:
            pairs = list(enumerate(parsed))
        else:
            raise ValueError(f"{label} model metadata must be an 80-entry object or list")
        if len(pairs) > 80:
            raise ValueError(f"{label} model metadata has too many class entries")
        if isinstance(parsed, _ObjectPairs):
            keys = []
            for key, _ in pairs:
                if not isinstance(key, str) or key in keys:
                    raise ValueError(f"{label} model metadata has duplicate/invalid JSON IDs")
                keys.append(key)

    names = _class_names_from_mapping(pairs, label)
    if names != expected_names:
        raise ValueError(f"{label} model metadata class names differ from frozen class map")
    return names


def _validate_session(session, options, label, class_names):
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"{label} actual providers are not CPUExecutionProvider only")
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f"{label} must expose exactly one input and one output")
    inp, out = inputs[0], outputs[0]
    if inp.name != "images" or inp.shape != list(INPUT_SHAPE) \
            or inp.type != "tensor(float)":
        raise ValueError(f"{label} input contract mismatch")
    if out.name != "output0" or out.shape != list(OUTPUT_SHAPE) \
            or out.type != "tensor(float)":
        raise ValueError(f"{label} output contract mismatch")
    metadata = session.get_modelmeta()
    custom = getattr(metadata, "custom_metadata_map", {}) or {}
    names_text = custom.get("names")
    if not isinstance(names_text, str):
        raise ValueError(f"{label} model metadata lacks class names")
    try:
        _parse_class_names(names_text, class_names, label)
    except ValueError as exc:
        raise ValueError(
            f"{label} model metadata names rejected: {exc}; "
            f"raw_repr={names_text[:512]!r}"
        ) from exc
    return {
        "providers_requested": ["CPUExecutionProvider"],
        "providers_actual": session.get_providers(),
        "input_name": inp.name, "input_shape": list(inp.shape),
        "input_type": inp.type, "output_name": out.name,
        "output_shape": list(out.shape), "output_type": out.type,
        "custom_class_names_present": True,
        "intra_op_threads": options.intra_op_num_threads,
        "inter_op_threads": options.inter_op_num_threads,
        "graph_optimization_level": "ORT_ENABLE_ALL",
        "profiling": False,
    }


def summarize_ms(samples):
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or len(values) != EVALUATION_COUNT \
            or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("timing summary requires exactly 45 finite nonnegative values")
    mean = float(np.mean(values))
    return {
        "n": len(values), "units": "milliseconds",
        "mean": mean, "median": float(np.median(values)),
        "p95_linear": float(np.percentile(values, 95, method="linear")),
        "population_stddev": float(np.std(values, ddof=0)),
        "min": float(np.min(values)), "max": float(np.max(values)),
        "reciprocal_mean_single_call_per_second": (1000.0 / mean if mean > 0 else None),
        "rate_label": "reciprocal mean single-call latency; not sustained throughput",
    }


def _run_stage(*, label, model_path, expected_model_sha256, rows, helper,
               ort_module, class_names, output_root, clock):
    if expected_model_sha256 not in {FP32_SHA256, SELECTIVE_INT8_SHA256}:
        raise ValueError(f"{label} model SHA argument is not a frozen identity")
    model_path = _regular_file(model_path, f"{label} model")
    model_digest = sha256(model_path)
    if model_digest != expected_model_sha256:
        raise ValueError(f"{label} model hash mismatch: {model_digest}")

    options = ort_module.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort_module.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_profiling = False
    init_start = clock()
    session = ort_module.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"],
    )
    init_end = clock()
    session_info = _validate_session(session, options, label, class_names)
    session_info["session_initialization_ms"] = (init_end - init_start) / 1e6
    input_name, output_name = session_info["input_name"], session_info["output_name"]
    zero = np.zeros(INPUT_SHAPE, dtype=np.float32)
    warmup_ms = []
    for warmup_index in range(WARMUP_COUNT):
        start = clock()
        outputs = session.run([output_name], {input_name: zero})
        end = clock()
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise ValueError(f"{label} warmup {warmup_index} returned invalid output list")
        value = outputs[0]
        if not isinstance(value, np.ndarray) or value.shape != OUTPUT_SHAPE \
                or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"{label} warmup {warmup_index} output contract invalid")
        warmup_ms.append((end - start) / 1e6)

    path = output_root / f"{label.lower()}-measurements.jsonl"
    model_times, pipeline_times, records = [], [], []
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            # Re-hash immediately before use; source IO/hash work is outside timers.
            if sha256(row["path"]) != row["image_sha256"]:
                raise ValueError(f"image changed before evaluation: {row['filename']}")
            pipeline_start = clock()
            with helper.Image.open(row["path"]) as source:
                image = source.convert("RGB")
                tensor, scale, left, top = helper.letterbox(image)
                feed = np.ascontiguousarray(tensor[None, ...], dtype=np.float32)
                if feed.shape != INPUT_SHAPE or not np.isfinite(feed).all():
                    raise ValueError(f"invalid preprocessed feed: {row['filename']}")
                model_start = clock()
                outputs = session.run([output_name], {input_name: feed})
                model_end = clock()
                if not isinstance(outputs, list) or len(outputs) != 1:
                    raise ValueError(f"invalid output list: {row['filename']}")
                raw = outputs[0]
                if not isinstance(raw, np.ndarray) or raw.shape != OUTPUT_SHAPE \
                        or raw.dtype != np.float32 or not np.isfinite(raw).all():
                    raise ValueError(f"invalid output contract: {row['filename']}")
                detections = helper.decode(
                    raw[0], scale, left, top, image.size, conf=0.25,
                )
            pipeline_end = clock()
            feed_hash = hashlib.sha256(feed.tobytes()).hexdigest()
            output_hash = hashlib.sha256(raw.tobytes()).hexdigest()
            model_ms = (model_end - model_start) / 1e6
            pipeline_ms = (pipeline_end - pipeline_start) / 1e6
            model_times.append(model_ms)
            pipeline_times.append(pipeline_ms)
            record = {
                "index": row["index"], "filename": row["filename"],
                "image_sha256": row["image_sha256"],
                "feed_sha256": feed_hash, "raw_output_sha256": output_hash,
                "raw_output_shape": list(raw.shape), "raw_output_dtype": str(raw.dtype),
                "model_only_ms": model_ms, "single_image_pipeline_ms": pipeline_ms,
                "post_nms_detection_count": len(detections),
                "pipeline_definition": (
                    "open/decode RGB + shared letterbox + session.run + shared "
                    "confidence-0.25/class-aware-NMS decoder; excludes input rehash, "
                    "JSONL writes and process startup"
                ),
            }
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            records.append(record)
    del session
    return {
        "model_sha256": model_digest, "session": session_info,
        "warmup": {
            "count": WARMUP_COUNT, "excluded_from_evaluation": True,
            "zero_tensor_sha256": hashlib.sha256(zero.tobytes()).hexdigest(),
            "times_ms": warmup_ms,
        },
        "evaluation_count": len(records),
        "model_only": summarize_ms(model_times),
        "single_image_pipeline": summarize_ms(pipeline_times),
        "measurements_file": path.name,
        "records": records,
    }


def _rss_vm_hwm_kib():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def run_benchmark(*, model_fp32, model_fp32_sha256, model_int8,
                  model_int8_sha256, images_root, manifest, manifest_sha256,
                  helper_path, helper_sha256, class_metadata, output,
                  git_revision, git_dirty_state, command_argv=None,
                  ort_module=None, helper_module=None, clock=time.perf_counter_ns):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output root already exists: {output}")
    # Reserve the unique directory first, then preserve any later failure inside it.
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    state = {
        "schema": "yolo11n-cm5-paired-performance-diagnostic-v1",
        "status": "FAILED", "result_label": "PERFORMANCE_DIAGNOSTIC_ONLY",
        "quality_disposition": "selective candidate remains rejected; no promotion",
        "started_utc": utc_now(), "stage": "preflight",
        "model_sha256_expected": {
            "fp32": model_fp32_sha256, "selective_int8": model_int8_sha256},
        "manifest_sha256_expected": manifest_sha256,
        "completed_stages": [],
        "git_revision": git_revision,
        "git_dirty_state": git_dirty_state,
        "command_argv": list(sys.argv if command_argv is None else command_argv),
        "runner_sha256": sha256(Path(__file__).resolve()),
    }
    try:
        if not isinstance(git_revision, str) or re.fullmatch(
                r"[0-9a-f]{40}", git_revision) is None:
            raise ValueError("git revision must be a full lowercase 40-hex commit ID")
        if git_dirty_state not in {"clean", "dirty", "unknown"}:
            raise ValueError("git dirty state must be clean, dirty, or unknown")
        for label, path, expected in (
                ("FP32", model_fp32, FP32_SHA256),
                ("selective INT8", model_int8, SELECTIVE_INT8_SHA256)):
            if expected not in {FP32_SHA256, SELECTIVE_INT8_SHA256} \
                    or expected != (FP32_SHA256 if label == "FP32" else SELECTIVE_INT8_SHA256):
                raise ValueError(f"{label} expected model SHA is not frozen")
            _regular_file(path, f"{label} model")
            observed = sha256(path)
            if observed != expected:
                raise ValueError(f"{label} model hash mismatch: {observed}")
        manifest_path, manifest_digest, rows = _load_manifest(
            manifest, images_root, manifest_sha256)
        helper_hash = SHARED_HELPER_SHA256
        if helper_module is None:
            helper_module, helper_hash = _load_shared_helper(helper_path, helper_sha256)
        else:
            if helper_sha256 != SHARED_HELPER_SHA256:
                raise ValueError("helper SHA argument differs from frozen helper")
            # Even with an injected helper, verify the exact helper source file.
            if sha256(_regular_file(helper_path, "shared helper")) != SHARED_HELPER_SHA256:
                raise ValueError("shared helper source hash mismatch")
        metadata_path, metadata_hash, class_names = _validate_class_metadata(class_metadata)
        if ort_module is None:
            import onnxruntime as ort_module
        if ort_module.__version__ != ORT_VERSION:
            raise RuntimeError(f"ONNX Runtime must be {ORT_VERSION}, got {ort_module.__version__}")
        state.update({
            "stage": "preflight_complete",
            "host": __import__("socket").gethostname(),
            "python_version": sys.version,
            "numpy_version": np.__version__,
            "onnxruntime_version": ort_module.__version__,
            "pillow_version": getattr(helper_module.Image, "__version__", None),
            "available_execution_providers": ort_module.get_available_providers(),
            "thread_environment": {
                key: os.environ.get(key) for key in (
                    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "model_paths": {
                "fp32": str(Path(model_fp32)), "selective_int8": str(Path(model_int8))},
            "manifest_path": str(manifest_path), "manifest_sha256": manifest_digest,
            "images_root": str(Path(images_root)),
            "image_count": len(rows), "ordered_images": [
                {"index": row["index"], "filename": row["filename"],
                 "sha256": row["image_sha256"]} for row in rows],
            "shared_helper_path": str(Path(helper_path)),
            "shared_helper_sha256": helper_hash,
            "class_metadata_path": str(metadata_path),
            "class_metadata_sha256": metadata_hash,
            "class_count": len(class_names),
            "input_shape": list(INPUT_SHAPE), "output_shape": list(OUTPUT_SHAPE),
            "seed": None, "profiling": False,
            "warmups_per_model": WARMUP_COUNT,
            "evaluation_calls_per_model": EVALUATION_COUNT,
            "total_forward_calls": 2 * (WARMUP_COUNT + EVALUATION_COUNT),
            "session_order": ["fp32", "selective_int8"],
        })
        results = {}
        for label, model_path, expected in (
                ("fp32", model_fp32, FP32_SHA256),
                ("selective_int8", model_int8, SELECTIVE_INT8_SHA256)):
            state["stage"] = f"{label}_session_and_measurement"
            results[label] = _run_stage(
                label=label, model_path=model_path,
                expected_model_sha256=expected, rows=rows,
                helper=helper_module, ort_module=ort_module,
                class_names=class_names, output_root=output, clock=clock)
            state["completed_stages"].append(label)
            state.setdefault("completed_results", {})[label] = {
                key: value for key, value in results[label].items()
                if key != "records"
            }
            # Require the same ordered pixel tensor bytes from both sessions.
            if label == "fp32":
                state["fp32_feed_sha256"] = [
                    record["feed_sha256"] for record in results[label]["records"]]
            else:
                candidate_feeds = [
                    record["feed_sha256"] for record in results[label]["records"]]
                if candidate_feeds != state["fp32_feed_sha256"]:
                    raise ValueError("paired model feed tensor SHA-256 mismatch")
        protected = {
            "fp32_model": sha256(model_fp32),
            "selective_int8_model": sha256(model_int8),
            "manifest": sha256(manifest_path),
            "shared_helper": sha256(helper_path),
            "class_metadata": sha256(metadata_path),
            "images": {row["filename"]: sha256(row["path"]) for row in rows},
        }
        expected_protected = {
            "fp32_model": FP32_SHA256,
            "selective_int8_model": SELECTIVE_INT8_SHA256,
            "manifest": MANIFEST_SHA256,
            "shared_helper": SHARED_HELPER_SHA256,
            "class_metadata": CLASS_METADATA_SHA256,
            "images": {row["filename"]: row["image_sha256"] for row in rows},
        }
        if protected != expected_protected:
            raise RuntimeError("protected source/input hashes changed during run")
        state.update({
            "stage": "complete", "status": "COMPLETED_UNREVIEWED",
            "finished_utc": utc_now(), "results": results,
            "protected_sha256_after": protected,
            "process_vm_hwm_kib_cumulative": _rss_vm_hwm_kib(),
            "rss_interpretation": "single-process cumulative high-water mark; not per-model RSS",
            "comparability_limits": [
                "one paired block only; no repeatability or sustained-performance claim",
                "development images, not GT accuracy evaluation",
                "performance diagnostic only; rejected candidate is not promoted",
                "single-call reciprocal mean is not camera throughput",
                "pipeline excludes process startup, input rehash, and evidence writes",
            ],
        })
        _exclusive_json(output / "run-summary.json", state)
        return state
    except BaseException as exc:
        state.update({
            "status": "FAILED", "finished_utc": utc_now(),
            "exception_type": type(exc).__name__, "exception": str(exc),
            "traceback": traceback.format_exc(),
            "process_vm_hwm_kib_cumulative": _rss_vm_hwm_kib(),
        })
        try:
            _exclusive_json(output / "failure.json", state)
        except FileExistsError:
            pass
        raise


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-fp32", required=True)
    parser.add_argument("--model-fp32-sha256", required=True, choices=[FP32_SHA256])
    parser.add_argument("--model-int8", required=True)
    parser.add_argument("--model-int8-sha256", required=True,
                        choices=[SELECTIVE_INT8_SHA256])
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True, choices=[MANIFEST_SHA256])
    parser.add_argument("--helper", default=str(SHARED_HELPER_DEFAULT))
    parser.add_argument("--helper-sha256", required=True, choices=[SHARED_HELPER_SHA256])
    parser.add_argument("--class-metadata", default=str(CLASS_METADATA_DEFAULT))
    parser.add_argument("--class-metadata-sha256", required=True,
                        choices=[CLASS_METADATA_SHA256])
    parser.add_argument("--git-revision", required=True)
    parser.add_argument("--git-dirty-state", required=True,
                        choices=["clean", "dirty", "unknown"])
    parser.add_argument("--output", required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    run_benchmark(
        model_fp32=args.model_fp32,
        model_fp32_sha256=args.model_fp32_sha256,
        model_int8=args.model_int8,
        model_int8_sha256=args.model_int8_sha256,
        images_root=args.images_root, manifest=args.manifest,
        manifest_sha256=args.manifest_sha256,
        helper_path=args.helper, helper_sha256=args.helper_sha256,
        class_metadata=args.class_metadata,
        git_revision=args.git_revision,
        git_dirty_state=args.git_dirty_state,
        command_argv=list(sys.argv if argv is None else
                          ["cm5_diagnostic_benchmark.py", *argv]),
        output=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
