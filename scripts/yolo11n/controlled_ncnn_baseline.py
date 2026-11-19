#!/usr/bin/env python3
"""One-pass YOLO11n NCNN controlled baseline; import is side-effect free."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path


INPUT_SIZE = 640
THREADS = 4
WARMUP_COUNT = 3
IMAGE_COUNT = 45
CONFIDENCE = 0.25
NMS_IOU = 0.45
RAW_OUTPUT_LIMIT = 256 * 1024 * 1024
MIN_FREE_BYTES = 2 * 1024**3
OPTION_CONTRACT = {
    "num_threads": THREADS,
    "use_fp16_storage": True,
    "use_fp16_packed": True,
    "use_fp16_arithmetic": True,
    "use_int8_inference": True,
    "use_vulkan_compute": False,
    "use_packing_layout": True,
    "use_winograd_convolution": True,
    "use_sgemm_convolution": True,
}
OPTION_POLICY = {
    "basis": "captured bare-Net defaults from the pinned preparation snapshot",
    "snapshot_ncnn_version": "1.0.20260526",
    "values_are": "explicitly set to and read back from snapshot-observed values",
    "precision_warning": "capability/options do not prove model weight precision or kernel use",
}
EXPECTED_MODEL_SHA256 = {
    "param": "a86e075ff708b84e3e0d920a37ce3e3d9c56665b7956326152a6f988f4c43911",
    "bin": "473134686ff9f37d94486736e61e0dd56bf0e5a9851e205c923b201ac80146ee",
    "metadata": "6c4a8cd7d1144b954eccdf54e3b8670d3f89db0840469c0ed6e8bb9be265f849",
}
EXPECTED_IMAGE_HELPER_SHA256 = (
    "20b3356842dcda7404214a03aad2868ba50f4e4ad94fa1081a718ea0583a38e2"
)


class BlockedConfiguration(RuntimeError):
    """Runtime cannot establish the declared backend option contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_new_path(path: Path) -> Path:
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return path


def write_json_exclusive(path: Path, payload: dict) -> None:
    path = Path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def expected_options() -> dict:
    return dict(OPTION_CONTRACT)


def configure_and_read_options(net) -> dict:
    """Explicitly set every declared precision/thread option and read it back."""
    opt = getattr(net, "opt", None)
    if opt is None:
        raise BlockedConfiguration("NCNN Net exposes no opt object")
    for name, value in OPTION_CONTRACT.items():
        try:
            getattr(opt, name)
            setattr(opt, name, value)
            actual = getattr(opt, name)
        except Exception as exc:
            raise BlockedConfiguration(
                f"NCNN option {name!r} is unsupported or not writable/readable"
            ) from exc
        if actual != value:
            raise BlockedConfiguration(
                f"NCNN option {name!r}: requested {value!r}, got {actual!r}"
            )
    return {name: getattr(opt, name) for name in OPTION_CONTRACT}


def read_and_validate_options(net, expected: dict | None = None) -> dict:
    expected = expected_options() if expected is None else dict(expected)
    opt = getattr(net, "opt", None)
    if opt is None:
        raise BlockedConfiguration("NCNN Net exposes no opt object")
    actual = {}
    for name in expected:
        try:
            actual[name] = getattr(opt, name)
        except Exception as exc:
            raise BlockedConfiguration(f"NCNN option {name!r} cannot be read") from exc
    if actual != expected:
        raise BlockedConfiguration(
            f"NCNN options changed: expected {expected!r}, got {actual!r}"
        )
    return actual


def validate_expected_image_manifest(paths, expected_rows, *, expected_count=IMAGE_COUNT,
                                     hash_file=sha256_file) -> list[dict]:
    ordered = sorted((Path(path) for path in paths), key=lambda path: path.name)
    if len(ordered) != expected_count:
        raise ValueError(f"Expected {expected_count} images, found {len(ordered)}")
    if len({path.name for path in ordered}) != len(ordered):
        raise ValueError("Image filenames are not unique")
    if not isinstance(expected_rows, list) or len(expected_rows) != expected_count:
        raise ValueError("Expected image manifest has wrong row count")
    expected = {}
    for row in expected_rows:
        if not isinstance(row, dict) or set(row) != {"filename", "sha256"}:
            raise ValueError("Invalid expected image manifest row")
        name, digest = row["filename"], row["sha256"]
        if (not isinstance(name, str) or Path(name).name != name
                or name in (".", "..") or not isinstance(digest, str)
                or len(digest) != 64
                or any(char not in "0123456789abcdefABCDEF" for char in digest)):
            raise ValueError("Invalid filename or SHA-256 in image manifest")
        if name in expected:
            raise ValueError(f"Duplicate expected image filename: {name}")
        expected[name] = digest.lower()
    actual_rows = []
    for path in ordered:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Image must be a regular nonsymlink file: {path}")
        digest = hash_file(path)
        if expected.get(path.name) != digest:
            raise ValueError(f"Image manifest mismatch: {path.name}")
        actual_rows.append({"filename": path.name, "sha256": digest})
    if set(expected) != {path.name for path in ordered}:
        raise ValueError("Expected image manifest filenames differ from input directory")
    return actual_rows


def validate_output_matrix(array, *, finite_check=None) -> dict:
    """Require a finite float32 NCNN detection output [84, proposals]."""
    shape = getattr(array, "shape", None)
    if shape is None or len(shape) != 2 or int(shape[0]) != 84 or int(shape[1]) <= 0:
        raise ValueError(f"Invalid NCNN output shape: {shape!r}")
    dtype = str(getattr(array, "dtype", ""))
    if dtype != "float32":
        raise ValueError(f"NCNN output must be float32, got {dtype!r}")
    if finite_check is not None:
        try:
            finite = bool(finite_check(array))
        except Exception as exc:
            raise ValueError("Unable to validate output tensor finiteness") from exc
        if not finite:
            raise ValueError("Output tensor contains nonfinite values")
    else:
        try:
            values = array.flat
        except AttributeError:
            values = (value for row in array for value in row)
        for index, value in enumerate(values):
            try:
                finite = math.isfinite(float(value))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid output scalar at flat index {index}") from exc
            if not finite:
                raise ValueError(f"Nonfinite output scalar at flat index {index}")
    return {"shape": [int(shape[0]), int(shape[1])], "dtype": dtype,
            "finite": True}


def validate_detections(detections, image_size) -> list[dict]:
    width, height = image_size
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0):
        raise ValueError(f"Invalid source image size: {image_size!r}")
    rows = []
    for index, detection in enumerate(detections):
        if not isinstance(detection, (tuple, list)) or len(detection) != 3:
            raise ValueError(f"Malformed detection row {index}")
        box, score, class_id = detection
        if not isinstance(box, (tuple, list)) or len(box) != 4:
            raise ValueError(f"Malformed box in detection row {index}")
        try:
            coords = [float(value) for value in box]
            score = float(score)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Non-numeric detection row {index}") from exc
        if not all(math.isfinite(value) for value in [*coords, score]):
            raise ValueError(f"Nonfinite detection row {index}")
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"Detection score out of range in row {index}")
        if type(class_id) is not int or not 0 <= class_id < 80:
            raise ValueError(f"Invalid class id in detection row {index}")
        x1, y1, x2, y2 = coords
        if (x1 < 0 or y1 < 0 or x2 > width or y2 > height
                or x1 > x2 or y1 > y2):
            raise ValueError(f"Invalid source-coordinate box in row {index}")
        rows.append({
            "class_id": class_id, "confidence": score,
            "bbox_xyxy": coords,
        })
    return rows


def latency_summary(values) -> dict:
    values = [float(value) for value in values]
    if not values or not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Latency series must be nonempty, finite and nonnegative")
    ordered = sorted(values)
    def linear_percentile(p):
        position = (len(ordered) - 1) * p
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "count": len(values),
        "unit": "ms",
        "mean": statistics.mean(values),
        "median": linear_percentile(0.50),
        "p95_linear": linear_percentile(0.95),
        "p95_nearest_rank": ordered[p95_index],
        "percentile_definition": "linear interpolation at (n-1)*p; nearest-rank p95 also reported separately",
        "minimum": ordered[0],
        "maximum": ordered[-1],
        "population_stddev": statistics.pstdev(values),
        "raw_values": values,
    }


def process_one_image(path, *, preprocess, infer, output_to_array, decode,
                      finite_check=None, clock=time.perf_counter):
    """Process one image; validation is inside full-pipeline timing, writes outside."""
    process_start = clock()
    image, tensor, scale, left, top = preprocess(Path(path))
    model_start = clock()
    inference_result = infer(tensor)
    output = getattr(inference_result, "output", inference_result)
    model_end = clock()
    array = output_to_array(output)
    output_metadata = validate_output_matrix(array, finite_check=finite_check)
    detections = decode(array, scale, left, top, image.size)
    valid_detections = validate_detections(detections, image.size)
    process_end = clock()
    return {
        "image": image,
        "detections": valid_detections,
        "output": output_metadata,
        "raw_output": array,
        "inference_result": inference_result,
        "inference_ms": (model_end - model_start) * 1000.0,
        "processing_ms": (process_end - process_start) * 1000.0,
        "processing_timing_note": "includes JPEG decode, preprocessing, model interval, output conversion and validation/decode; excludes artifact writes and rendering",
    }


def _read_vm_hwm_kib(path=Path("/proc/self/status")):
    try:
        for line in path.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _git_state(repo_root: Path) -> dict:
    def git(*args):
        try:
            result = subprocess.run(
                ["git", *args], cwd=repo_root, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            )
            return {"argv": ["git", *args], "exitcode": result.returncode,
                    "stdout": result.stdout, "stderr": result.stderr}
        except OSError as exc:
            return {"argv": ["git", *args], "exitcode": None,
                    "stdout": "", "stderr": str(exc)}
    return {
        "head": git("rev-parse", "HEAD"),
        "status_full_including_untracked_paths": git(
            "status", "--short", "--untracked-files=all"
        ),
    }


def _load_image_helpers():
    # Loaded only in the CM5 run path; host mock tests do not need NCNN/NumPy/PIL.
    from image import decode, letterbox
    from PIL import Image
    import numpy
    import ncnn
    return ncnn, numpy, Image, letterbox, decode


def run_baseline(*, model_dir: Path, images_dir: Path, expected_images_path: Path,
                 output_dir: Path, repo_root: Path, ncnn_module=None,
                 numpy_module=None, pil_image_module=None, letterbox=None,
                 decode=None, clock=time.perf_counter,
                 raw_output_limit=RAW_OUTPUT_LIMIT, min_free_bytes=MIN_FREE_BYTES,
                 expected_count=IMAGE_COUNT,
                 expected_model_hashes=None,
                 expected_image_helper_sha256=EXPECTED_IMAGE_HELPER_SHA256):
    """Run exactly one warmup+45-image pass; dependencies injectable for mocks."""
    model_dir, images_dir = Path(model_dir), Path(images_dir)
    expected_images_path, output_dir, repo_root = map(
        Path, (expected_images_path, output_dir, repo_root)
    )
    assert_new_path(output_dir)
    if not output_dir.parent.is_dir():
        raise FileNotFoundError(f"Output parent must already exist: {output_dir.parent}")
    free_before = shutil.disk_usage(output_dir.parent).free
    if free_before < min_free_bytes:
        raise RuntimeError("BLOCKED: less than required free-space reserve")
    output_dir.mkdir(exist_ok=False)
    model_paths = {
        "param": model_dir / "model.ncnn.param",
        "bin": model_dir / "model.ncnn.bin",
        "metadata": model_dir / "metadata.yaml",
    }
    expected_model_hashes = (
        dict(EXPECTED_MODEL_SHA256) if expected_model_hashes is None
        else dict(expected_model_hashes)
    )
    detections_path = output_dir / "detections.jsonl"
    result_path = output_dir / "run.json"
    result = {
        "status": "running",
        "precision_label": "NCNN backend-specific precision; weight precision unknown",
        "hypothesis": "existing hashed NCNN artifact produces finite valid detections under declared options on the current 45 images; timing boundaries are explicit",
        "claims_not_made": [
            "FP32 precision", "COCO mAP/accuracy", "historical benchmark reproduction",
        ],
        "config": {
            "input_size": INPUT_SIZE, "threads": THREADS,
            "warmup_count": WARMUP_COUNT,
            "warmup_input_shape": [3, INPUT_SIZE, INPUT_SIZE],
            "warmup_input_dtype": "float32",
            "warmup_policy": "three zero-input forward calls; excluded from measured rows",
            "image_count": expected_count, "confidence_threshold": CONFIDENCE,
            "classwise_nms_iou": NMS_IOU,
            "raw_output_byte_limit": raw_output_limit,
            "options_requested": expected_options(),
            "options_policy": OPTION_POLICY,
        },
        "artifacts": {},
        "inputs": {"path": str(images_dir)},
        "command": list(sys.argv),
        "cwd": str(Path.cwd()),
        "git": _git_state(repo_root),
        "runtime": {
            "python": sys.version, "platform": platform.platform(),
        },
        "timing_contract": {
            "model": "extractor creation + NCNN Mat(tensor).clone + ex.input + ex.extract",
            "processing": "disk open/JPEG decode + RGB conversion + letterbox + model interval + output conversion + finite/output/detection validation + decode/NMS; validation overhead included",
            "excluded": "artifact writes and rendering",
            "session_load": "Net creation, explicit options, load_param and load_model measured separately",
            "processing_includes_validation": True,
            "raw_output_archives": "one compressed NPZ per measured image, written after timer stops",
        },
        "measurement": {"inference_ms": [], "processing_ms": []},
        "warmup_model_ms": [],
        "forward_calls_expected": WARMUP_COUNT + expected_count,
        "forward_calls_started": 0,
        "forward_calls_completed": 0,
        "raw_output_files": [],
        "detection_file": str(detections_path),
        "free_bytes_before": free_before,
        "rss": {
            "source": "/proc/self/status VmHWM",
            "unit": "KiB",
            "boundary": "process high-water after last image and per-image file writes, before final run.json write",
        },
    }
    raw_bytes = 0
    rc = 2
    try:
        if ncnn_module is None:
            ncnn_module, numpy_module, pil_image_module, letterbox, decode = _load_image_helpers()
        elif any(value is None for value in
                 (numpy_module, pil_image_module, letterbox, decode)):
            raise ValueError("Injected runtime requires numpy, PIL.Image, letterbox and decode")
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {images_dir}")
        image_paths = sorted(
            (path for path in images_dir.iterdir()
             if path.suffix.lower() in {".jpg", ".jpeg", ".png"}),
            key=lambda path: path.name,
        )
        expected_payload = json.loads(expected_images_path.read_text(encoding="utf-8"))
        expected_rows = expected_payload.get("images")
        image_manifest_before = validate_expected_image_manifest(
            image_paths, expected_rows, expected_count=expected_count,
        )
        # Decode every input before any model construction/load so corrupt,
        # missing, or hash-mismatched files fail before model work.
        for path in image_paths:
            with pil_image_module.open(path) as image:
                image.load()
        result["input_preflight"] = {
            "regular_files": len(image_paths),
            "hashes_verified_before_model_work": True,
            "full_decode_verified_before_model_work": True,
        }
        hashes_before = {}
        for name, path in model_paths.items():
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(f"Missing regular model artifact {name}: {path}")
            hashes_before[name] = sha256_file(path)
            if expected_model_hashes.get(name) != hashes_before[name]:
                raise ValueError(f"Model artifact hash mismatch before load: {name}")
        result["artifacts"] = {
            name: {"path": str(path), "sha256_before": hashes_before[name],
                   "bytes": path.stat().st_size}
            for name, path in model_paths.items()
        }
        result["inputs"] = {"path": str(images_dir), "hashes_before": image_manifest_before}
        # Verify the pinned preprocessing/decoder implementation before even
        # constructing a Net; a mismatch must fail before model work.
        if letterbox is None or not hasattr(letterbox, "__code__"):
            raise ValueError("Injected image helper lacks a verifiable source file")
        helper_path = Path(letterbox.__code__.co_filename).resolve()
        helper_hash = sha256_file(helper_path)
        if helper_hash != expected_image_helper_sha256:
            raise ValueError(f"Image helper source hash mismatch before model work: {helper_hash}")
        if not hasattr(ncnn_module, "Net"):
            raise BlockedConfiguration("NCNN module has no Net constructor")
        init_start = clock()
        net = ncnn_module.Net()
        options_before = configure_and_read_options(net)
        result["options_before_load"] = options_before
        param_rc = net.load_param(str(model_paths["param"]))
        if param_rc != 0:
            raise RuntimeError(f"load_param failed with NCNN code {param_rc}")
        model_rc = net.load_model(str(model_paths["bin"]))
        if model_rc != 0:
            raise RuntimeError(f"load_model failed with NCNN code {model_rc}")
        result["load_codes"] = {"load_param": param_rc, "load_model": model_rc}
        result["options_after_load"] = read_and_validate_options(net)
        result["session_load_init_ms"] = (clock() - init_start) * 1000.0
        result["runtime"]["ncnn"] = getattr(ncnn_module, "__version__", "unknown")
        result["runtime"]["numpy"] = getattr(numpy_module, "__version__", "unknown")
        result["runtime"]["pillow"] = getattr(
            sys.modules.get("PIL"), "__version__",
            getattr(pil_image_module, "__version__", "unknown"),
        )
        result["source_files"] = {
            "harness": {"path": str(Path(__file__).resolve()),
                        "sha256": sha256_file(Path(__file__))},
            "image_helper": {"path": str(helper_path), "sha256": helper_hash},
        }

        def preprocess(path):
            with pil_image_module.open(path) as source:
                image = source.convert("RGB")
            tensor, scale, left, top = letterbox(image, INPUT_SIZE)
            return image, tensor, scale, left, top

        def infer(tensor):
            result["forward_calls_started"] += 1
            with net.create_extractor() as extractor:
                input_code = extractor.input("in0", ncnn_module.Mat(tensor).clone())
                if input_code != 0:
                    raise RuntimeError(f"NCNN ex.input failed with code {input_code}")
                code, output = extractor.extract("out0")
                if code != 0:
                    raise RuntimeError(f"NCNN ex.extract failed with code {code}")
                result["forward_calls_completed"] += 1
                return output

        def output_to_array(output):
            return numpy_module.asarray(output)

        zero_input = numpy_module.zeros(
            (3, INPUT_SIZE, INPUT_SIZE), dtype=numpy_module.float32,
        )
        for _ in range(WARMUP_COUNT):
            start = clock()
            warm_output = infer(zero_input)
            elapsed = (clock() - start) * 1000.0
            validate_output_matrix(
                output_to_array(warm_output),
                finite_check=lambda array: bool(numpy_module.isfinite(array).all()),
            )
            result["warmup_model_ms"].append(elapsed)
            del warm_output
        del zero_input

        raw_output_dir = output_dir / "raw_outputs"
        raw_output_dir.mkdir(exist_ok=False)
        with detections_path.open("x", encoding="utf-8") as detections_file:
            for index, path in enumerate(image_paths, 1):
                row = process_one_image(
                    path, preprocess=preprocess, infer=infer,
                    output_to_array=output_to_array, decode=decode,
                    finite_check=lambda array: bool(numpy_module.isfinite(array).all()),
                    clock=clock,
                )
                current_hash = sha256_file(path)
                expected_hash = image_manifest_before[index - 1]["sha256"]
                if current_hash != expected_hash:
                    raise RuntimeError(f"Image changed during run: {path.name}")
                record = {
                    "index": index, "filename": path.name,
                    "input_sha256": current_hash,
                    "inference_ms": row["inference_ms"],
                    "processing_ms": row["processing_ms"],
                    "output": row["output"],
                    "detections": row["detections"],
                }
                raw_name = f"{index:02d}_{path.name}.npz"
                raw_path = raw_output_dir / raw_name
                with raw_path.open("xb") as raw_stream:
                    numpy_module.savez_compressed(raw_stream, output=row["raw_output"])
                raw_size = raw_path.stat().st_size
                raw_bytes += raw_size
                if raw_bytes > raw_output_limit:
                    raise RuntimeError("BLOCKED: raw-output archive limit exceeded")
                result["raw_output_files"].append({
                    "filename": raw_name, "bytes": raw_size,
                    "sha256": sha256_file(raw_path),
                    "tensor_nbytes": int(row["raw_output"].nbytes),
                })
                record["ncnn_return_codes"] = {
                    "input": 0,
                    "extract": 0,
                }
                encoded = (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()
                if raw_bytes + len(encoded) > raw_output_limit:
                    raise RuntimeError("BLOCKED: raw detections output limit exceeded")
                detections_file.write(encoded.decode())
                detections_file.flush()
                raw_bytes += len(encoded)
                result["measurement"]["inference_ms"].append(row["inference_ms"])
                result["measurement"]["processing_ms"].append(row["processing_ms"])
                result["raw_output_bytes"] = raw_bytes
                print(f"[{index:02d}/{expected_count}] {row['inference_ms']:.3f} ms inference; {len(row['detections'])} detections")
                del row

        image_manifest_after = [
            {"filename": path.name, "sha256": sha256_file(path)}
            for path in image_paths
        ]
        if image_manifest_after != image_manifest_before:
            raise RuntimeError("Input image manifest changed during run")
        for name, path in model_paths.items():
            after_hash = sha256_file(path)
            result["artifacts"][name]["sha256_after"] = after_hash
            if after_hash != hashes_before[name]:
                raise RuntimeError(f"Model artifact changed during run: {name}")
        result["inputs"]["hashes_after"] = image_manifest_after
        result["latency_summary"] = {
            "inference": latency_summary(result["measurement"]["inference_ms"]),
            "processing": latency_summary(result["measurement"]["processing_ms"]),
        }
        result["raw_detections_and_arrays_bytes"] = raw_bytes
        result["rss"]["vmhwm_kib"] = _read_vm_hwm_kib()
        result["rss"]["measurement_process"] = "harness process; not model-only peak RSS"
        result["rss"]["archive_overhead"] = (
            "VmHWM includes the process high-water from per-image NPZ/JSON writes and other harness work"
        )
        result["free_bytes_after"] = shutil.disk_usage(output_dir.parent).free
        result["status"] = "completed_unreviewed"
        rc = 0
    except Exception as exc:
        result["status"] = "blocked_or_failed"
        result["exception_type"] = type(exc).__name__
        result["exception"] = str(exc)
        result["rss"]["vmhwm_kib"] = _read_vm_hwm_kib()
        result["raw_detections_bytes"] = raw_bytes
        if "image_paths" in locals() and "image_manifest_before" in locals():
            try:
                after_rows = [
                    {"filename": path.name, "sha256": sha256_file(path)}
                    for path in image_paths
                ]
                result.setdefault("inputs", {})["hashes_after_failure"] = after_rows
            except Exception as hash_exc:
                result.setdefault("inputs", {})["hash_after_failure_error"] = str(hash_exc)
        if "hashes_before" in locals():
            for name, path in model_paths.items():
                try:
                    result.setdefault("artifacts", {}).setdefault(name, {})[
                        "sha256_after_failure"
                    ] = sha256_file(path)
                except Exception as hash_exc:
                    result.setdefault("artifacts", {}).setdefault(name, {})[
                        "hash_after_failure_error"
                    ] = str(hash_exc)
        if detections_path.is_file():
            result["detections_sha256_partial_or_complete"] = sha256_file(detections_path)
    write_json_exclusive(result_path, result)
    return rc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="one controlled pass; no retries")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--expected-images", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--repo-root", type=Path, required=True)
    args = parser.parse_args(argv)
    return run_baseline(
        model_dir=args.model_dir, images_dir=args.images,
        expected_images_path=args.expected_images, output_dir=args.output,
        repo_root=args.repo_root,
    )


if __name__ == "__main__":
    raise SystemExit(main())
