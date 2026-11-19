"""Read-only, streaming YOLO11n ONNX capture; never quantizes or times inference.

The input manifest is an ordered JSON list of {path, sha256} rows.  This tool
deliberately requires the caller to freeze that manifest and a new output
directory before a separately authorized capture.
"""
import argparse
import hashlib
import gc
import json
import os
from pathlib import Path

import numpy as np

MODEL_SHA256 = "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d"
INT8_MODEL_SHA256 = "57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65"
SELECTIVE_INT8_MODEL_SHA256 = "084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c"
EVAL45_MANIFEST_SHA256 = "d12ef06952c7649e1ecc30ee13ba23f361573a9013c5e208e46657dfdb828d6d"
SELECTIVE_HOLDOUT64_MANIFEST_SHA256 = "de1db5b190bf38a6a955455220d0376fbe565fe1891a269000894d2805a22430"
REFERENCE_INPUTS_SHA256 = "73902042b688db4a6c15a1d0f42d5c60d9bd27d1348e831876a0d9c9237d48d9"
REFERENCE_ORT_SHA256 = "55d316996ec8d4cd52e5968b047ec245f1689527f44ae86638a22d5be5fa801e"
REFERENCE_CAPTURE_META_SHA256 = "a843a0fa228f9883cd0af968ec3eb75b5ab5eaf53971430a230d25da9731cf41"
CLASS_METADATA_SHA256 = "2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36"
OUTPUT_SHAPE = (1, 84, 8400)
MAX_CAPTURE_BYTES = 512 * 1024**2
SELECTIVE_EVALUATION_COUNT = 64
REFERENCE_CONTROL_COUNT = 3
EXPECTED_CAPTURE_SHAPE_BYTES = int(np.prod(OUTPUT_SHAPE)) * np.dtype(np.float32).itemsize
EXPECTED_SELECTIVE_RAW_BYTES = (
    2 * SELECTIVE_EVALUATION_COUNT * (EXPECTED_CAPTURE_SHAPE_BYTES + 256))
CLASS_METADATA = (Path(__file__).resolve().parents[2]
                  / "results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json")
SCREEN_HELPER = Path(__file__).with_name("host_fp32_export_screen.py")
WORKSPACE = Path(__file__).resolve().parents[2]
REFERENCE_MANIFEST = (
    WORKSPACE / "results/m4/yolo11n-paired45-capture-20261118-luna-02/"
    "output/attempt/fp32/capture.json")
SELECTIVE_HOLDOUT_PROFILE = "selective_holdout64"
PAIRED45_PROFILE = "legacy_paired45"


def _shared_screen():
    import importlib.util
    path = Path(__file__).with_name("host_fp32_export_screen.py")
    spec = importlib.util.spec_from_file_location("host_fp32_export_screen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def letterbox(*args, **kwargs):
    return _shared_screen().letterbox(*args, **kwargs)


def compare_raw(reference, candidate):
    """Mirror the existing screen's exact raw output contract/tolerances."""
    if not isinstance(reference, np.ndarray) or not isinstance(candidate, np.ndarray):
        raise ValueError("outputs must be numpy arrays")
    if (reference.shape != candidate.shape or reference.ndim != 3
            or reference.shape[0] != 1 or reference.shape[1] != 84
            or reference.shape[2] == 0):
        raise ValueError("unsupported output shape")
    if reference.dtype != np.float32 or candidate.dtype != np.float32:
        raise ValueError("outputs must be float32")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("nonfinite output")
    difference = np.abs(candidate.astype(np.float64) - reference.astype(np.float64))
    box_ok = difference[:, :4] <= 0.01 + 0.0001 * np.abs(reference[:, :4])
    score_ok = difference[:, 4:] <= 0.0001
    return {
        "pass": bool(box_ok.all() and score_ok.all()),
        "box_failures": int((~box_ok).sum()),
        "score_failures": int((~score_ok).sum()),
        "max_abs": float(difference.max()),
        "mae": float(difference.mean()),
    }


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def exclusive_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def validate(model, manifest, output, reference_inputs, reference_outputs,
             images_dir, profile=PAIRED45_PROFILE):
    model, manifest, output = map(Path, (model, manifest, output))
    reference_inputs, reference_outputs = map(Path, (reference_inputs, reference_outputs))
    images_dir = Path(images_dir) if images_dir is not None else None
    if output.exists() or output.is_symlink():
        raise FileExistsError("output must be new")
    if model.is_symlink() or not model.is_file() or sha256(model) != MODEL_SHA256:
        raise ValueError("baseline model identity mismatch")
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("invalid manifest")
    for p, expected in ((reference_inputs, REFERENCE_INPUTS_SHA256),
                        (reference_outputs, REFERENCE_ORT_SHA256)):
        if p.is_symlink() or not p.is_file() or sha256(p) != expected:
            raise ValueError(f"archived reference identity mismatch: {p}")
    if profile not in {PAIRED45_PROFILE, SELECTIVE_HOLDOUT_PROFILE}:
        raise ValueError("unsupported frozen paired-capture profile")
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    source_rows = manifest_data.get("images") if isinstance(manifest_data, dict) else None
    expected_count = 64 if profile == SELECTIVE_HOLDOUT_PROFILE else 45
    expected_manifest_sha = (
        SELECTIVE_HOLDOUT64_MANIFEST_SHA256
        if profile == SELECTIVE_HOLDOUT_PROFILE else EVAL45_MANIFEST_SHA256)
    if not isinstance(source_rows, list) or len(source_rows) != expected_count:
        raise ValueError(f"manifest must contain exactly {expected_count} evaluation images")
    if sha256(manifest) != expected_manifest_sha:
        raise ValueError("frozen evaluation manifest hash mismatch")
    if profile == SELECTIVE_HOLDOUT_PROFILE:
        selection = manifest_data.get("selection", {})
        if (selection.get("status") != "FROZEN_PROPOSED_UNLABELED_HOLDOUT"
                or selection.get("seed") != 1
                or selection.get("selected_count") != 64
                or selection.get("balanced_origin_counts") != {
                    "coco_2017": 32, "openimages_v7": 32}):
            raise ValueError("selective profile requires the exact frozen seed-1 32/32 holdout")
        if images_dir is not None:
            raise ValueError("selective holdout profile uses manifest-bound image paths, not images-dir")
    elif images_dir is None:
        raise ValueError("legacy paired45 profile requires its frozen images directory")
    seen = set()
    rows = []
    source_ids = set()
    origin_counts = {"coco_2017": 0, "openimages_v7": 0}
    for index, row in enumerate(source_rows):
        if profile == SELECTIVE_HOLDOUT_PROFILE:
            if (not isinstance(row, dict)
                    or not {"filename", "path", "sha256", "source_id",
                            "origin", "selection_order"} <= set(row)):
                raise ValueError("malformed selective holdout image row")
            if row["selection_order"] != index + 1:
                raise ValueError("selective holdout manifest order is not frozen")
            source_id = row["source_id"]
            if not isinstance(source_id, str) or not source_id or source_id in source_ids:
                raise ValueError("selective holdout source IDs must be present and unique")
            source_ids.add(source_id)
            if row["origin"] not in origin_counts:
                raise ValueError("unexpected selective holdout origin")
            origin_counts[row["origin"]] += 1
        elif not isinstance(row, dict) or set(row) != {"filename", "sha256"}:
            raise ValueError("malformed image row")
        name = row["filename"]
        if not isinstance(name, str) or Path(name).name != name or name in seen:
            raise ValueError("invalid or duplicate image filename")
        if profile == SELECTIVE_HOLDOUT_PROFILE:
            raw_path = Path(row["path"])
            p = raw_path if raw_path.is_absolute() else WORKSPACE / raw_path
            if p.name != name or p.resolve() != p.absolute():
                raise ValueError("selective holdout path is not a direct frozen manifest identity")
        else:
            p = images_dir / name
        if p.is_symlink() or not p.is_file():
            raise ValueError("invalid image path")
        if sha256(p) != row["sha256"]:
            raise ValueError(f"image hash mismatch: {p}")
        seen.add(name)
        rows.append({
            "path": str(p.resolve()), "filename": name, "sha256": row["sha256"],
            **({"source_id": row["source_id"], "origin": row["origin"]}
               if profile == SELECTIVE_HOLDOUT_PROFILE else {}),
        })
    if profile == SELECTIVE_HOLDOUT_PROFILE and origin_counts != {
            "coco_2017": 32, "openimages_v7": 32}:
        raise ValueError("selective holdout origin count imbalance")
    return model, rows, output


def frozen_development_controls():
    """Return controls indexed by the preserved successful paired45 FP32 capture."""
    path = REFERENCE_MANIFEST
    if (path.is_symlink() or not path.is_file()
            or sha256(path) != REFERENCE_CAPTURE_META_SHA256):
        raise ValueError("archived FP32 control capture identity mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("images")
    checks = data.get("reference_checks")
    if (data.get("model_sha256") != MODEL_SHA256
            or data.get("manifest_sha256") != EVAL45_MANIFEST_SHA256
            or not data.get("external_reference_checks_enabled")
            or not isinstance(rows, list) or len(rows) != 45
            or not isinstance(checks, list) or len(checks) != 3):
        raise ValueError("archived paired45 FP32 control metadata is malformed")
    selected = []
    for index, (row, check) in enumerate(zip(rows[:3], checks)):
        if (not isinstance(row, dict) or row.get("index") != index
                or not isinstance(check, dict) or check.get("index") != index
                or not check.get("comparison", {}).get("pass")):
            raise ValueError("archived FP32 control row/check mismatch")
        filename = row["filename"]
        if (not isinstance(filename, str) or Path(filename).name != filename
                or row.get("image_sha256") != check.get("image_sha256")):
            raise ValueError("invalid development control filename")
        image = Path(row["image"])
        if (image.is_symlink() or not image.is_file()
                or sha256(image) != row["image_sha256"]):
            raise ValueError("development control image identity mismatch")
        selected.append({
            "path": str(image.resolve()), "filename": filename,
            "sha256": row["image_sha256"],
        })
    return selected


def _archive_array(archive, index):
    key = f"image{index}"
    if key not in archive.files:
        raise ValueError(f"reference archive missing {key}")
    value = archive[key]
    if not isinstance(value, np.ndarray) or value.dtype != np.float32:
        raise ValueError(f"reference {key} must be float32 ndarray")
    if not np.isfinite(value).all():
        raise ValueError(f"reference {key} contains nonfinite values")
    return value


def compare_reference(expected, captured, index):
    if expected.shape != OUTPUT_SHAPE or captured.shape != OUTPUT_SHAPE:
        raise ValueError(f"reference output shape mismatch at index {index}")
    if (expected.dtype != np.float32 or captured.dtype != np.float32
            or not np.isfinite(expected).all() or not np.isfinite(captured).all()):
        raise ValueError(f"reference output dtype/nonfinite mismatch at index {index}")
    report = compare_raw(expected, captured)
    if not report["pass"]:
        raise ValueError(f"archived ORT reference parity failed at index {index}")
    return report


def validate_feed_tensor(value, *, expected_shape=(1, 3, 640, 640)):
    if not isinstance(value, np.ndarray):
        raise ValueError("images feed must be a numpy array")
    if value.dtype != np.float32 or value.shape != expected_shape:
        raise ValueError(
            f"images feed must be float32 {expected_shape}, got {value.dtype} {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("images feed contains nonfinite values")
    return value


def assert_paired_feed_identities(fp32_rows, int8_rows):
    """Fail capture before completion unless every evaluation feed is identical."""
    if not isinstance(fp32_rows, list) or not isinstance(int8_rows, list):
        raise ValueError("paired capture records must be lists")
    if len(fp32_rows) != len(int8_rows):
        raise ValueError("paired capture evaluation counts differ")
    for index, (fp, iq) in enumerate(zip(fp32_rows, int8_rows)):
        if (fp.get("index") != index or iq.get("index") != index
                or fp.get("image_sha256") != iq.get("image_sha256")
                or fp.get("tensor_sha256") != iq.get("tensor_sha256")
                or not isinstance(fp.get("tensor_sha256"), str)
                or len(fp["tensor_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in fp["tensor_sha256"])):
            raise ValueError(f"paired feed tensor identity mismatch at index {index}")


def capture(model_path, rows, output, *, reference_inputs, reference_outputs,
            warmups=5, check_external_references=True, combined_output_root=None,
            progress=None, reference_rows=None):
    """Capture raw outputs sequentially; no elapsed-time measurements."""
    import onnxruntime as ort
    from PIL import Image

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_profiling = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    requested_providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(model_path), sess_options=opts,
                                   providers=requested_providers)
    actual_providers = session.get_providers()
    if actual_providers != ["CPUExecutionProvider"]:
        raise RuntimeError("unexpected execution provider")
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("expected single-input, single-output ONNX model")
    if inputs[0].shape != [1, 3, 640, 640]:
        raise ValueError(f"unexpected input contract: {inputs[0].shape}")
    if inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)":
        raise ValueError("expected float32 input and output contract")

    # Explicit zero-input warmups, separate from the 45 evaluation calls.
    zero = np.zeros((1, 3, 640, 640), dtype=np.float32)
    run_counts = {
        "warmup_attempts": 0, "warmup_completed": 0,
        "reference_attempts": 0, "reference_completed": 0,
        "evaluation_attempts": 0, "evaluation_completed": 0,
    }
    if progress is not None:
        progress.update(run_counts)
        progress.setdefault("evaluation_records", [])
        progress.setdefault("reference_records", [])

    def run_one(kind, tensor):
        validate_feed_tensor(tensor)
        key_attempted, key_completed = f"{kind}_attempts", f"{kind}_completed"
        run_counts[key_attempted] += 1
        if progress is not None:
            progress[key_attempted] = run_counts[key_attempted]
        result = session.run(None, {inputs[0].name: tensor})
        run_counts[key_completed] += 1
        if progress is not None:
            progress[key_completed] = run_counts[key_completed]
        return result

    warmup_sha256 = hashlib.sha256(zero.tobytes()).hexdigest()
    for _ in range(warmups):
        run_one("warmup", zero)

    from contextlib import ExitStack
    ref_rows = []
    if check_external_references:
        # Only the FP32 baseline uses the preserved external three-image control.
        with ExitStack() as stack:
            input_archive = stack.enter_context(np.load(reference_inputs, allow_pickle=False))
            output_archive = stack.enter_context(np.load(reference_outputs, allow_pickle=False))
            for index in range(3):
                controls = reference_rows if reference_rows is not None else rows
                if len(controls) < 3:
                    raise ValueError("three archived control rows are required")
                row = controls[index]
                path = Path(row["path"])
                if sha256(path) != row["sha256"]:
                    raise ValueError(f"reference image hash changed at index {index}")
                with Image.open(path) as src:
                    image = src.convert("RGB")
                    tensor, scale, left, top = letterbox(image)
                x = validate_feed_tensor(tensor[None].astype(np.float32, copy=False))
                expected_x = _archive_array(input_archive, index)
                if expected_x.shape != x.shape or not np.array_equal(expected_x, x):
                    raise ValueError(f"reference input tensor mismatch at index {index}")
                if hashlib.sha256(x.tobytes()).digest() != hashlib.sha256(expected_x.tobytes()).digest():
                    raise ValueError(f"reference input tensor hash mismatch at index {index}")
                expected_y = _archive_array(output_archive, index)
                raw = run_one("reference", x)[0]
                if not isinstance(raw, np.ndarray) or raw.shape != OUTPUT_SHAPE:
                    raise ValueError(f"invalid reference output shape at index {index}")
                if raw.dtype != np.float32 or not np.isfinite(raw).all():
                    raise ValueError(f"invalid reference output dtype/values at index {index}")
                report = compare_reference(expected_y, raw, index)
                ref_rows.append({
                    "index": index, "image_sha256": row["sha256"],
                    "tensor_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                    "expected_raw_sha256": hashlib.sha256(expected_y.tobytes()).hexdigest(),
                    "captured_raw_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                    "comparison": report,
                })
                if progress is not None:
                    progress["reference_records"] = list(ref_rows)

    records = []
    for index, row in enumerate(rows):
        path = Path(row["path"])
        if sha256(path) != row["sha256"]:
            raise ValueError(f"evaluation image hash changed at index {index}")
        with Image.open(path) as src:
            image = src.convert("RGB")
            tensor, scale, left, top = letterbox(image)
        x = validate_feed_tensor(tensor[None].astype(np.float32, copy=False))
        raw = run_one("evaluation", x)[0]
        if not isinstance(raw, np.ndarray) or raw.shape != OUTPUT_SHAPE:
            raise ValueError(f"invalid output shape at index {index}: {getattr(raw, 'shape', None)}")
        if raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError(f"invalid output dtype/values at index {index}")
        file = output / f"raw-{index:02d}.npy"
        projected_size = raw.nbytes + 256
        budget_root = Path(combined_output_root) if combined_output_root else output
        existing_bytes = sum(
            p.stat().st_size for p in budget_root.rglob("*")
            if p.is_file() and not p.is_symlink())
        if existing_bytes + projected_size > MAX_CAPTURE_BYTES:
            raise RuntimeError("raw capture would exceed 512 MiB output cap")
        with file.open("xb") as f:
            np.save(f, raw, allow_pickle=False)
        if sum(r["raw_bytes"] for r in records) + file.stat().st_size > MAX_CAPTURE_BYTES:
            raise RuntimeError("raw capture exceeds 512 MiB")
        records.append({
            "index": index, "image": str(path), "filename": row["filename"],
            "image_sha256": row["sha256"],
            **({"source_id": row["source_id"], "origin": row["origin"]}
               if "source_id" in row else {}),
            "tensor_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            "raw_file": file.name, "raw_sha256": sha256(file),
            "raw_bytes": file.stat().st_size, "shape": list(raw.shape),
            "dtype": str(raw.dtype), "letterbox": {
                "scale": scale, "left": left, "top": top, "image_size": list(image.size)},
        })
        if progress is not None:
            progress["evaluation_records"] = list(records)
    session_record = {
        "model_path": str(model_path),
        "requested_providers": requested_providers,
        "actual_providers": actual_providers,
        "intra_op_threads": opts.intra_op_num_threads,
        "inter_op_threads": opts.inter_op_num_threads,
        "graph_optimization_level": "ORT_ENABLE_ALL",
        "profiling": opts.enable_profiling,
        "input_name": inputs[0].name,
        "input_shape": list(inputs[0].shape),
        "input_type": inputs[0].type,
        "output_name": outputs[0].name,
        "output_type": outputs[0].type,
    }
    return {
        "reference_checks": ref_rows, "evaluation": records,
        "session": session_record,
        "call_counts": run_counts,
        "warmup_zero_tensor_sha256": warmup_sha256,
        "external_reference_checks_enabled": check_external_references,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images-dir")
    ap.add_argument("--reference-inputs", required=True)
    ap.add_argument("--reference-outputs", required=True)
    ap.add_argument("--screen-helper-sha256", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--paired-model",
                    help="optional frozen INT8 candidate; enables sequential FP32/INT8 capture")
    ap.add_argument("--profile", choices=[SELECTIVE_HOLDOUT_PROFILE],
                    help="explicitly select the single frozen selective holdout64 profile")
    args = ap.parse_args(argv)
    if (len(args.screen_helper_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.screen_helper_sha256)
            or SCREEN_HELPER.is_symlink() or not SCREEN_HELPER.is_file()
            or sha256(SCREEN_HELPER) != args.screen_helper_sha256):
        raise ValueError("shared screen helper identity mismatch before capture")
    profile = SELECTIVE_HOLDOUT_PROFILE if args.profile else PAIRED45_PROFILE
    if profile == SELECTIVE_HOLDOUT_PROFILE and not args.paired_model:
        raise ValueError("selective holdout profile is only valid for paired capture")
    if profile == PAIRED45_PROFILE:
        model, rows, output = validate(
            args.model, args.manifest, args.output, args.reference_inputs,
            args.reference_outputs, args.images_dir)
    else:
        model, rows, output = validate(
            args.model, args.manifest, args.output, args.reference_inputs,
            args.reference_outputs, None, profile=profile)
    paired_model = None
    paired_candidate_sha = INT8_MODEL_SHA256
    if args.paired_model:
        paired_model = Path(args.paired_model)
        paired_candidate_sha = (
            SELECTIVE_INT8_MODEL_SHA256
            if profile == SELECTIVE_HOLDOUT_PROFILE else INT8_MODEL_SHA256)
        if (paired_model.is_symlink() or not paired_model.is_file()
                or sha256(paired_model) != paired_candidate_sha):
            raise ValueError("frozen INT8 candidate identity mismatch")
    control_rows = (
        frozen_development_controls()
        if profile == SELECTIVE_HOLDOUT_PROFILE and paired_model is not None
        else None)
    if CLASS_METADATA.is_symlink() or not CLASS_METADATA.is_file() \
            or sha256(CLASS_METADATA) != CLASS_METADATA_SHA256:
        raise ValueError("frozen class metadata identity mismatch")
    class_metadata = json.loads(CLASS_METADATA.read_text(encoding="utf-8"))["head"]["names"]
    if len(class_metadata) != 80 or set(class_metadata) != {str(i) for i in range(80)}:
        raise ValueError("expected complete 80-class mapping")
    output.mkdir(mode=0o700)
    if paired_model is not None:
        if (profile == SELECTIVE_HOLDOUT_PROFILE
                and EXPECTED_SELECTIVE_RAW_BYTES > MAX_CAPTURE_BYTES):
            raise RuntimeError("frozen selective paired raw capture exceeds 512 MiB budget")
        fp32_dir, int8_dir = output / "fp32", output / "int8"
        fp32_dir.mkdir(mode=0o700)
        int8_dir.mkdir(mode=0o700)
        protected_paths = [
            model, paired_model, Path(args.manifest), Path(args.reference_inputs),
            Path(args.reference_outputs), CLASS_METADATA, SCREEN_HELPER,
            *(Path(row["path"]) for row in rows),
        ]
        if control_rows is not None:
            protected_paths.extend([
                REFERENCE_MANIFEST, *(Path(row["path"]) for row in control_rows)])
        protected_before = {str(path.resolve()): sha256(path)
                            for path in protected_paths}
        expected_manifest_sha = (
            SELECTIVE_HOLDOUT64_MANIFEST_SHA256
            if profile == SELECTIVE_HOLDOUT_PROFILE else EVAL45_MANIFEST_SHA256)
        expected = {
            str(model.resolve()): MODEL_SHA256,
            str(paired_model.resolve()): paired_candidate_sha,
            str(Path(args.manifest).resolve()): expected_manifest_sha,
            str(Path(args.reference_inputs).resolve()): REFERENCE_INPUTS_SHA256,
            str(Path(args.reference_outputs).resolve()): REFERENCE_ORT_SHA256,
            str(CLASS_METADATA.resolve()): CLASS_METADATA_SHA256,
            str(SCREEN_HELPER.resolve()): args.screen_helper_sha256,
        }
        expected.update({str(Path(row["path"]).resolve()): row["sha256"]
                         for row in rows})
        if control_rows is not None:
            expected[str(REFERENCE_MANIFEST.resolve())] = REFERENCE_CAPTURE_META_SHA256
            expected.update({
                str(Path(row["path"]).resolve()): row["sha256"]
                for row in control_rows})
        current_stage = "fp32"
        completed_stages = []
        progress = {
            "stage": current_stage,
            "warmup_attempts": 0, "warmup_completed": 0,
            "reference_attempts": 0, "reference_completed": 0,
            "evaluation_attempts": 0, "evaluation_completed": 0,
            "reference_records": [], "evaluation_records": [],
        }
        try:
            fp32 = capture(
                model, rows, fp32_dir,
                reference_inputs=args.reference_inputs,
                reference_outputs=args.reference_outputs,
                warmups=5, check_external_references=True,
                combined_output_root=output, progress=progress,
                reference_rows=control_rows)
            exclusive_json(fp32_dir / "capture.json", {
                "stage": "FP32",
                "profile": profile,
                "model_sha256": sha256(model),
                "manifest_sha256": sha256(args.manifest),
                "reference_checks": fp32["reference_checks"],
                "reference_checks_passed": all(
                    row["comparison"]["pass"] for row in fp32["reference_checks"]),
                "external_reference_checks_enabled": True,
                "warmup_calls": 5,
                "reference_calls": 3,
                "evaluation_calls": len(fp32["evaluation"]),
                "call_counts": fp32["call_counts"],
                "warmup_zero_tensor_sha256": fp32["warmup_zero_tensor_sha256"],
                "session": fp32["session"],
                "images": fp32["evaluation"],
                "reference_control_source_capture_sha256": (
                    REFERENCE_CAPTURE_META_SHA256 if control_rows is not None else None),
                "reference_control_images": control_rows,
                "measured_timing": False,
            })
            completed_stages.append("fp32")
            del fp32
            gc.collect()

            current_stage = "int8"
            progress = {
                "stage": current_stage,
                "warmup_attempts": 0, "warmup_completed": 0,
                "reference_attempts": 0, "reference_completed": 0,
                "evaluation_attempts": 0, "evaluation_completed": 0,
                "reference_records": [], "evaluation_records": [],
            }
            int8 = capture(
                paired_model, rows, int8_dir,
                reference_inputs=args.reference_inputs,
                reference_outputs=args.reference_outputs,
                warmups=5, check_external_references=False,
                combined_output_root=output, progress=progress)
            if int8["reference_checks"] or int8["external_reference_checks_enabled"]:
                raise AssertionError("INT8 stage must not consume FP32 external reference outputs")
            fp32_records = json.loads(
                (fp32_dir / "capture.json").read_text(encoding="utf-8"))["images"]
            assert_paired_feed_identities(fp32_records, int8["evaluation"])
            exclusive_json(int8_dir / "capture.json", {
                "stage": "INT8",
                "profile": profile,
                "model_sha256": sha256(paired_model),
                "manifest_sha256": sha256(args.manifest),
                "reference_checks": [],
                "reference_checks_passed": None,
                "external_reference_checks_enabled": False,
                "warmup_calls": 5,
                "reference_calls": 0,
                "evaluation_calls": len(int8["evaluation"]),
                "call_counts": int8["call_counts"],
                "warmup_zero_tensor_sha256": int8["warmup_zero_tensor_sha256"],
                "session": int8["session"],
                "images": int8["evaluation"],
                "measured_timing": False,
            })
            completed_stages.append("int8")
            del int8
            gc.collect()

            protected_after = {str(path.resolve()): sha256(path)
                               for path in protected_paths}
            if protected_after != expected or protected_before != expected:
                raise RuntimeError("protected paired inputs changed during capture")
            exclusive_json(output / "paired-capture.json", {
                "status": "CAPTURE_COMPLETE",
                "profile": profile,
                "fp32_model": str(model), "fp32_model_sha256": sha256(model),
                "candidate_model": str(paired_model),
                "candidate_model_sha256": sha256(paired_model),
                "manifest_sha256": sha256(args.manifest),
                "reference_inputs_sha256": sha256(args.reference_inputs),
                "reference_outputs_sha256": sha256(args.reference_outputs),
                "helper_sha256": sha256(SCREEN_HELPER),
                "class_metadata_sha256": sha256(CLASS_METADATA),
                "class_mapping": class_metadata,
                "reference_control_source_capture_sha256": (
                    REFERENCE_CAPTURE_META_SHA256 if control_rows is not None else None),
                "reference_control_images": control_rows,
                "ort_version": __import__("onnxruntime").__version__,
                "python_version": __import__("sys").version,
                "numpy_version": np.__version__,
                "seed": None,
                "randomized_operations": False,
                "ordered_images": [
                    {"index": i, "filename": row["filename"],
                     "sha256": row["sha256"],
                     **({"source_id": row["source_id"], "origin": row["origin"]}
                        if profile == SELECTIVE_HOLDOUT_PROFILE else {})}
                    for i, row in enumerate(rows)],
                "stages": {
                    "fp32": {
                        "calls": {"zero_warmup": 5,
                                  "external_reference": REFERENCE_CONTROL_COUNT,
                                  "evaluation": len(rows),
                                  "total": 5 + REFERENCE_CONTROL_COUNT + len(rows)},
                        "reference_checks": REFERENCE_CONTROL_COUNT,
                        "evaluation_records": len(rows),
                        "session": json.loads((fp32_dir / "capture.json").read_text())["session"],
                    },
                    "int8": {
                        "calls": {"zero_warmup": 5, "external_reference": 0,
                                  "evaluation": len(rows), "total": 5 + len(rows)},
                        "reference_checks": 0,
                        "evaluation_records": len(rows),
                        "session": json.loads((int8_dir / "capture.json").read_text())["session"],
                    },
                },
                "evaluation_count": len(rows),
                "total_inference_calls": 10 + REFERENCE_CONTROL_COUNT + 2 * len(rows),
                "expected_raw_tensor_bytes": EXPECTED_CAPTURE_SHAPE_BYTES,
                "projected_raw_capture_bytes": (
                    EXPECTED_SELECTIVE_RAW_BYTES
                    if profile == SELECTIVE_HOLDOUT_PROFILE else
                    2 * len(rows) * (EXPECTED_CAPTURE_SHAPE_BYTES + 256)),
                "raw_capture_byte_limit": MAX_CAPTURE_BYTES,
                "stages_sequential_fresh_sessions": True,
                "protected_sha256_before": protected_before,
                "protected_sha256_after": protected_after,
                "measured_timing": False,
                "accuracy_gate_applied_to_int8": False,
            })
        except Exception as exc:
            exclusive_json(output / "failure.json", {
                "status": "FAILED",
                "stage": current_stage,
                "completed_stages": completed_stages,
                "progress_counters": progress,
                "fp32_raw_files": len(list(fp32_dir.glob("raw-*.npy"))),
                "int8_raw_files": len(list(int8_dir.glob("raw-*.npy"))),
                "exception": type(exc).__name__,
                "message": str(exc),
                "protected_sha256_before": protected_before,
                "protected_sha256_at_failure": {
                    str(path.resolve()): sha256(path)
                    for path in protected_paths if path.is_file()},
            })
            raise
        return 0

    try:
        result = capture(model, rows, output,
                         reference_inputs=args.reference_inputs,
                         reference_outputs=args.reference_outputs)
        protected = {
            str(model): sha256(model), str(args.manifest): sha256(args.manifest),
            str(args.reference_inputs): sha256(args.reference_inputs),
            str(args.reference_outputs): sha256(args.reference_outputs),
            str(CLASS_METADATA): sha256(CLASS_METADATA),
            str(SCREEN_HELPER): sha256(SCREEN_HELPER),
        }
        protected.update({row["path"]: sha256(row["path"]) for row in rows})
        expected_protected = {
            str(model): MODEL_SHA256, str(args.manifest): EVAL45_MANIFEST_SHA256,
            str(args.reference_inputs): REFERENCE_INPUTS_SHA256,
            str(args.reference_outputs): REFERENCE_ORT_SHA256,
            str(CLASS_METADATA): CLASS_METADATA_SHA256,
            str(SCREEN_HELPER): args.screen_helper_sha256,
        }
        expected_protected.update({row["path"]: row["sha256"] for row in rows})
        if protected != expected_protected:
            raise RuntimeError("protected baseline/manifest/reference inputs changed during capture")
        exclusive_json(output / "capture.json", {
            "model": str(model), "model_sha256": sha256(model),
            "manifest_sha256": sha256(args.manifest),
            "protected_inputs_sha256": protected,
            "class_mapping_source": str(CLASS_METADATA),
            "class_mapping_source_sha256": sha256(CLASS_METADATA),
            "shared_screen_helper_sha256": sha256(SCREEN_HELPER),
            "class_mapping": class_metadata,
            "ort_version": __import__("onnxruntime").__version__,
            "execution_provider": "CPUExecutionProvider", "intra_op_threads": 2,
            "inter_op_threads": 1, "graph_optimization_level": "ORT_ENABLE_ALL",
            "profiling": False, "warmup_calls": 5, "reference_calls": 3,
            "evaluation_calls": 45, "measured_timing": False, "results_are_timed": False,
            "reference_checks": result["reference_checks"],
            "images": result["evaluation"]})
    except Exception as exc:
        exclusive_json(output / "failure.json", {
            "status": "FAILED", "exception": type(exc).__name__, "message": str(exc)})
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
