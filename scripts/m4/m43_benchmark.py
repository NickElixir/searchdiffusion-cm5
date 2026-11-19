#!/usr/bin/env python3
"""M4.3 paired-output helpers; importing this module performs no model work."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


BOX_ATOL = 0.01
BOX_RTOL = 0.0001
SCORE_ATOL = 0.0001
SCORE_RTOL = 0.0
N_VALUES = (1, 2, 7)
POSTPROCESS_CONTRACT = {
    "input_size": 640, "confidence_threshold": 0.10,
    "nms_iou_threshold": 0.70, "max_detections": 300,
    "provider": "CPUExecutionProvider", "optimization": "ORT_ENABLE_ALL",
    "intra_op_threads": 2, "inter_op_threads": 1,
}


def validate_benchmark_config(config):
    for key, expected in POSTPROCESS_CONTRACT.items():
        if config.get(key) != expected:
            raise ValueError(f"Incompatible benchmark setting {key}: {config.get(key)!r}")
    if config.get("profiling", False) is not False:
        raise ValueError("ORT profiling must remain disabled for benchmark timing")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def proc_rss_kib():
    """Current process RSS from procfs; null where unavailable."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def collect_provenance(*, model, vocabulary, image_paths, config, source_paths):
    """Capture command, git state, identities and runtime without launching inference."""
    import cv2
    import onnxruntime as ort

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).resolve().parents[2],
            text=True, stderr=subprocess.STDOUT,
        ).strip()

    return {
        "argv": list(sys.argv), "cwd": str(Path.cwd()),
        "git_revision": git("rev-parse", "HEAD"),
        "git_dirty_state": git("status", "--short", "--untracked-files=all"),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "opencv": cv2.__version__,
            "onnxruntime": ort.__version__,
        },
        "config": config,
        "artifacts_sha256": {
            "model": sha256(Path(model)), "vocabulary": sha256(Path(vocabulary)),
            "images": ordered_image_manifest(image_paths),
            "sources": {str(Path(path)): sha256(Path(path)) for path in source_paths},
        },
        "environment_settings": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
    }


def create_cpu_session(model_path):
    """Create a fixed CPU EP session and keep initialization time separate."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    start = time.perf_counter()
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"],
    )
    initialization_ms = (time.perf_counter() - start) * 1000
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected execution providers: {session.get_providers()}")
    return session, initialization_ms


def timed_vocabulary_update(detector, names):
    """Measure the existing M3 worker/vocabulary update separately."""
    start = time.perf_counter()
    stats = detector.set_vocabulary(names)
    return {
        "vocabulary_update_ms": (time.perf_counter() - start) * 1000,
        "worker_stats": stats,
        "ordered_names": list(names),
        "separate_from_inference_timing": True,
    }


def ordered_image_manifest(paths):
    """Return stable filename/hash identities; reject duplicate filenames."""
    rows = []
    names = set()
    for path in sorted(map(Path, paths), key=lambda item: item.name):
        if path.name in names:
            raise ValueError(f"Duplicate image filename: {path.name}")
        names.add(path.name)
        rows.append({"filename": path.name, "sha256": sha256(path)})
    if not rows:
        raise ValueError("Evaluation image set is empty")
    return rows


def vocabulary_snapshot(names, embeddings):
    """Validate and freeze an ordered names/embeddings snapshot."""
    names = tuple(names)
    array = np.asarray(embeddings)
    if (not names or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Vocabulary names must be unique nonblank strings")
    if array.shape != (1, len(names), 512) or array.dtype != np.float32:
        raise ValueError("Vocabulary embeddings must be FP32 [1,N,512]")
    if not np.isfinite(array).all():
        raise ValueError("Vocabulary embeddings contain nonfinite values")
    # Own immutable bytes; protects a captured detector feed from later mutation.
    frozen = np.frombuffer(np.ascontiguousarray(array).tobytes(), dtype=np.float32)
    return names, frozen.reshape(array.shape)


def validate_detector_tensors(predictions, prototypes, n):
    predictions = np.asarray(predictions)
    prototypes = np.asarray(prototypes)
    if predictions.shape != (1, 36 + n, 8400) or prototypes.shape != (1, 32, 160, 160):
        raise ValueError("Unexpected detector output shape")
    if predictions.dtype != np.float32 or prototypes.dtype != np.float32:
        raise ValueError("Detector outputs must be FP32")
    if not np.isfinite(predictions).all() or not np.isfinite(prototypes).all():
        raise ValueError("Detector outputs contain nonfinite values")
    return predictions, prototypes


def _iou(a, b):
    left = max(float(a[0]), float(b[0]))
    top = max(float(a[1]), float(b[1]))
    right = min(float(a[2]), float(b[2]))
    bottom = min(float(a[3]), float(b[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union else 1.0


def compare_detections(reference, candidate, ref_masks, candidate_masks, *, class_count):
    """Strict promotion screen plus descriptive deterministic class-aware IoU matching."""
    if type(class_count) is not int or class_count < 1:
        raise ValueError("class_count must be a positive integer")

    def arrays(rows, masks, label):
        rows = list(rows)
        count = len(rows)
        boxes_raw = (np.asarray([row["bbox_xyxy"] for row in rows]) if count
                     else np.empty((0, 4), dtype=np.float64))
        scores_raw = (np.asarray([row["confidence"] for row in rows]) if count
                      else np.empty((0,), dtype=np.float64))
        classes = (np.asarray([row["class_id"] for row in rows]) if count
                   else np.empty((0,), dtype=np.int64))
        masks = np.asarray(masks)
        if (boxes_raw.shape != (count, 4) or boxes_raw.dtype.kind not in "fiu"
                or scores_raw.shape != (count,) or scores_raw.dtype.kind not in "fiu"):
            raise ValueError(f"Invalid {label} box/score shape or dtype")
        if (classes.shape != (count,) or classes.dtype.kind not in "iu"
                or np.any(classes < 0) or np.any(classes >= class_count)):
            raise ValueError(f"Invalid {label} class shape, dtype or range")
        if masks.dtype != np.bool_ or masks.ndim != 3 or masks.shape[0] != count:
            raise ValueError(f"Invalid {label} masks")
        boxes = boxes_raw.astype(np.float64)
        scores = scores_raw.astype(np.float64)
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite {label} outputs")
        return rows, boxes, scores, classes, masks

    reference, rb, rs, rc, rm = arrays(reference, ref_masks, "reference")
    candidate, cb, cs, cc, cm = arrays(candidate, candidate_masks, "candidate")
    if rm.shape[1:] != cm.shape[1:]:
        raise ValueError("Reference/candidate mask dimensions differ")

    exact_order = (len(reference) == len(candidate)
                   and np.array_equal(rc, cc)
                   and np.allclose(cb, rb, atol=BOX_ATOL, rtol=BOX_RTOL)
                   and np.allclose(cs, rs, atol=SCORE_ATOL, rtol=SCORE_RTOL))
    exact_masks = len(reference) == len(candidate) and np.array_equal(rm, cm)

    # Deterministic greedy matching: descending IoU, then reference/candidate indices.
    possible = sorted(
        ((_iou(rb[i], cb[j]), i, j) for i in range(len(reference))
         for j in range(len(candidate)) if rc[i] == cc[j]),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    used_ref, used_candidate, matches = set(), set(), []
    match_iou_threshold = 0.5
    for overlap, i, j in possible:
        if overlap < match_iou_threshold:
            continue
        if i not in used_ref and j not in used_candidate:
            used_ref.add(i)
            used_candidate.add(j)
            matches.append({
                "reference_index": i, "candidate_index": j, "class_id": int(rc[i]),
                "box_iou": overlap,
                "box_max_abs_error": float(np.max(np.abs(rb[i] - cb[j]))),
                "score_abs_error": float(abs(rs[i] - cs[j])),
                "mask_iou": _iou_mask(rm[i], cm[j]),
            })
    return {
        "strict_screen_pass": bool(exact_order and exact_masks),
        "descriptive_match_iou_threshold": match_iou_threshold,
        "reference_count": len(reference), "candidate_count": len(candidate),
        "added_count": len(candidate) - len(matches),
        "lost_count": len(reference) - len(matches),
        "class_order_identical": bool(np.array_equal(rc, cc)),
        "boxes_scores_within_fp32_tolerance": bool(exact_order),
        "masks_bit_identical": bool(exact_masks),
        "matches": matches,
        "interpretation": "strict FP32-relative screening only; not an INT8 accuracy metric",
    }


def _iou_mask(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def tensor_error(reference, candidate):
    """Descriptive raw-tensor errors; relative denominator is max(abs(reference))."""
    ref, cand = np.asarray(reference), np.asarray(candidate)
    if ref.shape != cand.shape:
        raise ValueError("Raw tensor shapes differ")
    if not np.isfinite(ref).all() or not np.isfinite(cand).all():
        raise ValueError("Raw tensors must be finite")
    delta = np.abs(ref.astype(np.float64) - cand.astype(np.float64))
    denom = float(np.max(np.abs(ref))) if ref.size else 0.0
    return {
        "shape": list(ref.shape), "max_absolute_error": float(delta.max()) if delta.size else 0.0,
        "mean_absolute_error": float(delta.mean()) if delta.size else 0.0,
        "max_relative_error": float(delta.max() / denom) if denom else None,
        "relative_error_denominator": "max(abs(reference tensor)); null when denominator is zero",
        "descriptive_only": True,
    }


def save_raw_archive(path: Path, *, predictions, prototypes):
    """Write raw detector tensors exclusively, with pickle-free numeric arrays."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    overlap = set(predictions) & set(prototypes)
    if overlap:
        raise ValueError(f"Duplicate tensor keys across archives: {sorted(overlap)}")
    arrays = {}
    for key, value in list(predictions.items()) + list(prototypes.items()):
        safe_key = str(key)
        if not safe_key or safe_key in arrays:
            raise ValueError("Raw tensor archive keys must be nonempty and unique")
        array = np.asarray(value)
        if array.dtype.hasobject or not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"Invalid raw tensor: {safe_key}")
        arrays[safe_key] = array
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return sha256(path)


def write_json_exclusive(path: Path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def paired_block_summary(fp32_ms, candidate_ms):
    """Report per-image paired ratios; no uncertainty inference from three blocks."""
    fp, cand = np.asarray(fp32_ms, dtype=np.float64), np.asarray(candidate_ms, dtype=np.float64)
    if fp.shape != cand.shape or fp.ndim != 2 or fp.shape[0] != 3 or fp.shape[1] != 45:
        raise ValueError("Expected exactly three paired blocks of 45 timings")
    if not np.isfinite(fp).all() or not np.isfinite(cand).all() or np.any(fp <= 0) or np.any(cand <= 0):
        raise ValueError("Timings must be finite and positive")
    block_ratios = np.median(cand / fp, axis=1)
    return {
        "block_median_candidate_to_fp32_ratios": block_ratios.tolist(),
        "median_improvement_fraction": float(1 - np.median(block_ratios)),
        "block_p95_candidate_ms": np.percentile(cand, 95, axis=1).tolist(),
        "block_p95_fp32_ms": np.percentile(fp, 95, axis=1).tolist(),
        "all_blocks_p95_nonregression": bool(np.all(
            np.percentile(cand, 95, axis=1) <= np.percentile(fp, 95, axis=1))),
        "provisional_advance_screen": bool(
            1 - np.median(block_ratios) >= 0.10
            and np.all(np.percentile(cand, 95, axis=1) <= np.percentile(fp, 95, axis=1))),
        "caveat": "three block summaries only; not a confidence interval or 135 independent replicates",
    }


def run_dataset_pass(session, image_paths, names, embeddings, n, *, warmup_iterations=5,
                     config=None, image_reader=None, preprocess_fn=None,
                     nms_fn=None, masks_fn=None):
    """Performance pass: no raw tensor accumulation or mask packing/archival."""
    import cv2
    from scripts.m2.benchmark_masks_45 import masks_batched, nms_with_coefficients
    from scripts.m2.validate_numpy_nms import preprocess

    if n not in N_VALUES or warmup_iterations < 1:
        raise ValueError("N must be 1/2/7 and at least one warmup is required")
    if config is not None:
        validate_benchmark_config(config)
    image_reader = image_reader or cv2.imread
    preprocess_fn = preprocess_fn or preprocess
    nms_fn = nms_fn or nms_with_coefficients
    masks_fn = masks_fn or masks_batched
    names, embeddings = vocabulary_snapshot(names, embeddings)
    if len(names) < n:
        raise ValueError("Vocabulary is shorter than requested N")
    names = names[:n]
    embeddings = np.ascontiguousarray(embeddings[:, :n])
    paths = sorted(map(Path, image_paths), key=lambda item: item.name)
    manifest = ordered_image_manifest(paths)
    first = image_reader(str(paths[0]))
    if first is None:
        raise ValueError(f"Cannot decode image: {paths[0]}")
    warm_tensor = preprocess_fn(first)
    for _ in range(warmup_iterations):
        warm = session.run(["predictions", "prototypes"],
                           {"images": warm_tensor, "text_embeddings": embeddings})
        validate_detector_tensors(*warm, n)

    rows = []
    rss_samples = [{"boundary": "before_pass", "rss_kib": proc_rss_kib(),
                    "monotonic_s": time.monotonic()}]
    for index, (path, identity) in enumerate(zip(paths, manifest)):
        pipeline_start = time.perf_counter()
        start = time.perf_counter()
        frame = image_reader(str(path))
        decode_ms = (time.perf_counter() - start) * 1000
        if frame is None:
            raise ValueError(f"Cannot decode image: {path}")
        start = time.perf_counter()
        tensor = preprocess_fn(frame)
        preprocess_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        pred, proto = session.run(["predictions", "prototypes"],
                                  {"images": tensor, "text_embeddings": embeddings})
        inference_ms = (time.perf_counter() - start) * 1000
        pred, proto = validate_detector_tensors(pred, proto, n)
        start = time.perf_counter()
        boxes, coeff, classes, scores = nms_fn(pred, n=n)
        detection_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        masks = masks_fn(coeff, proto[0], boxes)
        masks_ms = (time.perf_counter() - start) * 1000
        pipeline_elapsed_ms = (time.perf_counter() - pipeline_start) * 1000
        rows.append({
            **identity, "original_shape": list(frame.shape), "n": n,
            "decode_ms": decode_ms, "preprocess_ms": preprocess_ms,
            "model_only_ms": inference_ms, "detection_postprocess_ms": detection_ms,
            "mask_postprocess_ms": masks_ms, "elapsed_pipeline_ms": pipeline_elapsed_ms,
            "detection_count": int(len(boxes)),
        })
        rss_samples.append({
            "boundary": f"after_image_{index:04d}", "rss_kib": proc_rss_kib(),
            "monotonic_s": time.monotonic(),
        })
    return {
        "n": n, "names": list(names), "warmup_iterations": warmup_iterations,
        "image_manifest": manifest, "rows": rows,
        "rss_procfs_boundary_samples": rss_samples,
        "timing_note": "decode, preprocessing, model-only inference, NMS, masks and elapsed pipeline timed separately; no raw archive or mask packing in this pass",
        "rss_note": "procfs samples at pass/image boundaries; not a sampled peak RSS",
    }


def run_quality_capture_pass(session, image_paths, names, embeddings, n, *,
                             image_reader=None, preprocess_fn=None,
                             nms_fn=None, masks_fn=None):
    """Untimed quality pass; retains raw tensors and packed masks outside performance run."""
    import cv2
    from scripts.m2.benchmark_masks_45 import masks_batched, nms_with_coefficients
    from scripts.m2.validate_numpy_nms import preprocess

    if n not in N_VALUES:
        raise ValueError("N must be 1/2/7")
    image_reader = image_reader or cv2.imread
    preprocess_fn = preprocess_fn or preprocess
    nms_fn = nms_fn or nms_with_coefficients
    masks_fn = masks_fn or masks_batched
    names, embeddings = vocabulary_snapshot(names, embeddings)
    if len(names) < n:
        raise ValueError("Vocabulary is shorter than requested N")
    names, embeddings = names[:n], np.ascontiguousarray(embeddings[:, :n])
    paths = sorted(map(Path, image_paths), key=lambda item: item.name)
    manifest = ordered_image_manifest(paths)
    rows, raw_predictions, raw_prototypes, packed_masks = [], {}, {}, {}
    for index, (path, identity) in enumerate(zip(paths, manifest)):
        frame = image_reader(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode image: {path}")
        tensor = preprocess_fn(frame)
        pred, proto = session.run(
            ["predictions", "prototypes"], {"images": tensor, "text_embeddings": embeddings},
        )
        pred, proto = validate_detector_tensors(pred, proto, n)
        boxes, coeff, classes, scores = nms_fn(pred, n=n)
        masks = masks_fn(coeff, proto[0], boxes)
        key = f"{index:04d}"
        raw_predictions[f"pred_{key}"] = pred.copy()
        raw_prototypes[f"proto_{key}"] = proto.copy()
        packed_masks[f"mask_{key}"] = np.packbits(masks.reshape(-1), bitorder="little")
        rows.append({
            **identity, "original_shape": list(frame.shape), "n": n,
            "detections": [
                {"class_id": int(cls), "class_name": names[int(cls)],
                 "confidence": float(score), "bbox_xyxy": box.tolist()}
                for box, cls, score in zip(boxes, classes, scores)
            ],
            "mask_shape": list(masks.shape), "mask_key": f"mask_{key}",
        })
    return {
        "n": n, "names": list(names), "image_manifest": manifest, "rows": rows,
        "raw_predictions": raw_predictions, "raw_prototypes": raw_prototypes,
        "packed_masks": packed_masks, "mask_bitorder": "little",
        "timing_note": "untimed quality/raw-capture pass; do not use for performance",
    }


def save_pass_artifacts(output_dir: Path, run, provenance):
    """Persist raw quality artifacts into a fresh directory, never performance timings."""
    if "timing_note" not in run or "untimed quality/raw-capture pass" not in run["timing_note"]:
        raise ValueError("Only the separate untimed quality pass may be archived here")
    required = {"argv", "git_revision", "git_dirty_state", "environment",
                "config", "artifacts_sha256", "environment_settings"}
    if not isinstance(provenance, dict) or not required.issubset(provenance):
        raise ValueError("Complete run provenance is required")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    tensor_hash = save_raw_archive(
        output_dir / "raw-tensors.npz",
        predictions=run["raw_predictions"], prototypes=run["raw_prototypes"],
    )
    mask_hash = save_raw_archive(output_dir / "packed-masks.npz",
                                 predictions=run["packed_masks"], prototypes={})
    report = {key: value for key, value in run.items()
              if key not in ("raw_predictions", "raw_prototypes", "packed_masks")}
    report["provenance"] = provenance
    report["artifact_sha256"] = {
        "raw_tensors_npz": tensor_hash, "packed_masks_npz": mask_hash,
    }
    write_json_exclusive(output_dir / "run.json", report)
    return report
