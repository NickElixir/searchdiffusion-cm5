"""Deterministic offline analysis of frozen paired45 or selective-holdout64 captures."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

import numpy as np


BASELINE_SHA256 = "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d"
INT8_SHA256 = "57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65"
MANIFEST_SHA256 = "d12ef06952c7649e1ecc30ee13ba23f361573a9013c5e208e46657dfdb828d6d"
SELECTIVE_INT8_SHA256 = "084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c"
SELECTIVE_MANIFEST_SHA256 = "de1db5b190bf38a6a955455220d0376fbe565fe1891a269000894d2805a22430"
HELPER_SHA256 = "579024fb364135a49e5cb2e3c2cc75fa7b456605fb2b2ccbf9897df4094398aa"
OUTPUT_SHAPE = (1, 84, 8400)
CONFIDENCE = 0.25
NMS_IOU = 0.45
MATCH_IOU = 0.50

WORKSPACE = Path(__file__).resolve().parents[2]
HELPER_PATH = WORKSPACE / "scripts/yolo11n/host_fp32_export_screen.py"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_decode():
    if HELPER_PATH.is_symlink() or sha256(HELPER_PATH) != HELPER_SHA256:
        raise ValueError("frozen decode helper SHA mismatch")
    spec = importlib.util.spec_from_file_location(
        "_paired45_frozen_decode_helper", HELPER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot import frozen decode helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.decode


def _iou(box_a, box_b):
    a = np.asarray(box_a, dtype=np.float64)
    b = np.asarray(box_b, dtype=np.float64)
    if (a.shape != (4,) or b.shape != (4,) or not np.isfinite(a).all()
            or not np.isfinite(b).all()):
        raise ValueError("decoded boxes must be four finite coordinates")
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    inter_w = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    inter_h = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    intersection = inter_w * inter_h
    union = aw * ah + bw * bh - intersection
    return float(intersection / union) if union > 0 else 0.0


def greedy_class_aware_matches(fp32_detections, int8_detections, threshold=MATCH_IOU):
    """Greedy one-to-one IoU matching with the frozen deterministic tie key."""
    edges = []
    for fp_index, fp in enumerate(fp32_detections):
        for int_index, quant in enumerate(int8_detections):
            if int(fp[2]) != int(quant[2]):
                continue
            overlap = _iou(fp[0], quant[0])
            if overlap >= threshold:
                edges.append((overlap, float(fp[1]), float(quant[1]),
                              fp_index, int_index))
    edges.sort(key=lambda row: (-row[0], -row[1], -row[2], row[3], row[4]))
    used_fp, used_int8, matched = set(), set(), []
    for overlap, fp_score, int8_score, fp_index, int_index in edges:
        if fp_index in used_fp or int_index in used_int8:
            continue
        used_fp.add(fp_index)
        used_int8.add(int_index)
        box_abs_diffs = np.abs(
            np.asarray(fp32_detections[fp_index][0], dtype=np.float64)
            - np.asarray(int8_detections[int_index][0], dtype=np.float64))
        matched.append({
            "fp32_index": fp_index,
            "int8_index": int_index,
            "class_id": int(fp32_detections[fp_index][2]),
            "iou": overlap,
            "fp32_score": fp_score,
            "int8_score": int8_score,
            "score_abs_diff": abs(fp_score - int8_score),
            "fp32_box_xyxy": [float(x) for x in fp32_detections[fp_index][0]],
            "int8_box_xyxy": [float(x) for x in int8_detections[int_index][0]],
            "box_xyxy_abs_differences": box_abs_diffs.tolist(),
            "box_xyxy_abs_diff_mae": float(box_abs_diffs.mean()),
            "box_xyxy_abs_diff_max": float(box_abs_diffs.max()),
        })
    lost = [i for i in range(len(fp32_detections)) if i not in used_fp]
    added = [i for i in range(len(int8_detections)) if i not in used_int8]
    return matched, lost, added


def _detection_record(detection, index):
    box, score, class_id = detection
    return {
        "index": index, "class_id": int(class_id), "score": float(score),
        "box_xyxy": [float(value) for value in box],
    }


def analyze_image(fp32, int8, geometry, decode_fn):
    if not isinstance(fp32, np.ndarray) or not isinstance(int8, np.ndarray):
        raise ValueError("raw outputs must be NumPy arrays")
    if fp32.shape != OUTPUT_SHAPE or int8.shape != OUTPUT_SHAPE:
        raise ValueError(f"raw outputs must have shape {OUTPUT_SHAPE}")
    if fp32.dtype != np.float32 or int8.dtype != np.float32:
        raise ValueError("raw outputs must be float32")
    if not np.isfinite(fp32).all() or not np.isfinite(int8).all():
        raise ValueError("raw outputs must be finite")
    scale = float(geometry["scale"])
    left, top = int(geometry["left"]), int(geometry["top"])
    image_size = geometry["image_size"]
    if (not np.isfinite(scale) or scale <= 0 or len(image_size) != 2
            or int(image_size[0]) <= 0 or int(image_size[1]) <= 0):
        raise ValueError("invalid frozen letterbox geometry")

    fp_box = fp32[0, :4, :].astype(np.float64)
    iq_box = int8[0, :4, :].astype(np.float64)
    fp_score = fp32[0, 4:, :].astype(np.float64)
    iq_score = int8[0, 4:, :].astype(np.float64)
    box_delta = np.abs(iq_box - fp_box)
    score_delta = np.abs(iq_score - fp_score)
    fp_argmax = np.argmax(fp_score, axis=0)
    iq_argmax = np.argmax(iq_score, axis=0)
    fp_max = np.max(fp_score, axis=0)
    iq_max = np.max(iq_score, axis=0)
    changed = fp_argmax != iq_argmax
    transitions = np.bincount(
        fp_argmax.astype(np.int64) * 80 + iq_argmax.astype(np.int64),
        minlength=80 * 80).reshape(80, 80)

    threshold_rows = []
    for class_id in range(80):
        fp_on = fp_score[class_id] >= CONFIDENCE
        iq_on = iq_score[class_id] >= CONFIDENCE
        threshold_rows.append({
            "class_id": class_id,
            "fp32_at_or_above_0_25": int(fp_on.sum()),
            "int8_at_or_above_0_25": int(iq_on.sum()),
            "crossed_up_to_at_or_above_0_25": int((~fp_on & iq_on).sum()),
            "crossed_down_below_0_25": int((fp_on & ~iq_on).sum()),
        })

    # Reuse the original fixed decode/NMS implementation: confidence 0.25,
    # clipping to original image size before classwise NMS at IoU 0.45.
    fp_dets = decode_fn(fp32[0], scale, left, top, image_size, conf=CONFIDENCE)
    iq_dets = decode_fn(int8[0], scale, left, top, image_size, conf=CONFIDENCE)
    for det in fp_dets + iq_dets:
        box = np.asarray(det[0], dtype=np.float64)
        if (box.shape != (4,) or not np.isfinite(box).all()
                or not np.isfinite(float(det[1]))
                or not 0 <= int(det[2]) < 80):
            raise ValueError("decoded detection has invalid box/score/class")
    fp_degenerate = [i for i, d in enumerate(fp_dets)
                     if d[0][2] <= d[0][0] or d[0][3] <= d[0][1]]
    iq_degenerate = [i for i, d in enumerate(iq_dets)
                     if d[0][2] <= d[0][0] or d[0][3] <= d[0][1]]
    matches, lost_ids, added_ids = greedy_class_aware_matches(fp_dets, iq_dets)
    matched_scores = [row["score_abs_diff"] for row in matches]
    matched_box_diffs = [
        difference for row in matches
        for difference in row["box_xyxy_abs_differences"]]

    fp_counts = np.bincount([int(d[2]) for d in fp_dets], minlength=80)
    iq_counts = np.bincount([int(d[2]) for d in iq_dets], minlength=80)
    by_class = []
    for class_id in range(80):
        crossing = threshold_rows[class_id]
        by_class.append({
            "class_id": class_id,
            "fp32_detections_after_nms": int(fp_counts[class_id]),
            "int8_detections_after_nms": int(iq_counts[class_id]),
            "matched": sum(row["class_id"] == class_id for row in matches),
            "lost": sum(int(fp_dets[i][2]) == class_id for i in lost_ids),
            "added": sum(int(iq_dets[i][2]) == class_id for i in added_ids),
            "fp32_score_positions_at_or_above_0_25":
                crossing["fp32_at_or_above_0_25"],
            "int8_score_positions_at_or_above_0_25":
                crossing["int8_at_or_above_0_25"],
            "score_crossed_up": crossing["crossed_up_to_at_or_above_0_25"],
            "score_crossed_down": crossing["crossed_down_below_0_25"],
        })
    return {
        "raw_tensor": {
            "boxes_xywh": {
                "mae": float(box_delta.mean()),
                "max_abs": float(box_delta.max()),
                "elements": int(box_delta.size),
            },
            "class_scores": {
                "mae": float(score_delta.mean()),
                "max_abs": float(score_delta.max()),
                "elements": int(score_delta.size),
            },
            "score_max_per_anchor": {
                "mae": float(np.abs(iq_max - fp_max).mean()),
                "max_abs": float(np.abs(iq_max - fp_max).max()),
            },
            "class_argmax": {
                "changed_anchor_count": int(changed.sum()),
                "anchor_count": int(changed.size),
                "changed_by_fp32_class": np.bincount(
                    fp_argmax[changed], minlength=80).astype(int).tolist(),
                "changed_by_int8_class": np.bincount(
                    iq_argmax[changed], minlength=80).astype(int).tolist(),
                "transition_histogram_fp32_class_rows_int8_class_columns":
                    transitions.astype(int).tolist(),
            },
            "confidence_threshold_crossings_by_class": threshold_rows,
        },
        "postprocess": {
            "confidence_threshold": CONFIDENCE,
            "nms_iou_threshold": NMS_IOU,
            "box_iou_match_threshold": MATCH_IOU,
            "nms_source": "host_fp32_export_screen.decode; np.argsort(scores)[::-1] tie behavior preserved",
            "fp32_detection_count": len(fp_dets),
            "int8_detection_count": len(iq_dets),
            "fp32_degenerate_positive_score_box_indices": fp_degenerate,
            "int8_degenerate_positive_score_box_indices": iq_degenerate,
            "matched_count": len(matches),
            "lost_count": len(lost_ids),
            "added_count": len(added_ids),
            "matched_score_abs_diff_mae": (
                float(np.mean(matched_scores)) if matched_scores else None),
            "matched_score_abs_diff_max": (
                float(np.max(matched_scores)) if matched_scores else None),
            "matched_box_xyxy_abs_diff_mae": (
                float(np.mean(matched_box_diffs)) if matched_box_diffs else None),
            "matched_box_xyxy_abs_diff_max": (
                float(np.max(matched_box_diffs)) if matched_box_diffs else None),
            "matched": matches,
            "lost_fp32": [_detection_record(fp_dets[i], i) for i in lost_ids],
            "added_int8": [_detection_record(iq_dets[i], i) for i in added_ids],
            "per_class": by_class,
        },
    }


def _load_capture_stage(pair_root, stage, expected_sha, manifest_sha, expected_count=45):
    stage_root = pair_root / stage
    meta_path = stage_root / "capture.json"
    if meta_path.is_symlink() or not meta_path.is_file():
        raise ValueError(f"missing capture metadata for {stage}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("model_sha256") != expected_sha or meta.get("manifest_sha256") != manifest_sha:
        raise ValueError(f"{stage} capture identity mismatch")
    rows = meta.get("images")
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError(f"{stage} capture must contain exactly {expected_count} ordered outputs")
    return stage_root, meta


def _validate_paired_tensor_hashes(fp32_row, int8_row, index):
    """Fail closed unless both runs have the same valid feed-tensor identity."""
    values = []
    for label, row in (("FP32", fp32_row), ("INT8", int8_row)):
        value = row.get("tensor_sha256")
        if value is None:
            raise ValueError(
                f"comparability failure: missing {label} tensor_sha256 at image index {index}")
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
            raise ValueError(
                f"comparability failure: malformed {label} tensor_sha256 at image index {index}")
        values.append(value.lower())
    if values[0] != values[1]:
        raise ValueError(
            f"comparability failure: FP32/INT8 tensor_sha256 mismatch at image index {index}")


def pooled_research_gate(fp32_count, added_count, matched):
    """Return predeclared pooled holdout diagnostics; never imply GT accuracy."""
    if fp32_count == 0 or not matched:
        return {"status": "UNDEFINED",
                "reason": "zero FP32 denominator or no matched detections"}
    matched_ratio = len(matched) / fp32_count
    added_ratio = added_count / fp32_count
    ious = np.asarray([row["iou"] for row in matched], dtype=np.float64)
    score_errors = np.asarray(
        [row["score_abs_diff"] for row in matched], dtype=np.float64)
    if (not np.isfinite(ious).all() or not np.isfinite(score_errors).all()
            or np.any(ious < 0) or np.any(ious > 1) or np.any(score_errors < 0)):
        raise ValueError("pooled matched diagnostics must be finite and valid")
    median_iou = float(np.median(ious))
    p95_score = float(np.percentile(score_errors, 95, method="linear"))
    checks = {
        "matched_over_fp32_gte_0_95": matched_ratio >= 0.95,
        "added_over_fp32_lte_0_05": added_ratio <= 0.05,
        "median_iou_gte_0_90": median_iou >= 0.90,
        "linear_p95_score_abs_error_lte_0_05": p95_score <= 0.05,
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "pooled": {"fp32": fp32_count, "matched": len(matched),
                   "added": added_count, "matched_over_fp32": matched_ratio,
                   "added_over_fp32": added_ratio, "median_iou": median_iou,
                   "p95_score_abs_error_linear": p95_score},
        "thresholds": {"matched_over_fp32_min": 0.95,
                       "added_over_fp32_max": 0.05,
                       "median_iou_min": 0.90,
                       "p95_score_abs_error_max": 0.05},
        "checks": checks,
        "uncertainty": "dependent observations; no confidence intervals",
    }


def analyze_pair(pair_root, analysis_output):
    pair_root, analysis_output = Path(pair_root), Path(analysis_output)
    pair_meta_path = pair_root / "paired-capture.json"
    if pair_meta_path.is_symlink() or not pair_meta_path.is_file():
        raise ValueError("paired capture metadata is missing")
    pair_meta = json.loads(pair_meta_path.read_text(encoding="utf-8"))
    if pair_meta.get("status") != "CAPTURE_COMPLETE":
        raise ValueError("paired capture did not complete")
    if pair_meta.get("fp32_model_sha256") != BASELINE_SHA256:
        raise ValueError("FP32 baseline SHA mismatch")
    profile = pair_meta.get("profile", "legacy_paired45")
    if profile == "selective_holdout64":
        candidate_sha, manifest_sha, count = (
            SELECTIVE_INT8_SHA256, SELECTIVE_MANIFEST_SHA256, 64)
    elif profile == "legacy_paired45":
        candidate_sha, manifest_sha, count = INT8_SHA256, MANIFEST_SHA256, 45
    else:
        raise ValueError("unapproved paired capture profile")
    if pair_meta.get("candidate_model_sha256") != candidate_sha:
        raise ValueError("INT8 candidate SHA mismatch")
    if pair_meta.get("manifest_sha256") != manifest_sha:
        raise ValueError("evaluation manifest SHA mismatch")
    class_mapping = pair_meta.get("class_mapping")
    if (not isinstance(class_mapping, dict)
            or set(class_mapping) != {str(i) for i in range(80)}):
        raise ValueError("paired capture class mapping is not complete 80-class identity")
    if analysis_output.exists() or analysis_output.is_symlink():
        raise FileExistsError("offline analysis output must be new")

    fp_root, fp_meta = _load_capture_stage(
        pair_root, "fp32", BASELINE_SHA256, manifest_sha, count)
    iq_root, iq_meta = _load_capture_stage(
        pair_root, "int8", candidate_sha, manifest_sha, count)
    expected_stage_profile = profile
    if (fp_meta.get("profile", "legacy_paired45") != expected_stage_profile
            or iq_meta.get("profile", "legacy_paired45") != expected_stage_profile):
        raise ValueError("capture-stage profile mismatch")
    if (not fp_meta["external_reference_checks_enabled"]
            or len(fp_meta["reference_checks"]) != 3
            or not all(row["comparison"]["pass"] for row in fp_meta["reference_checks"])):
        raise ValueError("FP32 three-image archived control checks did not pass")
    if iq_meta["external_reference_checks_enabled"] or iq_meta["reference_checks"]:
        raise ValueError("INT8 outputs must not be compared to FP32 external controls")
    if profile == "selective_holdout64":
        fp_calls = fp_meta.get("call_counts", {})
        iq_calls = iq_meta.get("call_counts", {})
        if (fp_calls.get("warmup_completed") != 5
                or fp_calls.get("reference_completed") != 3
                or fp_calls.get("evaluation_completed") != 64
                or iq_calls.get("warmup_completed") != 5
                or iq_calls.get("reference_completed") != 0
                or iq_calls.get("evaluation_completed") != 64):
            raise ValueError("selective capture stage call counts mismatch")
    expected_order = [
        {"index": i, "filename": a["filename"], "sha256": a["image_sha256"],
         **({"source_id": a["source_id"], "origin": a["origin"]}
            if profile == "selective_holdout64" else {})}
        for i, a in enumerate(fp_meta["images"])]
    if pair_meta["ordered_images"] != expected_order:
        raise ValueError("paired metadata does not match captured FP32 order")
    if [r["image_sha256"] for r in fp_meta["images"]] != [
            r["image_sha256"] for r in iq_meta["images"]]:
        raise ValueError("FP32/INT8 evaluation order or identities differ")
    decode_fn = load_decode()

    per_image = []
    aggregate_box_abs_sum = aggregate_score_abs_sum = 0.0
    aggregate_box_count = aggregate_score_count = 0
    box_max = score_max = 0.0
    aggregate_transitions = np.zeros((80, 80), dtype=np.int64)
    aggregate_up = np.zeros(80, dtype=np.int64)
    aggregate_down = np.zeros(80, dtype=np.int64)
    aggregate_fp_counts = np.zeros(80, dtype=np.int64)
    aggregate_iq_counts = np.zeros(80, dtype=np.int64)
    aggregate_matched = np.zeros(80, dtype=np.int64)
    aggregate_lost = np.zeros(80, dtype=np.int64)
    aggregate_added = np.zeros(80, dtype=np.int64)
    pooled_fp32 = pooled_added = 0
    pooled_matched, pooled_ious, pooled_score_errors = [], [], []

    for index, (fp_row, iq_row) in enumerate(zip(fp_meta["images"], iq_meta["images"])):
        if fp_row["index"] != index or iq_row["index"] != index:
            raise ValueError("capture records are not in exact manifest index order")
        _validate_paired_tensor_hashes(fp_row, iq_row, index)
        geometry = fp_row.get("letterbox")
        if geometry != iq_row.get("letterbox"):
            raise ValueError(f"letterbox geometry mismatch at index {index}")
        raw_paths = []
        for stage_root, row in ((fp_root, fp_row), (iq_root, iq_row)):
            expected_raw_name = f"raw-{index:02d}.npy"
            if row.get("raw_file") != expected_raw_name:
                raise ValueError(f"unexpected raw output path at index {index}")
            raw_path = stage_root / expected_raw_name
            if (raw_path.is_symlink() or not raw_path.is_file()
                    or sha256(raw_path) != row["raw_sha256"]):
                raise ValueError(f"raw output hash mismatch: {raw_path}")
            raw_paths.append(raw_path)
        with raw_paths[0].open("rb") as stream:
            fp_raw = np.load(stream, allow_pickle=False)
        with raw_paths[1].open("rb") as stream:
            iq_raw = np.load(stream, allow_pickle=False)
        result = analyze_image(fp_raw, iq_raw, geometry, decode_fn)
        result["index"] = index
        result["filename"] = fp_row["filename"]
        result["image_sha256"] = fp_row["image_sha256"]
        if profile == "selective_holdout64":
            result["source_id"] = fp_row["source_id"]
            result["origin"] = fp_row["origin"]
        result["fp32_raw_sha256"] = fp_row["raw_sha256"]
        result["int8_raw_sha256"] = iq_row["raw_sha256"]
        per_image.append(result)
        post = result["postprocess"]
        pooled_fp32 += post["fp32_detection_count"]
        pooled_added += post["added_count"]
        pooled_matched.extend(post["matched"])
        pooled_ious.extend(item["iou"] for item in post["matched"])
        pooled_score_errors.extend(item["score_abs_diff"] for item in post["matched"])

        box = result["raw_tensor"]["boxes_xywh"]
        score = result["raw_tensor"]["class_scores"]
        aggregate_box_abs_sum += box["mae"] * box["elements"]
        aggregate_score_abs_sum += score["mae"] * score["elements"]
        aggregate_box_count += box["elements"]
        aggregate_score_count += score["elements"]
        box_max = max(box_max, box["max_abs"])
        score_max = max(score_max, score["max_abs"])
        transition = np.asarray(
            result["raw_tensor"]["class_argmax"]
            ["transition_histogram_fp32_class_rows_int8_class_columns"],
            dtype=np.int64)
        aggregate_transitions += transition
        for row in result["raw_tensor"]["confidence_threshold_crossings_by_class"]:
            class_id = row["class_id"]
            aggregate_up[class_id] += row["crossed_up_to_at_or_above_0_25"]
            aggregate_down[class_id] += row["crossed_down_below_0_25"]
        for row in result["postprocess"]["per_class"]:
            class_id = row["class_id"]
            aggregate_fp_counts[class_id] += row["fp32_detections_after_nms"]
            aggregate_iq_counts[class_id] += row["int8_detections_after_nms"]
            aggregate_matched[class_id] += row["matched"]
            aggregate_lost[class_id] += row["lost"]
            aggregate_added[class_id] += row["added"]

    class_summary = [{
        "class_id": i,
        "fp32_post_nms": int(aggregate_fp_counts[i]),
        "int8_post_nms": int(aggregate_iq_counts[i]),
        "matched": int(aggregate_matched[i]),
        "lost": int(aggregate_lost[i]),
        "added": int(aggregate_added[i]),
        "score_crossed_up_at_0_25": int(aggregate_up[i]),
        "score_crossed_down_below_0_25": int(aggregate_down[i]),
    } for i in range(80)]
    transition_list = aggregate_transitions.astype(int).tolist()
    worst_box = sorted(
        range(count),
        key=lambda i: (-per_image[i]["raw_tensor"]["boxes_xywh"]["max_abs"], i))[:10]
    worst_score = sorted(
        range(count),
        key=lambda i: (-per_image[i]["raw_tensor"]["class_scores"]["max_abs"], i))[:10]
    worst_changes = sorted(
        range(count),
        key=lambda i: (-per_image[i]["postprocess"]["lost_count"]
                       - per_image[i]["postprocess"]["added_count"], i))[:10]
    quality_gate = None
    if profile == "selective_holdout64":
        if (pair_meta.get("reference_control_source_capture_sha256")
                != "a843a0fa228f9883cd0af968ec3eb75b5ab5eaf53971430a230d25da9731cf41"):
            raise ValueError("selective capture is not tied to archived independent controls")
        if (fp_meta.get("reference_control_source_capture_sha256")
                != pair_meta["reference_control_source_capture_sha256"]):
            raise ValueError("FP32 control provenance differs between stage and pair metadata")
        if pair_meta.get("total_inference_calls") != 141:
            raise ValueError("selective capture call budget mismatch")
        quality_gate = pooled_research_gate(
            pooled_fp32, pooled_added, pooled_matched)
    analysis_output.mkdir(mode=0o700)
    report = {
        "status": "EXPLORATORY_ANALYSIS_COMPLETE",
        "fp32_reference_gate": {
            "checks": 3,
            "all_passed": all(x["comparison"]["pass"] for x in fp_meta["reference_checks"]),
            "tolerances": {
                "boxes_xywh": "atol=0.01 + rtol=0.0001*abs(reference)",
                "class_scores": "atol=0.0001, rtol=0",
            },
        },
        "int8_fp32_numeric_gate": quality_gate,
        "int8_external_reference_comparison": "NOT_APPLIED_BY_DESIGN",
        "configuration": {
            "confidence_threshold": CONFIDENCE, "nms_iou_threshold": NMS_IOU,
            "class_count": 80, "evaluation_count": count,
            "profile": profile, "manifest_sha256": manifest_sha,
            "matched_box_iou_threshold": MATCH_IOU,
            "decoder": "frozen host_fp32_export_screen.decode",
            "nms_tie_order": "np.argsort(scores)[::-1] preserved from frozen decoder",
            "greedy_match_order": "(-IoU, -FP32 score, -INT8 score, FP32 index, INT8 index)",
            "class_agnostic_matching": False,
        },
        "aggregate_raw_tensor_differences": {
            "boxes_xywh": {
                "mae": aggregate_box_abs_sum / aggregate_box_count,
                "max_abs": box_max,
                "element_count": aggregate_box_count,
                "units": "raw model box coordinates",
            },
            "class_scores": {
                "mae": aggregate_score_abs_sum / aggregate_score_count,
                "max_abs": score_max,
                "element_count": aggregate_score_count,
                "units": "class confidence scores",
            },
            "class_argmax_changes": {
                "count": int(aggregate_transitions.sum() -
                             np.trace(aggregate_transitions)),
                "anchor_count": count * 8400,
                "transition_histogram_fp32_class_rows_int8_class_columns": transition_list,
            },
            "confidence_threshold_crossings_by_class": [{
                "class_id": i,
                "crossed_up_to_at_or_above_0_25": int(aggregate_up[i]),
                "crossed_down_below_0_25": int(aggregate_down[i]),
            } for i in range(80)],
        },
        "postprocess_aggregate_by_class": class_summary,
        "per_image": per_image,
        "worst_examples_no_threshold_selection": {
            "top10_box_max_abs_image_indices": worst_box,
            "top10_score_max_abs_image_indices": worst_score,
            "top10_decoded_lost_plus_added_image_indices": worst_changes,
        },
        "quality_claims": {
            "ground_truth_or_map_used": False,
            "accuracy_pass": False,
            "int8_accuracy_gate": False,
            "timing_or_fps_measured": False,
            "threshold_or_model_tuned": False,
        },
    }
    with (analysis_output / "analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = analyze_pair(args.pair_root, args.output)
    print(json.dumps({
        "status": report["status"],
        "analysis": str(Path(args.output) / "analysis.json"),
        "evaluation_images": len(report["per_image"]),
        "timing_measured": False,
        "int8_accuracy_gate": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
