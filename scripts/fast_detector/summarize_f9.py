#!/usr/bin/env python3
"""Reconcile per-window F9 throughput, frame identities and resource records."""
import argparse
import json
import math
from pathlib import Path
import statistics

from verify_ros_b0_pilot import rows, verify_frame_identity


def latency(values):
    values = sorted(values)
    if not values:
        return None
    index = .95 * (len(values)-1)
    lo, hi = math.floor(index), math.ceil(index)
    return {"p50": statistics.median(values), "p95": values[lo] + (index-lo)*(values[hi]-values[lo])}


def processes(path, ticks):
    if not path.exists():
        return None
    samples = rows(path)
    first, last = samples[0], samples[-1]
    assert first["stage"] == "start" and last["stage"] == "end"

    def key(row):
        return row["pid"], row["start_ticks"]

    index = {key(row): row for row in last["processes"]}
    result = []
    for row in first["processes"]:
        identity = key(row)
        end = index.get(identity)
        elapsed = (last["mono_ns"] - first["mono_ns"]) / 1e9
        peaks = [p["peak_rss_kib"] for sample in samples for p in sample["processes"] if key(p) == identity]
        result.append({"role": row["role"], "name": row["name"], "pid": row["pid"],
                       "peak_rss_kib": max(peaks),
                       "cpu_pct_one_core": None if end is None else
                       100 * (end["cpu_ticks"] - row["cpu_ticks"]) / ticks / elapsed})
    return result


def summarize(run, guard):
    config = json.loads((run/"window.json").read_text())
    status = json.loads((guard/"status.json").read_text())
    assert status["status"] == "completed_unreviewed" and not status["cleanup_errors"] and status["returncode"] == 0
    start, end = config["start_ns"], config["end_ns"]
    seconds = (end-start)/1e9
    mode = config.get("mode", "live")
    all_processed = rows(run/"processed.jsonl")
    all_received = rows(run/"received.jsonl")
    assert len({row["id"] for row in all_received}) == len(all_received)
    by_id = {r["id"]: r for r in all_received}
    received = {i: r for i, r in by_id.items() if start <= r["receipt_mono_ns"] < end}
    complete = [p for p in all_processed if start <= p["end_ns"] < end]
    replacements = {r["replaced_id"] for r in received.values() if r["replaced_id"] is not None}
    processed_ids = {row["id"] for row in complete}
    assert len(processed_ids) == len(complete)
    cohort_done = processed_ids & received.keys()
    cohort_replaced = replacements & received.keys()
    cohort_late = {p["id"] for p in all_processed if p["end_ns"] >= end} & received.keys()
    assert not cohort_done & cohort_replaced
    source_identity = None
    if mode != "standalone":
        source_identity = verify_frame_identity(all_received, all_processed, "camera_optical_frame")
    for frame in all_processed:
        assert frame["receipt_ns"] <= frame["start_ns"] <= frame["end_ns"] and frame["frame_age_ms"] >= 0
        if mode != "standalone":
            assert frame["receipt_ns"] == by_id[frame["id"]]["receipt_mono_ns"]
        for box in frame["detections"]:
            x1, y1, x2, y2 = box["xyxy"]
            x, y = box["center_xy"]
            assert 0 <= x1 < x2 <= frame["width"] and 0 <= y1 < y2 <= frame["height"]
            assert math.isclose(x, (x1+x2)/2) and math.isclose(y, (y1+y2)/2)
    publisher = None
    if mode == "replay":
        published = rows(run/"published.jsonl")
        window = [row for row in published if start <= row["publish_start_ns"] < end]
        pub_stamps = {row["stamp_ns"] for row in window}
        callback_stamps = {r["stamp_ns"] for r in all_received}
        assert len(pub_stamps) == len(window)
        assert callback_stamps <= {row["stamp_ns"] for row in published}
        publisher = {"published": len(window), "seconds": seconds, "input_fps": len(window)/seconds,
                     "publish_call_ms": latency((r["publish_end_ns"]-r["publish_start_ns"])/1e6 for r in window),
                     "published_cohort_without_observed_callback": len(pub_stamps-callback_stamps),
                     "missed_pacing_slots": sum(r["missed_pacing_slots"] for r in window)}
    if mode == "live":
        diagnostics = [r for r in rows(run/"camera-diagnostics.jsonl") if start <= r["mono_ns"] < end]
        assert len(diagnostics) >= 2
        first, last = diagnostics[0], diagnostics[-1]
        counters = first["values"], last["values"]
        assert all(float(row["values"]["requested_fps"]) == config["requested_fps"] for row in diagnostics)
        assert all(row["values"]["connected"] == "true" for row in diagnostics)
        span = (last["mono_ns"] - first["mono_ns"])/1e9
        matching = sum(first["mono_ns"] <= r["receipt_mono_ns"] < last["mono_ns"] for r in received.values())
        delta = int(counters[1]["published_frames"])-int(counters[0]["published_frames"])
        publisher = {"published": delta, "seconds": span, "input_fps": delta/span,
                     "count_basis": "camera diagnostic counter delta, bounded by diagnostic callback times",
                     "sub_received_in_diagnostics_span": matching, "published_minus_sub_received_estimate": delta-matching,
                     "capture_drop_counter_delta": int(counters[1]["dropped_frames"])-int(counters[0]["dropped_frames"]),
                     "capture_errors": int(counters[1]["capture_errors"]),
                     "reconnect_attempts": int(counters[1]["reconnect_attempts"]), "publish_call_ms": None}
        assert publisher["capture_errors"] == publisher["reconnect_attempts"] == 0
        if "stamp_ns" in first:
            wall_span = (last["stamp_ns"] - first["stamp_ns"])/1e9
            publisher["source_diagnostic_seconds"] = wall_span
            publisher["input_fps_source_diagnostic_clock"] = delta/wall_span
            publisher["diagnostic_callback_age_ms"] = latency(
                (r["receipt_wall_ns"]-r["stamp_ns"])/1e6 for r in diagnostics)
    if mode == "standalone":
        count = sum(start <= p["receipt_ns"] < end for p in all_processed)
        publisher = {"direct_inputs": count, "input_fps": count/seconds, "publish_call_ms": None}
    for p in complete:
        if "preprocess_ms" in p:
            assert math.isclose(sum(p[k] for k in ("preprocess_ms", "inference_ms", "postprocess_ms")),
                                p["pipeline_ms"], abs_tol=1e-8)
    timing = {k: latency(p[k] for p in complete if k in p)
              for k in ("preprocess_ms", "inference_ms", "postprocess_ms", "pipeline_ms", "frame_age_ms")}
    timing.update(receipt_to_done_ms=latency((p["end_ns"]-p["receipt_ns"])/1e6 for p in complete),
                  callback_body_ms=latency(x["callback_ms"] for x in received.values() if "callback_ms" in x),
                  visualization_ms=None, detection_publish_ms=None)
    tele = rows(guard/"telemetry.jsonl")
    throttle = sorted({row["throttle_sensor"]["parsed"]["decision"] for row in tele})
    assert tele[0]["preflight"] and tele[0]["temperature_c"] < 75
    assert max(row["temperature_c"] for row in tele) < 85
    assert set(throttle) <= {"ALLOW_NO_REPORTED_BITS", "ALLOW_WITH_HISTORY"}
    frequency = [row["cpu_frequency_sensor"]["parsed"] for row in tele
                 if isinstance(row["cpu_frequency_sensor"]["parsed"], int)]
    return {"mode": mode, "requested_fps": config["requested_fps"], "seconds": seconds,
            "publisher": publisher, "subscriber_callback_fps": len(received)/seconds if mode != "standalone" else None,
            "processed_fps": len(complete)/seconds, "processed_in_window": len(complete),
            "received_in_window": len(received) if mode != "standalone" else None,
            "received_cohort_processed": len(cohort_done) if mode != "standalone" else None,
            "received_cohort_replaced": len(cohort_replaced) if mode != "standalone" else None,
            "received_cohort_completed_after_window": len(cohort_late) if mode != "standalone" else None,
            "received_cohort_unresolved_at_window_end":
                len(received)-len(cohort_done)-len(cohort_replaced) if mode != "standalone" else None,
            "processed_from_before_window": len(processed_ids-received.keys()) if mode != "standalone" else None,
            "replacement_of_pre_window_frame": len(replacements-received.keys()) if mode != "standalone" else None,
            "detector_cpu_pct_one_core": config["detector_cpu_percent_one_core"],
            "detector_peak_rss_kib": config["peak_rss_kib"], "source_identity": source_identity,
            "detection_count": sum(len(frame["detections"]) for frame in complete),
            "processes": processes(run/"processes.jsonl", config.get("cpu_ticks_per_second")),
            "timing_ms": timing, "watchdog_samples": len(tele), "throttle_decisions": throttle,
            "temp_preflight_c": tele[0]["temperature_c"], "temp_peak_c": max(row["temperature_c"] for row in tele),
            "cpu0_frequency_khz_range": [min(frequency), max(frequency)] if frequency else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps({path.name.removesuffix("-result"): summarize(
        path, path.with_name(path.name.removesuffix("-result")+"-guard"))
        for path in sorted(args.root.glob("*-result"))}, indent=2, allow_nan=False))
