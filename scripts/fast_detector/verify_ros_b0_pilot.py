#!/usr/bin/env python3
"""Verify ROS B0 pilot windows and derive throughput, age and known drops."""
import argparse
import json
import math
from pathlib import Path
import statistics


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_frame_identity(received, processed, expected_frame_id):
    if not received or not processed:
        raise ValueError("no frame identity evidence")
    if any(row.get("frame_id") != expected_frame_id for row in received):
        raise ValueError("missing or unexpected subscriber frame_id")
    index = {row["id"]: row for row in received}
    for row in processed:
        source = index.get(row["id"])
        if (source is None or row.get("frame_id") != source["frame_id"]
                or row["stamp_ns"] != source["stamp_ns"]):
            raise ValueError(f"source header mismatch for record {row['id']}")
    return {"received_headers": len(received), "matching_processed_headers": len(processed),
            "frame_id": expected_frame_id}


def verify(root, fps, threads, expected_frame_id=None, *, backend="ort", seconds=20):
    tag = f"{fps}fps-t{threads}"
    guard = root / f"{tag}-guard"
    run = root / f"{tag}-result"
    status = json.loads((guard/"status.json").read_text())
    win = json.loads((run/"window.json").read_text())
    if status["status"] != "completed_unreviewed" or status["cleanup_errors"] or status["returncode"]:
        raise ValueError(f"{tag}: watchdog did not complete cleanly")
    if win["requested_fps"] != fps or win[f"{backend}_options"]["num_threads"] != threads:
        raise ValueError(f"{tag}: configuration mismatch")
    start, end = win["start_ns"], win["end_ns"]
    if (end-start)/1e9 != seconds:
        raise ValueError(f"{tag}: unexpected timing window")
    recv = rows(run/"received.jsonl")
    proc = rows(run/"processed.jsonl")
    diags = rows(run/"camera-diagnostics.jsonl")
    incoming = {x["id"]: x for x in recv if start <= x["receipt_mono_ns"] < end}
    complete = [p for p in proc if start <= p["end_ns"] < end]
    replaced = {x["replaced_id"] for x in recv if start <= x["receipt_mono_ns"] < end}
    dropped = len(replaced & incoming.keys())
    if len(recv) != len({x["id"] for x in recv}) or len(proc) != len({x["id"] for x in proc}):
        raise ValueError(f"{tag}: repeated frame")
    identity = None if expected_frame_id is None else verify_frame_identity(recv, proc, expected_frame_id)
    index = {x["id"]: x for x in recv}
    for p in proc:
        r = index[p["id"]]
        if (p["stamp_ns"] != r["stamp_ns"] or p["receipt_ns"] != r["receipt_mono_ns"]
                or not p["receipt_ns"] <= p["start_ns"] <= p["end_ns"] or p["frame_age_ms"] < 0
                or not p["frame_id"]):
            raise ValueError(f"{tag}: frame identity or timing mismatch")
        for box in p["detections"]:
            x1,y1,x2,y2 = box["xyxy"]
            if not (0 <= x1 < x2 <= p["width"] and 0 <= y1 < y2 <= p["height"]
                    and all(math.isclose(a,b) for a,b in zip(box["center_xy"],
                                                            ((x1+x2)/2,(y1+y2)/2)))):
                raise ValueError(f"{tag}: coordinates outside camera frame")
    if not incoming or not complete or not diags or any(
        float(d["values"]["requested_fps"]) != fps or int(d["values"]["capture_errors"]) != 0
        or int(d["values"]["reconnect_attempts"]) != 0 for d in diags
    ):
        raise ValueError(f"{tag}: missing or invalid camera diagnostics")
    tele = rows(guard/"telemetry.jsonl")
    throttle = sorted({row["throttle_sensor"]["parsed"]["decision"] for row in tele})
    if (not tele or not tele[0]["preflight"] or tele[0]["temperature_c"] >= 75
            or any(t >= 85 for t in (row["temperature_c"] for row in tele))
            or set(throttle) - {"ALLOW_NO_REPORTED_BITS", "ALLOW_WITH_HISTORY"}):
        raise ValueError(f"{tag}: invalid watchdog data")
    stats = {"arrivals": len(incoming), "processed": len(complete),
             "subscriber_fps": len(incoming)/seconds, "processed_fps": len(complete)/seconds,
             "latest_slot_drops_in_window": dropped,
             "camera_capture_drops_cumulative": int(diags[-1]["values"]["dropped_frames"]),
             "detector_cpu_percent_one_core": win["detector_cpu_percent_one_core"],
             "detector_peak_rss_kib": win["peak_rss_kib"], "throttle_decisions": throttle,
             "watchdog_samples": len(tele), "peak_temp_c": max(row["temperature_c"] for row in tele)}
    diagnostics_in_window = [row for row in diags if start <= row["mono_ns"] < end]
    if len(diagnostics_in_window) >= 2:
        first, last = diagnostics_in_window[0], diagnostics_in_window[-1]
        span = (last["mono_ns"] - first["mono_ns"])/1e9
        published = int(last["values"]["published_frames"]) - int(first["values"]["published_frames"])
        received_in_span = sum(first["mono_ns"] <= row["receipt_mono_ns"] < last["mono_ns"]
                               for row in incoming.values())
        stats.update(camera_publish_fps_from_diagnostics=published/span,
                     camera_diagnostics_span_s=span, published_minus_received_estimate=published-received_in_span)
    if identity is not None:
        stats["source_header_identity"] = identity
    series = {key: [p[key] for p in complete] for key in ("inference_ms", "pipeline_ms", "frame_age_ms")}
    series["receipt_to_done_ms"] = [(p["end_ns"]-p["receipt_ns"])/1e6 for p in complete]
    for key, values in series.items():
        vals = sorted(values)
        i = .95*(len(vals)-1)
        stats[key] = {"p50": statistics.median(vals),
                      "p95": vals[math.floor(i)]+(i%1)*(vals[math.ceil(i)]-vals[math.floor(i)])}
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cell", choices=("15:2", "30:4", "30:2", "30:3", "15:4"))
    parser.add_argument("--expected-frame-id")
    parser.add_argument("--backend", choices=("ort", "ncnn"), default="ort")
    parser.add_argument("--seconds", type=int, choices=(20, 300), default=20)
    args = parser.parse_args()
    if args.expected_frame_id == "":
        parser.error("--expected-frame-id must be nonempty")
    cells = ((15, 2), (30, 4), (30, 2), (15, 4))
    if args.cell:
        fps, threads = map(int, args.cell.split(":"))
        cells = ((fps, threads),)
    print(json.dumps({f"{fps}fps-t{t}": verify(args.root, fps, t, args.expected_frame_id,
                                             backend=args.backend, seconds=args.seconds)
                      for fps, t in cells}, indent=2))
