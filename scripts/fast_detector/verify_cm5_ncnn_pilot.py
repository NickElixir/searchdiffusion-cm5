#!/usr/bin/env python3
"""Verify the paired CM5 results, hashes, sample order and watchdog evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def load(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(root, *, threads=2, size=320, backend="ncnn", manifest_path=None, compare_b2=False,
          variants=None, samples=100, input_mode="jpeg", int8=False):
    manifest_path = manifest_path or root / "data/manifest.json"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest = load(manifest_path)["images"]
    expected_order = [(row["order"], row["id"], row["sha256"]) for row in manifest[:samples]]
    verified = {}
    variants = variants or (("B0", "B2") if compare_b2 else ("A0", "B0"))
    for variant in variants:
        channels = {"A0": 84, "B0": 369, "B2": 63}[variant]
        run = root / f"{variant}-result"
        guard = root / f"{variant}-guard"
        final = load(guard / "status.json")
        smoke = load(run / "smoke.json")
        summary = load(run / "summary.json")
        raw = run / "timings.jsonl"
        timings = jsonl(raw)
        telemetry = jsonl(guard / "telemetry.jsonl")
        if (final["status"] != "completed_unreviewed" or final["cleanup_errors"]
                or final["returncode"] or not telemetry or not telemetry[0]["preflight"]):
            raise ValueError(f"{variant}: guard did not complete cleanly")
        temperatures = [x["temperature_c"] for x in telemetry]
        if not temperatures[0] < 75 or max(temperatures) >= 85:
            raise ValueError(f"{variant}: temperature crossed stop threshold")
        throttle = [x["throttle_sensor"]["parsed"] for x in telemetry]
        if any(x["decision"] not in ("ALLOW_NO_REPORTED_BITS", "ALLOW_WITH_HISTORY") for x in throttle):
            raise ValueError(f"{variant}: invalid throttle evidence")
        anchors = sum((size // stride)**2 for stride in (8, 16, 32))
        opts = smoke["options"]
        valid = (opts.get("providers") == ["CPUExecutionProvider"]
                 and opts.get("execution_mode") == "ORT_SEQUENTIAL" and opts.get("inter_op_threads") == 1
                 if backend == "ort" else all(opts.get(k) is False for k in ("use_vulkan_compute",
                     "use_fp16_storage", "use_fp16_packed", "use_fp16_arithmetic"))
                     and opts.get("use_int8_inference") is int8)
        command = final["command"]
        expected_flags = {"--variant": variant, "--threads": str(threads), "--size": str(size),
                          "--backend": backend, "--samples": str(samples), "--input-mode": input_mode}
        defaults = {"--backend": "ncnn", "--size": "320", "--samples": "100", "--input-mode": "jpeg"}
        valid_command = ("--int8" in command) == int8 and all(
            (command[command.index(flag) + 1] if flag in command else defaults.get(flag)) == expected
            for flag, expected in expected_flags.items())
        if (summary["manifest_sha256"] != manifest_sha or summary.get("size", 320) != size
                or summary.get("backend", "ncnn") != backend or smoke.get("backend", "ncnn") != backend
                or summary.get("input_mode", "jpeg") != input_mode
                or smoke["shape"] != [channels, anchors] or opts["num_threads"] != threads
                or not valid or not valid_command):
            raise ValueError(f"{variant}: unexpected runtime contract")
        if variant == "B2":
            probes = smoke["real_frame_probes"]
            if [(p["id"], p["sha256"]) for p in probes] != [(r["id"], r["sha256"]) for r in manifest[::40]]:
                raise ValueError("B2: real-frame parity evidence is missing or out of order")
        if (len(timings) != summary["samples"] or len(timings) != samples
                or hashlib.sha256(raw.read_bytes()).hexdigest() != summary["timings_sha256"]
                or [(r["order"], r["id"], r["image_sha256"]) for r in timings] != expected_order):
            raise ValueError(f"{variant}: timing identity mismatch")
        for r in timings:
            stages = [r[f"{key}_ms"] for key in ("decode", "preprocess", "inference", "postprocess")]
            if not all(math.isfinite(x) and x >= 0 for x in stages) or not math.isclose(
                    sum(stages), r["pipeline_ms"], abs_tol=1e-8):
                raise ValueError(f"{variant}: invalid timing decomposition")
        for key in summary["stages"]:
            series = sorted(r[f"{key}_ms"] for r in timings)
            p95_index = .95 * (len(series) - 1)
            lo, hi = math.floor(p95_index), math.ceil(p95_index)
            p95 = series[lo] + (p95_index - lo) * (series[hi] - series[lo])
            reported = summary["stages"][key]
            mean = statistics.mean(series)
            for name, result in (("mean_ms", mean), ("p95_ms", p95),
                                 ("p50_ms", statistics.median(series)),
                                 ("fps_from_mean_ms", 1000 / mean if mean else None)):
                if result is None and reported[name] in (None, math.inf):
                    continue
                if not math.isclose(result, reported[name], rel_tol=1e-10):
                    raise ValueError(f"{variant}: inconsistent {key}/{name}")
        verified[variant] = {
            "samples": len(timings), "guard_samples": len(telemetry),
            "threads": threads,
            "size": size,
            "backend": backend, "runtime_version": summary.get("runtime_version", summary.get("ncnn")),
            "timings_sha256": summary["timings_sha256"],
            "temperature_preflight_c": temperatures[0], "temperature_max_c": max(temperatures),
            "throttle_decisions": sorted({x["decision"] for x in throttle}),
            "throttle_history_masks": sorted({x["history_mask"] for x in throttle}),
            "inference": summary["stages"]["inference"], "pipeline": summary["stages"]["pipeline"],
        }
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--size", type=int, choices=(256, 288, 320, 416, 640), default=320)
    parser.add_argument("--backend", choices=("ncnn", "ort"), default="ncnn")
    parser.add_argument("--compare-b2", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=("A0", "B0", "B2"))
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--input-mode", choices=("jpeg", "bgr"), default="jpeg")
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.root, threads=args.threads, size=args.size, backend=args.backend,
                           manifest_path=args.manifest, compare_b2=args.compare_b2, variants=args.variants,
                           samples=args.samples, input_mode=args.input_mode, int8=args.int8), indent=2))
