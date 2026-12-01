#!/usr/bin/env python3
"""Recompute the counterbalanced CM5 ORT thread comparison from saved evidence."""
import argparse
import json
from pathlib import Path

from verify_cm5_ncnn_pilot import check, load


ORDER = ("r1:t2:A0", "r1:t4:B0", "r1:t4:A0", "r1:t2:B0",
         "r2:t2:B0", "r2:t4:A0", "r2:t4:B0", "r2:t2:A0")


def verify(root, manifest):
    observed_order = tuple((root / "block-order.txt").read_text().splitlines())
    if observed_order != ORDER:
        raise ValueError("unexpected planned order")
    trials = {}
    runtime = None
    for r in ("r1", "r2"):
        for n in (2, 4):
            folder = root / r / f"t{n}"
            verified = check(folder, threads=n, backend="ort", manifest_path=manifest)
            for v, evidence in verified.items():
                summary = load(folder / f"{v}-result/summary.json")
                guard = load(folder / f"{v}-guard/status.json")
                if guard["events"][-1]["kind"] != "PAIR" or any(
                    flag != "ALLOW_NO_REPORTED_BITS" for flag in evidence["throttle_decisions"]
                ):
                    raise ValueError(f"{r}/{n}/{v}: unexpected sensor evidence; inspect manually")
                config = tuple(summary[k] for k in ("platform", "runtime_version", "numpy", "pillow", "warmup"))
                if runtime is not None and config != runtime:
                    raise ValueError("runtime protocol changed")
                runtime = config
                trials[f"{r}:t{n}:{v}"] = {**evidence,
                    "cpu_pct_one_core": summary["cpu_percent_of_one_core_including_logging"],
                    "wall_fps": summary["wall_fps_including_logging"],
                    "guard_finalized_s": guard["finalized_s"]}
    actual_order = tuple(sorted(trials, key=lambda key: trials[key]["guard_finalized_s"]))
    if actual_order != observed_order:
        raise ValueError("guard records do not match the predeclared order")
    pairs = {}
    for r in ("r1", "r2"):
        for v in ("A0", "B0"):
            two, four = (trials[f"{r}:t{n}:{v}"] for n in (2, 4))
            pairs[f"{r}:{v}"] = {
                "pipeline_fps_2": two["pipeline"]["fps_from_mean_ms"],
                "pipeline_fps_4": four["pipeline"]["fps_from_mean_ms"],
                "pipeline_fps_gain_pct": 100 * (four["pipeline"]["fps_from_mean_ms"] /
                                                two["pipeline"]["fps_from_mean_ms"] - 1),
                "pipeline_p95_2_ms": two["pipeline"]["p95_ms"],
                "pipeline_p95_4_ms": four["pipeline"]["p95_ms"],
                "cpu_pct_2": two["cpu_pct_one_core"], "cpu_pct_4": four["cpu_pct_one_core"],
            }
    return {"blocks": trials, "pairs": pairs, "frames_total": sum(x["samples"] for x in trials.values()),
            "telemetry_samples_total": sum(x["guard_samples"] for x in trials.values()),
            "max_temperature_c": max(x["temperature_max_c"] for x in trials.values())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--manifest", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(verify(args.root, args.manifest), indent=2))
