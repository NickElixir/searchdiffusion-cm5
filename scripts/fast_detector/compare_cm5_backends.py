#!/usr/bin/env python3
"""Recheck both retrieved CM5 320 FP32 pairs and compare matching timing stages."""
import argparse
import json
from pathlib import Path

from verify_cm5_ncnn_pilot import check, load


def compare(ncnn, ort):
    baseline = check(ncnn)
    candidate = check(ort, backend="ort", manifest_path=ncnn / "data/manifest.json")
    values = {}
    for variant, old in baseline.items():
        new = candidate[variant]
        a = load(ncnn / f"{variant}-result/summary.json")
        b = load(ort / f"{variant}-result/summary.json")
        if any(a[k] != b[k] for k in ("platform", "numpy", "pillow", "warmup", "variant")):
            raise ValueError(f"{variant}: runtime environments differ outside the backend")
        values[variant] = {stage: {
            "ncnn_fps": old[stage]["fps_from_mean_ms"],
            "ort_fps": new[stage]["fps_from_mean_ms"],
            "ort_fps_change_percent": 100 * (new[stage]["fps_from_mean_ms"] /
                                            old[stage]["fps_from_mean_ms"] - 1),
            "ncnn_p95_ms": old[stage]["p95_ms"], "ort_p95_ms": new[stage]["p95_ms"],
        } for stage in ("inference", "pipeline")}
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncnn", type=Path, required=True)
    parser.add_argument("--ort", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.ncnn, args.ort), indent=2))
