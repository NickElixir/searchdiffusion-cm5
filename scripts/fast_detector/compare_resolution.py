#!/usr/bin/env python3
"""Verify paired COCO captures and report per-model resolution deltas."""
import argparse
import json
from pathlib import Path

from capture_reference import sha


def verify(capture, metrics_file, variant, size, manifest_path):
    config = json.loads((capture / "config.json").read_text())
    metrics = json.loads(metrics_file.read_text())
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = sha(manifest_path)
    if (config["variant"] != variant or metrics["variant"] != variant or metrics["scope"] != "common21"
            or config["dataset_manifest_sha256"] != manifest_hash or metrics["manifest_sha256"] != manifest_hash
            or metrics["annotation_sha256"] != sha(manifest_path.parent / "annotations.json")
            or sha(capture / "predictions.jsonl") != metrics["predictions_sha256"]
            or len(metrics["per_class"]) != 21 or metrics["images"] != 240 or len(manifest["images"]) != 240
            or config["head_end2end"]):
        raise ValueError(f"{variant}/{size}: capture or metrics identity mismatch")
    kwargs = config["predict_kwargs"]
    if kwargs["imgsz"] != size or kwargs["device"] != "cpu" or kwargs.get("half", False) or kwargs.get("quantize", 32) != 32:
        raise ValueError(f"{variant}/{size}: resolution or precision mismatch")
    with (capture / "predictions.jsonl").open() as stream:
        for line, row in zip(stream, manifest["images"], strict=True):
            prediction = json.loads(line)
            if any(row[key] != prediction[key] for key in ("id", "sha256", "width", "height")):
                raise ValueError(f"{variant}/{size}: prediction/frame mismatch")
    return config, metrics


def compare(manifest, sources, intermediate=None):
    results = {}
    for variant, path320, path640, metrics640 in sources:
        c320, m320 = verify(path320, path320 / "common21-metrics/metrics.json", variant, 320, manifest)
        c640, m640 = verify(path640, metrics640, variant, 640, manifest)
        config_fields = ("checkpoint_sha256", "class_names", "python", "versions", "cv2",
                         "torch_intra_threads", "torch_interop_threads", "opencv_threads")
        nms_fields = ("rect", "device", "conf", "iou", "max_det", "agnostic_nms", "augment")
        if (any(c320[k] != c640[k] for k in config_fields)
                or any(c320["predict_kwargs"][k] != c640["predict_kwargs"][k] for k in nms_fields)
                or any(m320[k] != m640[k] for k in ("mapping", "pycocotools", "fixed_point_iou",
                                                     "fixed_point_min_confidence", "small_operating_point"))
                or m320["fixed_point_micro"]["gt"] != m640["fixed_point_micro"]["gt"]):
            raise ValueError(f"{variant}: unpaired comparison")
        results[variant] = {key: {"320": m320[key], "640": m640[key],
                                  "delta_pp_320_minus_640": 100 * (m320[key] - m640[key])}
                            for key in ("mAP50_95", "mAP50", "small_AR50_95")}
        if intermediate is not None:
            path416 = intermediate / variant
            c416, m416 = verify(path416, path416 / "common21-metrics/metrics.json", variant, 416, manifest)
            if (any(c416[k] != c320[k] for k in config_fields)
                    or any(c416["predict_kwargs"][k] != c320["predict_kwargs"][k]
                           for k in (*nms_fields, "nms", "quantize"))
                    or any(m416[k] != m320[k] for k in ("mapping", "pycocotools", "fixed_point_iou",
                                                        "fixed_point_min_confidence", "small_operating_point"))
                    or m416["fixed_point_micro"]["gt"] != m320["fixed_point_micro"]["gt"]):
                raise ValueError(f"{variant}: unpaired 416 comparison")
            for key, entry in results[variant].items():
                entry.update({"416": m416[key],
                              "delta_pp_416_minus_320": 100 * (m416[key] - m320[key]),
                              "delta_pp_416_minus_640": 100 * (m416[key] - m640[key])})
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--a0", nargs=3, type=Path, required=True, metavar=("CAP320", "CAP640", "METRICS640"))
    p.add_argument("--b0", nargs=3, type=Path, required=True, metavar=("CAP320", "CAP640", "METRICS640"))
    p.add_argument("--intermediate", type=Path, help="directory with A0 and B0 416 captures")
    args = p.parse_args()
    print(json.dumps(compare(args.manifest, [("A0", *args.a0), ("B0", *args.b0)],
                             args.intermediate), indent=2))
