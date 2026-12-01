#!/usr/bin/env python3
"""Freeze native host detections from a provenance-checked Ultralytics checkpoint."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def capture(args):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    if sha(args.model) != args.sha256:
        raise ValueError("checkpoint hash mismatch; refusing to load")
    manifest_hash = sha(args.manifest)
    if manifest_hash != args.manifest_sha256:
        raise ValueError("dataset manifest hash mismatch")
    manifest = json.loads(args.manifest.read_text())
    images = manifest["images"]
    if not images or len({row["id"] for row in images}) != len(images):
        raise ValueError("empty manifest or duplicate IDs")
    args.out.mkdir()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    checkpoint = YOLO(str(args.model), task="detect")
    expected_count = {"A0": 80, "B0": 365}[args.variant]
    names = {int(key): value for key, value in checkpoint.names.items()}
    if set(names) != set(range(expected_count)):
        raise ValueError(f"{args.variant} requires {expected_count} contiguous class indices")
    kwargs = {"imgsz": args.size, "rect": False, "device": "cpu", "quantize": 32, "nms": True,
              "conf": 0.001, "iou": 0.70, "max_det": 300, "agnostic_nms": False,
              "verbose": False, "save": False, "augment": False}
    unique_json(args.out / "config.json", {
        "command": sys.argv, "variant": args.variant, "checkpoint": str(args.model),
        "checkpoint_sha256": args.sha256, "dataset_manifest": str(args.manifest),
        "dataset_manifest_sha256": manifest_hash,
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], text=True).splitlines(),
        "python": platform.python_version(), "system": platform.platform(),
        "versions": {key: importlib.metadata.version(key) for key in ("torch", "ultralytics", "numpy")},
        "cv2": cv2.__version__, "seed": 0, "torch_intra_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "opencv_threads": cv2.getNumThreads(), "class_names": names, "predict_kwargs": kwargs,
        "head_end2end": bool(getattr(checkpoint.model.model[-1], "end2end", False)),
        "output": "postprocessed native detections, source-image xyxy; not pre-top-k tensors",
    })
    preview_dir = args.out / "previews"
    preview_dir.mkdir()
    total = 0
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as out:
        for i, row in enumerate(images):
            image = args.manifest.parent / row["image_path"]
            data = image.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"image hash mismatch: {row['id']}")
            bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                               cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            height, width = row["height"], row["width"]
            if bgr is None or bgr.shape != (height, width, 3):
                raise ValueError(f"decoded source shape mismatch: {row['id']}")
            detection, = checkpoint.predict(source=bgr, **kwargs)
            if checkpoint.predictor.model.end2end:
                raise ValueError("this common-class comparison requires one-to-many inference with NMS")
            if detection.orig_shape != (height, width) or detection.boxes is None:
                raise ValueError(f"unexpected result contract: {row['id']}")
            boxes = detection.boxes
            predictions = []
            for xyxy, confidence, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True):
                x1, y1, x2, y2 = xyxy
                if not (0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height
                        and np.isfinite(confidence) and 0 <= confidence <= 1
                        and cls == int(cls) and int(cls) in names):
                    raise ValueError(f"invalid detection: {row['id']}")
                predictions.append({"xyxy": xyxy, "score": confidence, "class_id": int(cls),
                                    "name": names[int(cls)]})
            out.write(json.dumps({"id": row["id"], "source_image_id": row["source_image_id"],
                                  "sha256": row["sha256"], "width": width, "height": height,
                                  "detections": predictions}, ensure_ascii=False, allow_nan=False) + "\n")
            total += len(predictions)
            if i < 12:
                reliable = boxes.conf >= 0.25
                preview = detection[reliable].plot()
                ok, encoded = cv2.imencode(".jpg", preview)
                if not ok:
                    raise ValueError("preview encoding failed")
                with (preview_dir / f"{i:03d}.jpg").open("xb") as file:
                    file.write(encoded.tobytes())
    artifact = args.out / "predictions.jsonl"
    unique_json(args.out / "summary.json", {
        "images": len(images), "detections": total, "prediction_sha256": sha(artifact),
        "accuracy_calculated": False, "hardware_validation": False,
    })
    print(f"{args.variant}: {len(images)} images, {total} detections, SHA-256 {sha(artifact)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("A0", "B0"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(320, 416, 640), default=640)
    capture(parser.parse_args())
