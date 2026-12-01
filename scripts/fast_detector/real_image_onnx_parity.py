#!/usr/bin/env python3
"""Paired CPU FP32 parity on a fixed stratified prefix of Dataset A."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

from capture_reference import sha, unique_json
from evaluate_coco_subset import evaluate


MANIFEST_SHA = "23f6c9934997cad65bdf8b3d273607618adc4e333a64f2b8d6b77dd8f4393a22"


def run(args):
    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch
    import ultralytics
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import nms, ops

    root = args.out.resolve()
    source = args.manifest.resolve()
    if sha(source) != MANIFEST_SHA:
        raise ValueError("unexpected Dataset A manifest")
    manifest = json.loads(source.read_text())
    annotations = source.parent / "annotations.json"
    if sha(annotations) != manifest["annotation_sha256"]:
        raise ValueError("unexpected original annotations")
    gt = json.loads(annotations.read_text())
    rows = manifest["images"][:60]
    ids = {x["source_image_id"] for x in rows}
    if len(ids) != 60:
        raise ValueError("bounded subset must contain 60 unique image IDs")
    root.mkdir()
    subset = root / "manifest.json"
    unique_json(root / "annotations.json", {**gt,
                "images": [x for x in gt["images"] if x["id"] in ids],
                "annotations": [x for x in gt["annotations"] if x["image_id"] in ids]})
    unique_json(subset, {**manifest, "images": rows, "parent_manifest_sha256": MANIFEST_SHA,
                         "annotation_sha256": sha(root / "annotations.json"),
                         "selection": "first 60 frozen Dataset A rows, before predictions"})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    export = json.loads((args.export / "export_config.json").read_text())
    contract = json.loads((args.export / "parity.json").read_text())
    model_path = args.export / "checkpoint.onnx"
    if (export["variant"] != args.variant or export["export"]["imgsz"] != 320
            or export["export"]["quantize"] != 32 or sha(args.checkpoint) != export["checkpoint_sha256"]
            or sha(model_path) != contract["files"]["checkpoint.onnx"]["sha256"]):
        raise ValueError("unexpected checkpoint/export provenance")
    model = ultralytics.YOLO(str(args.checkpoint)).model.cpu().float().eval()
    model.end2end = False
    if model.end2end:
        raise ValueError("PyTorch end-to-end head still enabled")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    letterbox = LetterBox(new_shape=(320, 320), auto=False)
    names = {int(i): name for i, name in contract["class_names"].items()}
    if names != model.names:
        raise ValueError("class metadata differs")
    outputs = defaultdict(list)
    differences = []
    with torch.inference_mode():
        for row in rows:
            data = (source.parent / row["image_path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("image hash mismatch")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None or image.shape[:2] != (row["height"], row["width"]):
                raise ValueError("source geometry mismatch")
            x = np.ascontiguousarray(letterbox(image=image)[..., ::-1].transpose(2, 0, 1)[None],
                                     dtype=np.float32) / np.float32(255)
            pt = model(torch.from_numpy(x))[0].numpy()
            onnx, = session.run(["output0"], {"images": x})
            shape = tuple(contract["output"]["shape"])
            if any(y.shape != shape or y.dtype != np.float32 or not np.isfinite(y).all() for y in (pt, onnx)):
                raise ValueError("invalid dense model output")
            summary = {"id": row["id"], "input_sha256": hashlib.sha256(x.tobytes()).hexdigest()}
            for key, sl, atol in (("xywh", slice(0, 4), .01), ("probability", slice(4, None), 1e-4)):
                a, b = pt[:, sl], onnx[:, sl]
                summary[key] = {"max_abs": float(np.max(np.abs(b-a))),
                                "within_tolerance": bool(np.allclose(b, a, rtol=1e-4, atol=atol))}
            ids_by_backend = {}
            for backend, raw in (("pytorch", pt), ("ort", onnx)):
                preds, = nms.non_max_suppression(torch.from_numpy(raw.copy()), conf_thres=.001,
                                                 iou_thres=.70, nc=len(names), max_det=300)
                preds[:, :4] = ops.scale_boxes((320, 320), preds[:, :4], image.shape)
                values = [{"xyxy": [x1, y1, x2, y2], "score": score,
                           "class_id": int(cls), "name": names[int(cls)]}
                          for x1, y1, x2, y2, score, cls in preds.tolist()]
                outputs[backend].append({**{k: row[k] for k in ("id", "source_image_id", "sha256", "width", "height")},
                                         "detections": values})
                ids_by_backend[backend] = preds[:, 5].tolist()
                summary[f"{backend}_count"] = len(values)
            summary["same_post_nms_class_order"] = ids_by_backend["pytorch"] == ids_by_backend["ort"]
            differences.append(summary)
    unique_json(root / "per-image-differences.json", differences)
    scores = {}
    for backend, rows in outputs.items():
        capture = root / backend
        capture.mkdir()
        predictions = capture / "predictions.jsonl"
        with predictions.open("x") as f:
            for row in rows:
                f.write(json.dumps(row, allow_nan=False) + "\n")
        unique_json(capture / "config.json", {"variant": args.variant, "class_names": names,
                    "dataset_manifest_sha256": sha(subset), "backend": backend,
                    "runtime_version": torch.__version__ if backend == "pytorch" else ort.__version__,
                    "checkpoint_sha256": export["checkpoint_sha256"], "onnx_sha256": sha(model_path),
                    "command": sys.argv, "size": 320, "threads": 2, "confidence": .001, "nms_iou": .70})
        unique_json(capture / "summary.json", {"prediction_sha256": sha(predictions)})
        evaluate(capture, subset, capture / "metrics", "common21")
        scores[backend] = json.loads((capture / "metrics/metrics.json").read_text())
    report = {"frames": len(differences), "subset_sha256": sha(subset),
              "dense_pass_count": sum(e["xywh"]["within_tolerance"] and e["probability"]["within_tolerance"] for e in differences),
              "identical_post_nms_class_order_count": sum(e["same_post_nms_class_order"] for e in differences),
              "max_abs": {k: max(e[k]["max_abs"] for e in differences) for k in ("xywh", "probability")},
              "metric_delta_pp_ort_minus_pytorch": {k: 100*(scores["ort"][k]-scores["pytorch"][k])
                  for k in ("mAP50_95", "mAP50", "small_AR50_95")}}
    unique_json(root / "parity-summary.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("A0", "B0"), required=True)
    for key in ("manifest", "checkpoint", "export", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    run(p.parse_args())
