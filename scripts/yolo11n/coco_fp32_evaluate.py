"""One fixed COCO protocol. No work occurs at import time.

Actual evaluation requires explicit --execute and separately authorized data,
runtime dependencies and an externally supervised resource-bound launcher.
"""
import argparse
import ast
import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import coco_eval_prep as prep

MODEL_SHA = "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d"
CONFIG = {"seed": 0, "input_size": 640, "confidence": .001, "nms_iou": .7,
          "multi_label": True, "max_nms_candidates": 30000, "max_detections": 300,
          "coco_max_dets": [1, 10, 100], "ort_intra_threads": 2, "ort_inter_threads": 1,
          "provider": "CPUExecutionProvider", "batch": 1, "split": "val2017",
          "preprocess": "PIL RGB bilinear centered square letterbox fill 114 /255 NCHW"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def val_images(images, expected=5000):
    index = prep.validate_images(images)
    if len(index) != expected:
        raise ValueError("wrong image count")
    filenames = []
    for image in images:
        name = image.get("file_name")
        if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
            raise ValueError("invalid image filename")
        filenames.append(name)
    if len(set(filenames)) != len(filenames):
        raise ValueError("duplicate image filename")
    return sorted(images, key=lambda x: x["id"]), index


def letterbox(im, size=640):
    w, h = im.size
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    if min(nw, nh) < 1:
        raise ValueError("zero resized dimension")
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    tensor = np.ascontiguousarray((np.asarray(canvas, dtype=np.float32) / 255).transpose(2, 0, 1)[None])
    return tensor, scale, left, top


def nms(boxes, scores, threshold=.7):
    if not len(scores):
        return []
    x1, y1, x2, y2 = boxes.T
    area = np.maximum(x2-x1, 0) * np.maximum(y2-y1, 0)
    order = np.argsort(-scores, kind="stable")
    kept = []
    while len(order):
        current = order[0]
        kept.append(int(current))
        if len(order) == 1:
            break
        remaining = order[1:]
        inter = np.maximum(np.minimum(x2[current], x2[remaining])-np.maximum(x1[current], x1[remaining]), 0) * np.maximum(np.minimum(y2[current], y2[remaining])-np.maximum(y1[current], y1[remaining]), 0)
        iou = inter / np.maximum(area[current] + area[remaining] - inter, 1e-9)
        order = remaining[iou <= threshold]
    return kept


def decode(raw, scale, left, top, image_id, images, categories):
    """Multilabel candidates; NMS in network space, then inverse/clip."""
    if not isinstance(raw, np.ndarray) or raw.dtype != np.float32 or raw.ndim != 3 or raw.shape[:2] != (1, 84) or not raw.shape[2]:
        raise ValueError("unsupported raw output")
    if not np.isfinite(raw).all() or not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid raw/scale")
    predictions = raw[0].T
    if np.any(predictions[:, 4:] < 0) or np.any(predictions[:, 4:] > 1):
        raise ValueError("invalid class scores")
    proposals, classes = np.where(predictions[:, 4:] > CONFIG["confidence"])
    scores = predictions[proposals, classes + 4]
    if np.any(scores > 1) or np.any(scores < 0):
        raise ValueError("invalid class scores")
    if not len(scores):
        return []
    order = np.argsort(-scores, kind="stable")[:CONFIG["max_nms_candidates"]]
    proposals, classes, scores = proposals[order], classes[order], scores[order]
    xywh = predictions[proposals, :4]
    boxes = np.empty_like(xywh)
    boxes[:, 0] = xywh[:, 0]-xywh[:, 2]/2
    boxes[:, 1] = xywh[:, 1]-xywh[:, 3]/2
    boxes[:, 2] = xywh[:, 0]+xywh[:, 2]/2
    boxes[:, 3] = xywh[:, 1]+xywh[:, 3]/2
    if np.any(boxes[:, 2] <= boxes[:, 0]) or np.any(boxes[:, 3] <= boxes[:, 1]):
        raise ValueError("invalid candidate box")
    selected = []
    for cls in np.unique(classes):
        ix = np.flatnonzero(classes == cls)
        selected.extend(ix[nms(boxes[ix], scores[ix])].tolist())
    selected.sort(key=lambda i: (-float(scores[i]), int(i)))
    selected = selected[:CONFIG["max_detections"]]
    records = []
    for i in selected:
        box = boxes[i].astype(np.float64)
        box[[0, 2]] = (box[[0, 2]]-left)/scale
        box[[1, 3]] = (box[[1, 3]]-top)/scale
        # Detections wholly in padding become zero-area after clipping.
        try:
            record = prep.detection_to_coco(image_id, int(classes[i]), float(scores[i]), box, images, categories)
        except ValueError as e:
            if str(e) == "empty box after clipping":
                continue
            raise
        records.append(record)
    return records


def validate_model_names(value, categories):
    names = ast.literal_eval(value)
    if isinstance(names, dict):
        if set(names) != set(range(80)):
            raise ValueError("model category IDs not contiguous 0..79")
        names = [names[i] for i in range(80)]
    if not isinstance(names, list) or len(names) != 80 or len(categories) != 80:
        raise ValueError("expected 80 categories")
    return prep.category_map(names, categories)


def check_model_without_external_data(path):
    import onnx
    model = onnx.load(str(path), load_external_data=False)
    def check_graph(graph):
        tensors = list(graph.initializer)
        for sparse in graph.sparse_initializer:
            tensors += [sparse.values, sparse.indices]
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR:
                    tensors.append(attr.t)
                elif attr.type == onnx.AttributeProto.TENSORS:
                    tensors.extend(attr.tensors)
                elif attr.type == onnx.AttributeProto.GRAPH:
                    check_graph(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        check_graph(sub)
        if any(t.data_location == onnx.TensorProto.EXTERNAL or t.external_data for t in tensors):
            raise ValueError("external data rejected")
    check_graph(model.graph)
    onnx.checker.check_model(model)


def empty_coco_results(coco_gt, COCO):
    """Avoid pycocotools loadRes([]), which indexes the empty list."""
    result = COCO()
    result.dataset = {"images": list(coco_gt.dataset["images"]),
                      "categories": list(coco_gt.dataset["categories"]), "annotations": []}
    result.createIndex()
    return result


def evaluate(args):
    import onnxruntime as ort
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if sha(args.model) != MODEL_SHA:
        raise ValueError("wrong model hash")
    annotation_hash = sha(args.annotations)
    with open(args.annotations) as f:
        annotation = json.load(f)
    images, image_index = val_images(annotation["images"])
    # Only categories and image metadata are used during inference.
    check_model_without_external_data(args.model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    if len(sess.get_inputs()) != 1 or len(sess.get_outputs()) != 1:
        raise ValueError("unexpected model IO")
    mapping = validate_model_names(sess.get_modelmeta().custom_metadata_map["names"], annotation["categories"])
    ids = [x["id"] for x in images]
    del annotation
    root = Path(args.output)
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.mkdir(mode=0o700)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--short", "--untracked-files=normal"], capture_output=True, text=True, check=True).stdout
    state = {"status": "started", "model_sha256": MODEL_SHA, "annotation_sha256": annotation_hash,
             "argv": sys.argv, "config": CONFIG, "numpy": np.__version__, "onnxruntime": ort.__version__,
             "pycocotools": importlib.metadata.version("pycocotools"), "python": sys.version,
             "platform": platform.platform(), "git_revision": revision, "git_dirty": dirty,
             "utc_start": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "images_expected": len(images), "category_map": mapping,
             "note": "accuracy evaluation, not CM5 FPS"}
    with (root / "config.json").open("x") as f:
        json.dump(state, f, indent=2)
    try:
        started = time.monotonic()
        count = 0
        with (root / "predictions.json").open("x") as out, (root / "images.jsonl").open("x") as log:
            out.write("[")
            for row in images:
                path = Path(args.images) / row["file_name"]
                if path.is_symlink() or not path.is_file():
                    raise ValueError("missing or symlink image")
                image_hash = sha(path)
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    if im.size != image_index[row["id"]]:
                        raise ValueError("image dimensions mismatch")
                    tensor, scale, left, top = letterbox(im)
                prediction = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
                records = decode(prediction, scale, left, top, row["id"], image_index, mapping)
                for record in records:
                    if count:
                        out.write(",")
                    json.dump(record, out, allow_nan=False)
                    count += 1
                log.write(json.dumps({"image_id": row["id"], "sha256": image_hash, "detections": len(records)}) + "\n")
                log.flush()
            out.write("]")
        # Ground truth is loaded only after all inference/predictions are complete.
        gt = COCO(str(args.annotations))
        dt = gt.loadRes(str(root / "predictions.json")) if count else empty_coco_results(gt, COCO)
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = ids
        evaluator.params.maxDets = CONFIG["coco_max_dets"]
        evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
        precision = evaluator.eval["precision"]
        classes = {}
        for i, cat in enumerate(evaluator.params.catIds):
            values = precision[:, :, i, 0, 2]
            valid = values[values >= 0]
            classes[str(cat)] = None if not valid.size else float(valid.mean())
        if sha(args.annotations) != annotation_hash or sha(args.model) != MODEL_SHA:
            raise ValueError("protected input changed")
        with (root / "metrics.json").open("x") as f:
            json.dump({"status": "complete", "stats": evaluator.stats.tolist(), "per_category_ap": classes,
                       "predictions": count, "predictions_sha256": sha(root / "predictions.json"),
                       "image_manifest_sha256": sha(root / "images.jsonl"),
                       "elapsed_full_accuracy_run_seconds": time.monotonic()-started,
                       "utc_end": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       "annotation_sha256_after": sha(args.annotations)}, f, indent=2, allow_nan=False)
    except Exception as exc:
        with (root / "failure.json").open("x") as f:
            json.dump({"status": "failed_partial", "type": type(exc).__name__, "error": str(exc)}, f)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        print("dry-run only: no model or dataset loaded")
        return 0
    evaluate(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
