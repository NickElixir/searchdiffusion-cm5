"""Bounded host FP32 screen. Default mode never loads a checkpoint."""

from contextlib import contextmanager
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys

import numpy as np
from PIL import Image


def letterbox(image, size=640):
    width, height = image.size
    scale = min(size / width, size / height)

    new_width = round(width * scale)
    new_height = round(height * scale)

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    left = (size - new_width) // 2
    top = (size - new_height) // 2

    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, (left, top))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.ascontiguousarray(array.transpose(2, 0, 1))

    return chw, scale, left, top


def nms(boxes, scores, threshold=0.45):
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = np.argsort(scores)[::-1]
    keep = []

    while order.size:
        current = order[0]
        keep.append(current)

        if order.size == 1:
            break

        remaining = order[1:]

        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])

        intersection = (
            np.maximum(xx2 - xx1, 0)
            * np.maximum(yy2 - yy1, 0)
        )
        union = areas[current] + areas[remaining] - intersection
        iou = intersection / np.maximum(union, 1e-9)

        order = remaining[iou <= threshold]

    return keep


def decode(output, scale, left, top, image_size, conf=0.25):
    predictions = np.asarray(output).T

    if predictions.ndim != 2 or predictions.shape[1] != 84:
        raise ValueError(f"Unexpected output shape: {output.shape}")

    class_scores = predictions[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = np.max(class_scores, axis=1)

    valid = scores >= conf
    predictions = predictions[valid]
    class_ids = class_ids[valid]
    scores = scores[valid]

    xywh = predictions[:, :4]
    boxes = np.empty_like(xywh)
    boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2

    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / scale

    width, height = image_size
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)

    results = []
    for class_id in np.unique(class_ids):
        indices = np.where(class_ids == class_id)[0]
        selected = nms(boxes[indices], scores[indices])

        for index in indices[selected]:
            results.append((
                boxes[index].tolist(),
                float(scores[index]),
                int(class_ids[index]),
            ))

    return sorted(results, key=lambda x: x[1], reverse=True)


def compare_raw(reference, candidate):
    """Check the proposed decoded-XYWH plus 80-class contract; no reshaping."""
    if not isinstance(reference, np.ndarray) or not isinstance(candidate, np.ndarray):
        raise ValueError("outputs must be numpy arrays")
    if (reference.shape != candidate.shape or reference.ndim != 3
            or reference.shape[0] != 1 or reference.shape[1] != 84
            or reference.shape[2] == 0):
        raise ValueError("unsupported output shape")
    if reference.dtype != np.float32 or candidate.dtype != np.float32:
        raise ValueError("outputs must be float32")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("nonfinite output")
    difference = np.abs(candidate.astype(np.float64) - reference.astype(np.float64))
    box_ok = difference[:, :4] <= 0.01 + 0.0001 * np.abs(reference[:, :4])
    score_ok = difference[:, 4:] <= 0.0001
    return {
        "pass": bool(box_ok.all() and score_ok.all()),
        "box_failures": int((~box_ok).sum()),
        "score_failures": int((~score_ok).sum()),
        "max_abs": float(difference.max()),
        "mae": float(difference.mean()),
    }


@contextmanager
def capture_export_helper(module, observe):
    """Intercept the actual helper once, observing its exact prepared model.

    Only synthetic mocks are authorized at present. The caller owns any
    inference in observe; the original helper is always restored.
    """
    original = module.torch2onnx
    calls = []

    def wrapped(model, inputs, *args, **kwargs):
        if calls:
            raise RuntimeError("second export attempt")
        calls.append(True)
        observe(model, inputs)
        return original(model, inputs, *args, **kwargs)

    module.torch2onnx = wrapped
    try:
        yield calls
    finally:
        module.torch2onnx = original


CHECKPOINT_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
IMAGES = {
    "openimages__16bb316c7c76b5a5.jpg": "3049676abe565a9f04056fb86a093087389f2f21e46b2ad9fe39d32b248bc64c",
    "openimages__2edc0212721c4f22.jpg": "6a4d34cd2c0bbccb40528b3d39decd3e09a99675dbe20ed4c979e4c17db78722",
    "openimages__46b3ee69cede9f7c.jpg": "366d83099a80eccd9f3abc212ef69da4d4da5d023daa61568881513b9ed4decc",
}
RAW_LIMIT = 256 * 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def regular(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not a regular non-symlink file: {path}")
    return path


def validate_inputs(checkpoint, manifest):
    checkpoint = regular(checkpoint)
    if digest(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("checkpoint hash mismatch")
    rows = json.loads(regular(manifest).read_text())
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("expected exactly three images")
    paths = []
    for row, name in zip(rows, sorted(IMAGES)):
        if set(row) != {"path", "sha256"}:
            raise ValueError("invalid manifest row")
        path = regular(row["path"])
        if path.name != name or row["sha256"] != IMAGES[name] or digest(path) != IMAGES[name]:
            raise ValueError("image identity mismatch")
        paths.append(path)
    return checkpoint, paths


def isolation_evidence():
    parent = os.environ.get("PARENT_NETNS", "")
    child = os.readlink("/proc/self/ns/net")
    interfaces = [
        line.split(":")[0].strip()
        for line in Path("/proc/net/dev").read_text().splitlines()[2:]
        if ":" in line
    ]
    if not parent.startswith("net:[") or parent == child or set(interfaces) - {"lo"}:
        raise RuntimeError("network namespace policy not established")
    for key in ("YOLO_CONFIG_DIR", "HOME", "TMPDIR", "XDG_CACHE_HOME"):
        if not os.environ.get(key, "").startswith("/tmp/screen/"):
            raise RuntimeError(f"unsafe {key}")
    if os.environ.get("YOLO_AUTOINSTALL") != "False" or os.environ.get("YOLO_OFFLINE") != "True":
        raise RuntimeError("offline policy missing")
    with socket.socket() as probe:
        probe.settimeout(1)
        loopback_code = probe.connect_ex(("127.0.0.1", 9))
    return {"parent_netns": parent, "child_netns": child, "interfaces": interfaces,
            "loopback_connect_ex": loopback_code,
            "fds": sorted(int(x) for x in os.listdir("/proc/self/fd") if x.isdigit())}


def model_array(value):
    if isinstance(value, (tuple, list)):
        if not value:
            raise ValueError("empty model output")
        value = value[0]
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    compare_raw(value, value)
    return value.copy()


def save_arrays(path, arrays):
    if sum(x.nbytes for x in arrays) > RAW_LIMIT:
        raise ValueError("raw arrays exceed limit")
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **{f"image{i}": x for i, x in enumerate(arrays)})


def graph_check(path):
    import onnx
    model = onnx.load(str(path), load_external_data=False)
    # This bounded experiment rejects external data instead of following paths.
    for initializer in model.graph.initializer:
        if initializer.data_location == onnx.TensorProto.EXTERNAL or initializer.external_data:
            raise ValueError("external ONNX data unsupported")
        if initializer.data_type in (onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE,
                                     onnx.TensorProto.BFLOAT16):
            raise ValueError("non-FP32 floating initializer")
    if any(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in model.graph.node):
        raise ValueError("quantization node in baseline")
    onnx.checker.check_model(model)
    if not any(x.domain in ("", "ai.onnx") and x.version == 17 for x in model.opset_import):
        raise ValueError("unexpected opset")
    return {"inputs": [x.name for x in model.graph.input], "outputs": [x.name for x in model.graph.output],
            "initializers": len(model.graph.initializer)}


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def execute_screen(root, checkpoint, paths):
    """One future export only; caller must independently authorize execution."""
    import torch
    import onnxruntime as ort
    from ultralytics import YOLO
    import ultralytics.utils.export.engine as engine

    protected = {str(p): digest(p) for p in [checkpoint, *paths, Path(__file__).resolve()]}
    def event(name, payload):
        _write_json(root / (name + ".json"), payload)

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    stage = root / "stage"
    stage.mkdir()
    staged = stage / "yolo11n.pt"
    with checkpoint.open("rb") as source, staged.open("xb") as target:
        shutil.copyfileobj(source, target)
    if digest(staged) != CHECKPOINT_SHA or (stage / "yolo11n.onnx").exists():
        raise RuntimeError("staging validation failed")
    tensors, geometry = [], []
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
            tensor, scale, left, top = letterbox(image)
            geometry.append((scale, left, top, image.size))
            tensors.append(torch.from_numpy(tensor[None]))
    save_arrays(root / "inputs.npz", [x.numpy() for x in tensors])
    event("01-inputs", {"images": [str(x) for x in paths],
                        "image_sha256": [digest(x) for x in paths],
                        "input_archive_sha256": digest(root / "inputs.npz"),
                        "tensor_sha256": [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in tensors],
                        "protected_before": protected, "seed": 0})
    model = YOLO(str(staged))
    model.model.cpu().float().eval()
    head = model.model.model[-1]
    state = {"original_head": type(head).__name__, "original_end2end": bool(getattr(head, "end2end", False)),
             "names": {str(k): v for k, v in model.model.names.items()}}
    if state["original_head"] != "Detect" or state["original_end2end"] or len(state["names"]) != 80:
        raise ValueError("unsupported original head")
    with torch.inference_mode():
        original = [model_array(model.model(t)) for t in tensors]
    save_arrays(root / "original.npz", original)
    event("02-original", {"sha256": digest(root / "original.npz"), "head": state})
    prepared = []

    def observe(actual, example):
        prepared_head = actual.model[-1]
        state["prepared_head"] = type(prepared_head).__name__
        state["prepared_end2end"] = bool(getattr(prepared_head, "end2end", False))
        state["prepared_names"] = {str(k): v for k, v in actual.names.items()}
        if (state["prepared_head"] != "Detect" or state["prepared_end2end"]
                or state["prepared_names"] != state["names"]):
            raise ValueError("prepared head differs")
        with torch.inference_mode():
            prepared.extend(model_array(actual(t)) for t in tensors)
        save_arrays(root / "prepared.npz", prepared)
        event("03-prepared", {"sha256": digest(root / "prepared.npz"), "head": state,
                              "original_to_prepared": [compare_raw(a, b) for a, b in zip(original, prepared)]})

    with capture_export_helper(engine, observe) as calls:
        result = model.export(format="onnx", device="cpu", batch=1, imgsz=640, opset=17,
                              dynamic=False, simplify=False, nms=None, quantize=32)
    onnx_path = stage / "yolo11n.onnx"
    if len(calls) != 1 or Path(result).resolve() != onnx_path.resolve() or not onnx_path.is_file():
        raise RuntimeError("export contract failed")
    event("04-export", {"sha256": digest(onnx_path), "bytes": onnx_path.stat().st_size, "helper_calls": len(calls)})
    graph = graph_check(onnx_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        raise ValueError("unexpected ORT signature")
    outputs = [model_array(session.run(None, {session.get_inputs()[0].name: t.numpy()})[0]) for t in tensors]
    if sum(x.nbytes for group in (original, prepared, outputs) for x in group) + sum(t.numel() * t.element_size() for t in tensors) > RAW_LIMIT:
        raise ValueError("combined raw arrays exceed limit")
    save_arrays(root / "ort.npz", outputs)
    pairs = {}
    post_equal = True
    for name, left, right in (("original_to_prepared", original, prepared), ("prepared_to_ort", prepared, outputs)):
        pairs[name] = [compare_raw(a, b) for a, b in zip(left, right)]
        for a, b, g in zip(left, right, geometry):
            post_equal &= decode(a[0], *g) == decode(b[0], *g)
    raw_pass = all(x["pass"] for rows in pairs.values() for x in rows)
    status = "FAIL" if not raw_pass else "PARTIAL"
    # Retained indices and threshold crossing are not yet proven.
    protected_after = {p: digest(p) for p in protected}
    if protected != protected_after:
        raise RuntimeError("protected source changed")
    artifacts = {name: digest(root / name) for name in ("inputs.npz", "original.npz", "prepared.npz", "ort.npz")}
    return {"status": status, "reason": "post-NMS retained-index verification not implemented",
            "post_nms_exact_equal": bool(post_equal), "comparisons": pairs, "head": state,
            "graph": graph, "onnx_sha256": digest(onnx_path),
            "input_sha256": [digest(x) for x in paths], "protected_before": protected,
            "protected_after": protected_after, "raw_artifact_sha256": artifacts}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--image-manifest")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--execute-export", action="store_true")
    args = parser.parse_args(argv)
    if not args.smoke and not args.execute_export:
        print("dry-run: no model loaded")
        return 0
    isolation = isolation_evidence()
    root = Path(args.run_root)
    if root.parent != Path("/tmp/screen/output") or root.name in ("", ".", ".."):
        raise ValueError("run root must be a direct child of /tmp/screen/output")
    if root.exists() or root.is_symlink():
        raise FileExistsError("run root exists")
    if shutil.disk_usage(root.parent).free < 2 * 1024**3 + RAW_LIMIT:
        raise RuntimeError("insufficient output reserve")
    root.mkdir(mode=0o700)
    _write_json(root / "isolation.json", isolation)
    if args.smoke:
        import torch, torchvision, onnx, onnxruntime, PIL, ultralytics
        from ultralytics.utils import USER_CONFIG_DIR
        if not str(USER_CONFIG_DIR).startswith(os.environ["YOLO_CONFIG_DIR"] + "/"):
            raise RuntimeError("config fallback")
        _write_json(root / "smoke.json", {"torch": torch.__version__, "torchvision": torchvision.__version__,
                    "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__, "numpy": np.__version__,
                    "pillow": PIL.__version__, "ultralytics": ultralytics.__version__,
                    "providers": onnxruntime.get_available_providers(), "cuda": torch.cuda.is_available()})
        return 0
    if os.environ.get("APPROVED_CHECKPOINT_DESERIALIZATION") != "YES":
        raise RuntimeError("checkpoint deserialization not approved")
    try:
        checkpoint, paths = validate_inputs(args.checkpoint, args.image_manifest)
        result = execute_screen(root, checkpoint, paths)
        _write_json(root / "result.json", result)
        return 0 if result["status"] == "PASS" else 2
    except Exception as exc:
        stages = sorted(x.name for x in root.glob("0[1-4]-*.json"))
        _write_json(root / "failure.json", {"status": "BLOCKED_OR_FAILED", "last_completed_stage": stages[-1] if stages else "pre-input", "type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    sys.exit(main())
