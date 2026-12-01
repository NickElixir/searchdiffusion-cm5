#!/usr/bin/env python3
"""Single ARM64 NCNN FP32 block; run only under the repository safety guard."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
from PIL import Image, __version__ as pillow_version


MANIFEST_SHA = "e7429d1e84265e8aea45e79f99dae593c5907e481ffa0abeb05807c6c9fb7919"
MODEL_CLASSES = {"A0": 80, "B0": 365, "B2": 59}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preprocess(image, size=320):
    scale = min(size / image.width, size / image.height)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), ((size-w)//2, (size-h)//2))
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255)


def preprocess_bgr(pixels, size=320):
    """Convert the camera's contiguous 640×480 bgr8 buffer without a strided copy."""
    image = Image.frombytes("RGB", (640, 480), memoryview(pixels).cast("B"), "raw", "BGR", 0, 1)
    return preprocess(image, size)


def postprocess_indices(raw, confidence=.25, max_detections=300):
    """Best class per anchor, then stable class-aware NMS (IoU > .70)."""
    classes = raw[4:].argmax(axis=0)
    scores = raw[4 + classes, np.arange(raw.shape[1])]
    ix = np.flatnonzero(scores >= confidence)
    order = ix[np.argsort(-scores[ix], kind="stable")]
    xy = raw[:2].T
    half = raw[2:4].T * .5
    lo, hi = xy - half, xy + half
    area = np.prod(np.maximum(hi - lo, 0), axis=1)
    kept = []
    while len(order) and len(kept) < max_detections:
        i, order = order[0], order[1:]
        kept.append(i)
        intersection = np.prod(np.maximum(np.minimum(hi[i], hi[order]) -
                                          np.maximum(lo[i], lo[order]), 0), axis=1)
        ratio = intersection / np.maximum(area[i] + area[order] - intersection, 1e-9)
        order = order[(classes[i] != classes[order]) | (ratio <= .70)]
    return kept, classes, scores, lo, hi


def postprocess(raw):
    kept, *_ = postprocess_indices(raw)
    return len(kept)


@contextmanager
def backend_session(model, backend, threads, size, shape, *, int8=False):
    if backend == "ort":
        if int8:
            raise ValueError("the INT8 pilot requires NCNN")
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        settings = {"num_threads": opt.intra_op_num_threads, "inter_op_threads": opt.inter_op_num_threads,
                    "execution_mode": opt.execution_mode.name, "graph_optimization": opt.graph_optimization_level.name,
                    "providers": ["CPUExecutionProvider"]}
        session = ort.InferenceSession(str(model / "checkpoint.onnx"), sess_options=opt,
                                       providers=settings["providers"])
        inp, = session.get_inputs()
        out, = session.get_outputs()
        if (session.get_providers() != settings["providers"] or inp.name != "images" or out.name != "output0"
                or inp.shape != [1, 3, size, size] or out.shape != [1, *shape]
                or inp.type != "tensor(float)" or out.type != "tensor(float)"):
            raise ValueError("unexpected ORT graph contract")

        def infer(tensor):
            output, = session.run(["output0"], {"images": tensor[None]})
            return output[0]

        yield infer, settings, ort.__version__
        return

    import ncnn
    with ncnn.Net() as net:
        settings = {"num_threads": threads, "use_vulkan_compute": False,
                    "use_fp16_storage": False, "use_fp16_packed": False,
                    "use_fp16_arithmetic": False, "use_int8_inference": int8}
        for key, value in settings.items():
            setattr(net.opt, key, value)
        if any(getattr(net.opt, k) != v for k, v in settings.items()):
            raise RuntimeError("unexpected runtime options")
        for fn, name in ((net.load_param, "model.ncnn.param"), (net.load_model, "model.ncnn.bin")):
            if fn(str(model / name)) != 0:
                raise RuntimeError(f"cannot load {name}")
        if list(net.input_names()) != ["in0"] or list(net.output_names()) != ["out0"]:
            raise ValueError("blob names do not match host contract")
        for key in ("lightmode", "openmp_blocktime", "use_packing_layout", "use_sgemm_convolution",
                    "use_int8_arithmetic", "use_int8_packed", "use_int8_storage",
                    "use_winograd_convolution", "use_winograd23_convolution",
                    "use_winograd43_convolution", "use_winograd63_convolution"):
            if hasattr(net.opt, key):
                settings[key] = getattr(net.opt, key)

        def infer(tensor):
            with net.create_extractor() as ex:
                if ex.input("in0", ncnn.Mat(tensor)) != 0:
                    raise RuntimeError("NCNN input failure")
                code, mat = ex.extract("out0")
                if code != 0:
                    raise RuntimeError("NCNN output failure")
                return mat

        yield infer, settings, ncnn.__version__


def main(args):
    if platform.machine() != "aarch64" or "Compute Module 5" not in Path(
            "/sys/firmware/devicetree/base/model").read_text():
        raise RuntimeError("expected physical CM5")
    root = args.root
    model = root / args.variant
    manifest = root / "data/manifest.json"
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError("Dataset C manifest hash mismatch")
    rows = json.loads(manifest.read_text())["images"]
    if len(rows) != 100 or [r["order"] for r in rows] != list(range(100)):
        raise ValueError("unexpected Dataset C order")
    contract = json.loads((model / "parity.json").read_text())
    classes = MODEL_CLASSES[args.variant]
    size = args.size
    shape = (classes + 4, sum((size // stride)**2 for stride in (8, 16, 32)))
    if (not contract["pass"] or contract["output"]["shape"] != [1, *shape]
            or contract["input"]["shape"] != [3, size, size]
            or args.int8 != (contract.get("arithmetic") == "CPU INT8")):
        raise ValueError("unexpected host contract")
    for path in sorted(model.iterdir()):
        if path.name != "parity.json" and digest(path) != contract["files"][path.name]["sha256"]:
            raise ValueError(f"artifact hash mismatch: {path.name}")
    arrays = np.load(model / "parity_arrays.npz", allow_pickle=False)
    for r in rows:
        if digest(manifest.parent / r["image_path"]) != r["sha256"]:
            raise ValueError(f"image hash mismatch: {r['id']}")

    timed_rows = rows[:args.samples]
    bgr_frames = {}
    if args.input_mode == "bgr":
        for row in timed_rows:
            with Image.open(manifest.parent / row["image_path"]) as encoded:
                # Model the contiguous bgr8 bytes delivered by the 640×480 camera.
                rgb = encoded.convert("RGB").resize((640, 480), Image.Resampling.BILINEAR)
                bgr_frames[row["id"]] = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])

    result_dir = root / f"{args.variant}-result"
    result_dir.mkdir()
    with backend_session(model, args.backend, args.threads, size, shape, int8=args.int8) as (
            infer, settings, version):
        if arrays["input"].shape != (1, 3, size, size):
            raise ValueError("unexpected parity input shape")
        smoke = np.array(infer(arrays["input"][0]))
        if smoke.shape != shape or smoke.dtype != np.float32 or not np.isfinite(smoke).all():
            raise ValueError("invalid smoke output")
        errors = {}
        reference_key = "host_int8" if args.int8 else "host_pytorch"
        limits = (1.5, .025, .005) if args.int8 else (.01, .0001, .0001)
        box_atol, score_atol, rtol = limits
        regions = (("xywh", slice(0, 4), box_atol), ("probability", slice(4, None), score_atol))
        for label, region, atol in regions:
            ref, got = arrays["int8" if args.int8 else "pytorch"][0, region], smoke[region]
            errors[label] = float(np.max(np.abs(got - ref)))
            np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)
        probe_errors = []
        if args.variant == "B2":
            expected_probes = [{"id": row["id"], "sha256": row["sha256"]} for row in rows[::40]]
            if [{k: probe[k] for k in ("id", "sha256")} for probe in contract["probe_frames"]] != expected_probes:
                raise ValueError("unexpected B2 real-frame probes")
            probe_key = "probe_int8" if args.int8 else "probe_pytorch"
            for probe, tensor, reference in zip(expected_probes, arrays["probe_inputs"], arrays[probe_key], strict=True):
                actual = np.asarray(infer(tensor))
                if actual.shape != shape or actual.dtype != np.float32 or not np.isfinite(actual).all():
                    raise ValueError(f"invalid B2 real-frame output: {probe['id']}")
                record = {**probe, f"max_abs_vs_{reference_key}": {}}
                for label, region, atol in regions:
                    np.testing.assert_allclose(actual[region], reference[region], rtol=rtol, atol=atol)
                    record[f"max_abs_vs_{reference_key}"][label] = float(
                        np.max(np.abs(actual[region]-reference[region])))
                probe_errors.append(record)
        with (result_dir / "smoke.json").open("x") as f:
            report = {"shape": shape, "backend": args.backend, "runtime_version": version, "options": settings,
                      f"max_abs_vs_{reference_key}": errors,
                      "parity_tolerances": {"xywh_atol": box_atol, "score_atol": score_atol, "rtol": rtol}}
            if probe_errors:
                report["real_frame_probes"] = probe_errors
            json.dump(report, f)

        def image_run(row):
            start = time.perf_counter_ns()
            if args.input_mode == "bgr":
                decoded = start
                tensor = preprocess_bgr(bgr_frames[row["id"]], size)
            else:
                with Image.open(manifest.parent / row["image_path"]) as encoded:
                    image = encoded.convert("RGB")
                decoded = time.perf_counter_ns()
                tensor = preprocess(image, size)
            prepared = time.perf_counter_ns()
            mat = infer(tensor)
            inferred = time.perf_counter_ns()
            raw = np.asarray(mat)
            if raw.shape != shape or raw.dtype != np.float32 or not np.isfinite(raw).all():
                raise RuntimeError("invalid dense output")
            count = postprocess(raw)
            end = time.perf_counter_ns()
            return {"order": row["order"], "id": row["id"], "image_sha256": row["sha256"],
                    "detections": count, "decode_ms": (decoded-start)/1e6,
                    "preprocess_ms": (prepared-decoded)/1e6, "inference_ms": (inferred-prepared)/1e6,
                    "postprocess_ms": (end-inferred)/1e6, "pipeline_ms": (end-start)/1e6}

        for row in rows[:5]:
            image_run(row)
        t0, c0 = time.perf_counter(), time.process_time()
        with (result_dir / "timings.jsonl").open("x") as f:
            timings = []
            for row in timed_rows:
                values = image_run(row)
                timings.append(values)
                f.write(json.dumps(values) + "\n")
                f.flush()
        elapsed, cpu = time.perf_counter()-t0, time.process_time()-c0
    summary = {"variant": args.variant, "size": size, "warmup": 5, "samples": len(timings),
               "input_mode": args.input_mode,
               "precision": "int8" if args.int8 else "fp32",
               "platform": platform.platform(), "manifest_sha256": MANIFEST_SHA,
               "timings_sha256": digest(result_dir / "timings.jsonl"),
               "backend": args.backend, "runtime_version": version, "numpy": np.__version__, "pillow": pillow_version,
               "cpu_percent_of_one_core_including_logging": 100 * cpu / elapsed,
               "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "wall_fps_including_logging": len(timings)/elapsed, "stages": {}}
    for stage in ("decode", "preprocess", "inference", "postprocess", "pipeline"):
        series = np.array([x[f"{stage}_ms"] for x in timings])
        mean = float(series.mean())
        summary["stages"][stage] = {"mean_ms": mean, "p50_ms": float(np.median(series)),
                                      "p95_ms": float(np.percentile(series, 95)),
                                      "fps_from_mean_ms": 1000/mean if mean else None}
    with (result_dir / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--variant", choices=tuple(MODEL_CLASSES), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--size", type=int, choices=(256, 288, 320, 416, 640), default=320)
    parser.add_argument("--backend", choices=("ncnn", "ort"), default="ncnn")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--input-mode", choices=("jpeg", "bgr"), default="jpeg")
    parser.add_argument("--samples", type=int, choices=range(5, 101), default=100, metavar="5..100")
    main(parser.parse_args())
