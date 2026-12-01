#!/usr/bin/env python3
"""Export an FP32 external-NMS candidate and compare dense tensors on host."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from capture_reference import sha, unique_json


def run(args):
    import numpy as np
    import torch
    from ultralytics import YOLO

    source, smoke_input, out = (p.resolve() for p in (args.model, args.input, args.out))
    expected_names, expected_sha = {
        "A0": (80, "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
        "B0": (365, "fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3"),
        "B2": (59, "fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3"),
    }[args.variant]
    if sha(source) != expected_sha:
        raise ValueError("unexpected source checkpoint hash")
    x = np.load(smoke_input, allow_pickle=False)
    if x.shape != (1, 3, 640, 640) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("unexpected smoke tensor")
    if args.variant == "B2":
        if args.mapping is None or args.probe_manifest is None or args.backend != "ncnn":
            raise ValueError("B2 requires NCNN, a mapping and real-frame probe manifest")
    elif args.mapping is not None or args.probe_manifest is not None:
        raise ValueError("real-frame mapping options are for B2")
    mapping_path = args.mapping.resolve() if args.mapping is not None else None
    manifest_path = args.probe_manifest.resolve() if args.probe_manifest is not None else None
    out.mkdir()
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_state = subprocess.check_output(["git", "status", "--short"], text=True).splitlines()
    # PNNX may create and clean relative debug files. Keep it inside this new run.
    os.chdir(out)
    stage = out / "checkpoint.pt"
    with stage.open("xb") as file:
        file.write(source.read_bytes())
    if sha(stage) != expected_sha:
        raise ValueError("unexpected staged checkpoint hash")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = YOLO(str(stage))
    probe_meta, probe_inputs, probe_refs, probe_source_checks = [], [], [], []
    if mapping_path is not None:
        from PIL import Image

        from check_reduced_office_head import reduce_head
        from cm5_ncnn_pilot import MANIFEST_SHA, preprocess

        mapping = json.loads(mapping_path.read_text())
        if mapping["checkpoint_sha256"] != expected_sha or sha(manifest_path) != MANIFEST_SHA:
            raise ValueError("B2 mapping or probe manifest provenance mismatch")
        original_model = model.model.cpu().float().eval()
        original_model.end2end = False
        model.model, kept, _ = reduce_head(original_model, mapping)
        # Probe early, middle and late frames without consulting predictions.
        for row in json.loads(manifest_path.read_text())["images"][::40]:
            image = manifest_path.parent / row["image_path"]
            if sha(image) != row["sha256"]:
                raise ValueError(f"probe hash mismatch: {row['id']}")
            with Image.open(image) as data:
                probe_inputs.append(preprocess(data.convert("RGB"), args.size))
            probe_meta.append({"id": row["id"], "sha256": row["sha256"]})
        if len(probe_meta) != 3:
            raise ValueError("expected three real-frame probes")
        with torch.inference_mode():
            for tensor in probe_inputs:
                reference = original_model(torch.from_numpy(tensor[None]))[0][:, [0,1,2,3] + [4+i for i in kept]]
                reduced = model.model(torch.from_numpy(tensor[None]))[0]
                torch.testing.assert_close(reduced, reference, atol=1e-5, rtol=1e-5)
                probe_refs.append(reduced.numpy().copy())
                probe_source_checks.append(float((reference-reduced).abs().max()))
    names = {int(i): label for i, label in model.names.items()}
    if model.task != "detect" or set(names) != set(range(expected_names)):
        raise ValueError("unexpected checkpoint class contract")
    if args.size != 640:
        x = np.ascontiguousarray(x[:, :, :args.size, :args.size])
    model.model.end2end = False
    model.model.cpu().float().eval()
    with torch.inference_mode():
        dense = model.model(torch.from_numpy(x))[0].numpy().copy()
    settings = dict(format=args.backend, imgsz=args.size, device="cpu", batch=1,
                    quantize=32, nms=None)
    if args.backend == "onnx":
        settings.update(opset=17, dynamic=False, simplify=False)
    command = {"command": sys.argv, "variant": args.variant, "export": settings,
               "checkpoint_sha256": expected_sha, "input_source_sha256": sha(smoke_input),
               "platform": platform.platform(), "git_head": git_head, "git_status": git_state,
               "versions": {p: importlib.metadata.version(p) for p in ("torch", "ultralytics", "numpy",
                            *({"ncnn": ("ncnn", "pnnx"), "onnx": ("onnx", "onnxruntime")}[args.backend]))}}
    if mapping_path is not None:
        command.update(mapping_sha256=sha(mapping_path), probe_manifest_sha256=sha(manifest_path))
    unique_json(out / "export_config.json", command)
    export_path = Path(model.export(**settings))
    if args.backend == "onnx":
        import onnx
        import onnxruntime as ort

        graph = onnx.load(export_path)
        onnx.checker.check_model(graph)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess = ort.InferenceSession(str(export_path), sess_options=options, providers=["CPUExecutionProvider"])
        input_info, = sess.get_inputs()
        output_info, = sess.get_outputs()
        if input_info.type != "tensor(float)" or output_info.type != "tensor(float)":
            raise RuntimeError("expected FP32 input/output")
        input_name, output_name = input_info.name, output_info.name
        actual, = sess.run([output_name], {input_name: x})
        artifact_files = [export_path]
    else:
        import ncnn
        param, weights = export_path / "model.ncnn.param", export_path / "model.ncnn.bin"
        with ncnn.Net() as net:
            net.opt.num_threads = 2
            net.opt.use_vulkan_compute = False
            net.opt.use_fp16_storage = False
            net.opt.use_fp16_packed = False
            net.opt.use_fp16_arithmetic = False
            net.opt.use_int8_inference = False
            if net.load_param(str(param)) != 0 or net.load_model(str(weights)) != 0:
                raise RuntimeError("NCNN artifact failed to load")
            input_name, = net.input_names()
            output_name, = net.output_names()
            def infer(tensor):
                with net.create_extractor() as extractor:
                    if extractor.input(input_name, ncnn.Mat(tensor)) != 0:
                        raise RuntimeError("NCNN rejected input")
                    code, output = extractor.extract(output_name)
                    if code != 0:
                        raise RuntimeError(f"NCNN extraction failed: {code}")
                    return np.asarray(output).copy()[None]

            actual = infer(x[0])
            probe_outputs = [infer(tensor) for tensor in probe_inputs]
        artifact_files = [param, weights, export_path / "metadata.yaml"]
    expected_shape = (1, expected_names + 4, sum((args.size // s)**2 for s in (8, 16, 32)))
    if (actual.shape != expected_shape or dense.shape != expected_shape
            or actual.dtype != np.float32 or not np.isfinite(actual).all()):
        raise ValueError(f"unexpected outputs: {args.backend} {actual.shape}, PyTorch {dense.shape}")
    extra = {}
    if probe_inputs:
        extra = {"probe_inputs": np.stack(probe_inputs), "probe_pytorch": np.concatenate(probe_refs),
                 "probe_ncnn": np.concatenate(probe_outputs)}
    np.savez_compressed(out / "parity_arrays.npz", input=x, pytorch=dense, **{args.backend: actual}, **extra)
    checks = {}
    for label, region, atol, rtol in (("xywh", slice(0, 4), 0.01, 1e-4),
                                      ("probability", slice(4, None), 1e-4, 1e-4)):
        ref, got = dense[:, region], actual[:, region]
        checks[label] = {"atol": atol, "rtol": rtol,
                         "max_abs": float(np.max(np.abs(got - ref))),
                         "pass": bool(np.allclose(got, ref, rtol=rtol, atol=atol))}
    for i, (probe, ref, got) in enumerate(zip(probe_meta, probe_refs, probe_outputs if probe_inputs else [], strict=True)):
        if got.shape != expected_shape or got.dtype != np.float32 or not np.isfinite(got).all():
            raise ValueError(f"unexpected real-frame output: {probe['id']}")
        probe["max_abs_vs_b0_projected"] = probe_source_checks[i]
        for label, region in (("xywh", slice(0, 4)), ("probability", slice(4, None))):
            limits = checks[label]
            checks[f"probe_{i}_{label}"] = {"atol": limits["atol"], "rtol": limits["rtol"],
                "max_abs": float(np.max(np.abs(got[:, region]-ref[:, region]))),
                "pass": bool(np.allclose(got[:, region], ref[:, region],
                                         rtol=limits["rtol"], atol=limits["atol"]))}
    report = {"backend": args.backend, "pass": all(check["pass"] for check in checks.values()), "checks": checks,
              "input": {"name": input_name, "shape": [3, args.size, args.size]},
              "output": {"name": output_name, "shape": list(expected_shape),
                         "contract": "dense xywh in input pixels, class probabilities, external NMS"},
              "class_names": names, "threads": 2, "arithmetic": "CPU FP32",
              "files": {p.name: {"sha256": sha(p), "size_bytes": p.stat().st_size}
                        for p in (*artifact_files, out / "parity_arrays.npz")}}
    if mapping_path is not None:
        report.update(mapping_sha256=sha(mapping_path), probe_frames=probe_meta)
    unique_json(out / "parity.json", report)
    if sha(source) != expected_sha:
        raise RuntimeError("original checkpoint changed")
    print(json.dumps({key: report[key] for key in ("pass", "checks", "input", "output")}))
    if not report["pass"]:
        raise ValueError(f"{args.backend} parity outside predeclared tolerances")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("A0", "B0", "B2"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(256, 288, 320, 416, 640), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("ncnn", "onnx"), default="ncnn")
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--probe-manifest", type=Path)
    run(parser.parse_args())
