#!/usr/bin/env python3
"""Y0.1: verify and audit the exact official checkpoint on the CPU-only iMac."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import urllib.request

from capture_reference import sha, unique_json
from filter_reference import load_vocabulary


URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-objv1-150.pt"
SIZE = 5975045
DIGEST = "fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3"
EXPECTED = {
    "one2many_boxes": (1, 4, 8400),
    "one2many_logits": (1, 365, 8400),
    "one2one_boxes": (1, 4, 8400),
    "one2one_logits": (1, 365, 8400),
    "decoded_one2one_topk": (1, 300, 6),
}


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def verify_checkpoint(path):
    size, digest = path.stat().st_size, sha(path)
    if (size, digest) != (SIZE, DIGEST):
        raise ValueError(f"official asset integrity mismatch: size={size}, sha256={digest}")
    return {"size_bytes": size, "sha256": digest}


def snapshot(output):
    import torch

    decoded, branches = output
    result = {"decoded_one2one_topk": decoded.detach().clone()}
    for branch in ("one2many", "one2one"):
        result[f"{branch}_boxes"] = branches[branch]["boxes"].detach().clone()
        result[f"{branch}_logits"] = branches[branch]["scores"].detach().clone()
    for key, tensor in result.items():
        if (tuple(tensor.shape) != EXPECTED[key] or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()):
            raise ValueError(f"invalid {key}: {tensor.shape}, {tensor.device}, {tensor.dtype}")
    scores, ids = result["decoded_one2one_topk"][0, :, 4:].T
    if not ((scores >= 0).all() and (scores <= 1).all()
            and (scores[:-1] >= scores[1:]).all()
            and (ids == ids.trunc()).all() and ((0 <= ids) & (ids < 365)).all()):
        raise ValueError("invalid post-top-k scores, ordering, or class indices")
    return result


def compare(first, second):
    import torch

    if not torch.equal(first["decoded_one2one_topk"][..., 5], second["decoded_one2one_topk"][..., 5]):
        raise ValueError("post-top-k class ordering changed")
    result = {}
    for key in EXPECTED:
        torch.testing.assert_close(first[key], second[key], atol=1e-5, rtol=1e-5)
        result[key] = {"shape": list(first[key].shape),
                       "max_absolute_difference": (first[key] - second[key]).abs().max().item()}
    return result


def run(out, spec, source=None):
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect
    from ultralytics.utils.torch_utils import get_flops

    dmi = Path("/sys/class/dmi/id")
    vendor = (dmi / "sys_vendor").read_text().strip()
    product = (dmi / "product_name").read_text().strip()
    if "Apple" not in vendor or not product.startswith("iMac"):
        raise ValueError(f"expected a physical iMac, observed {vendor}/{product}")
    out.mkdir()
    unique_json(out / "runtime.json", {
        "command": sys.argv, "vendor": vendor, "hardware_model": product,
        "platform": platform.platform(), "python": platform.python_version(),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], text=True).splitlines(),
        "versions": {p: version(p) for p in ("torch", "ultralytics", "numpy", "onnx",
                                             "onnxruntime", "onnxscript", "ncnn",
                                             "ultralytics-thop")},
        "execution": "PyTorch CPU FP32; no export or CM5 in this run",
        "threads": {"torch_intra": 4, "torch_interop": 1}, "seed": 20261201,
        "spec_sha256": sha(spec), "audit_script_sha256": sha(Path(__file__)),
        "vocabulary_reader_sha256": sha(Path(__file__).with_name("filter_reference.py")),
    })
    path = out / "yolo26n-objv1-150.pt"
    if source is None:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read(SIZE + 1)
    else:
        verify_checkpoint(source)
        data = source.read_bytes()
    with path.open("xb") as file:
        file.write(data)
    before = verify_checkpoint(path)
    unique_json(out / "provenance.json", {
        "url": URL, "asset_id": 340373016,
        "published": {"size_bytes": SIZE, "sha256": DIGEST}, "local_before_load": before,
        "prior_verified_download": str(source) if source is not None else None,
        "model_policy": "Ultralytics AGPL-3.0/Enterprise; no redistribution claim",
        "dataset": "Objects365v1 (Ultralytics reports 150 epochs at 640)",
        "dataset_license": "CC-BY-4.0 per source's dataset documentation; separate from model policy",
    })
    torch.manual_seed(20261201)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    yolo = YOLO(str(path))
    model = yolo.model.cpu().float().eval()
    head = model.model[-1]
    names = {int(k): v for k, v in yolo.names.items()}
    approved = load_vocabulary(spec, "B0")
    if (yolo.task != "detect" or type(head) is not Detect or head.nc != 365
            or model.yaml.get("scale") != "n" or set(names) != set(range(365))
            or len(set(names.values())) != 365 or model.yaml.get("end2end") is not True
            or head.nl != 3 or head.reg_max != 1
            or head.stride.tolist() != [8, 16, 32] or head.max_det != 300):
        raise ValueError("loaded checkpoint differs from the declared model/head contract")
    mapping = [
        {"spec_index": idx, "approved_name": label, "actual_at_spec_index": names[idx],
         "casefold_name_matches": [{"index": j, "name": name} for j, name in names.items()
                                   if name.casefold() == label.casefold()]}
        for idx, label in approved.items()
    ]
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("model parameters are not CPU FP32")
    unique_json(out / "names.json", {
        "model_names": names, "approved_vocabulary_comparison": mapping,
        "exact_index_and_name_matches": sum(names[idx] == label for idx, label in approved.items()),
        "casefold_index_and_name_matches": sum(names[idx].casefold() == label.casefold()
                                               for idx, label in approved.items()),
        "mapping_status": "Diagnostic only; spelling-only candidates are not a canonical mapping",
    })
    projections = {}
    for key in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
        group = getattr(head, key)
        projections[key] = [list(branch[-1].weight.shape) for branch in group]
        channels = 4 if key.endswith("cv2") else 365
        if len(projections[key]) != 3 or any(shape[0] != channels for shape in projections[key]):
            raise ValueError(f"unexpected projections in {key}")
    x = torch.rand((1, 3, 640, 640), dtype=torch.float32, device="cpu")
    with (out / "input.npy").open("xb") as file:
        np.save(file, x.numpy(), allow_pickle=False)
    with torch.inference_mode():
        loaded_end2end = head.end2end
        native, _ = model(x)
        native_shape = (1, 300, 6) if loaded_end2end else (1, 369, 8400)
        if (tuple(native.shape) != native_shape or native.dtype != torch.float32
                or native.device.type != "cpu" or not torch.isfinite(native).all()):
            raise ValueError(f"invalid default output: {native.shape}")
        with (out / "default-decoded.npy").open("xb") as file:
            np.save(file, native.numpy(), allow_pickle=False)
        head.end2end = True
        if not head.end2end:
            raise ValueError("could not select the loaded one-to-one head")
        first = snapshot(model(x))
        second = snapshot(model(x))
        comparisons = compare(first, second)
    for index, result in enumerate((first, second), 1):
        with (out / f"forward-{index}.npz").open("xb") as file:
            np.savez_compressed(file, **{key: tensor.numpy() for key, tensor in result.items()})
    with torch.inference_mode():
        flops = get_flops(model, imgsz=640)
    unique_json(out / "architecture.json", {
        "task": yolo.task, "scale": model.yaml["scale"], "model_class": type(model).__name__,
        "layer_types": [type(module).__name__ for module in model.model],
        "head": type(head).__name__, "nc": head.nc, "strides": head.stride.tolist(),
        "reg_max": head.reg_max, "yaml_end2end": model.yaml["end2end"],
        "loaded_end2end": loaded_end2end, "default_output_shape": list(native_shape),
        "repeat_test_end2end": head.end2end, "detector_max_det": head.max_det,
        "projection_weights": projections, "parameters": sum(p.numel() for p in model.parameters()),
        "thop_gflops": flops or None, "estimated_gmac": flops / 2 if flops else None,
        "flops_scope": "Ultralytics THOP hook-based estimate; excludes uncounted functional ops incl. top-k",
        "export_support": "ONNX and NCNN documented; actual artifact export/parity deferred to Y0.6",
    })
    after = verify_checkpoint(path)
    unique_json(out / "smoke.json", {
        "execution_device": "cpu", "dtype": "float32", "repeat_passes_explicit_end2end": 2,
        "separate_default_mode_passes": 1, "atol": 1e-5, "rtol": 1e-5,
        "input_sha256": sha(out / "input.npy"), "tensors": comparisons,
        "topk_class_order_equal": True, "local_checkpoint_after_inference": after, "hardware_benchmark": False,
    })
    with (out / "SHA256SUMS").open("x") as file:
        for item in sorted(out.iterdir()):
            if item.name != "SHA256SUMS":
                file.write(f"{sha(item)}  {item.name}\n")
    print(f"Y0.1 evidence: {out}; 65 vocabulary entries inspected; 2/2 CPU FP32 repeat forwards; "
          f"max abs difference={max(v['max_absolute_difference'] for v in comparisons.values()):g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="reuse an existing official asset after hash verification")
    parser.add_argument("--spec", type=Path, default=Path(__file__).resolve().parents[2] /
                        "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md")
    args = parser.parse_args()
    run(args.out, args.spec, args.source)
