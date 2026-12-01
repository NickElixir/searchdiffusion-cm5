#!/usr/bin/env python3
"""Verify physical YOLO26n projection reduction against a frozen source mapping."""

import argparse
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import sys

from capture_reference import sha, unique_json


def reduce_head(source, mapping):
    import torch

    channels = mapping["channels"]
    indices = [row["source_model_class_index"] for row in channels]
    if (len(set(indices)) != len(indices) or len(indices) != 59
            or [row["reduced_model_class_index"] for row in channels] != list(range(59))):
        raise ValueError("invalid physical-channel contract")
    if any(source.names[idx] != row["original_class_name"] for idx, row in zip(indices, channels, strict=True)):
        raise ValueError("checkpoint names differ from mapping")
    reduced = deepcopy(source)
    head = reduced.model[-1]
    if head.nc != 365:
        raise ValueError("unexpected source head")
    for branch in (head.cv3, head.one2one_cv3):
        for stage in branch:
            projection = stage[-1]
            if not isinstance(projection, torch.nn.Conv2d) or projection.out_channels != 365 or projection.groups != 1:
                raise ValueError("unexpected classification projection")
            projection.weight = torch.nn.Parameter(projection.weight.detach()[indices].clone())
            projection.bias = torch.nn.Parameter(projection.bias.detach()[indices].clone())
            projection.out_channels = len(indices)
    head.nc = len(indices)
    head.no = head.reg_max * 4 + head.nc
    reduced.yaml["nc"] = len(indices)
    reduced.names = dict(enumerate(source.names[idx] for idx in indices))
    changed = {f"model.{len(reduced.model)-1}.{branch}.{i}.{len(stage)-1}.{p}"
               for branch in ("cv3", "one2one_cv3") for i, stage in enumerate(getattr(head, branch))
               for p in ("weight", "bias")}
    source_state, reduced_state = source.state_dict(), reduced.state_dict()
    if source_state.keys() != reduced_state.keys() or not changed <= source_state.keys():
        raise ValueError("unexpected state keys")
    for key, tensor in reduced_state.items():
        expected = source_state[key][indices] if key in changed else source_state[key]
        if not torch.equal(tensor, expected):
            raise ValueError(f"unintended state change: {key}")
    return reduced, indices, changed


def run(args):
    import torch
    from PIL import Image
    from ultralytics import YOLO

    from cm5_ncnn_pilot import preprocess

    mapping = json.loads(args.mapping.read_text())
    source_sha = sha(args.model)
    if source_sha != mapping["checkpoint_sha256"]:
        raise ValueError("checkpoint hash mismatch")
    manifest = json.loads(args.manifest.read_text())
    rows = manifest["images"][::48]
    if len(rows) != 5:
        raise ValueError("expected five fixed probe images")
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    source = YOLO(str(args.model)).model.cpu().float().eval()
    source.end2end = False
    reduced, indices, changed = reduce_head(source, mapping)

    args.out.mkdir()
    probes = []
    with torch.inference_mode():
        for size in (320, 416, 640):
            inputs = [("synthetic-seed-0", torch.rand((1, 3, size, size),
                       generator=torch.Generator().manual_seed(0)))]
            for row in rows:
                image = args.manifest.parent / row["image_path"]
                if sha(image) != row["sha256"]:
                    raise ValueError(f"image hash mismatch: {row['id']}")
                with Image.open(image) as data:
                    inputs.append((row["id"], torch.from_numpy(preprocess(data.convert("RGB"), size))[None]))
            for identity, tensor in inputs:
                a, raw_a = source(tensor)
                b, raw_b = reduced(tensor)
                checks = {"decoded": torch.max(torch.abs(a[:, [0, 1, 2, 3] + [4+i for i in indices]]-b)).item()}
                torch.testing.assert_close(a[:, [0, 1, 2, 3] + [4+i for i in indices]], b, atol=1e-5, rtol=1e-5)
                for branch in ("one2many", "one2one"):
                    torch.testing.assert_close(raw_a[branch]["boxes"], raw_b[branch]["boxes"], atol=0, rtol=0)
                    expected, got = raw_a[branch]["scores"][:, indices], raw_b[branch]["scores"]
                    torch.testing.assert_close(expected, got, atol=1e-5, rtol=1e-5)
                    checks[f"{branch}_logit_max_abs"] = torch.max(torch.abs(expected-got)).item()
                probes.append({"input": identity, "size": size, "max_abs": checks})
    if sha(args.model) != source_sha:
        raise ValueError("source checkpoint changed")
    unique_json(args.out / "parity.json", {
        "command": sys.argv, "checkpoint_sha256": source_sha, "mapping_sha256": sha(args.mapping),
        "manifest_sha256": sha(args.manifest), "versions": {p: importlib.metadata.version(p)
        for p in ("torch", "ultralytics")}, "torch_intra_threads": 2, "torch_interop_threads": 1,
        "source_parameters": sum(p.numel() for p in source.parameters()),
        "reduced_parameters": sum(p.numel() for p in reduced.parameters()),
        "atol": 1e-5, "rtol": 1e-5, "changed_tensors": sorted(changed), "probes": probes,
    })
    print(f"B2: {len(probes)} probe pairs passed for both raw branches and decoded one-to-many output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "mapping", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
