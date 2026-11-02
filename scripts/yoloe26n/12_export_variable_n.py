#!/usr/bin/env python3
"""E2.12: Export YOLOE-26n segmentation with dynamic class count."""

import argparse
import types
from pathlib import Path

import numpy as np
import onnx
import torch
from ultralytics import YOLOE


DEFAULT_OUTPUT = Path(
    "results/dynamic_vocabulary/e2_12/"
    "yoloe26n_variable_n_reexport.onnx"
)
DEFAULT_PROFILE = Path(
    "results/dynamic_vocabulary/vocabulary_a.npz"
)


def dynamic_forward_head(
    self, x, box_head, cls_head, mask_head, contrastive_head
):
    assert len(x) == 4

    batch = x[0].shape[0]

    boxes = torch.cat(
        [
            box_head[i](x[i]).reshape(
                batch, 4 * self.reg_max, -1
            )
            for i in range(self.nl)
        ],
        dim=-1,
    )

    # Do not reshape scores using self.nc: it is frozen by tracing.
    scores = torch.cat(
        [
            contrastive_head[i](
                cls_head[i](x[i]), x[-1]
            ).flatten(2)
            for i in range(self.nl)
        ],
        dim=-1,
    )

    masks = torch.cat(
        [
            mask_head[i](x[i]).reshape(batch, self.nm, -1)
            for i in range(self.nl)
        ],
        dim=-1,
    )

    return {
        "boxes": boxes,
        "scores": scores,
        "mask_coefficient": masks,
        "feats": x[:3],
    }


class VariableNYOLOE(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, images, text_embeddings):
        return self.network.predict(
            images, tpe=text_embeddings
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="yoloe-26n-seg.pt")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        raise FileExistsError(
            f"{args.output} already exists; use --force to overwrite"
        )

    torch.set_num_threads(2)

    with np.load(args.profile, allow_pickle=False) as data:
        embeddings = np.ascontiguousarray(
            data["embeddings"], dtype=np.float32
        )

    assert embeddings.ndim == 3
    assert embeddings.shape[0] == 1
    assert embeddings.shape[2] == 512

    model = YOLOE(args.checkpoint)
    model.load_prompt_embeddings(str(args.profile))

    network = model.model.eval()
    head = network.model[-1]

    # Embeddings are already prepared by Ultralytics.
    head.reprta = torch.nn.Identity()
    head.export = True
    head.format = "onnx"

    head.forward_head = types.MethodType(
        dynamic_forward_head, head
    )

    wrapper = VariableNYOLOE(network).eval()

    image = torch.rand(
        1, 3, 640, 640, dtype=torch.float32
    )
    pe = torch.from_numpy(embeddings)

    with torch.no_grad():
        predictions, prototypes = wrapper(image, pe)

    expected = (1, 36 + embeddings.shape[1], 8400)

    assert tuple(predictions.shape) == expected
    assert tuple(prototypes.shape) == (1, 32, 160, 160)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        (image, pe),
        str(args.output),
        input_names=["images", "text_embeddings"],
        output_names=["predictions", "prototypes"],
        dynamic_axes={
            "text_embeddings": {1: "num_classes"},
            "predictions": {1: "prediction_channels"},
        },
        opset_version=17,
        dynamo=False,
    )

    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)

    print("EXPORT PASS")
    print("Output:", args.output)
    print("Size (MiB):", round(
        args.output.stat().st_size / 1024**2, 2
    ))
    print("ONNX inputs:")
    for item in graph.graph.input:
        dims = [
            d.dim_param or d.dim_value
            for d in item.type.tensor_type.shape.dim
        ]
        print(f"  {item.name}: {dims}")


if __name__ == "__main__":
    main()
