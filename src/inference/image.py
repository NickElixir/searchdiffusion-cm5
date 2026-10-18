
import argparse
import time
from pathlib import Path

import ncnn
import numpy as np
from PIL import Image, ImageDraw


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="results/detection.jpg")
    parser.add_argument("--model", default="models/yolo11n_ncnn_model")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    tensor, scale, left, top = letterbox(image, args.size)

    net = ncnn.Net()
    net.opt.num_threads = args.threads
    model_dir = Path(args.model)

    assert net.load_param(str(model_dir / "model.ncnn.param")) == 0
    assert net.load_model(str(model_dir / "model.ncnn.bin")) == 0

    start = time.perf_counter()
    with net.create_extractor() as ex:
        assert ex.input("in0", ncnn.Mat(tensor).clone()) == 0
        result, output = ex.extract("out0")
        assert result == 0, f"NCNN error: {result}"

    inference_ms = (time.perf_counter() - start) * 1000
    output_array = np.array(output)

    detections = decode(
        output_array, scale, left, top, image.size
    )

    draw = ImageDraw.Draw(image)
    for box, score, class_id in detections:
        draw.rectangle(tuple(box), outline="red", width=3)
        draw.text(
            (box[0], max(0, box[1] - 14)),
            f"class {class_id}: {score:.2f}",
            fill="red",
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)

    print(f"NCNN output: {output_array.shape}")
    print(f"Inference: {inference_ms:.2f} ms")
    print(f"Detections: {len(detections)}")
    for box, score, class_id in detections:
        print(f"  class={class_id} confidence={score:.3f} box={box}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
