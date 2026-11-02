import json
from pathlib import Path

from ultralytics import YOLO, YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
MODELS = ROOT / "models/yoloe26n"
EXPORTS = MODELS / "exports_7classes"
OUT = ROOT / "results/yoloe26n_macbook/export_verification"

OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "chair",
    "door",
    "fire extinguisher",
    "desk",
    "dining table",
    "laptop",
    "backpack",
]

images = sorted(IMAGES.glob("*.jpg"))
assert len(images) == 45

# Three different benchmark images.
selected = [images[i] for i in (0, 16, 30)]

pytorch = YOLOE("yoloe-26n-seg.pt")
pytorch.load_prompt_embeddings(
    str(MODELS / "seven_classes_26n.npz")
)

models = {
    "pytorch": pytorch,
    "onnx": YOLO(
        str(EXPORTS / "yoloe-26n-seg.onnx"),
        task="segment",
    ),
    "ncnn": YOLO(
        str(EXPORTS / "yoloe-26n-seg_ncnn_model"),
        task="segment",
    ),
}

report = {}

for backend, model in models.items():
    print(f"\n=== {backend.upper()} ===", flush=True)

    report[backend] = {}

    for image in selected:
        result = model.predict(
            source=str(image),
            imgsz=640,
            conf=0.25,
            iou=0.70,
            device="cpu",
            verbose=False,
        )[0]

        actual_names = [
            result.names[i] for i in range(7)
        ]
        if actual_names != CLASSES:
            raise RuntimeError(
                f"{backend}: unexpected class mapping "
                f"{actual_names}"
            )

        detections = []

        for box in result.boxes:
            cid = int(box.cls.item())
            detections.append({
                "class_id": cid,
                "class": result.names[cid],
                "confidence": round(
                    float(box.conf.item()), 5
                ),
                "bbox": [
                    round(float(v), 2)
                    for v in box.xyxy[0].cpu().tolist()
                ],
            })

        report[backend][image.name] = detections

        print(
            f"{image.name[:35]}: "
            f"{len(detections)} detections",
            flush=True,
        )

        for d in detections:
            print(
                f"  {d['class']}: "
                f"{d['confidence']:.4f}"
            )

(OUT / "report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nSUCCESS: report saved")
print(OUT / "report.json")
