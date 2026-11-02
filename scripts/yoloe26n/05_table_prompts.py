import json
from pathlib import Path
from collections import Counter

from ultralytics import YOLOE

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
OUT = ROOT / "results/yoloe26n_macbook/table_prompts"
OUT.mkdir(parents=True, exist_ok=True)

images = sorted(IMAGES.glob("*.jpg"))
assert len(images) == 45

BASE_CLASSES = [
    "chair",
    "door",
    "fire extinguisher",
    "table",
    "laptop",
    "backpack",
]

PROMPTS = [
    "table",
    "dining table",
    "desk",
    "office table",
]

summary = []

for prompt in PROMPTS:
    print(f"\n=== TEST: {prompt} ===", flush=True)

    classes = BASE_CLASSES.copy()
    classes[3] = prompt

    model = YOLOE("yoloe-26n-seg.pt")

    if prompt == "table":
        model.load_prompt_embeddings(
            str(ROOT / "models/yoloe26n/six_classes_26n.npz")
        )
    else:
        model.set_classes(classes)

    counts = Counter()
    table_candidates = []
    table_images = 0

    for i, image in enumerate(images, 1):
        result = model.predict(
            source=str(image),
            imgsz=640,
            conf=0.05,
            iou=0.70,
            device="cpu",
            verbose=False,
        )[0]

        has_table = False

        for box in result.boxes:
            cls = int(box.cls.item())
            confidence = float(box.conf.item())

            if cls == 3:
                table_candidates.append({
                    "image": image.name,
                    "confidence": confidence,
                    "box": box.xyxy[0].cpu().tolist(),
                })

                if confidence >= 0.25:
                    counts["table_025"] += 1
                    has_table = True

                if confidence >= 0.10:
                    counts["table_010"] += 1

                counts["table_005"] += 1

        if has_table:
            table_images += 1

        print(f"[{i:02d}/45] {image.name[:35]}", flush=True)

    record = {
        "prompt": prompt,
        "table_at_005": counts["table_005"],
        "table_at_010": counts["table_010"],
        "table_at_025": counts["table_025"],
        "images_with_table_at_025": table_images,
        "max_confidence": (
            max(x["confidence"] for x in table_candidates)
            if table_candidates else None
        ),
    }

    summary.append(record)

    safe_name = prompt.replace(" ", "_")
    (OUT / f"{safe_name}.json").write_text(
        json.dumps(table_candidates, indent=2)
    )

    print(json.dumps(record, indent=2), flush=True)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n=== FINAL COMPARISON ===")
for row in summary:
    print(
        f"{row['prompt']:<15} "
        f"0.05={row['table_at_005']:<4} "
        f"0.10={row['table_at_010']:<4} "
        f"0.25={row['table_at_025']:<4} "
        f"max_conf={row['max_confidence']}"
    )
