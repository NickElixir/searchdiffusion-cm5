import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path.home() / "projects/searchdiffusion-cm5"
IMAGES = ROOT / "data/benchmark_v1/images"
DATA = ROOT / "results/yoloe26n_macbook/table_prompts"
OUT = DATA / "visual_review"
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.25
TILE_W, TILE_H = 480, 340
COLUMNS = 3
FONT = ImageFont.load_default()


def make_sheet(prompt):
    filename = prompt.replace(" ", "_") + ".json"
    records = json.loads((DATA / filename).read_text())

    grouped = defaultdict(list)
    for item in records:
        if item["confidence"] >= THRESHOLD:
            grouped[item["image"]].append(item)

    ranked = sorted(
        grouped.items(),
        key=lambda pair: max(
            d["confidence"] for d in pair[1]
        ),
        reverse=True,
    )

    if not ranked:
        print(f"{prompt}: no detections")
        return

    rows = (len(ranked) + COLUMNS - 1) // COLUMNS
    sheet = Image.new(
        "RGB",
        (COLUMNS * TILE_W, rows * TILE_H),
        "white",
    )

    for index, (image_name, detections) in enumerate(ranked):
        path = IMAGES / image_name
        with Image.open(path) as source:
            original = source.convert("RGB")

        image = original.copy()
        draw = ImageDraw.Draw(image)

        for d in detections:
            box = d["box"]
            draw.rectangle(box, outline="red", width=5)
            draw.text(
                (max(0, box[0]), max(0, box[1] - 15)),
                f'{prompt} {d["confidence"]:.2f}',
                fill="red",
                font=FONT,
                stroke_width=2,
                stroke_fill="white",
            )

        image.thumbnail((TILE_W - 16, TILE_H - 55))

        tile = Image.new("RGB", (TILE_W, TILE_H), "white")
        x = (TILE_W - image.width) // 2
        tile.paste(image, (x, 8))

        tile_draw = ImageDraw.Draw(tile)
        tile_draw.text(
            (10, TILE_H - 38),
            image_name[:60],
            fill="black",
            font=FONT,
        )
        tile_draw.text(
            (10, TILE_H - 20),
            f"Detections: {len(detections)}",
            fill="black",
            font=FONT,
        )

        col = index % COLUMNS
        row = index // COLUMNS
        sheet.paste(tile, (col * TILE_W, row * TILE_H))

    output = OUT / f'{prompt.replace(" ", "_")}_review.jpg'
    sheet.save(output, quality=90)

    print(f"{prompt}: {len(ranked)} images")
    print(f"Saved: {output}")


for prompt in ["desk", "dining table", "office table"]:
    make_sheet(prompt)
