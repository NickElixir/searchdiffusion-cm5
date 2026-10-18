
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

ROOT = Path.home() / "projects/searchdiffusion-dataset"
SOURCE = ROOT / "selected/roboflow_diverse"
OUTPUT = SOURCE / "contact_sheet.jpg"

CLASS_NAMES = [
    "bin", "chair", "door", "fire extinguisher",
    "human", "shelf", "table"
]

COLORS = [
    "#808080", "#16A34A", "#2563EB",
    "#DC2626", "#CA8A04", "#9333EA", "#0891B2"
]

THUMB_W = 480
THUMB_H = 320
HEADER_H = 30
COLUMNS = 3

images = sorted(
    p for p in (SOURCE / "images").iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

rows = math.ceil(len(images) / COLUMNS)

sheet = Image.new(
    "RGB",
    (COLUMNS * THUMB_W, rows * (THUMB_H + HEADER_H)),
    "white"
)

draw_sheet = ImageDraw.Draw(sheet)

font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font = (
    ImageFont.truetype(font_path, 16)
    if Path(font_path).exists()
    else ImageFont.load_default()
)

for index, image_path in enumerate(images):
    image = Image.open(image_path).convert("RGB")
    original_w, original_h = image.size

    scale = min(
        THUMB_W / original_w,
        THUMB_H / original_h
    )

    new_w = round(original_w * scale)
    new_h = round(original_h * scale)

    resized = image.resize(
        (new_w, new_h),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB", (THUMB_W, THUMB_H), "#202020"
    )

    offset_x = (THUMB_W - new_w) // 2
    offset_y = (THUMB_H - new_h) // 2

    canvas.paste(resized, (offset_x, offset_y))
    draw = ImageDraw.Draw(canvas)

    label_path = SOURCE / "labels" / (
        image_path.stem + ".txt"
    )

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()

            if len(parts) < 5:
                continue

            class_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])

            if not 0 <= class_id < len(CLASS_NAMES):
                continue

            x1 = offset_x + (xc - bw / 2) * new_w
            y1 = offset_y + (yc - bh / 2) * new_h
            x2 = offset_x + (xc + bw / 2) * new_w
            y2 = offset_y + (yc + bh / 2) * new_h

            color = COLORS[class_id]

            draw.rectangle(
                (x1, y1, x2, y2),
                outline=color,
                width=3
            )

            label = CLASS_NAMES[class_id]
            bbox = draw.textbbox((0, 0), label, font=font)

            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

            tx = max(0, min(x1, THUMB_W - text_w - 8))
            ty = max(0, y1 - text_h - 8)

            draw.rectangle(
                (tx, ty, tx + text_w + 8, ty + text_h + 6),
                fill=color
            )

            draw.text(
                (tx + 4, ty + 3 - bbox[1]),
                label,
                fill="white",
                font=font
            )

    col = index % COLUMNS
    row = index // COLUMNS

    px = col * THUMB_W
    py = row * (THUMB_H + HEADER_H)

    draw_sheet.text(
        (px + 8, py + 5),
        f"{index + 1:02d} | {image_path.name[:45]}",
        fill="black",
        font=font
    )

    sheet.paste(canvas, (px, py + HEADER_H))

sheet.save(OUTPUT, quality=90)

print(f"Images: {len(images)}")
print(f"Contact sheet: {OUTPUT}")
print(f"Resolution: {sheet.size[0]}x{sheet.size[1]}")
