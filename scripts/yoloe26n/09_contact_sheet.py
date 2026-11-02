from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path.home() / "projects/searchdiffusion-cm5"
OUT = ROOT / "results/yoloe26n_macbook/seven_classes"
SOURCE = OUT / "annotated"

images = sorted(SOURCE.glob("*.jpg"))
assert len(images) == 45, len(images)

COLS = 3
TILE_W = 480
TILE_H = 345
ROWS = (len(images) + COLS - 1) // COLS

sheet = Image.new(
    "RGB",
    (COLS * TILE_W, ROWS * TILE_H),
    "white",
)

font = ImageFont.load_default()

for i, path in enumerate(images):
    with Image.open(path) as source:
        img = source.convert("RGB")
        img.thumbnail((TILE_W - 16, TILE_H - 55))

    tile = Image.new("RGB", (TILE_W, TILE_H), "white")
    tile.paste(
        img,
        ((TILE_W - img.width) // 2, 8)
    )

    draw = ImageDraw.Draw(tile)
    draw.text(
        (8, TILE_H - 35),
        path.name[:59],
        font=font,
        fill="black",
    )

    col = i % COLS
    row = i // COLS

    sheet.paste(
        tile,
        (col * TILE_W, row * TILE_H)
    )

output = OUT / "contact_sheet.jpg"
sheet.save(output, quality=90)

print("Saved:", output)
