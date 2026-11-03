
from pathlib import Path
import cv2
import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"

image_path = sorted(
    (ROOT / "data/benchmark_v1/images").glob("*.jpg")
)[0]

image = cv2.imread(str(image_path))
assert image is not None

height, width = image.shape[:2]
scale = min(640 / width, 640 / height)

new_width = round(width * scale)
new_height = round(height * scale)

resized = cv2.resize(image, (new_width, new_height))

dw = 640 - new_width
dh = 640 - new_height

left = dw // 2
top = dh // 2

canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
canvas[top:top + new_height, left:left + new_width] = resized

rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

tensor = np.ascontiguousarray(
    rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
)

output = ROOT / "results/yoloe_cm5/input.npy"
np.save(output, tensor)

print("Image:", image_path.name)
print("Original size:", width, height)
print("Tensor shape:", tensor.shape)
print("Scale:", scale)
print("Padding:", left, top)
print("Saved:", output)
