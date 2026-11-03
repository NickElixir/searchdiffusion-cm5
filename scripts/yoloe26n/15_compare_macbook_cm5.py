import json
from pathlib import Path

import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
BASE = ROOT / "results/yoloe26n_cm5"

def load(path):
    with path.open() as f:
        return {
            r["filename"]: r
            for line in f
            if (r := json.loads(line))
        }


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    return inter / max(aa + ab - inter, 1e-9)


mac = load(BASE / "macbook_reference/predictions.jsonl")
cm5 = load(BASE / "quality/predictions.jsonl")

assert set(mac) == set(cm5)
assert len(mac) == 45

matched = 0
total_mac = 0
total_cm5 = 0
ious = []
confidence_diffs = []
disagreements = []

for name in sorted(mac):
    a = mac[name]["merged_detections"]
    b = cm5[name]["merged_detections"]

    total_mac += len(a)
    total_cm5 += len(b)

    candidates = []

    for i, left in enumerate(a):
        for j, right in enumerate(b):
            if left["merged_class"] != right["merged_class"]:
                continue

            score = iou(left["box"], right["box"])

            if score >= 0.50:
                candidates.append((score, i, j))

    candidates.sort(reverse=True)

    used_a = set()
    used_b = set()

    for score, i, j in candidates:
        if i in used_a or j in used_b:
            continue

        used_a.add(i)
        used_b.add(j)

        matched += 1
        ious.append(score)
        confidence_diffs.append(
            abs(a[i]["confidence"] - b[j]["confidence"])
        )

    missing_mac = len(a) - len(used_a)
    missing_cm5 = len(b) - len(used_b)

    if missing_mac or missing_cm5:
        disagreements.append({
            "filename": name,
            "macbook": len(a),
            "cm5": len(b),
            "matched": len(used_a),
            "unmatched_macbook": missing_mac,
            "unmatched_cm5": missing_cm5,
        })

summary = {
    "images": 45,
    "macbook_detections": total_mac,
    "cm5_detections": total_cm5,
    "matched": matched,
    "match_fraction_macbook": (
        matched / total_mac if total_mac else None
    ),
    "match_fraction_cm5": (
        matched / total_cm5 if total_cm5 else None
    ),
    "mean_matched_iou": (
        float(np.mean(ious)) if ious else None
    ),
    "median_matched_iou": (
        float(np.median(ious)) if ious else None
    ),
    "mean_confidence_difference": (
        float(np.mean(confidence_diffs))
        if confidence_diffs else None
    ),
    "images_with_disagreement": len(disagreements),
    "disagreements": disagreements,
}

(BASE / "quality/comparison.json").write_text(
    json.dumps(summary, indent=2)
)

print("=== MACBOOK VS CM5 ===")
print(json.dumps(summary, indent=2))
