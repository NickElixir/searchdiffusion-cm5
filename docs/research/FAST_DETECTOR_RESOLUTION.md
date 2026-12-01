# Y0.2 — 320×320 versus 640×640 quality

The paired comparison estimates the effect of resolution on the **same model**, not the effect of changing runtime or the final accuracy of the deployed NCNN detector. Both resolutions use the same frozen 240-image Dataset A, original COCO validation boxes, the 21-class projection, host CPU FP32 PyTorch, one-to-many inference with class-aware NMS, score floor 0.001, NMS IoU 0.70 and native cap 300. COCO bbox metrics use maximum 100 detections per image/category; AR small averages IoU 0.50–0.95 for the COCO small-area range. Source results at 640 are reused, not rerun. None of these data establish container recall.

Verification checks source manifest, annotation and prediction hashes, image identity and order, checkpoint hashes recorded by capture, class projection, numeric precision, NMS settings, dependency versions, and both resolutions. Implementation: `scripts/fast_detector/compare_resolution.py`. The A0 640 capture predates the explicit `nms=True` and `quantize=32` flags; its recorded `half=False`, host FP32 and YOLO11n one-to-many contract are equivalent for this comparison.

| Model | mAP50–95, 640 → 320 | Δ pp | AR small, 640 → 320 | Δ pp |
|---|---:|---:|---:|---:|
| A0 | 27.96% → 15.80% | −12.17 | 31.58% → 11.48% | −20.10 |
| B0 | 21.95% → 12.22% | −9.73 | 26.33% → 8.31% | −18.02 |

Both lose considerable small-object recall. The 320×320 CM5 speed data do not justify selecting 320 as the final resolution. A 416×416 comparison is a useful intermediate check. Per-image predictions and per-class metrics: `results/fast-detector-a0-b0-a320-20261201-01/{A0,B0}/`. Verification output `verified-resolution.json` SHA-256 `8b2e437de737ed5bfa5b80a197e65028730210d1dcc095e65e9c425e6ac22ca0`. All 10 Fast Detector unit tests passed.

```bash
export PYTHONDONTWRITEBYTECODE=1
root=results/fast-detector-a0-b0-a320-20261201-01
b0=results/fast-detector-b0-a-nms-20261201T162403Z-imac
python3 scripts/fast_detector/compare_resolution.py \
  --manifest results/fast-detector-dataset-a-coco-val2017-20261201-01/manifest.json \
  --a0 "$root/A0" results/fast-detector-a0-a-pytorch-20261201-01 \
  results/fast-detector-a0-a-common21-metrics-20261201-02/metrics.json \
  --b0 "$root/B0" "$b0" "$b0/common21-metrics/metrics.json"
```

For the three-way comparison, append
`--intermediate results/fast-detector-a0-b0-a416-20261201-01`.
This verifies the 416 capture against the two saved resolutions and reports differences in percentage points.

## 416×416 follow-up

| Model / metric | 320 | 416 | 640 | 416 vs 320 | 416 vs 640 |
|---|---:|---:|---:|---:|---:|
| A0 mAP50–95 | 15.80% | 20.59% | 27.96% | +4.80 pp | −7.37 pp |
| A0 AR small | 11.48% | 18.47% | 31.58% | +6.99 pp | −13.11 pp |
| B0 mAP50–95 | 12.22% | 16.05% | 21.95% | +3.83 pp | −5.91 pp |
| B0 AR small | 8.31% | 15.04% | 26.33% | +6.73 pp | −11.29 pp |

416 improves both metrics over 320, but neither model comes within two percentage points of its corresponding 640 mAP50–95 on this subset. The 416 measurements are host quality only; CM5 latency, NCNN real-image parity and container recall are not established. Evidence: `results/fast-detector-a0-b0-a416-20261201-01/{A0,B0}/` (raw predictions and per-class scores), and `verified-resolution.json` SHA-256 `75f502d7c81167ffb11a23beaa8fe16d2f1a119c815fa2fb739577d298810bad`. The expanded verifier test suite passed **11 tests**.
