# Y0.2 and Y0.6 — A0/B0 host evidence

## Dataset A, common 21 classes (640×640 CPU FP32)

Same 240 COCO val2017 images and annotations, native one-to-many inference with class-aware NMS (confidence floor 0.001, IoU 0.70, maximum 300 native detections). Evaluation uses the same class projection and COCO bbox metrics. Native candidate caps can still affect the two models differently. This is subset evidence, not full-dataset or container accuracy.

| Model | mAP50 | mAP50–95 | AR small | Micro recall (IoU 0.50, confidence 0.25) |
|---|---:|---:|---:|---:|
| A0 YOLO11n | 42.00% | 27.96% | 31.58% | 343/1,100 (31.18%) |
| B0 YOLO26n | 34.36% | 21.95% | 26.33% | 290/1,100 (26.36%) |

B0 `results/fast-detector-b0-a-nms-20261201T162403Z-imac/common21-metrics/metrics.json`; frozen predictions SHA-256 `ac6f2c1a06b02c863a8e95e46f1f5bcb913f37fb5baab721ace7dadedc4621b8`, 52,505 detections over 240 images. [A0 evidence](FAST_DETECTOR_A0_BASELINE.md). B0 trails A0 here; this does not select a winner or say which model detects plastic containers. The 2 pp guideline in §25 is for optimization against the same reference model, not an automatic A0/B0 rejection criterion.

## NCNN host smoke at 320×320

`scripts/fast_detector/export_ncnn_pilot.py`, Ultralytics 8.4.180, PNNX 20260526 and NCNN 1.0.20261020. FP32 storage (`fp16=0` export) and CPU FP32 runtime (FP16 options disabled), two threads. Synthetic input cropped identically from the saved Y0.1 tensor. External NMS; parity is on dense tensors **before NMS**, not on real-image detections.

| Variant | Run directory under `results/` | NCNN output (restored batch axis) | Max abs. xywh error | Max abs. probability error |
|---|---|---|---:|---:|
| A0 | `y06-a0-ncnn320-20261201T162635Z-imac` | `[1,84,2100]` | 0.001648 px | 2.15e-8 |
| B0 | `y06-b0-ncnn320-20261201T162617Z-imac` | `[1,369,2100]` | 0.001656 px | 7.08e-8 |

Both pass elementwise `allclose` (boxes `atol=0.01`, scores `atol=1e-4`, both `rtol=1e-4`). `parity.json` holds output contracts, class names and exported artifact SHA-256 values; `parity_arrays.npz` and `export_config.json` hold arrays, commands and versions. Neither the 640-pixel quality results nor the synthetic parity test establishes 320-pixel quality or CM5 throughput. ONNX, real-image export parity, guarded CM5 benchmark and independent verification of the benchmark protocol remain pending.
