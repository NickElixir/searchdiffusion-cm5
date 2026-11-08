# M2 — YOLOE-26n-seg Variable-N on Raspberry Pi CM5

## Status

**Functional validation: PASS**

**Production qualification: INCOMPLETE**

M2 implements fixed-vocabulary object detection and instance
segmentation using dynamic text embeddings supplied to ONNX Runtime.

No PyTorch or Ultralytics installation is required on CM5.

## Hardware and runtime

- Device: Raspberry Pi Compute Module 5
- CPU: 4x Cortex-A76
- Runtime: ONNX Runtime CPUExecutionProvider
- Model: YOLOE-26n-seg Variable-N
- Input: RGB FP32, 1x3x640x640
- Vocabulary input: FP32, 1xNx512
- Tested N: 1, 2, 7
- Recommended intra-op threads: 2
- Confidence threshold: 0.10
- NMS IoU threshold: 0.70
- Maximum detections: 300

## M2.4 — Dynamic vocabulary and NumPy NMS

Detection counts:

| Vocabulary | Detections |
| --- | ---: |
| N=1 | 3 |
| N=2 | 5 |
| N=7 | 9 |
| N=2 repeated | 5 |

Repeated N=2 inference produced identical raw predictions:
maximum absolute difference = 0.

Result: PASS.

## M2.5 — CPU thread benchmark

Mean inference latency (ms):

| CPU threads | N=1 | N=2 | N=7 |
| --- | ---: | ---: | ---: |
| 1 | 591.3 | 590.9 | 591.8 |
| 2 | 405.5 | 404.9 | 409.2 |
| 4 | 405.1 | 415.6 | 418.7 |

Recommended configuration: 2 threads.

Four threads did not provide a consistent throughput benefit.

## M2.6–M2.8 — Segmentation and reference parity

- N=7: 9 detections, 9 nonempty masks
- NumPy/OpenCV masks vs Ultralytics process_mask:
  - Mean mask IoU: 1.000000
  - Minimum mask IoU: 1.000000
  - Mismatched pixels: 0

ONNX vs PyTorch checkpoint:

- Matched detections: 9/9
- Unmatched PyTorch detections: 0
- Minimum bounding-box IoU: 0.99424958
- Maximum confidence difference: 0.00000155
- Minimum mask IoU: 1.000000

These comparisons used one reference image and N=7.

Result: PASS for the tested input.

## M2.9 — Detection pipeline, 45 images

Configuration: N=7, 2 CPU threads.

| Stage | Mean ms | P95 ms |
| --- | ---: | ---: |
| Preprocessing | 6.06 | 9.08 |
| ONNX inference | 401.13 | 402.64 |
| NumPy NMS | 1.03 | 1.45 |
| Total | 408.21 | 411.55 |

- Throughput: 2.45 FPS
- Total detections: 240
- Masks excluded from timing
- JPEG decoding excluded from timing

Result: PASS.

## M2.10 — Full segmentation pipeline, 45 images

Configuration: N=7, 2 CPU threads.

| Stage | Mean ms | P95 ms |
| --- | ---: | ---: |
| JPEG decode + preprocessing | 69.09 | 143.65 |
| ONNX inference | 389.19 | 402.94 |
| NumPy NMS | 0.93 | 1.28 |
| Sequential masks | 16.82 | 42.86 |
| Chunked masks | 15.49 | 39.66 |
| Full pipeline, chunked | 474.70 | 529.06 |

- Throughput: 2.11 FPS
- Peak process RSS: 659.13 MiB
- Total detections: 240
- Nonempty masks: 240
- Sequential/chunked masks: pixel-identical on all 45 images

The chunked implementation still resizes masks individually
using OpenCV; it is not fully vectorized.

Result: PASS.

## M2.11 — Original-coordinate masks

Reference image resolution: 1024x683.

- Bounding boxes in valid coordinates: 9/9
- Nonempty native-resolution masks: 9/9
- Mean IoU, rescaled binary vs native masks: 0.987553
- Minimum IoU: 0.983226

For native-resolution segmentation, prefer reconstructing
mask logits with letterbox-aware scaling before thresholding.

The independent NumPy/OpenCV native-resolution implementation
has not yet been qualified against process_mask_native.

## Known limitations

1. No ground-truth detection or segmentation accuracy evaluation.
2. No independent NumPy/OpenCV parity test for native-resolution masks.
3. No long-duration thermal or throttling qualification.
4. No real CSI-camera streaming benchmark.
5. No integration into the shared perception/SLAM pipeline.
6. No concurrent M1+M2 scheduling qualification.
7. The benchmarks are sequential single-process experiments.
8. Model artifacts, vocabulary files, and source images are
   required separately for reproduction.

## Engineering decision

Use ONNX Runtime with two intra-op CPU threads as the initial
M2 baseline.

Prefer scheduled or event-triggered M2 execution alongside
the faster M1 detector. Concurrent execution requires its
own latency, memory, and thermal measurements.

M2 is functionally validated for the tested configurations,
but is not yet production-qualified.

## Reproducibility

CM5 scripts: `scripts/m2/`

CM5 reports:
`results/dynamic_vocabulary/m2_validation/`

Mac reference parity scripts: `scripts/m2/`

Mac reference reports:
`results/m2_mask_parity/`

Required ONNX model:
`results/dynamic_vocabulary/e2_12/yoloe26n_variable_n_v2.onnx`

Required N=7 vocabulary:
`models/yoloe26n/seven_classes_26n.npz`

Reference PyTorch checkpoint:
`yoloe-26n-seg.pt`
