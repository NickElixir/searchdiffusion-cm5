# YOLOE-26n Dynamic Vocabulary — E2.11 / E2.12

Date: 2026-11-02

## Objective

Validate dynamic open-vocabulary object detection on Raspberry Pi CM5
using ONNX Runtime and externally supplied text embeddings.

## Model

- Base checkpoint: yoloe-26n-seg.pt
- Runtime: ONNX Runtime CPU
- Input image: float32 [1, 3, 640, 640]
- Text embeddings: float32 [1, N, 512]
- Predictions: [1, 36 + N, 8400]
- Mask prototypes: [1, 32, 160, 160]
- ONNX opset: 17

## Key implementation details

Prepared text embeddings from save_prompt_embeddings() must not be
transformed by reprta a second time.

The export wrapper uses torch.nn.Identity() for head.reprta.

The original YOLOE forward_head() uses self.nc in reshape operations.
For Variable-N export, class scores are flattened across spatial axes
with flatten(2), preserving the runtime class dimension N.

The installed Ultralytics source is not modified on disk.

## E2.11 — Fixed N=2, Dynamic Embeddings

Validated on MacBook Air M1 and Raspberry Pi CM5.

One ONNX Runtime session supports vocabulary switching A -> B -> A.

CM5 results:
- A1: 515.4 ms, 5 detections
- B: 510.3 ms, 0 detections
- A2: 506.2 ms, 5 detections
- A1 vs A2 maximum difference: 0.0
- Temperature after test: 54.3 C
- Throttling: 0x0

## E2.12 — Variable N

Validated on MacBook Air M1 using one ONNX Runtime session.

- N=1: predictions [1, 37, 8400] — PASS
- N=2: predictions [1, 38, 8400] — PASS
- N=7: predictions [1, 43, 8400] — PASS
- N=2 again: identical predictions — PASS

Maximum class-score difference vs PyTorch: 5.60e-6.
Maximum mask-prototype difference: 1.15e-4.

## Detection parity

N=2:
- ONNX detections: 5
- PyTorch detections: 5
- Minimum matched bounding-box IoU: 0.999120
- Maximum confidence difference: 1.95e-6

N=7:
- ONNX detections: 9
- PyTorch detections: 9
- Minimum matched bounding-box IoU: 0.994249
- Maximum confidence difference: 1.55e-6

## Validation status

PASS:
- Dynamic text embeddings in ONNX Runtime
- Variable number of classes N=1,2,7 on MacBook
- Numerical parity against PyTorch
- Detection parity with NMS for N=2 and N=7
- Fixed-N Dynamic ONNX v2 on Raspberry Pi CM5

NOT YET VALIDATED:
- Variable-N ONNX on Raspberry Pi CM5 — validated in E2.12.7
- Sustained inference performance
- Simultaneous execution with SLAM
- ROS 2 integration
- Live CSI camera with Variable-N ONNX

## Next steps

1. Validate Variable-N ONNX on CM5.
2. Preserve reproducible export and parity scripts.
3. Design a ROS 2 perception package supporting fixed and open vocabulary.
4. Integrate segmentation output with semantic mapping.

## E2.12.7 — Variable-N ONNX on Raspberry Pi CM5

- Status: PASS
- One ONNX Runtime InferenceSession for N=1,2,7,2
- ONNX Runtime version: 1.31.0
- Session initialization: 137.034 ms
- Repeated N=2 predictions: maximum absolute difference 0.0

| Profile | Detections | Median inference |
|---|---:|---:|
| N=1 | 3 | 504.9 ms |
| N=2 | 5 | 505.0 ms |
| N=7 | 9 | 505.4 ms |
| N=2 again | 5 | 505.1 ms |

- Before: `{'temperature': "temp=48.8'C", 'throttled': 'throttled=0x0'}`
- After: `{'temperature': "temp=53.8'C", 'throttled': 'throttled=0x0'}`
- Scope: short CPU-only inference test on one static image
- Not validated: sustained loads, live CSI, end-to-end latency, ROS 2

Raw measurements: `results/dynamic_vocabulary/e2_12/cm5_benchmark.json`
