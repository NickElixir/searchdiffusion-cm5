# M4.2 — ONNX Runtime operator profile on CM5

## Setup and identity

FP32 YOLOE-26n-seg Variable-N, SHA-256 `c2147ccf44bec1996a1ab4a0adf42dc10335e86f0275bbf1eacdea428a2e3518`, ONNX opset 17, ORT 1.31.0, CPUExecutionProvider, `ORT_ENABLE_ALL`, intra/inter threads 2/1. The CM5 model hash matches M4.1 exactly. Inputs: `images` FP32 `[1,3,640,640]`, `text_embeddings` FP32 `[1,num_classes,512]`; outputs: `predictions` `[1,prediction_channels,8400]`, `prototypes` `[1,32,160,160]`. All 45 image hashes and the N=7 vocabulary hash were matched against M4.1 before execution.

The original graph contains 650 nodes: Conv 117, ConvTranspose 1, MatMul 4, Einsum 3, Softmax 2, ReduceL2 2, Sigmoid 100, Mul 124, Add 36, and other shape/elementwise operations. No Gemm, QuantizeLinear or DequantizeLinear nodes are present. Static node counts are **not** runtime invocation counts. Optimizations produce executed operators such as QuickGelu, FusedConv and FusedMatMul; these are reported as ORT names without assuming a one-to-one mapping to original nodes. The graph has attention-related MatMul/Softmax/Einsum and normalization-related ReduceL2, but stage names alone do not establish their precise roles.

## Measurement and correctness

Five warmup runs and session initialization are excluded from aggregation; all 45 measured runs are included. Only ORT `Node` events ending in `_kernel_time` within each measured `model_run` span are aggregated. Times are **elapsed kernel event durations**, not process CPU time; they can include thread scheduling and profiling overhead. Their sum is not guaranteed to equal wall-clock inference, particularly with parallel execution. ONNX Runtime built-in profiling is enabled for the session; image decoding and preprocessing are outside the timed inference call.

M4.1 unprofiled mean inference was 389.11 ms; profiled mean was **408.79 ms** (p50 409.20, p95 425.28), a measured difference of **+5.06%**. This is an apparent profiling overhead, not an isolated causal estimate: the runs were separate, and temperatures/conditions differed. The aggregated kernel event duration averaged **405.14 ms per image**, versus 408.79 ms measured inference wall time; do not assume those quantities must match. Maximum sampled temperature was **84.25 °C**, CPU0 reported 2400 MHz in samples. M4.1 peaked at 81.5 °C; 0.2 s samples can miss brief spikes, and power warnings remain unverified because `vcgencmd` could not open `/dev/vcio`. A previous run reached 85.9 °C. Do not treat this run as a sustained, thermally unrestricted peak.

Output comparison against saved M4.1 references: 240 detections; maximum absolute box and confidence differences **0**; masks **bit-identical**, minimum mask IoU **1.0**. This verifies profiling did not change observed outputs for these 45 images, not ground-truth quality.

## Executed operator groups

Percentages use the sum of measured kernel event durations. Counts are kernel invocations over 45 images, excluding warmups.

| ORT operator | Total ms | % kernel time | Invocations | Mean per image ms |
|---|---:|---:|---:|---:|
| Conv | 11086.4 | 60.81% | 4995 | 246.37 |
| Einsum | 2708.7 | 14.86% | 135 | 60.19 |
| QuickGelu | 2512.9 | 13.78% | 4455 | 55.84 |
| ConvTranspose | 623.3 | 3.42% | 45 | 13.85 |
| Concat | 559.8 | 3.07% | 1260 | 12.44 |
| Add | 189.9 | 1.04% | 945 | 4.22 |
| Split | 155.2 | 0.85% | 540 | 3.45 |
| Resize | 131.4 | 0.72% | 180 | 2.92 |
| FusedMatMul | 105.7 | 0.58% | 180 | 2.35 |
| FusedConv | 81.5 | 0.45% | 270 | 1.81 |
| Softmax | 32.0 | 0.18% | 90 | 0.71 |
| MaxPool | 10.2 | 0.06% | 135 | 0.23 |

## Twenty highest cumulative-duration nodes

Every node below executed 45 times. Mean is per execution/inference; total is across the 45 measured images.

| # | Executed ORT node | Operator | Total ms | Mean ms |
|---:|---|---|---:|---:|
| 1 | `/model.23/cv4.0/Einsum` | Einsum | 2254.1 | 50.09 |
| 2 | `/model.23/proto/cv2/conv/Conv` | Conv | 1520.1 | 33.78 |
| 3 | `/model.23/cv3.0/cv3.0.2/Conv` | Conv | 747.1 | 16.60 |
| 4 | `/model.23/proto/upsample/ConvTranspose` | ConvTranspose | 623.3 | 13.85 |
| 5 | `/model.2/cv2/conv/Conv` | Conv | 480.0 | 10.67 |
| 6 | `/model.1/conv/Conv` | Conv | 461.3 | 10.25 |
| 7 | `/model.3/conv/Conv` | Conv | 445.4 | 9.90 |
| 8 | `/model.23/proto/cv3/conv/Conv` | Conv | 400.0 | 8.89 |
| 9 | `/model.5/conv/Conv` | Conv | 395.2 | 8.78 |
| 10 | `/model.0/conv/Conv` | Conv | 383.5 | 8.52 |
| 11 | `/model.23/cv4.1/Einsum` | Einsum | 380.7 | 8.46 |
| 12 | `/model.23/proto/cv1/conv/Conv` | Conv | 379.5 | 8.43 |
| 13 | `/model.23/proto/feat_fuse/conv/Conv` | Conv | 376.5 | 8.37 |
| 14 | `/model.16/cv1/conv/Conv` | Conv | 325.7 | 7.24 |
| 15 | `/model.2/cv2/act/Mul/QuickGeluFusion/` | QuickGelu | 321.9 | 7.15 |
| 16 | `/model.23/proto/cv2/act/Mul/QuickGeluFusion/` | QuickGelu | 293.6 | 6.52 |
| 17 | `/model.0/act/Mul/QuickGeluFusion/` | QuickGelu | 292.4 | 6.50 |
| 18 | `/model.2/cv1/conv/Conv` | Conv | 245.1 | 5.45 |
| 19 | `/model.4/cv2/conv/Conv` | Conv | 242.3 | 5.38 |
| 20 | `/model.23/cv5.0/cv5.0.0/conv/Conv` | Conv | 215.5 | 4.79 |

## Quantization readiness — analysis only

- **Candidates for measurement:** Conv dominates (60.81% of measured kernel durations; another 0.45% is reported as FusedConv). Start by examining a **selective static INT8 PTQ experiment on a limited set of Conv-heavy backbone/neck nodes**, leaving vocabulary-sensitive detection and segmentation outputs in FP32 initially. Calibrate using representative, held-out deployment images and test N=1/2/7 plus full box, confidence and mask quality. Operator selection and boundaries must be validated against the actual quantizer's generated graph and Cortex-A76 CPUExecutionProvider kernel support. This is a proposal, not evidence of a speedup.
- **Investigate:** the first executed Einsum alone averages 50.09 ms and all Einsum 14.86% of measured kernel durations; QuickGelu contributes 13.78%, while ConvTranspose is 3.42%. Their quantized support, runtime implementation and relationship to graph outputs need direct inspection. Quantizing Conv alone may leave these costly FP32 operations untouched. Profiling indicates bottlenecks, not why they are slow.
- **Likely FP32 initially:** dynamic-vocabulary embedding/similarity path, normalization/Softmax and segmentation mask reconstruction, until compatibility and accuracy are demonstrated. N=7 results do not prove behavior or speed for N=1/2 or arbitrary N.
- **Costs beyond core INT8 kernels:** added Q/DQ and layout conversions at mixed-precision boundaries, memory bandwidth, activation functions and mask postprocessing can erase gains. The current FP32 graph has no Q/DQ, so no Q/DQ overhead has been measured. ARM Cortex-A76 instruction/kernel availability and ORT version must be checked empirically; neither operator coverage nor acceleration is guaranteed.

Compared with an unrestricted whole-model attempt, selective static Conv PTQ is recommended as the first future experiment because measured Conv cost is dominant and it can limit exposure of sensitive dynamic head/segmentation paths. Dynamic INT8 would avoid calibration but its usable Conv kernels and CPU performance here are unverified; do not assume a benefit. This milestone did **not** quantize, export or alter any model.

## Reproduce

The CM5 environment did not have the optional `onnx` package; graph metadata was generated on the development machine, then checked against the model hash on CM5. No packages were installed on CM5. On a machine with `onnx`, generate a fresh metadata path:

```bash
python scripts/m4/inspect_onnx_graph.py \
  --model /path/to/yoloe26n_variable_n_v2.onnx --output /path/to/new-graph.json
```

Copy the metadata and scripts to an isolated CM5 directory. Then use the same artifacts and a **new, nonexistent** output directory:

```bash
PY="$HOME/projects/searchdiffusion-yoloe/.venv-yoloe/bin/python"
BASE="$HOME/projects/searchdiffusion-yoloe"
"$PY" scripts/m4/profile_onnx_ops.py \
  --model "$BASE/results/dynamic_vocabulary/e2_12/yoloe26n_variable_n_v2.onnx" \
  --vocab "$BASE/models/yoloe26n/seven_classes_26n.npz" \
  --images "$HOME/projects/searchdiffusion-cm5/data/benchmark_v1/images" \
  --baseline "$HOME/projects/m4-fp32-baseline.fV0enG2w/n7" \
  --graph-info /path/to/graph.json --output /path/to/new-profile-directory
```

The script validates artifact hashes and M4.1 image order, compares boxes/scores/masks, and writes `operator-profile.json` and the full ORT trace. The compact machine-readable report and ~15 MiB trace for this run are stored outside Git in `results/m4/cm5-ort-profile-McwV41Wp/`, with a remote copy under `~/projects/m4-operator-profile.McwV41Wp/profile-n7/`. The graph metadata is `results/m4/onnx-graph-c2147ccf.json`. Keep the M4.1 `report.json` and `masks.npz` when moving the baseline; they are not Git-tracked. `python -m unittest discover -s tests/m4 -v` checks parsing, warmup/event exclusion and the M4.1 output contract.
