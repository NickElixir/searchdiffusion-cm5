# Y0.7 — CM5 NCNN FP32 320×320 pilot protocol

The bounded comparison uses A0 then B0 at 320×320 and two NCNN threads on the physical CM5, using the existing project virtual environment. Both run five warmup images and the same 100 Dataset C files in manifest order. The pair is a short pilot, not a sustained or order-balanced comparison.

- Use the SSH alias `drone` and a new remote directory; do not install dependencies or change CM5 configuration. Verify the transferred package with `sha256sum --strict -c SHA256SUMS`. The worker also verifies model artifacts against host parity hashes and checks all Dataset C image identities.
- Use the existing `safety_v5.py` guard unmodified for each worker. Required telemetry and guard cleanup are fail-closed. A stage verification failure, smoke mismatch, safety abort or unknown transport outcome stops the pair. Do not retry an uncertain remote execution until process state is verified.
- Before warmup, compare one ARM64 raw output with the iMac PyTorch tensor (box `atol=.01`, score `atol=.0001`, both `rtol=.0001`). Require successful blob extraction, channel count, finite FP32 output, and no Vulkan, FP16, or INT8 runtime options.
- Each frame times JPEG decode, centered Pillow bilinear letterbox/RGB normalization, NCNN extractor creation/input/extraction, and output validation/argmax/class-aware NMS. NMS uses score ≥0.25, suppresses within class at IoU >0.70, and emits up to 300 results. Initialization, warmup, artifact hashes, rendering and log writes are outside frame latency. Whole-loop FPS includes logging and is separate from reciprocal mean pipeline time. CPU is expressed as percent of one core; RSS is process high-water mark.
- Evidence: `results/fast-detector-cm5-ncnn320-20261201-01/`; preserve raw `timings.jsonl`, `smoke.json`, `summary.json`, guard telemetry and status. Recompute checks with `scripts/fast_detector/verify_cm5_ncnn_pilot.py`. Zero observed throttle flags are not proof of stable power; the cached sensor can miss transient episodes.

## Results (2026-12-01)

The CM5 verified all **116 staged file hashes**. NCNN `1.0.20260526` on ARM64 returned FP32 tensors `[84,2100]` and `[369,2100]`; iMac PyTorch comparison passed with maximum absolute box errors 0.00108 px (A0) and 0.00224 px (B0), and maximum class probability errors 1.17e-8 and 1.27e-7.

| Variant | Inference p50 / p95 | Inference FPS¹ | Pipeline p50 / p95 | Pipeline FPS¹ | End-to-end file-loop FPS² | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| A0 YOLO11n | 69.99 / 71.31 ms | 14.27 | 82.73 / 92.91 ms | 11.86 | 11.84 | 101.2 MiB |
| B0 YOLO26n | 73.52 / 74.78 ms | 13.56 | 90.50 / 100.80 ms | 10.78 | 10.77 | 130.6 MiB |

¹ Reciprocal of measured mean stage latency. ² Includes timing log writes; not camera or ROS throughput.

A0 guard sampled 176 times (50.70 °C preflight, 56.75 °C max); B0 sampled 193 times (52.90 °C preflight, 57.30 °C max). No current or historical throttle flags were observed. Both guards returned zero with no cleanup errors (`completed_unreviewed`). Local verification recomputed raw-timing hashes, sample order and latency summaries for both 100-frame blocks (`verified-pair.json`).

A0 was faster in this paired configuration, but neither met even 15 FPS for the full file pipeline. A single fixed-order pair does not establish a sustained speedup or a model decision. Next useful checks: thread scaling under the same guard, real-image quality at 320×320, and target-domain container recall. Independent review, ONNX comparison and ROS joint validation remain outstanding.

## Thread scaling follow-up (2026-12-01)

The four new blocks used the original artifact bytes, manifest, watchdog and runtime; they ran in order A0/1, B0/1, B0/4, A0/4. Each used five excluded warmup frames and 100 measured frames. The original two-thread pair was not rerun. FPS below is reciprocal mean latency.

| Model | Threads | Inference FPS | Inference p95 (ms) | Pipeline FPS | Pipeline p95 (ms) | Peak temperature |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 1 | 12.30 | 81.97 | 10.50 | 103.21 | 56.75 °C |
| A0 | 2 | 14.27 | 71.31 | 11.86 | 92.91 | 56.75 °C |
| A0 | 4 | 12.70 | 80.79 | 10.75 | 101.35 | 62.25 °C |
| B0 | 1 | 11.47 | 87.97 | 9.43 | 113.66 | 57.30 °C |
| B0 | 2 | 13.56 | 74.78 | 10.78 | 100.80 | 57.30 °C |
| B0 | 4 | 12.89 | 80.22 | 10.38 | 104.07 | 61.15 °C |

All four watchdog runs completed with no cleanup errors and no observed current or historical throttle flags (822 samples total). Raw frame timings, ARM64 smoke/parity and watchdog telemetry are under `results/fast-detector-cm5-ncnn320-threads-20261201-01/{t1,t4}/`; `verified-pair.json` in each directory records the recomputed checks. Reproduce the verification with `python3 scripts/fast_detector/verify_cm5_ncnn_pilot.py <t1-or-t4-dir> --threads <1-or-4> --manifest results/fast-detector-cm5-ncnn320-20261201-01/data/manifest.json`.

Two threads is the best observed setting for both models by full-pipeline FPS and p95. This is not a controlled estimate of the isolated thread effect: the two-thread pair was collected separately, there is one block per cell, and temperature and run order differ. Keep two threads for subsequent pilot comparisons unless repeat measurements change the ranking. No tested cell met 15 file-pipeline FPS; this does not establish ROS throughput or container recall.

## 416×416 follow-up

The 416-pixel pair uses the same Dataset C, timing stages, two threads, five excluded warmup frames and watchdog as the initial 320-pixel pair. The exports passed the iMac NCNN FP32 vs PyTorch smoke comparison: A0 output `[1,84,3549]` with max box error 0.00360 px; B0 output `[1,369,3549]` with max box error 0.00208 px. Maximum score error was 1.08e-8 for A0 and 9.32e-7 for B0. These are one synthetic input per model, not ground-truth accuracy.

Evidence root: `results/fast-detector-cm5-ncnn416-20261201-01/`; staged artifacts and checksums are under `stage/`. Use `python3 scripts/fast_detector/verify_cm5_ncnn_pilot.py results/fast-detector-cm5-ncnn416-20261201-01 --size 416 --threads 2 --manifest results/fast-detector-cm5-ncnn320-20261201-01/data/manifest.json` to verify the retrieved ARM64 results.

On CM5, all 15 staged file hashes matched. The worker checked the original Dataset C manifest and all 100 frame hashes per model. The two ARM64 smoke outputs matched the PyTorch references within tolerance (max box error A0 0.00266 px, B0 0.00175 px).

| Model | Inference FPS | Inference p95 | Full pipeline FPS | Pipeline p95 | Peak temp |
|---|---:|---:|---:|---:|---:|
| A0 | 7.95 | 126.83 ms | 6.99 | 150.94 ms | 57.85 °C |
| B0 | 8.10 | 126.48 ms | 6.78 | 155.24 ms | 59.50 °C |

Both safeguards completed with zero cleanup errors and no observed throttle flags across 587 samples. The verifier checked the original 100-frame order, timing hashes, stage boundaries and latency summaries, saved in `verified-pair.json`; each `*-result/timings.jsonl` has the raw timings. In this single paired pilot, 416 delivered roughly 41% (A0) and 37% (B0) less pipeline FPS than 320/2, in exchange for [better host accuracy](FAST_DETECTOR_RESOLUTION.md#416416-follow-up). Neither configuration reaches 15 FPS at 416. This is not a sustained or ROS result or evidence about domain recall.
