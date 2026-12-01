# Y0.6/Y0.7 — ONNX Runtime FP32 at 320×320

The comparison uses the same two checkpoints as the archived [NCNN pilot](FAST_DETECTOR_CM5_PILOT.md), with fresh static ONNX exports (batch 1, opset 17, CPU FP32, no embedded NMS or simplification). Outputs are dense decoded xywh in input pixels with class probabilities: `[1,84,2100]` for A0, `[1,369,2100]` for B0. Both passed `onnx.checker` and the synthetic input comparison with PyTorch on iMac:

| Model | Max box difference (px) | Max score difference |
|---|---:|---:|
| A0 | 0.000946 | 1.36e-7 |
| B0 | 0.001663 | 1.39e-7 |

Artifacts, export settings, hashes and raw parity arrays: `results/fast-detector-cm5-ort320-20261201-01/export-{A0,B0}/`. The runtime adapter reproduced both host ORT tensors exactly. Thirteen Fast Detector tests passed. The updated verifier also rechecked both saved NCNN 100-frame runs; NCNN was not rerun.

The ORT CM5 protocol reuses the same physical device, Dataset C order, watchdog, Python executable, NumPy/Pillow and preprocessing/postprocessing as NCNN. Existing ORT 1.31.0 is made available via a package-only link in the new experiment directory; no device installation or configuration change. ORT uses only `CPUExecutionProvider`, sequential execution, two intra-op and one inter-op thread, graph optimizations enabled. Both protocols exclude five warmup frames and time decode, preprocessing, backend input/forward/output, postprocessing, and the full file pipeline. A single block compared against a saved block is not a sustained or order-balanced comparison.

## Verified CM5 results

All 11 staged file hashes matched. Each ARM64 smoke test passed against the iMac PyTorch tensors (maximum coordinate error A0 0.00055 px, B0 0.00226 px). Both 100-frame runs completed with no watchdog cleanup errors; 309 telemetry samples recorded no throttle flags, with a peak of 58.95 °C.

| Model | Inference FPS NCNN → ORT | Full pipeline FPS NCNN → ORT | Pipeline p95 NCNN → ORT |
|---|---:|---:|---:|
| A0 | 14.27 → 18.67 | 11.86 → 15.06 (+27.0%) | 92.91 → 73.88 ms |
| B0 | 13.56 → 17.65 | 10.78 → 13.71 (+27.2%) | 100.80 → 80.01 ms |

FPS in the table is the reciprocal of arithmetic mean latency. Actual file-loop throughput with log writes was 15.02 FPS (A0) and 13.69 FPS (B0). A0 crossed the preliminary 15 FPS target in this short run, not the 25–30 FPS objective. ORT is the stronger backend candidate for further controlled testing; this does not select a detector or quantify sustained/ROS throughput or plastic-container recall.

Raw per-frame timing and guard logs are stored in `results/fast-detector-cm5-ort320-20261201-01/`; `backend-comparison.json` is derived from the verified NCNN and ORT evidence. Recompute the backend deltas with:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/fast_detector/compare_cm5_backends.py \
  --ncnn results/fast-detector-cm5-ncnn320-20261201-01 \
  --ort results/fast-detector-cm5-ort320-20261201-01
```

## Real-frame ONNX/PyTorch parity

The first 60 rows of the already stratified Dataset A manifest were selected before running models. At 320×320 on the iMac, both backends received the same OpenCV-decoded, letterboxed FP32 tensor and used the same class-aware Ultralytics NMS (0.001 confidence floor, 0.70 IoU, 300 detections maximum) and inverse coordinate mapping. This parity test is not a reenactment of the Pillow-based CM5 timing pipeline. COCO bbox metrics use the same 21-class projection and source boxes.

| Model | Dense output within tolerance | Worst box / score error | Same post-NMS count / class sequence | mAP50–95 PyTorch → ORT | AR small PyTorch → ORT |
|---|---:|---|---:|---:|---:|
| A0 | 60/60 | 0.003754 px / 2.25e-5 | 60/60 / 57/60 | 10.94% → 10.94% | 9.85% → 9.85% |
| B0 | 60/60 | 0.006669 px / 2.62e-5 | 60/60 / 56/60 | 9.47% → 9.47% | 7.33% → 7.33% |

Both ΔmAP50–95 and ΔAR small were exactly 0 pp (also ΔmAP50 = 0 pp). Raw dense tolerances were `rtol=1e-4` with `atol=.01` for boxes and `.0001` for scores; post-NMS identity is not claimed. Data and run commands: `results/fast-detector-real-ort-parity-20261201-01/{A0,B0}/`, including `per-image-differences.json`, both raw prediction JSONLs, per-class COCO metrics, and `parity-summary.json`. Thirteen unit tests passed. This does not establish ARM64 real-frame parity, full Dataset A equivalence, box recall or ROS throughput.

## CM5 ORT thread scaling

The four new blocks reused the exact ONNX files, Dataset C order, runtime, warmup and watchdog from the 2-thread pair. Execution order: A0/1, B0/1, B0/4, A0/4. The 2-thread pair is archived, not rerun or counterbalanced against these blocks.

| Model | Intra-op threads | Inference FPS | Pipeline FPS | Pipeline p95 |
|---|---:|---:|---:|---:|
| A0 | 1 | 11.80 | 10.23 | 104.99 ms |
| A0 | 2 | 18.67 | 15.06 | 73.88 ms |
| A0 | 4 | 20.96 | 16.43 | 67.03 ms |
| B0 | 1 | 11.69 | 9.81 | 109.48 ms |
| B0 | 2 | 17.65 | 13.71 | 80.01 ms |
| B0 | 4 | 20.49 | 15.22 | 72.87 ms |

Four threads improved mean-derived pipeline FPS by 9.1% (A0) and 11.0% (B0) over the archived 2-thread blocks. Actual 4-thread file-loop throughput with log writes was 16.38 and 15.19 FPS, at about 395% CPU on a one-core scale for both. Four threads gave the highest standalone throughput but may leave little CPU for the camera and ROS; retain 2 and 4 for joint validation. This is not a sustained or order-balanced result.

All 11 staged hashes matched. Each block passed the ARM64 smoke check and watchdog cleanup; no throttle flags were observed in 713 new telemetry samples, peak temperature 65.55 °C. Evidence: `results/fast-detector-cm5-ort320-threads-20261201-01/{t1,t4}/`; each contains `verified-pair.json` and raw `*-result/timings.jsonl`, `*-guard/telemetry.jsonl`. Verify each with `verify_cm5_ncnn_pilot.py <block-dir> --backend ort --threads <1-or-4> --manifest results/fast-detector-cm5-ncnn320-20261201-01/data/manifest.json`.

## CM5 ORT counterbalanced repeats

Two repetitions per model and thread count, at 320×320 on identical Dataset C files. The second round reverses the first. SSH consumed the launcher's input after the first successful block; remote state was checked, and only the seven untouched blocks were resumed. This introduced a pause after the first block but did not change block order or conditions within blocks.

| Round / model | Pipeline FPS, 2 → 4 | Gain | Pipeline p95, 2 → 4 |
|---|---:|---:|---:|
| r1 A0 | 15.84 → 17.28 | +9.2% | 69.93 → 65.11 ms |
| r2 A0 | 15.93 → 16.54 | +3.8% | 69.76 → 66.71 ms |
| r1 B0 | 13.65 → 15.01 | +10.0% | 80.25 → 73.55 ms |
| r2 B0 | 14.25 → 15.46 | +8.5% | 77.36 → 72.13 ms |

Four threads improved FPS and p95 in every pair, but CPU rose from ~200% to ~394–395% (100% per core). Across 800 timed frames and 1,132 telemetry samples, all guards completed cleanly and observed no throttle flags; peak temperature was 67.75 °C. Verification checked hashes, frame order, latency summaries, and actual block order using guard timestamps. The maximum measured gain is not a sustained or ROS result. Keep both thread settings for joint camera validation.

Evidence: `results/fast-detector-cm5-ort320-repeat-20261201-01/verified-repeats.json`, plus `r{1,2}/t{2,4}/*-result/timings.jsonl` and `*-guard/telemetry.jsonl`. Recheck with `verify_ort_thread_repeats.py <evidence-root> --manifest results/fast-detector-cm5-ncnn320-20261201-01/data/manifest.json`.
