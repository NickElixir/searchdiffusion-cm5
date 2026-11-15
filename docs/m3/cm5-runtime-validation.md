# M3.12 CM5 FP32 validation — 2026-11-15

## Environment and scope

CM5, Ubuntu 24.04 ARM64, Python 3.12.3, NumPy 2.2.4, OpenCV 5.0.0, ONNX Runtime 1.31.0 CPUExecutionProvider, ftfy 6.3.1, regex 2026.11.8. Validation used `/home/admin/projects/m312-validation.ohjOi5EZ`, an isolated copy of the M3 source/tests plus M2 preprocessing and postprocessing. Models, BPE, tokenizer and reference embeddings were read from `/home/admin/projects/searchdiffusion-yoloe`; benchmark images from `/home/admin/projects/searchdiffusion-cm5/data/benchmark_v1/images`. Existing repositories and caches were not changed. Commands and paths are in `runtime-vocabulary.md`. No model was exported or downloaded.

## Functional results

- 13 unit tests passed on CM5, including subprocess errors, timeout, invalid output, ordering, duplicate names, concurrent snapshots and imports.
- Real `validate_runtime.py`, with `torch`, `ultralytics`, and `clip` imports blocked in both detector and subprocesses: PASS. N=7→2→1→2, repeated cached vocabulary, reorder/duplicates, N=8 partial miss (7 hits/1 miss), controlled subprocess failure and rollback, exact name mapping and mask shape all passed. Detector session initialized once.
- N=7 reference image: 9 detections, M2 detection class IDs and scores/boxes within `atol=1e-4` and box `atol=1e-2, rtol=1e-4`; aggregate mask IoU **1.0**.
- Separate real-worker reference `vocabulary_a.npz`: N=2→1→2 gave **5→3→5** detections; class IDs, boxes and scores matched M2 at the same tolerances; aggregate mask IoU **1.0** each time. Warm requests had 1/0 and 2/0 hits/misses.
- Concurrent benchmark completed without failed prediction calls; snapshot mappings were verified. No remaining worker process or temporary vocabulary directory was found immediately afterwards. Test results cover selected inputs, not ground-truth quality, native-coordinate masks or long-duration reliability.

## Benchmark

FP32 640×640, two detector intra-op threads, one inter-op; worker 1/1. Conf 0.10, IoU 0.70. Five warmups before each stable phase. Detection and segmentation timing excludes JPEG decode and includes preprocessing and M2 postprocessing. Primary run uses the same 45 images as M2, N=7. The during-update series repeatedly uses the first image (not all 45), detection-only, and starts/finishes calls across the update boundary, so FPS is reciprocal of average overlapping call latency, not a streaming frame-drop measurement. Counts are small; p95 is indicative only.

| Detection, 45-image run | Before | During partial update | After |
|---|---:|---:|---:|
| FPS | 2.52 | 1.64 | 2.23 |
| p50 ms | 396.7 | 577.6 | 446.2 |
| p95 ms | 399.7 | 795.6 | 472.6 |
| Calls | 45 | 7 | 45 |
| RSS | not sampled | 637.4 MiB combined peak, 429.4 MiB worker peak | 208.8 MiB after update |
| Temperature at phase end | 78.75 °C | 84.25 °C | 85.35 °C |
| CPU0 reported frequency | 2400 MHz | 2400 MHz | 2400 MHz |

Segmentation before: 2.36 FPS, mean 424.1 ms, p50 419.2 ms, p95 462.5 ms; after: 1.99 FPS, mean 501.5 ms, p50 498.4 ms, p95 539.4 ms. Both phases had 240 detections. The prior M2 detection-only baseline was 2.45 FPS and 240 detections with the same resolution, N, thresholds and 45 images; segmentation M2.10 includes JPEG decoding unlike this run and is not directly comparable. Counts are not detection-quality evaluation.

Concurrent warm update: 0.986 s, 7 hits/0 misses, 2 calls, 1.80 FPS, p50 555.3 ms, p95 573.7 ms, sampled combined/worker peak 276.6/68.6 MiB. Partial: 3.918 s, 7/1, 7 calls, 1.64 FPS, sampled 637.4/429.4 MiB. Cold: 6.527 s, 0/7, 11 calls, 1.66 FPS, sampled 638.4/429.6 MiB. No failures in these calls; post-update checks in the repeated run verified publication of the new names. The initial sequential cold update took 3.401 s.

A separate ten-image repeat after the device became hotter measured before/after detection FPS 2.18/2.03, segmentation 2.06/1.88, partial concurrent FPS 1.60, and partial update 3.906 s. Detector RSS after stable detection was 204.3 MiB before and 238.6 MiB after; sampled combined/worker peaks during partial update were 649.6/430.3 MiB. The repeat hit 85.9 °C. Raw JSON from these runs was retained locally under `/tmp/opencode/m312-cm5-benchmark*.json`, not in Git; rerun commands regenerate it on stdout.

Temperature and frequency are point samples, not continuous traces. The sysfs firmware throttled field returned `0` before/after, while `vcgencmd get_throttled` could not open `/dev/vcio`; power/throttle status was not independently confirmed. High temperatures and different start temperatures prevent attribution of before/after slowdown solely to runtime updates. `/proc` RSS is sampled and shared pages can be counted twice; worker `ru_maxrss` values after the detector ran showed inherited high-water behavior and must not be interpreted as actual worker-only peak. No power/thermal configuration was changed.

## Status

**Functional M3.12: PASS for tested scenarios on CM5.** FP32 performance baseline recorded with thermal and sampling caveats. This does not establish real-camera drop rates, ground-truth quality, native-resolution mask parity, or sustained thermally stable deployment performance. No Git commit was created.
