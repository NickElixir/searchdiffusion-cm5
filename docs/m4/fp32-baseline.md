# M4.1 — YOLOE-26n Variable-N FP32 baseline

This is an FP32 stage baseline, not quantization. Existing M2 preprocessing, NMS and chunked mask reconstruction are used without changing weights or detection/segmentation behavior. Model loading and five warmup inferences are outside steady-state timing. The input set is every `.jpg`, `.jpeg` and `.png` in the image directory, sorted by filename; JPEG decoding, SHA-256 computation and mask archival are excluded from the measured total. `total_ms` is wall time from preprocessing through mask reconstruction and includes output validation and timing overhead, so it need not equal the sum of stage means. FPS is 1000 / mean total latency, not camera-stream throughput. The saved 640×640 masks and boxes are in letterbox coordinates.

## Reproduction on CM5

In an isolated copy containing the M2/M3/M4 scripts, with dependencies as documented for M3:

```bash
cd /path/to/searchdiffusion-cm5-m311b
PY="$HOME/projects/searchdiffusion-yoloe/.venv-yoloe/bin/python"
BASE="$HOME/projects/searchdiffusion-yoloe"
"$PY" -m unittest discover -s tests/m4 -v
"$PY" scripts/m4/profile_fp32.py \
  --config scripts/m4/fp32_profile.json \
  --model "$BASE/results/dynamic_vocabulary/e2_12/yoloe26n_variable_n_v2.onnx" \
  --vocab "$BASE/models/yoloe26n/seven_classes_26n.npz" \
  --images "$HOME/projects/searchdiffusion-cm5/data/benchmark_v1/images" \
  --output /path/to/new-n7-output
```

`--output` must not already exist; no previous results are overwritten. Optional `--n 1` or `--n 2` uses the first N entries of the same seven-class vocabulary (not M2's separate two-class `vocabulary_a.npz`). Config specifies CPUExecutionProvider, 640×640, 2 intra-op/1 inter-op threads, N=7, thresholds 0.10/0.70 and 300 max detections. Since M2 postprocessing has fixed constants, incompatible config settings are rejected rather than silently ignored. Image, vocabulary and model SHA-256 hashes ensure the same data can be checked before future comparisons. Config, per-image stage timings, class IDs/names, confidence and boxes, environment, telemetry and summaries are in `report.json`. `masks.npz` stores bit-packed boolean masks with little bit order; reshape each array using its image's `mask_shape` after `np.unpackbits(..., bitorder='little', count=np.prod(shape))`. The report contains the mask archive SHA-256. Load archives with `allow_pickle=False`. These quality reference outputs permit later per-box/score and mask IoU comparisons; detection counts alone are not quality validation.

Temperature and CPU0 frequency are sampled every 0.2 seconds during measured frames, not continuously throughout initialization and warmup. The flag `thermally_constrained` is true if a sampled temperature is ≥85 °C; absent telemetry is reported as unknown, not a pass. Samples may miss short spikes. No CPU governor, power or thermal settings are changed. A `get_throttled` sysfs value is sampled when present, but this has not been independently validated as a complete power warning: `vcgencmd get_throttled` could not open `/dev/vcio`. Power supply status remains unresolved.

## CM5 measurement — 2026-11-15

Ubuntu 24.04 ARM64, Python 3.12.3, ONNX Runtime 1.31.0, NumPy 2.2.4, OpenCV 5.0.0; 45 M2 reference images, N=7, one pass after 5 warmups. Full machine-readable results are in the ignored local folder `results/m4/cm5-fp32-baseline-fV0enG2w/` and on CM5 under `~/projects/m4-fp32-baseline.fV0enG2w/n7/`. The portable summary, config, per-image hashes and artifact identities are retained in `docs/m4/cm5-fp32-n7-summary.json`; full per-image outputs and masks must be preserved separately if moving machines.

| Stage | Mean ms | p50 ms | p95 ms |
|---|---:|---:|---:|
| Preprocessing | 5.96 | 5.63 | 8.65 |
| ONNX inference | 389.11 | 386.19 | 403.39 |
| Detection NMS | 0.78 | 0.72 | 1.16 |
| Segmentation masks | 16.21 | 9.83 | 44.28 |
| Total, JPEG excluded | 413.51 | 409.44 | 446.50 |

Throughput: **2.42 FPS**; process high-water RSS **671.9 MiB**. Peak sampled temperature **81.5 °C** (109 samples), so the 85 °C flag was not triggered on this run; sampled CPU0 frequency was 2400 MHz. A previous M3 test reached 85.9 °C and this single run does not establish sustained thermal stability. The firmware sysfs field read zero, but the separate power warning limitation remains.

All 45 per-image detection counts match the M2 benchmark, 240 total; all 240 saved masks are nonempty. This is not a bounding-box/score/mask parity comparison against a complete stored M2 reference or ground-truth accuracy assessment. On the M2 reference image, M3 previously established detection/segmentation parity with the same postprocessing. Previous M2.10 inference/masks means were 389.19/15.49 ms; this run's 389.11/16.21 ms are comparable stages, but M2.10 included JPEG decode in its total and must not be compared directly to this run's total/FPS. M3's 45-image segmentation run likewise used the same core settings but measured a different wrapper and thermal conditions.

## Bottleneck and next investigation

ONNX inference is ~94% of mean measured total, far above masks (~4%), preprocessing (~1.4%) and NMS (<1%). Investigate the ONNX execution profile first to identify expensive operators and memory behavior before selecting any optimization. Stage timing alone cannot establish which operators dominate. Mask reconstruction is the secondary target, particularly p95; optimize only with explicit output-quality parity checks. No INT8 quantization or model re-export was performed in M4.1.
