# Y0.2 — YOLO11n A0 host reference on Dataset A

**Status: PARTIAL for Y0.2.** A0 host reference executed and scored. Does not close Y0.1, compare B0, establish container recall, or claim CM5 performance. Independent review is pending.

- Dataset: 240 stratified COCO val2017 images ([Dataset A](FAST_DETECTOR_DATASETS.md)); manifest SHA-256 `23f6c9934997cad65bdf8b3d273607618adc4e333a64f2b8d6b77dd8f4393a22`.
- Model: official historical `yolo11n.pt`, whose stored file SHA-256 was confirmed as `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` before loading. No reference file changed.
- Host: Python 3.12.15, PyTorch 2.9.1+cpu, Ultralytics 8.4.180, NumPy 2.2.4; FP32, 4 intra-op / 1 inter-op, batch 1, square 640×640. Input JPEGs are hash-verified and decoded without EXIF coordinate reorientation. Native A0 NMS is class-aware: IoU 0.70, score 0.001, max 300 results. These are native postprocessed predictions, not pre-NMS tensors.
- Capture: `results/fast-detector-a0-a-pytorch-20261201-01/`; 240 per-image records, 44,749 detections, 12 previews at confidence ≥0.25. `predictions.jsonl` SHA-256 `aef93a7de3a8f936871f5403accb8138dcc15628da06706217d31cca1ed142ae`.

| Projection of the same A0 capture | mAP50 | mAP50–95 | AR small (IoU 0.50–0.95) | Micro precision | Micro recall | GT at operating point |
|---|---:|---:|---:|---:|---:|---:|
| 21 directly comparable classes | 42.00% | 27.96% | 31.58% | 65.83% | 31.18% | 1,100 |
| All 25 approved COCO classes | 40.55% | 27.13% | 31.10% | 65.44% | 30.00% | 1,300 |

AP/AR use official COCO bbox metrics with a 100-detection cap; the fixed operating point is confidence ≥0.25 and IoU ≥0.50, respecting COCO crowd ignore rules. The 21-class projection excludes four non-bijective labels (`handbag`, `sports ball`, `bowl`, `orange`) from direct A0/B0 comparison only, not from either approved vocabulary. The 25-class row is a projection after native candidate selection; it is not evidence that pre-NMS filtering or a reduced head would produce the same results. B0's native top-k behavior must be recorded separately and treated as a candidate-selection confound rather than attributed to model accuracy alone.

Evidence:

- `results/fast-detector-a0-a-common21-metrics-20261201-02/metrics.json`, SHA-256 `32fb8ac539cebb1d56a5ba6c791741819e38e28959bd6c0fc57a2e9ee0773322`.
- `results/fast-detector-a0-a-coco25-metrics-20261201-02/metrics.json`, SHA-256 `347734da858305d5a5b55b3f778755240223426a5b79fb443c9ebd9a7004e3b7`.
- `-01` metric directories failed while serializing NumPy `int64`; preserved. Corrected serialization, added a regression assertion, and recalculated metrics from the same frozen predictions without rerunning inference.

Repeat with new run directories: `scripts/fast_detector/capture_reference.py` writes the exact command and settings to `config.json`; `scripts/fast_detector/evaluate_coco_subset.py` writes its exact command to `metrics.json`. Reused the existing host export environment and read-only `pycocotools` target; no package installation or change to the CM5. `python -m unittest discover -s tests/fast_detector -v` passed six tests under that environment with the existing `pycocotools` target on `PYTHONPATH`.

## Y0.3 — A1 post-NMS filter replay

`scripts/fast_detector/filter_reference.py` matched all 25 approved indices and names against the A0 checkpoint's recorded `model.names`. The resulting A1 capture, `results/fast-detector-a1-a-postfilter-20261201-01/`, retained **21,187 of 44,749** detections over 240 images, preserving original indices, scores, box coordinates, and order. The filtered `predictions.jsonl` SHA-256 is `e98b98ebc25e600f67d1363895a7b865b4e669b2313c4223fe89d6840ec0074e`.

All seven recorded metric structures exactly match A0 projected to COCO-25, including per-class values and detection counts (`results/fast-detector-a1-a-coco25-metrics-20261201-01/metrics.json`). This is expected: both operate on the same already selected candidates. No extra inference ran; no graph changed. Filtering before class selection, NMS, or top-k can admit candidates discarded by the full-vocabulary selection, and has not been tested here. B1 and graph-integrated filtering remain pending. The expanded unit suite passed **9 tests**.
