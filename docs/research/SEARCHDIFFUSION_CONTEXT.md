# SearchDiffusion — Research Architect handoff

Authoritative handoff summary as of 2026-11-15. Scope: **CPU-only open-vocabulary object detection and segmentation on Raspberry Pi Compute Module 5 (CM5)**. This summary reconciles repository source, committed history, and existing reports; it does not constitute a fresh hardware validation. Detailed reports and raw artifacts remain the evidence sources.

## Repository state and architecture

- Current HEAD is M3 completion commit **`57352659fc13e8337ee3f0af9e0c1c9dbfc64430`**, `feat(m3): add cached text encoder and runtime vocabulary updates`. Earlier history includes CM5 Variable-N validation (`dd84cce`) and M2 inference/segmentation validation (`5b53ba5`).
- At inspection, `docs/m4/`, `scripts/m4/`, and `tests/m4/` were **untracked/uncommitted**, as were the project agent configuration and `AGENTS.md`. M4 findings must not be represented as part of the committed M3 baseline.
- Detector: **YOLOE-26n-seg Variable-N ONNX**, FP32 image input `[1,3,640,640]` and vocabulary embeddings `[1,N,512]`. Runtime returns detections and segmentation prototypes.
- Text pipeline: **MobileCLIP2-B ONNX text encoder → YOLOE Text Head ONNX**, with a standalone NumPy/CLIP BPE tokenization path. The trusted tokenizer Python/BPE artifacts are supplied externally; the tested tokenizer also needs `ftfy` and `regex`, not the CLIP runtime package.
- A **short-lived subprocess** generates embeddings, caches per-class **raw** vectors, runs the text head for the requested ordered vocabulary, publishes validated output atomically, and exits. Cache identity includes class text and encoder/tokenizer/BPE hashes.
- The detector holds one ONNX Runtime session. Runtime vocabulary updates publish immutable names/embeddings snapshots atomically **without reloading the detector session**; worker failure preserves the previous vocabulary. M2 NumPy/OpenCV preprocessing, NMS, and chunked mask reconstruction are reused.

Implementation: `scripts/m3/generate_embeddings.py`, `scripts/m3/runtime_detector.py`, `scripts/m2/validate_numpy_nms.py`, `scripts/m2/benchmark_masks_45.py`. Contracts and artifact paths: [text worker](../m3/text-embedding-worker.md), [runtime vocabulary](../m3/runtime-vocabulary.md). Reference models/tokenizer assets are not bundled in this checkout; do not assume documented external paths are currently available.

## M2/M3 — established evidence and scope

**M3 is completed and committed.** [CM5 runtime validation](../m3/cm5-runtime-validation.md) records the real worker-to-detector pipeline passing on CM5, 13 unit tests, concurrency/rollback checks, and one detector session initialization. PyTorch, Ultralytics, and `clip` runtime imports were blocked during real validation and are not required.

- **N=1/2/7 vocabulary transitions** were validated, including N=7→2→1→2 and a separate reference N=2→1→2.
- Numerical parity and segmentation-mask compatibility passed on selected reference inputs: N=7 had 9 detections; boxes/scores matched M2 at documented tolerances (scores `atol=1e-4`; boxes `atol=1e-2, rtol=1e-4`), aggregate mask IoU **1.0**. The separate N=2/1/2 reference produced 5/3/5 detections and mask IoU **1.0**.
- Boxes and masks use **640×640 letterbox coordinates**, not native-image coordinates. This is functional validation, not ground-truth accuracy, arbitrary-vocabulary qualification, camera throughput, or long-duration reliability.

The [M2 CM5 baseline](../experiments/m2-variable-n-cm5-baseline.md) documents N=1/2/7, the two-thread choice, selected-image ONNX/PyTorch and mask parity, and 45-image detection/segmentation benchmarks. M2.10 included JPEG decoding in its total; its 474.70 ms / 2.11 FPS **cannot be directly compared** with M4.1's decode-excluded total. The older `experiments/yolo11n_baseline/{summary.json,predictions.jsonl}` describes a different YOLO11n NCNN model, four threads and three warmups—not a controlled YOLOE backend comparison.

The M3 report's “No Git commit was created” describes that validation operation; subsequent commit history confirms the M3 source and report were committed in `57352659…`.

## M4.1 — recorded CM5 FP32 baseline (uncommitted)

Sources: [baseline report](../m4/fp32-baseline.md), [portable machine-readable summary](../m4/cm5-fp32-n7-summary.json), `scripts/m4/profile_fp32.py`, `scripts/m4/fp32_profile.json`, `tests/m4/test_profile_fp32.py`.

**Conditions:** 45 M2 reference images, 640×640, N=7, ONNX Runtime **CPUExecutionProvider**, intra-op **2**, inter-op **1**, **5 warmup iterations**, then one measured pass. Confidence 0.10, NMS IoU 0.70, max detections 300. Environment recorded as Ubuntu 24.04 ARM64, Python 3.12.3, ORT 1.31.0, NumPy 2.2.4, OpenCV 5.0.0.

| Measurement | Recorded value |
|---|---:|
| Preprocessing mean | 5.96 ms |
| ONNX inference mean | 389.11 ms |
| Detection NMS mean | 0.78 ms |
| Segmentation masks mean | 16.21 ms |
| Full measured pipeline mean | 413.51 ms |
| Reciprocal mean latency | 2.42 FPS |
| Process high-water peak RSS | 671.9 MiB |
| Maximum sampled temperature | 81.5 °C |

“Full” here means preprocessing through masks, including validation/timing overhead; it **excludes JPEG decoding, model initialization, warmups, hashing, and mask archival**. FPS is not measured camera-stream throughput. All 45 detection counts matched M2 (240 total), with 240 nonempty masks; counts alone do not establish box/score/mask parity or accuracy.

Reference detector SHA-256: `c2147ccf44bec1996a1ab4a0adf42dc10335e86f0275bbf1eacdea428a2e3518`. Vocabulary SHA-256: `468d83bedf9a7806d0609a2a229fcd45694e80d16ac322a428f15d661acafbdc`. Per-image and mask-archive hashes are in the portable summary.

The report locates full `report.json` and `masks.npz` in ignored `results/m4/cm5-fp32-baseline-fV0enG2w/`, with a CM5 copy at `~/projects/m4-fp32-baseline.fV0enG2w/n7/`. These raw files were **not present in this checkout during inspection**; availability and hashes must be checked before comparative experiments.

## Existing M4.2 material and next milestones

Do not duplicate or discard existing uncommitted profiling work. [Operator profiling report](../m4/onnx-operator-profiling.md), `scripts/m4/{inspect_onnx_graph.py,profile_onnx_ops.py}`, and `tests/m4/test_profile_onnx_ops.py` already exist. The report records a same-hash CM5 run with 45 matched images: profiled inference **408.79 ms**, Conv **60.81%**, Einsum **14.86%**, QuickGelu **13.78%** of aggregated kernel-event durations; boxes/scores unchanged and masks bit-identical to saved M4.1 outputs. These are **reported existing results**, not newly reproduced here; kernel-event percentages are not wall-time fractions or guaranteed quantization gains.

Raw profile/trace and graph metadata are referenced under ignored `results/m4/cm5-ort-profile-McwV41Wp/` and `results/m4/onnx-graph-c2147ccf.json`, with remote profile copy `~/projects/m4-operator-profile.McwV41Wp/profile-n7/`; they were not present locally. The report proposes selective static Conv PTQ first, but that is a recommendation, not an executed INT8 result or an automatic change to the roadmap.

| Milestone | Research scope / handoff status |
|---|---|
| **M4.2** | ONNX operator profiling — existing uncommitted report/tooling; reconcile and independently review evidence before declaring closure. |
| **M4.3** | Dynamic/selective INT8 exploration — no completed result established by the inspected evidence. |
| **M4.4** | Static INT8 PTQ and calibration — use representative calibration data separate from evaluation. |
| **M4.5** | Backend comparison — compare equivalent artifacts, outputs, and experimental conditions. |
| **M4.6** | Sustained performance validation and final optimization recommendation — requires real CM5 evidence. |

## Unresolved questions and research constraints

- **Thermals:** M3 reached **85.9 °C**. M4.1's 81.5 °C sampled maximum (0.2 s sampling, measured frames only) does not establish sustained stability or exclude brief spikes. M4.2 reports 84.25 °C under different conditions.
- **Power:** supply/throttling status is unresolved. A zero sysfs field is not independently validated; `vcgencmd get_throttled` could not open `/dev/vcio`. Do not infer unrestricted power or thermal operation.
- **Quality:** no established ground-truth detection/segmentation accuracy evaluation, independent native-resolution mask qualification, or sustained/camera-stream deployment qualification. INT8 must preserve dynamic-N behavior and be checked for boxes, scores, and masks—not merely detection counts.
- **Comparability:** hold image hashes/order, vocabulary, model identity, preprocessing/postprocessing, timing boundaries, runtime/provider, thread settings, warmups, and thermal/load conditions consistent. Preserve raw measurements and report uncertainty; distinguish profiling overhead from actual optimization.
- **Preservation:** never overwrite reference ONNX models, FP32 artifacts, prior results, uncommitted work, or original worktrees. Use new, nonexistent output paths and record hashes/configurations. Follow root `AGENTS.md`: architect plans/delegates, engineer implements, reviewer independently assesses PASS/PARTIAL/FAIL/BLOCKED.
- **Authorization:** this handoff does not authorize experiments, model export/quantization, commits, pushes, OS upgrades, or hardware power/thermal changes. Hardware claims require real CM5 results for the exact candidate artifact.
