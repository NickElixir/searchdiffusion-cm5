# YOLO11n static INT8 paired-45 — architect disposition (2026-11-18)

## Decision

The independent reviewer returned **PASS for the exploratory paired
measurement packet**. The architect **ACCEPTS that measurement as complete for
its bounded descriptive purpose** and **REJECTS promotion of the current
all-Conv INT8 candidate**. This is not a ground-truth accuracy failure: no
ground truth, mAP, precision/recall, or accuracy gate was used. There is no
CM5 result, timing/FPS claim, or independent reproduction claim.

The candidate remains an experimental artifact, not a deployment model. The
FP32 baseline and all historical artifacts remain preserved. This review does
not change the accepted YOLOE M4.2 FP32 operator-profile PASS, the research
priority order, or the exclusion of YOLO11s.

## Generation and graph evidence (retained, not rerun)

- FP32 ONNX: 10,701,971 bytes,
  SHA-256 `baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d`.
- INT8 candidate: 3,188,699 bytes,
  SHA-256 `57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65`.
- One bounded generation command completed after an earlier failed scratch
  attempt; the failed scratch was retained. It did not overwrite the baseline.
  Full command, configurations, timestamps, versions, and raw generation audit
  are in `results/m4/yolo11n-static-int8-generation-20261118-luna-02/`.
- The retained audit reports 88/88 named Conv nodes with Q/DQ weight and
  activation boundaries; 87 satisfy its multi-scale per-channel classifier,
  one is strict-classifier unsupported/ambiguous, and zero are identified
  FP32 fallbacks. The ambiguous row is `/model.23/dfl/conv/Conv`: int8 weight,
  activation QDQ, scale shape `[1]`. This neither proves a fallback nor an
  executable INT8 kernel.
- Static QDQ used MinMax, QInt8 per-channel symmetric weights, QUInt8
  asymmetric activations, `reduce_range=False`, preprocessing disabled. The
  64 calibration feeds were 32 COCO train2017 and 32 OpenImages v7, inferred
  from reader control flow because no direct reader counter was recorded.
  Source IDs and image hashes were distinct from the evaluation-45 manifest;
  scene independence remains unknown. See the retained generation report,
  run record, QDQ structural review, and frozen calibration packet for detail.
- The official YOLO configuration reference was recorded as version 8.4.180
  in the preparation packet. A proposed selective exclusion must still be
  proven from the actual ONNX graph connectivity and source module roles; a
  `/model.23` name alone is insufficient to assert the complete Detect head.

## Paired capture and analysis

Exactly one authorized host capture and one offline analysis completed.
Capture command, UTC, exit codes, stdout/stderr, preflight, environment,
source/input hashes, and raw-output index are retained under
`results/m4/yolo11n-paired45-execution-20261118-luna-02/`. Raw paired tensors
and capture metadata are retained under
`results/m4/yolo11n-paired45-capture-20261118-luna-02/`; full analysis and
summary are under `results/m4/yolo11n-paired45-analysis-20261118-luna-02/`.

- FP32: 5 warmups + 3 archived strict controls + 45 evaluation calls = 53.
  All three archived controls passed; their observed max error and MAE were
  zero.
- INT8: 5 warmups + 45 evaluation calls = 50. The FP32 archived controls were
  intentionally not applied to INT8. The two stages used sequential fresh
  sessions. Both used ORT 1.31.0, CPUExecutionProvider, intra/inter-op threads
  2/1, `ORT_ENABLE_ALL`, profiling off. Input/output contract was
  `[1,3,640,640]` to float32 `[1,84,8400]`.
- All 45 FP32/INT8 feed tensor SHA-256 pairs were equal. Pre/post protected
  source, model, reference, manifest, and evaluation-image hashes matched.
- At confidence 0.25, class-aware NMS IoU 0.45 and class-aware greedy matching
  at IoU >= 0.5: FP32 yielded 184 detections, INT8 136; 122 were matched, 62
  were unmatched FP32 outputs, and 14 were unmatched INT8 outputs across 21
  classes. “Lost” and “added” here mean unmatched relative to the other
  model's postprocessed outputs only. The 14 additions may be true positives;
  the 62 unmatched FP32 detections are not a ground-truth recall/error rate.
- Per-image raw box-coordinate MAE min/median/p95/max:
  7.1451 / 9.5788 / 13.3843 / 16.4470. Raw box max-absolute difference:
  228.4747 / 315.9689 / 473.5508 / 592.6928. Raw class-score MAE:
  1.0909e-6 / 1.6144e-5 / 8.2088e-5 / 1.2747e-4. Raw class-score max-absolute
  difference: 0.010885 / 0.395122 / 0.906527 / 0.929097. These are separate
  descriptive raw-tensor quantities, not accuracy metrics. Class argmax
  changed at 214,289 of 378,000 anchors; this count is likewise descriptive
  and is not a quality score.
- No latency was measured. Launcher elapsed time is supervisory wall time,
  not inference latency. No new quantization, benchmark, or CM5 operation is
  authorized by this disposition.

The reviewer PASS applies to the exploratory measurement packet only; it does
not convert the measurements to GT accuracy evidence or CM5 validation.

## Bounded next preparation (not execution authorization)

Architectural hypothesis for at most **one** alternative candidate:
keeping the complete detection-head subgraph in FP32 while statically
quantizing only verified backbone/neck Conv nodes may reduce descriptive
divergence versus the all-88-Conv candidate. This is unproven; the DFL row is
not established as the cause. One selective configuration and prospective
holdout are now prepared; no candidate model has been generated.

**Preparation status: COMPLETE (read-only), no generation/inference.**
The reviewed candidate inventory contains 877 paths (SHA-256
`71030d3a8b53533461cd3b5eaab8609d1e024c25cad50993f45a9100c1e64ce6`).
After verifying current bytes/dimensions and filtering known source IDs,
exact SHA/source-ID overlaps, and dHash64 Hamming <=4 against both calibration
64 and development 45, **433 candidates were eligible** and **64 were frozen**
with seed 1 and one per source ID, balanced 32 COCO / 32 OpenImages.
Scene independence remains UNKNOWN. Ordered manifest SHA-256:
`de1db5b190bf38a6a955455220d0376fbe565fe1891a269000894d2805a22430`.
Exclusion flags overlap: COCO val 19; calibration exact SHA/source ID/dHash
<=4: 64 each; development exact SHA 30, source ID 0, dHash <=4: 30; unknown
origin/source ID 361. 444 distinct rows had one or more flags. Full per-row
source/image evidence is in
`results/m4/yolo11n-selective-prep-20261118-luna-01/holdout-inventory-audit.json`;
the frozen proposed set is `proposed-holdout64-manifest.json`. This is an
unlabeled comparative holdout, not GT/mAP validation. The development-45
manifest has 15 identifiable OpenImages source IDs; the other 30 Roboflow
entries did not resolve by SHA to the audited source-metadata CSVs. Therefore
source-ID exclusion is confirmed against the 64 calibration IDs and the 15
identifiable development IDs; for the remaining 30 development images only
exact-SHA and dHash exclusion can be confirmed. This does not establish source
or scene independence for those entries. Reviewer metadata also identifies a
shared `domestic_fishbowl_desk` scene/leakage block containing two selected
images. Of 64 images, 62 have unresolved/missing scene-group labels; recorded
leakage metadata has 62 singleton blocks and one two-image block. Treat this
as one pooled 64-image evaluation set, **not 64 independent scenes**. The
manifest is preserved unchanged; group summary:
`results/m4/yolo11n-selective-implprep-20261119-luna-01/holdout-group-summary.json`.

Read-only ONNX analysis found 355 graph nodes, 88 Conv nodes, opset 17.
Original head metadata identifies `Detect`; all 25 `/model.23/` Conv outputs
reach graph outputs. Existing Ultralytics 8.4.180 YAML assigns layers 0–10 to
backbone, layers 11–22 to neck, and layer 23 to `Detect([16,19,22])`.
Partition: 40 backbone + 23 neck Conv selected, all 25 Detect-module Conv
excluded; 63 + 25 = 88, each original Conv exactly once. Node lists and
connectivity are in `conv-partition.json`; source-role mapping and architecture
hashes are in `graph-role-review.json`.

The sole authoritative future config is
`results/m4/yolo11n-selective-prep-20261118-luna-01/proposed-quantization-config.json`
(full SHA-256 `df476358818ad49105f30b769d2c152042cea3a147001765b66c62f3dd682f06`).
The adjacent `proposed-selective-quantization-config.json` is only the node-list
sidecar, **not a second numerical candidate**. It reuses the frozen 64
calibration feeds, static QDQ MinMax, QInt8 per-channel symmetric weights,
QUInt8 asymmetric activations, `reduce_range=false`, preprocessing disabled,
all 80 classes and original graph IO. The all-88 config/candidate remains
protected historical evidence and is superseded only as the next-generation
plan, not edited or overwritten. No sweep/tuning. No quantization, model
generation, ONNX Runtime session, inference, profiling, or CM5 occurred.

The following pooled-holdout gate is **frozen before any holdout run**; a future
run still requires separate authorization:

1. Frozen pooled-holdout descriptive gate over all 64 images together:
   class-aware IoU-0.5 matched detections / total FP32 detections >= 0.95;
   total unmatched INT8 additions / total FP32 detections <= 0.05; median IoU
   over all matched detections >= 0.90; p95 absolute score difference over all
   matched detections <= 0.05, with NumPy linear percentile. Do not average
   per-image rates/medians/percentiles. If total FP32 detections is zero or
   there are no matches, the corresponding metric is **UNDEFINED**, never a
   pass. These frozen relative-to-FP32 tolerances are exploratory preservation
   criteria, not GT accuracy or milestone criteria. Passing cannot establish
   GT accuracy or deployment suitability; failure rejects without retuning.
   Because images share a known fishbowl leakage block and scene identity is
   mostly unresolved, report this as a pooled image-set result, not a
   64-independent-scene result.
2. Reuse archived baseline development-45 raw outputs only after exact hashes
   are verified; obtain paired baseline and selective sessions on the 64-image
   holdout, with calibration/evaluation separated. A reviewed execution packet
   must specify warmups, strict FP32 controls, output roots and resource budget.
   No benchmark or CM5 work is included here.

Current disposition is **PREP COMPLETE; execution remains unauthorized**.
These preparation artifacts are proposals pending independent review. Any
future generation or inference requires its own separate authorization.

## Evidence, provenance, and limitations

- Baseline SHA-256:
  `baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d`.
- Current INT8 SHA-256:
  `57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65`.
- Analyzer SHA-256: `c017cf315e94f9839a6befc80e6a87a18a421e4d9c2778a42edcc96ec59a2032`.
- Git revision: `57352659fc13e8337ee3f0af9e0c1c9dbfc64430`; checkout was dirty
  with existing untracked/uncommitted project work. Exact run commands and
  per-file raw hashes are in the execution evidence directory.
- Runtime: Python 3.12.15, NumPy 2.2.4, ONNX Runtime 1.31.0; capture is
  host-only. No ONNX operator profiling, latency benchmark, GT evaluation,
  CM5 validation, or independent hardware validation was done for this packet.
- The two documented helper/path-join errors happened in post-run evidence
  bookkeeping, not during model capture or analyzer execution. They are
  recorded in the run evidence; neither capture nor analysis was retried.
- Separate historical orchestration defects remain unresolved. No repair or
  hardware experiment is authorized here.
