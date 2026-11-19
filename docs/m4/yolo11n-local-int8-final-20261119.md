# YOLO11n local INT8 research cycle — final disposition

**Scope:** available local evidence for one all-88 and one selective 63/25
INT8 configuration. This closes the documented local research cycle only.
**The overall M4 program remains provisional and incomplete.**

## Architect decision and review

The independent reviewer returned **OVERALL FAIL for the predeclared
research-promotion gates** and assessed measurement/provenance as **VALID on
inspected evidence**. Review was read-only; it did not independently reproduce
hashes, tests, inference, capture or analysis. Architect accepts the gate FAIL,
**rejects selective promotion**, stops both INT8 configurations, and retains
the FP32 baseline. This is not a ground-truth accuracy failure.

No further model inference, PTQ/config tuning, quantization, profiling,
benchmark, or CM5 work is authorized for this cycle. Do not reuse the locked
holdout or start another candidate loop. Existing FP32/model/data artifacts,
both INT8 candidates, and historical success/failure evidence remain preserved.

## Artifact identities

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Official source checkpoint | 5,613,764 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| FP32 ONNX baseline | 10,701,971 | `baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d` |
| All-88 INT8 ONNX | 3,188,699 | `57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65` |
| Selective 63/25 INT8 ONNX | 4,492,610 | `084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c` |

The official checkpoint provenance is recorded in
`results/m4/yolo11n-checkpoint-provenance-20261116-terra-94b6e2/REPORT.md`.
The model/class contract is 80 classes and remains unchanged. The two INT8
configurations are experiments, not promoted artifacts. Captured class
metadata SHA-256:
`2cd5be6ee2b25be4a9e4a1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36`.

## Selective locked-holdout result

The single authorized capture ran **2026-11-18 22:09:22–22:09:47 UTC**;
2026-11-19 in the run directory name is not the capture date. The frozen
holdout manifest SHA-256 is
`de1db5b190bf38a6a955455220d0376fbe565fe1891a269000894d2805a22430`.
Calibration was 64 images, seed 0 (32 COCO train2017 and 32 OpenImages v7);
the 45-image development set was not the final evaluation. The locked
holdout was 64 images, seed 1, balanced 32/32 by source. Scene/group
independence is **UNKNOWN**: two images share a known leakage block, and 62
scene labels are unresolved. Treat this as pooled image evidence, not 64
independent scenes or evidence of scene-level generalization.

Capture used ONNX Runtime 1.31.0, CPUExecutionProvider, intra/inter-op threads
2/1, ORT_ENABLE_ALL, profiling off. There were 5 warmups + 3 archived controls
+ 64 evaluations for FP32 (72 calls) and 5 warmups + 64 evaluations for INT8
(69 calls), 141 total. All three FP32 archived controls passed; all 64 paired
input tensor hashes matched. Confidence threshold was 0.25, NMS IoU 0.45,
all 80 classes, class-aware greedy matching at IoU >=0.50.

| Pooled quantity | Result | Frozen bound | Outcome |
|---|---:|---:|---|
| FP32 detections | 541 | — | — |
| Matched detections | 418 | — | — |
| Lost FP32 detections | 123 | — | — |
| Added INT8 detections | 59 | — | — |
| INT8 candidate detections | 477 | — | — |
| Matched / FP32 | 0.7726432532 | >=0.95 | **FAIL** |
| Added / FP32 | 0.1090573013 | <=0.05 | **FAIL** |
| Median matched IoU | 0.9679191 | >=0.90 | PASS |
| Linear p95 matched absolute score error | 0.2395961 | <=0.05 | **FAIL** |

Three of four predeclared pooled research-preservation gates failed. The
all-88 paired45 result (184 FP32, 136 INT8, 122 matched, 62 unmatched FP32,
14 unmatched INT8) used a different evaluation set and scope. It does not
support a comparative selective-improvement claim. Unmatched outputs are not
ground-truth false positives or false negatives.

## What is not established

- **GT annotations/QA, mAP and task accuracy:** UNKNOWN/BLOCKED; no COCO
  download, annotation review or ground-truth evaluation was performed.
- **Scene independence:** UNKNOWN as described above.
- **Inference latency, FPS, inference p50/p95:** NOT MEASURED. Host launcher
  elapsed time 24.7858 s and process-tree RSS are supervisory/resource
  observations, not inference speed.
- **Actual INT8 kernel execution/profile, CM5 performance, power, thermal
  stability and efficiency:** NOT MEASURED / BLOCKED. No CM5 inference was run;
  this is not hardware validation.
- Historical NCNN 67.864 ms is not a comparable FP32 baseline: model/precision
  linkage is unknown, and its three attempts aborted at 4/45, 10/45 and 2/45.
  Preserve those abort records. Historical failed ORT scratch/single-path
  records likewise remain part of the evidence, not erased by later success.

The accepted M4.2 narrow YOLOE FP32 operator-profile PASS is a separate result.
Two CM5 orchestration defects and hardware validation remain backlog/blockers.
M4.3–M4.6 are not complete; the whole M4 program remains provisional.

## Next step

The highest-value local follow-up is a separately authorized GT annotation
and QA plan using already available images, followed by a new experiment
design before any additional PTQ. Do not reuse the spent holdout, retune the
two rejected configurations, or automatically start another quantization
loop.

## Evidence and provenance

- Capture and analysis root:
  `results/m4/yolo11n-selective-paired64-capture-20261119-luna-01/`
- Execution record and independent-review evidence:
  `results/m4/yolo11n-selective-paired64-capture-20261119-luna-01-execution-record-01/`
- Pooled analysis:
  `.../analysis/analysis.json`
- Per-image results and input/raw/output provenance:
  `.../final-review-data/per-image-results.csv`
- SHA-256 receipts for all 128 raw output files:
  `.../final-review-data/all-128-raw-output-sha256.txt`
- Consolidated capture/analysis, configurations, versions, commands, UTC,
  exit codes, reviewer scope and hashes:
  `.../final-review-data/analysis-summary-and-outcome.json`
- Reviewer handoff packet and run evidence hash ledger:
  `.../final-review-data/postreview-packet.json` and
  `.../final-review-data/complete-final-evidence-ledger.sha256`
- Frozen prelaunch packet SHA-256:
  `e88b0e298fe5c511f83352a9d3bd3c5ea4a56dc47124585440261218945d9bdb`
- Recorded Git revision: `57352659fc13e8337ee3f0af9e0c1c9dbfc64430`;
  checkout was dirty with existing untracked project work. Documentation
  changes are additive; no source/model/data/history was replaced.

This report records the architect's final disposition after the reviewer
verdict. It does not claim independent reproduction or close M4.

### Class-metadata hash correction (additive audit note)

The class-metadata SHA-256 printed above contains a transcription typo. The
actual file consumed by `scripts/yolo11n/onnx_capture.py` is
`results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json`.
A read-only SHA-256 of that file is
`2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36`.
This matches the capture packet's `class_metadata_sha256`; the previous value
in this report (`...a9e4...`) is retained above as historical text and is
incorrect. No capture or model artifact was changed.

## Additive status update — retrospective GT32 saved-raw diagnostic (2026-11-19)

This addendum supersedes only the earlier statement that COCO GT/mAP was
unknown: a single authorized offline evaluation has measured bbox AP on the
frozen 32-image retrospective COCO train2017 subset using preserved FP32 and
selective-INT8 raw outputs. The earlier statement remains a historical record
of evidence at its original cutoff. These are measured diagnostic metrics,
**not official val2017 or an independent/unbiased validation**.

| Metric | FP32 | Selective INT8 | INT8 − FP32 |
|---|---:|---:|---:|
| AP@[.50:.95] | 0.3671032197471169 | 0.3142029212853451 | -5.2900298462 pp |
| AP@.50 | 0.5161945285287985 | 0.4533687578885245 | -6.2825770640 pp |
| AP@.75 | 0.3909675111008248 | 0.3055912326815082 | -8.5376278419 pp |
| AR@100 | 0.5463405215344899 | 0.49509154881159106 | -5.1248972723 pp |

AP/AR values are fractions; differences are percentage points, computed
selective INT8 minus FP32 from the exact metric JSON. The proposed diagnostic
1 pp AP-loss bound is **failed**. Architect accepts the metrics as valid for
this diagnostic and **rejects selective promotion**; preserve the FP32
baseline. This does not automatically revise the earlier preservation FAIL.

The GT subset has 32 images, 393 annotations, 5 crowd annotations and the full
80-category COCO mapping. 28 categories have nonzero support; 52 have zero
support and AP is undefined (`null`), not zero. Model class count and ordering
remain unchanged. Raw prediction counts are 8,085 FP32 and 8,445 selective
INT8 at the locked low-confidence scoring protocol; these are not the
confidence-0.25 screen's detection counts.

**Review state:** actual GT32 metric review is **PASS**; architect accepts
metrics as valid for the bounded diagnostic. The worker gate JSON is an
engineer-materialized machine-readable approval record, not a cryptographic
signature. The metric source/results are linked at
[`POSTRUN-REPORT.md`](../../results/m4/yolo11n-gt32-ap32-postreview-20261119-luna-02/POSTRUN-REPORT.md)
and
[`lineage.json`](../../results/m4/yolo11n-gt32-ap32-postreview-20261119-luna-02/lineage.json).
The earlier raw-chain gate and its hash remain immutable; the
chain-readiness gate is not substituted for the post-metrics review.

Only the COCO 32-image subset has GT. The other 32 OpenImages images in the
mixed 64-image holdout still have no GT; the separate mixed 45-image dataset
also lacks GT, and manual QA remains blocked. No CLIP-derived GT was used.
No independent attestation of the local image bytes against original
COCO/Flickr bytes is available. CM5 metrics remain pending; one new diagnostic
CM5 benchmark is being prepared by the engineer and has not run. M4 remains
incomplete. Defer publication-final report refresh until the relevant
metrics/review streams are complete; model, weights, annotations and dataset
publication remains blocked pending license and permission checks.

Detailed protocol, provenance, exact hashes, raw outputs and all 80 category
support rows are in
[`yolo11n-gt32-retrospective-diagnostic-20261119.md`](yolo11n-gt32-retrospective-diagnostic-20261119.md).
