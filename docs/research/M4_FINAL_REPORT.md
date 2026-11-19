# M4 final report — provisional, program incomplete

## Current bounded YOLO11n phase disposition — 2026-11-19

The final CM5 performance-diagnostic reviewer verdict is **PASS** after
read-only evidence inspection; hashes, tests, inference, parity, and
measurements were not independently reproduced. Architect accepts this
bounded measurement PASS, rejects selective-INT8 promotion, retains FP32, and
closes the bounded YOLO11n optimization phase with a **negative optimization
outcome**. This is not completion of the whole M4 program and does not
authorize implementation of another model.

One paired CM5 block produced model-only mean latency 305.624 ms (FP32) and
289.390 ms (selective INT8), a descriptive 5.31% reduction (ratio 1.0561);
pipeline mean was 442.887 and 420.927 ms, a descriptive 4.96% reduction
(ratio 1.0522). These small one-block differences are not statistically
meaningful or sustained-performance claims. The separate retrospective GT32
diagnostic reported AP@[.50:.95] 0.3671032197471169 (FP32) versus
0.3142029212853451 (selective INT8), a −5.2900298462 pp loss against a
proposed <=1 pp bound. Its metric-review PASS accepts validity for that
bounded 32-image COCO train2017 diagnostic; it is not val2017/unbiased
validation or quality acceptance. The GT32 dataset and 45-image performance
set differ.

See the [authoritative bounded YOLO11n phase report](../m4/yolo11n-phase-final-20261119.md)
and linked raw run evidence. M4.5 backend comparison and M4.6 sustained
testing remain unperformed; M4 as a whole remains provisional/incomplete.
No future-model implementation, publication rights, numerical-parity claim,
INT8 kernel-coverage claim, power/efficiency result, or sustained-performance
claim follows from this closeout.

## Final local YOLO11n research-cycle disposition — 2026-11-19 (addendum)

This is a **documentation-only, outcome-driven closure of the available local
YOLO11n cycle**, not completion of M4. The independent post-review returned
**OVERALL FAIL for the predeclared research-promotion gates** and judged the
measurement/provenance **VALID on inspected evidence**. The reviewer performed
read-only inspection: hashes, tests, inference and measurements were **not
independently reproduced**. Architect decision: accept the gate FAIL, reject
selective-candidate promotion, stop both INT8 configurations, and retain the
FP32 baseline. This is **not a ground-truth accuracy failure**.

The official checkpoint identity is SHA-256
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.
Preserved FP32 ONNX is 10,701,971 bytes,
`baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d`.
The all-88 INT8 candidate remains preserved (3,188,699 bytes,
`57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65`).
The selective 63/25 candidate remains preserved (4,492,610 bytes,
`084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c`).
Original models, class metadata and artifacts were not replaced; the 80-class
contract remains unchanged. Both candidate configurations are consumed; no
more tuning, candidate inference, quantization, benchmark or CM5 run is
authorized by this disposition.

For the selective candidate, one locked pooled 64-image capture occurred
2026-11-18 22:09:22–22:09:47 UTC (the directory name's date is not the capture
date), with 64/64 equal paired input tensor hashes and three archived FP32
controls passing. Evaluation used confidence 0.25, NMS IoU 0.45, all 80
classes, and class-aware matching IoU 0.50. Pooled counts were FP32=541,
matched=418, lost FP32=123, added INT8=59, candidate total=477. The four
predeclared gates: matched/FP32 0.7726432532 (minimum 0.95, FAIL); added/FP32
0.1090573013 (maximum 0.05, FAIL); median matched IoU 0.9679191 (minimum 0.90,
PASS); linear p95 matched absolute score error 0.2395961 (maximum 0.05, FAIL).
Thus 3/4 fail, 1/4 pass. The separate all-88 paired-45 descriptive outcome was
184 FP32, 136 INT8, 122 matched, 62 unmatched FP32 and 14 unmatched INT8.
These candidates used different sets/protocol scopes; **no comparative
improvement claim** is made.

Calibration was 64 images, seed 0 (32 COCO train2017 + 32 OpenImages v7);
development set was 45 images. The locked evaluation manifest was 64 images,
seed 1 (32/32 source balance). Scene/group independence is UNKNOWN: two
holdout images share a known leakage block and 62 scene labels are unresolved.
This is pooled-image evidence, not 64 independent scenes or a generalization
claim. No COCO download, annotations, GT QA, mAP or accuracy evaluation was
performed. GT quality is UNKNOWN/BLOCKED. Inference latency, FPS and inference
p50/p95 are UNKNOWN/NOT MEASURED. The 24.7858 s host launcher elapsed time and
RSS are supervisory/resource observations only, not speed evidence. No actual
INT8 kernel execution/profile, CM5 validation, power/thermal or efficiency
claim exists. Historical NCNN 67.864 ms is not a comparable FP32 baseline:
precision/model linkage are unknown and attempts aborted at 4/45, 10/45 and
2/45. Preserve these failures and the historical failed ORT scratch/single-path
records; successful later steps do not erase them.

Next highest-value local work, after separate authorization and a documented
protocol, is GT annotation/QA on already available images, then a new
experiment design before any additional PTQ. Do not reuse the spent holdout or
begin another candidate loop. Existing M4.2 narrow YOLOE FP32 operator-profile
PASS remains a separate result. M4.3–M4.6 and overall M4 remain incomplete;
the two CM5 orchestration defects and hardware validation remain backlog /
blockers. CM5 was not run because the candidates failed the promotion gate,
not because hardware was validated.

Full capture, offline analysis, raw outputs, per-image evidence, provenance
and reviewer handoff are linked from
[`yolo11n-local-int8-final-20261119.md`](../m4/yolo11n-local-int8-final-20261119.md)
and `results/m4/yolo11n-selective-paired64-capture-20261119-luna-01-execution-record-01/final-review-data/`.
The earlier dated addenda below are retained as historical snapshots and are
superseded where they described selective inference/review as pending.

## Addendum — один selective YOLO11n artifact, structural gate only (2026-11-19)

После отдельного решения архитектора создан ровно один selective 63/25
candidate и выполнен load-only structural audit. Artifact:
`results/m4/yolo11n-selective-int8-generation-20261119-luna-01/output/attempt/yolo11n-int8.onnx`,
SHA-256 `084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c`.
Audit подтвердил 63 INT8 weight-QDQ Conv, 25 byte-identical FP32 excluded Conv,
неизменные IO signatures и 80-class mapping, 0 missing/unsupported Conv.
CPUExecutionProvider session был загружен без `run()`; holdout/evaluation,
accuracy/parity, benchmark и CM5 не выполнялись. Это structural gate, не
scientific или deployment acceptance; M4 остаётся незавершённым.

Полный run record: `results/m4/yolo11n-selective-int8-generation-20261119-luna-01/run-summary.md`
и соседние raw evidence.

## Addendum — YOLO11n static INT8 exploratory measurement (2026-11-18)

The independent reviewer returned PASS for the paired measurement packet.
Architect accepts that measurement for its bounded descriptive purpose and
rejects promotion of the current INT8 candidate. No GT accuracy failure is
claimed: no ground truth, mAP, or accuracy gate was used. On host CPU, 45
paired inputs produced equal feed-tensor hashes; three FP32 archived controls
passed. Post-NMS outputs were 184 FP32 and 136 INT8, with 122 matched, 62
unmatched FP32, and 14 unmatched INT8 outputs. These unmatched counts are not
recall/false-positive rates, and unmatched INT8 detections may be true
positives. No timing/FPS or CM5 claim is made.

This does not alter the narrow YOLOE M4.2 FP32 operator-profile PASS, model
priority order, or YOLO11s exclusion. The 45-image set is now development data
for a proposed, unproven selective alternative. Only preparation is proposed:
verify the ONNX graph's actual backbone/neck/head partition across all 88
Conv nodes and inventory an existing >=32-image disjoint holdout without
predictions. Read-only preparation is complete: 433/877 existing candidates
remain eligible after calibration/development overlap and dHash exclusions;
a seed-1, source-ID-capped 64-image proposed unlabeled holdout is frozen.
The exact graph partition selects 40 backbone + 23 neck Conv nodes and
excludes 25 Detect-module Conv nodes (sum 88). Scene independence is UNKNOWN.
Only 15 development-45 source IDs are identifiable in the retained metadata;
30 Roboflow entries lack a source-ID join, so source-ID exclusion applies to
the identifiable IDs while exact-SHA/dHash checks covered all 45. Two holdout
images share the known `domestic_fishbowl_desk` leakage block and 62 have
unresolved scene labels; results must be reported pooled, not as 64
independent scenes.
No candidate generation, inference, or CM5 run is authorized. Evidence:
`results/m4/yolo11n-selective-prep-20261118-luna-01/`.
See [`yolo11n-static-int8-paired45-20261118.md`](../m4/yolo11n-static-int8-paired45-20261118.md)
and run-specific raw evidence linked there. The overall M4 report remains
provisional; no independent review of future preparation or hardware
validation is implied.

No final optimization recommendation is established.

## Separate user-directed YOLO11n NCNN track — three aborts, STOP

This is not M4.2 evidence. The accepted M4.2 result remains the narrow YOLOE
FP32 CM5 N=7 fixed-45 operator-profile PASS; this YOLO11n activity does not
change its scope or the user-directed model priority order. YOLO11s remains
excluded.

Three controlled YOLO11n NCNN attempts ended in throttle-warning aborts:
4/45 records under the older legacy parser, 10/45 under the strict
`throttle-parser-v1`, and 2/45 after the user reported replacing the adapter.
Neither is a completed baseline, full-set accuracy evaluation, FP32 result,
COCO metric, speedup, or scientific PASS. Their raw
paths, model/guard identities, configuration and limitations are recorded in
`M4_PROGRESS.md`, `M4_DECISION_LOG.md`,
`M4_EXPERIMENT_REGISTRY.json`, and the individual run reports.

The approved protocol was 640 input, **4 threads**, 3 zero-input warmup forwards,
45 measured and 48 total. A previous new-run report incorrectly described
the request as 3 threads; its correction history is retained, and there is no
3-vs-4 configuration conflict. All three runs used the same frozen 45-image
manifest, which is not COCO ground truth. COCO quality remains unknown.
The NCNN model weight precision is unknown despite backend option flags
enabling FP16/INT8 modes; it is not labelled FP32.

The after-adapter strict-parser attempt passed preflight at 61.15°C with raw
`b'0\n'`, then captured `b'50000\n'`; its frozen ABI parsed only that current
sample as `0x50000`. This is not a cause diagnosis and does not back-decode
historical numeric values. The adapter manufacturer/model/rating is unknown
and the replacement was not independently verified; no clean-power
conclusion follows. The attempt persisted two records, eight detections, two
nonempty NPZs and a zero-byte partial NPZ; VmHWM/RSS and completed `run.json`
are unavailable. STOP: no further remote/hardware activity, inference,
retry, guard/parser change, firmware query, reset, governor or power change.
Independent review is pending; further hardware work requires separate
explicit authorization.

## Current accepted scope — M4.2 only

Final independent reviewer **PASS**; architect **ACCEPT/PASS** for exact
FP32 CM5 N=7, fixed 45-image operator profiling. Reviewer inspected evidence
read-only and did **not** independently reproduce hashes, tests, inference
or raw-output parity. Detailed protocol, identities, hashes, exact commands
and evidence-retention limitations:
[M4.2 B2 final](../m4/m42-b2-final-20261115.md).

B2 model-only wall mean/p50/p95: 421.101/416.486/434.444 ms, population
stddev 7.296 ms; kernel-event mean/p50/p95: 417.485/412.650/430.867 ms,
stddev 7.329 ms. Conv/QuickGelu/Einsum kernel shares: 60.278/14.540/14.532%.
Full trace reaggregation matched: 50 total, 5 warmups excluded, 45 measured.
Runtime comparison reported 240 detections, 45/45 passed, zero box/score
errors, exact masks/IoU 1. Host targeted tests: 10 passed; model return code 0,
cleanup errors empty, 513 guard pairs, preflight 63.9°C/sampled max 81.5°C.

The raw run remains `completed_unreviewed`, with final acceptance recorded
separately. `parity_recomputed=false`: new raw outputs/tensor hashes are
unavailable. Baseline optimization UNKNOWN prevents causal overhead/speedup
claims. RSS NOT RECORDED, power UNKNOWN. One pass is not sustained,
GT accuracy, other-N or INT8 validation. Historical baseline, initial
test/import failures and B1 preflight abort are preserved in the progress
and decision logs; B2 recovery did not relaunch inference.

**M4.3–M4.6 are UNSTARTED / NOT VALIDATED.** The current instruction is to
finish only M4.2; no further experiment is authorized by this closure.
Future dynamic/selective kernel coverage/cost investigation and selective
static Conv PTQ are proposals, not results or acceleration guarantees.
They require a new package, vocabulary/segmentation protection, held-out
calibration separate from evaluation, and predeclared quality acceptance.

## Historical gate snapshot — before authorized execution, retained

M4.2 initial independent source review returned FAIL; second revised-source review returns PARTIAL with prior substantive source defects addressed by inspection. Architect provisionally accepts source corrections, not validation, and pauses for execution approval. Zero tests have run successfully; provenance, benchmark equivalence and revised-source CM5 evidence remain unresolved. Historical raw artifacts have been located, but not independently checksum-verified. M4.3–M4.6 have not been executed in this coordination run and remain gated. Live CM5 availability is not yet established.

## Overall M4 remains provisional

Historical FP32 and operator-profile measurements are summarized in `M4_PROGRESS.md` with their provenance and limitations. They do not validate a new quantized artifact, sustained throughput, power efficiency or thermal stability.

This report will be finalized only against recorded experiment evidence and independent review. Until then, retain the FP32 baseline and do not infer INT8 gains.
