# M4 research progress

## Current YOLO11n phase disposition — 2026-11-19

The final CM5 reviewer returned **PASS** for the bounded performance-diagnostic measurement based on read-only inspection. Hashes, tests, inference, numerical parity and measurements were not independently reproduced. Architect **ACCEPTS** that measurement PASS for its limited descriptive scope, **REJECTS selective-INT8 promotion**, retains FP32, and **CLOSES the bounded YOLO11n optimization phase with a negative optimization outcome**. This is not completion of whole M4 and authorizes no future-model implementation.

On one fixed-order paired CM5 block (FP32 then selective INT8, 5 warmups + 45 timed calls each), model-only mean latencies were 305.624/289.390 ms (−5.31% latency; FP32/INT8 ratio 1.0561), and pipeline means were 442.887/420.927 ms (−4.96%; ratio 1.0522). These are small descriptive one-block differences, not statistically meaningful or sustained claims; no confidence interval/repeat block exists. See the [authoritative YOLO11n phase disposition](../m4/yolo11n-phase-final-20261119.md) for full statistics, limits, review and evidence.

Separately, accepted retrospective GT32 metrics show selective INT8 AP@[.50:.95] 0.3142029212853451 versus FP32 0.3671032197471169 (−5.2900298462 pp), failing the proposed <=1 pp loss bound. This is a 32-image COCO train2017 subset, not val2017 or unbiased validation, and is not the same dataset as the 45-image performance diagnostic. The separate metric review PASS means metric validity for that bounded diagnostic, not quality-gate acceptance.

### Final local YOLO11n cycle disposition — 2026-11-19

Independent reviewer final verdict: **OVERALL FAIL for the predeclared
research-promotion gates; measurement/provenance VALID on inspected evidence**.
Review was read-only and did not independently reproduce hashes, tests,
inference or measurements. Architect accepts this gate FAIL, **rejects
selective promotion**, stops both INT8 configurations, and retains FP32. This
is not a GT accuracy FAIL. No more model inference, PTQ/config tuning,
benchmark, quantization or CM5 work.

Selective locked holdout64: capture 2026-11-18 22:09:22–22:09:47 UTC; FP32
541, matched 418, lost 123, INT8 added 59, candidate total 477. At confidence
0.25, NMS IoU 0.45, all 80 classes, match IoU 0.50: matched/FP32 0.772643
(gate >=0.95 FAIL), added/FP32 0.109057 (<=0.05 FAIL), median matched IoU
0.967919 (>=0.90 PASS), linear p95 absolute matched score error 0.239596
(<=0.05 FAIL): 3 FAIL, 1 PASS. The all-88 paired45 counts (184/136/122/62/14)
are a different set and are not directly comparable; no selective-improvement
claim.

FP32 SHA `baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d`
(10,701,971 bytes) is retained. All-88 INT8
`57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65`
(3,188,699 bytes), selective INT8
`084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c`
(4,492,610 bytes), and official source checkpoint
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
remain preserved. Calibration: 64, seed 0, 32 COCO train2017 + 32
OpenImages v7; dev45; holdout64 seed 1 with 32/32 origin balance. Scene/group
independence UNKNOWN (two share known leakage block; 62 labels unresolved).
No GT annotations/QA, mAP, accuracy, speed/FPS/inference p50/p95, INT8 kernel
profile, CM5, power or thermal validation. Supervisory elapsed/RSS is not
performance. Historical NCNN 67.864 ms is non-comparable (unknown precision /
model linkage; 4/45, 10/45, 2/45 aborts); historical failures remain visible.

Next valuable local step is authorized GT annotation/QA on existing images,
then a separate experiment design before PTQ; do not reuse holdout or run
another candidate loop. Existing M4.2 narrow YOLOE profile PASS is separate.
M4.3–M4.6 and whole M4 remain incomplete; CM5 orchestration defects/hardware
validation remain blockers, not inferred host results. Detailed outcome and
raw evidence: [`yolo11n-local-int8-final-20261119.md`](../m4/yolo11n-local-int8-final-20261119.md)
and the linked run-specific execution record.

### YOLO11n static INT8 paired-45 disposition — 2026-11-18

Independent review **PASS** applies to the exploratory paired measurement
packet. Architect **ACCEPTS the bounded measurement** and **REJECTS promotion
of the current all-Conv INT8 candidate** because descriptive FP32/INT8
divergence is large. This is not a ground-truth accuracy failure: no GT/mAP
evaluation or accuracy gate was run. No CM5 or inference timing/FPS claim.

On the fixed 45-image host set, equal feed-tensor hashes were verified for all
45 pairs. FP32 controls passed 3/3; FP32 used 5 warmups + 3 controls + 45
evaluation calls, INT8 used 5 warmups + 45 evaluations. Results were 184 FP32
and 136 INT8 post-NMS detections, 122 matched, 62 unmatched FP32, 14 unmatched
INT8, across 21 classes. These are unmatched outputs, not recall/false-positive
rates; added outputs may be true positives. The 80-class model was unchanged.
Full report and raw run-specific evidence:
[`yolo11n-static-int8-paired45-20261118.md`](../m4/yolo11n-static-int8-paired45-20261118.md),
`results/m4/yolo11n-paired45-{capture,analysis,execution}-20261118-luna-02/`.

No alternative candidate was generated. Read-only PREP is complete:
the exact 88-Conv graph is partitioned into 40 backbone + 23 neck Conv nodes
selected and 25 `model.23` Detect-module Conv nodes excluded. The existing
877-path inventory yielded 433 candidates after overlap/dHash/source filters;
64 were deterministically frozen at seed 1, balanced 32 COCO / 32 OpenImages.
Source/scene independence remains UNKNOWN; only 15 development-45 source IDs
are identifiable while 30 Roboflow entries have unresolved source metadata.
Source-ID disjointness is confirmed against identifiable IDs; exact-SHA/dHash
checks cover all 45. Reviewer additionally identified two selected
`domestic_fishbowl_desk` images in one shared leakage block; 62 image scene
labels remain unresolved. This is a pooled 64-image holdout, not 64
independent scenes. Full manifests, exclusion flags,
source hashes and node lists are in
`results/m4/yolo11n-selective-prep-20261118-luna-01/`. The original 45 is
development data for this hypothesis. Generation/inference remains
unauthorized pending independent review and separate authorization. YOLOE
M4.2 PASS, cross-model priority order, and YOLO11s exclusion remain unchanged.
Ограниченная подготовка runner и mock-тесты описаны в
[`yolo11n-selective-int8-implementation-prep-20261119.md`](../m4/yolo11n-selective-int8-implementation-prep-20261119.md);
13 целевых mock-тестов прошли. Модель selective не создавалась, inference не
выполнялся. Подготовительный пакет готов к independent review; M4 не закрыт.

### Selective YOLO11n generation update — 2026-11-19

По решению архитектора EXECUTE/CONTINUE выполнен ровно один selective
generation и load-only structural audit. Import smoke фактического worker
интерпретатора прошёл: Pillow 13.0.0, ONNX Runtime 1.31.0, ONNX 1.23.2,
NumPy 2.2.4. Получен артефакт
`results/m4/yolo11n-selective-int8-generation-20261119-luna-01/output/attempt/yolo11n-int8.onnx`,
SHA-256 `084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c`.
Structural audit PASS: 63 Conv имеют валидный INT8 weight QDQ; 25 исключённых
Conv сохранили FP32 initializer bytes/hash; неподдержанных/пропущенных Conv
нет; 80-class mapping и IO shapes сохранены. Audit session —
CPUExecutionProvider, threads 2/1, profiling off, `run_calls=0`. Calibration
использовала 64 зафиксированных feed; evaluation/holdout/dev inference не
выполнялись.

Это только host structural gate: нет accuracy/parity, performance/kernel
coverage или CM5 результата. Сохранены два advisory warning quantizer о
preprocessing; frozen config NONE не менялся. Raw packet, stdout/stderr,
resource guard и graph/weight audit в generation root; сводка `run-summary.md`,
проверка и SHA ledger в `final-record-01/`. Передать candidate reviewer; не
объявлять scientific PASS или M4 завершённым.

## Active coordination — 2026-11-15

### YOLO11n FP32 host screen addendum — 2026-11-16

One authorized host CPU export produced ONNX SHA-256
`baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d`.
On three fixed images, both original-PyTorch→prepared-PyTorch and
prepared-PyTorch→ONNX Runtime raw comparisons passed the declared
componentwise tolerances. A subsequent offline trace found identical retained
proposal indices, classes and order in all six post-NMS comparisons, with
boxes and scores within the declared tolerances. Exact floating-point
lists were not identical. Evidence:
`results/m4/yolo11n-fp32-export-preflight-20261116-terra-f931/REPORT.md` and
`results/m4/yolo11n-fp32-nms-offline-20261116-terra-e742/REPORT.md`.
This is only a three-image host numerical screen, not deployment acceptance,
COCO accuracy, CM5 measurement, or milestone completion. NCNN precision and
the relationship between its historical model and this checkpoint remain
unresolved; COCO ground-truth accuracy remains unknown.

### User-directed YOLO11n NCNN track update — 2026-11-16

The separate YOLO11n detection-only investigation remains the top item in the
user-directed cross-model order; this is **not** M4.2 evidence and does not
change the accepted YOLOE M4.2 PASS or its model order. YOLO11s remains
excluded. Three controlled YOLO11n NCNN attempts are now recorded, all
**ABORTED / scientific BLOCKED** on the frozen throttle-warning guard:

| Attempt | Guard/parser | Persisted measured records | Outcome |
|---|---|---:|---|
| 2026-11-15 older attempt | legacy safety v3 / watchdog v2 | 4/45 | ABORTED; no completed baseline |
| 2026-11-16 new attempt | safety v4 / watchdog v3 / strict `throttle-parser-v1` | 10/45 | ABORTED; no completed baseline |
| 2026-11-16 after user-reported adapter change | same reviewed safety v4 / watchdog v3 / strict `throttle-parser-v1` | 2/45 | ABORTED; no completed baseline |

Evidence and raw identities are preserved at
`results/m4/yolo11n-baseline-execution-20261115-mluna-01/` and
`results/m4/yolo11n-baseline-execution-20261116-luna-01/` and
`results/m4/yolo11n-baseline-after-psu-20261116-luna-01/`. The middle report
corrects its earlier mistaken statement that the user requested three
threads: the authorizing protocol said **4 threads**, 3 zero-input warmup forwards,
45 measured, 48 total; actual packet/harness used four threads.

The preserved NCNN model hashes are param
`a86e075ff708b84e3e0d920a37ce3e3d9c56665b7956326152a6f988f4c43911`, bin
`473134686ff9f37d94486736e61e0dd56bf0e5a9851e205c923b201ac80146ee`, and
metadata `6c4a8cd7d1144b954eccdf54e3b8670d3f89db0840469c0ed6e8bb9be265f849`.
All three runs used the same declared NCNN options with 4 threads, FP16 storage/packing/arithmetic
enabled, INT8 inference enabled, Vulkan disabled, and packing layout,
Winograd and SGEMM enabled. These runtime options do not establish model
weight precision: label remains backend-specific/unknown, **not FP32**. The
fixed 45-image manifest is not COCO ground truth; COCO accuracy/quality remains
unknown. No full-set accuracy, successful baseline, speedup, or M4 milestone
PASS follows from these partial aborts.

In the second (10/45) attempt the guard captured the complete current raw bytes
`b'50000\n'` (`NTAwMDAK`) and the profile ABI parsed them as hexadecimal
`0x50000`; this applies only to that sample. No historical number is
back-decoded and no cause beyond the guard's throttle-warning abort is
inferred. The full raw status and partial-run statistics are linked in its
execution report. The STOP disposition below is the decision recorded after
this attempt, before the later separately authorized adapter-change attempt;
see its recorded outcome and the current STOP disposition below.

Before the third attempt the user reported replacing the power adapter.
Manufacturer/model/rating are unknown and the change was not independently
verified. The strict guard passed its preflight at 61.15°C with raw throttle
`b'0\n'`; it later aborted on complete runtime bytes `b'50000\n'` (current
sample only, ABI parse `0x50000`). The current result is **2/45**, 8
detections, 2 nonempty NPZ outputs and one preserved zero-byte partial NPZ.
The raw snapshot and pre/post source/model/input hash checks are in the
`after-psu` result directory. This adds no inference about power cause or
adapter effectiveness. STOP remains active: no more remote/hardware activity,
inference, retries, guard changes, firmware queries, reset, governor or power
changes. A further hardware attempt requires a new explicit user
authorization after review and any required user intervention.

### M4.3 synthetic-Conv host-only package — separate scope

User authorized M4.3–M4.6 research and project-venv/CM5 work. That bounded
M4.3 package included host-only generation and compatibility testing of
one synthetic dynamic-Conv candidate, plus additive benchmark-harness fixes.
It did not include full-model quantization, detector inference, or a CM5
probe. This is distinct from the separate YOLO11n NCNN track above. Existing
uncommitted artifacts remain user work. No model replacement,
Git push, destructive Git action, or power/thermal configuration change is
authorized.

Milestone scope comes from `SEARCHDIFFUSION_CONTEXT.md`; the operational gates below are architect acceptance criteria, not additional historical milestone definitions.

| Milestone | Objective | Current assessment | Gate |
|---|---|---|---|
| M4.2 | ONNX operator profiling | PASS: final independent evidence review; architect ACCEPT/PASS for exact FP32 CM5 N7 fixed-45 pass | Closed only within this narrow scope; limitations below remain explicit |
| M4.3 | Dynamic/selective INT8 exploration | HOST TINY-CONV COMPATIBILITY ONLY; NOT VALIDATED | Dynamic MatMul candidate rejected as a no-op. One named synthetic Conv was converted with ORT dynamic QInt8 weights; host graph/runtime compatibility passed. CM5 kernel coverage and full-model candidate scope remain unverified. |
| M4.4 | Static INT8 PTQ and calibration | UNSTARTED / NOT VALIDATED | Held-out calibration separate from evaluation; generated-graph coverage and quality evidence; do not skip M4.3 |
| M4.5 | Backend comparison | UNSTARTED / NOT VALIDATED | Justified alternative, equivalent model behavior and controlled CM5 comparison |
| M4.6 | Sustained validation and recommendation | UNSTARTED / NOT VALIDATED | Real sustained CM5 latency, memory, temperature and power-status evidence |

M4.4–M4.6 remain unstarted, not failed experiments. CM5 availability was
confirmed through the documented `drone` endpoint in read-only discovery.
The current M4.3 package has generated only one synthetic Conv candidate and
run it only on the host. No full detector model was quantized or inferred.
Overall M4 remains incomplete.

### Current M4.3 prerequisite package

Architect disposition: host-only tiny-kernel probe packet prepared; independent
review is pending. The original prerequisite snapshot is
[M4.3 prerequisites](../m4/m43-prereq-20261115.md); the additive probe report
is [M4.3 Conv kernel probe](../m4/m43-conv-kernelprobe-20261115.md).
The host-generated candidate was produced using ORT's actual dynamic
quantizer, then audited as one `ConvInteger` with signed INT8 weights and
dynamic UINT8 activation. Host ORT CPU EP compatibility passed on the
deterministic synthetic input; MAE/max-error are descriptive only. Latest
tests: 9 benchmark-harness tests, 6 tiny-probe tests, and 5 reused M3 runtime
tests passed. Raw evidence and exact commands are in
`results/m4/m43-kernelprobe-evidence-20261115-mluna-04/`. No CM5 probe,
full-model quantization/inference, accuracy claim, speedup, or milestone PASS
occurred. CM5 quantizer import is blocked by absent `onnx`; no installation
was attempted.

### M4.2 closure disposition — final review accepted

Independent reviewer **PASS** by read-only evidence inspection; architect
**ACCEPT/PASS**, continuing only closure of M4.2. Reviewer did not independently
reproduce hashes, tests, inference or raw-output parity. The accepted scope is
the exact FP32 model, CPU EP/ORT_ENABLE_ALL 2/1 threads, N7 and one fixed
45-image pass. Raw process status remains `completed_unreviewed`; the later
acceptance is not written into historical artifacts.

Final report: [M4.2 B2](../m4/m42-b2-final-20261115.md). B2 model-only wall
mean/p50/p95 421.101/416.486/434.444 ms, population stddev 7.296 ms;
kernel-event mean/p50/p95 417.485/412.650/430.867 ms, stddev 7.329 ms.
Conv/QuickGelu/Einsum shares 60.278/14.540/14.532%. Full trace reaggregation
matched the report: 50 total runs, 5 warmups excluded, 45 measured.
Runtime comparison reported 240 detections, zero box/score errors, exact
masks/IoU1 and 45/45 passed. `parity_recomputed=false`: new raw outputs were
not archived. Baseline optimization UNKNOWN; no causal overhead/speedup.
RSS NOT RECORDED, power UNKNOWN, no sustained/GT accuracy/other-N/INT8 claims.

History below is retained as chronological snapshots, not current status.

### First engineer handoff

Engineer performed a read-only source audit; no changes, tests, or fresh measurements. Execution is BLOCKED by the engineer's command-approval requirement. Reported concerns (pending independent verification): malformed/overlapping trace events, mask threshold 0.999 rather than 1.0, box-tolerance implementation, and missing identity/output-comparison tests. Independent read-only review has been requested. Architect decision: revise before closure; do not select quantization.

### Independent review and architect disposition

Reviewer returned **FAIL** after read-only inspection, not test execution. Confirmed inadequate malformed/overlapping event rejection, mask IoU gate 0.999 rather than 1.0, absolute-only box tolerance (stricter but different from the declared contract), missing regression tests and incomplete provenance/configuration linkage.

Correction: reviewer located historical raw baseline report/masks, operator report/trace and graph metadata at the documented `results/m4/` paths. Earlier absence statements describe the handoff inspection, not current availability. Reviewer inspected excerpts, not complete trace/masks or recomputed hashes.

Architect decision: **revise** M4.2. Engineer assigned narrowly scoped fixes, regression tests and provenance improvements under existing permissions. No quantization selection or milestone advancement. Fresh execution and exact-source hardware validation remain unaccepted.

### Revision handoff

Engineer revised `scripts/m4/profile_onnx_ops.py`, added `tests/m4/test_profile_onnx_ops_contract.py`, and recorded outcomes in `docs/m4/m42-revision-20261115-engineer-01.md`. Claimed fixes await independent review.

Execution attempts: `python -m pytest` failed because `python` was unavailable; `python3 -m pytest` failed because pytest was unavailable. **Zero tests collected or passed.** No fresh trace reaggregation, mask decoding, inference, hashes or hardware validation. Revised-source review requested; previous FAIL is not cleared. Do not install dependencies or evade execution approval.

### Revised-source independent review

Reviewer returned **PARTIAL**: principal trace and parity defects are corrected in source, but tests remain unexecuted. Remaining issues: explicit box/score/class shape and finite-value contracts, broadcastable malformed outputs, image identity/archive checksum rejection coverage, and incomplete Git/baseline effective-optimization provenance. Architect decision: continue bounded revision, not milestone advancement.

Correction: pytest is not required; the selected tests use standard-library unittest. Reviewer proposed bytecode-disabled targeted unittest discovery, subject to execution approval and installed NumPy/OpenCV/ORT dependencies. Import failures would not constitute passing tests. Engineer assigned remaining fixes and approval-respecting targeted validation.

### Second revision handoff — execution approval pending

Engineer reports strict output shapes/counts/finiteness, empty-detection handling, additional identity/parity tests and explicit baseline optimization uncertainty. Handoff: `docs/m4/m42-revision-20261115-engineer-02.md`. Independent read-only review requested. Tests executed this revision: **0**.

Pending approval:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests/m4 -p 'test_profile_onnx_ops*.py' -v
```

Read-only Git/hash commands are listed in the engineer handoff and remain pending approval. No dependency installations, hardware experiments or quantization have occurred.

### Second revision independent disposition

Reviewer verdict **PARTIAL**: previously substantive source defects appear addressed by inspection; no new material parity defect found. Ten test methods are expected, not executed results. Remaining gates are successful test execution, verified provenance, full trace/archive validation, baseline optimization comparability and revised-source CM5 evidence. Low-priority hardening remains for malformed non-string kernel `op_name`/`provider` metadata.

Architect decision: accept bounded source corrections provisionally; keep M4.2 open and **pause execution pending requested approval**. No further milestone advancement or quantization selection.

### Subsequent authorized execution and B1 abort

The first authorized system-Python unittest failed on missing `cv2`.
Stage A subsequently created one isolated host Python 3.12 environment;
the targeted operator-profiler suite passed **10 tests**, exit 0. This
supersedes the earlier zero-executed-test snapshot, not its history.
B0 identified the documented `drone` endpoint as CM5 and checked inputs/raw
artifacts. B1 was **aborted before model spawn** on the first sensor RPC
timeout (0.056389587 s); no accepted preflight sample or profiler output.
No automatic retry occurred. The cause was not established by later timing
diagnostics. Combined-worker and actual-worker no-model validations were
separate authorized safety steps, not model profiling or B1 retries.

### B2 and recovery; final-review transition

After safety/readiness review, one B2 ran with frozen safety v3 and four
production files. Model return code 0, cleanup errors empty, 513 guard pairs;
preflight 63.9°C, sampled maximum 81.5°C. Separate PID/start-ticks checks
confirmed parent/model/workers absent. Recovery did not relaunch anything:
23 remote artifacts matched the initial retrieval and offline validation
was byte-identical. Raw run status: `completed_unreviewed`.

The initial B2 recovery handoff was **final review PENDING**, architect
CONTINUE final review. The subsequent independent read-only verdict is
**PASS**; architect **ACCEPT/PASS** now closes the narrow M4.2 gate.
This does not establish independent raw-output parity or authorize M4.3.
All source/input/output identities, commands and ephemeral-evidence
retention warning are recorded in the linked final M4.2 document.

## M4.2 hypothesis and protocol

Hypothesis: the existing profiler isolates measured ORT kernel events correctly and does not alter FP32 detection/segmentation outputs. Operator-event fractions identify investigation priorities, not predicted wall-time gains.

- Audit/reuse `scripts/m4/profile_onnx_ops.py`, graph inspection, and existing tests.
- CPUExecutionProvider, ORT_ENABLE_ALL, intra/inter threads 2/1; five warmups; sorted 45-image measured pass; N=7; unchanged 640×640 preprocessing, confidence 0.10, NMS IoU 0.70, max detections 300.
- Verify model, vocabulary, image hashes/order, graph metadata and baseline archive identity before comparison.
- Exclude initialization/warmups from kernel aggregation. Distinguish elapsed kernel durations from inference wall time and decoding-excluded pipeline latency.
- FP32 profiling parity: identical class/order, boxes `atol=1e-2, rtol=1e-4`, scores `atol=1e-4`, mask IoU 1.0; report actual errors, not only threshold outcomes.
- Test warmup/event-span exclusion, malformed/missing/overlapping events, aggregation units/counts, identity rejection and output comparison.
- Record exact commands, revision/dirty state, versions, settings, hashes, raw evidence and limitations in fresh paths.
- Engineer executes; reviewer independently inspects evidence read-only; architect accepts, revises or rejects. No quantization selection before reviewer assessment.

## Historical context, not fresh measurements

M4.1 reports inference mean 389.11 ms, decode-excluded pipeline mean 413.51 ms (2.42 reciprocal-mean FPS), peak RSS 671.9 MiB, maximum sampled temperature 81.5 °C.

M4.2 reports profiled inference 408.79 ms, Conv/Einsum/QuickGelu kernel-event shares 60.81%/14.86%/13.78%, and bit-identical masks. Referenced raw artifacts were absent at handoff; these values have not been freshly reproduced or independently accepted in this coordination run.

Reference model SHA-256: `c2147ccf44bec1996a1ab4a0adf42dc10335e86f0275bbf1eacdea428a2e3518`.

See `M4_EXPERIMENT_REGISTRY.json`, `M4_DECISION_LOG.md` and `M4_FINAL_REPORT.md`.

## User-directed cross-model research order — additive note, 2026-11-15

This note records the user's revised research priority; it does **not** amend
the historical M4 milestone definitions or M4.2 acceptance.

1. YOLO11n detection-only on COCO (current priority).
2. YOLOE-26n-seg Variable-N ONNX detector.
3. MobileCLIP2-B ONNX text encoder.
4. YOLOE Text Head ONNX.

YOLO11s is explicitly excluded from consideration, export and quantization.
This order concerns investigation priority, not architecture: the existing
YOLOE text dataflow remains MobileCLIP → Text Head → YOLOE. No INT8 success is
presumed for any model. Each needs a preserved model-specific baseline,
coverage and quality gates, controlled performance evidence and CM5 review
before promotion; negative/no-improvement findings remain valid research
outcomes.

The M4.2 YOLOE PASS remains limited to its accepted FP32 CM5 N=7 fixed-45-image
operator-profile scope. The earlier YOLOE selective-Conv preparation remains
paused, and its two failed synthetic test runs remain failed historical
records. The present YOLO11n NCNN recovery packet
(`results/m4/yolo11n-ncnn-recovery-20261115-mluna-03/`) is preliminary and
not independently reviewed. It identifies current NCNN artifacts and hashes
current image bytes, but does not establish historical input-byte identity,
checkpoint provenance, or FP32 precision from `quantize: null`. The NCNN
historical benchmark is not an FP32 ONNX baseline or COCO ground-truth
evaluation. COCO acquisition remains blocked pending a documented source and
license, permitted split/annotations, storage and evaluation plan. No
inference, export or quantization is authorized here.

## YOLO11n retrospective GT32 saved-raw diagnostic — additive update, 2026-11-19

The earlier local YOLO11n report's “GT/mAP unknown” statement remains a
historical snapshot, superseded only for this retrospective 32-image COCO
train2017 subset. One authorized offline job scored saved FP32 and
selective-INT8 raw outputs. FP32 AP@[.50:.95] was
0.3671032197471169; selective INT8 was 0.3142029212853451; delta
-0.0529002984617718 fraction / **-5.2900298462 pp**. AP50 delta
-6.2825770640 pp, AP75 -8.5376278419 pp, AR@100 -5.1248972723 pp. The
proposed diagnostic 1 pp AP-loss limit was not met. Actual metric review is
**PASS**; architect ACCEPTS the metrics as valid for this bounded diagnostic
and **REJECTS selective promotion**. Retain FP32. This does not undo the prior
preservation FAIL and is not official val2017 or unbiased validation.

GT contains 32 images, 393 annotations, 5 crowd annotations and the full
80-category COCO mapping. 28 categories have nonzero support; 52 have zero
support and AP remains undefined/null. The remaining 32 OpenImages images in
the mixed holdout still have no GT; the separate mixed 45-image set also
remains without GT, and manual QA remains blocked. No CLIP-derived GT or class
remapping occurred. Prediction counts 8,085/8,445 are from the low-threshold
saved-raw scoring run, not confidence-0.25 screening counts.

The engineer-materialized reviewer gate JSON is a machine-readable approval
record, not a cryptographic signature; its original hash/artifact is
preserved. Metric source/results:
`results/m4/yolo11n-gt32-ap32-postreview-20261119-luna-02/POSTRUN-REPORT.md`
and `lineage.json`. Local image-byte identity to original COCO/Flickr is not
attested; no inference or model/data changes occurred.

Historical status: earlier SCP staging failures and the first metadata-parser
abort before inference remain preserved in their run records. The corrected
packet subsequently completed its one authorized guarded CM5 pair; those
execution blockers are resolved for this diagnostic only, not erased. The
separate GT32 retrospective review is documented at
`../m4/yolo11n-gt32-retrospective-diagnostic-20261119.md`. M4 remains
provisional/incomplete; M4.5 backend comparison and M4.6 sustained testing
remain unperformed. No future-model implementation is authorized here.
Publication permissions remain unresolved.
