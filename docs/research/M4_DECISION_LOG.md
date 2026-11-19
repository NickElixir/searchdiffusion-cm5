# M4 decision log

## 2026-11-19 — D015: accept bounded YOLO11n CM5 measurement; close phase negative

Final CM5 performance-diagnostic review verdict: **PASS**, based on read-only
inspection, not independent reproduction of hashes, tests, inference,
parity, or measurements. Architect accepts the measurement PASS only for its
bounded descriptive scope, **rejects selective-INT8 promotion**, retains the
FP32 baseline, and closes the bounded YOLO11n optimization phase with a
negative optimization outcome. This does not close whole M4 or authorize
future-model implementation.

The one fixed-order block (FP32 first, then selective INT8; five warmups and 45
timed calls each) showed model-only mean latency 305.624/289.390 ms and
pipeline mean 442.887/420.927 ms. The corresponding one-block latency
reductions are 5.31% and 4.96%; FP32/INT8 ratios are 1.0561 and 1.0522.
No statistical significance, repeated-block, or sustained-performance claim
is made. Temperature ranged 60.05–74.9 °C and CPU0 frequency 1.5–2.4 GHz over
805 samples; all sampled throttle masks were zero, but power health is
UNKNOWN. VmHWM 745,844 KiB (728.36 MiB) is cumulative whole-process HWM, not
per-model memory.

This small performance difference does not outweigh the separate GT32
diagnostic's −5.2900298462 pp AP@[.50:.95] change against a proposed <=1 pp
bound. GT32 metric validity was accepted for its retrospective 32-image COCO
train2017 subset only; it is not unbiased validation. The 32-image GT and
45-image performance sets differ. Selective and all-88 INT8 remain rejected;
no tuning follows. CM5 raw output tensors were not archived and kernel
profiling was off; numerical parity and actual quantized-kernel coverage are
not established. Full account: `../m4/yolo11n-phase-final-20261119.md`.
M4 remains provisional/incomplete; M4.5/M4.6 are not completed here.

## 2026-11-19 — D014: final selective post-review; reject promotion and stop

The independent reviewer returned **OVERALL FAIL for the predeclared
research-promotion gates** and **VALID measurement/provenance on inspected
evidence**. Review was read-only: it did not independently reproduce the
capture, analysis, hashes, tests or measurements. Architect accepts the gate
FAIL and **REJECTS selective promotion**. The locked holdout result is not a
ground-truth accuracy FAIL.

Selective holdout64 pooled results: FP32=541, matched=418, lost=123, added
INT8=59, INT8 total=477. Matched/FP32=0.7726432532 (min 0.95 FAIL);
added/FP32=0.1090573013 (max 0.05 FAIL); median matched IoU=0.9679191
(min 0.90 PASS); linear p95 matched absolute score error=0.2395961
(max 0.05 FAIL). Three of four frozen gates fail. Candidate parameters and
model are not adjusted. The all-88 45-image counts are from a different set;
no comparative selective-improvement claim is valid.

**STOP** all further inference, PTQ/config tuning, candidate generation,
profiling/benchmark and CM5 activity for this two-configuration cycle. Retain
FP32 and preserve both derived candidates and all historical failures.
Recommended next local work is GT annotation/QA on existing images followed
by a separately reviewed study design; no holdout reuse or automatic PTQ loop.
No GT/mAP, inference speed/FPS/p50/p95, actual INT8 kernel, CM5, power or
thermal result exists. Whole M4 remains provisional/incomplete. See
[`yolo11n-local-int8-final-20261119.md`](../m4/yolo11n-local-int8-final-20261119.md)
and linked execution evidence. This decision supersedes earlier selective
“pending review” handoff language, without rewriting those historical records.

## 2026-11-18 — D011: accept exploratory paired measurement; reject INT8 promotion

Independent reviewer: **PASS** for the exploratory paired measurement packet.
Architect decision: **ACCEPT the measurement as complete for its bounded
descriptive scope; REJECT promotion of the current all-Conv INT8 candidate**.
This is not a GT accuracy FAIL. The 45-image results show descriptive
divergence only: 184 FP32 vs 136 INT8 post-NMS outputs, 122 matched, 62
unmatched FP32 outputs and 14 unmatched INT8 outputs. Additions are not
classified as false positives; no GT/mAP metric was computed. All 45 feed
tensor hashes matched, and 3/3 FP32 archived controls passed.

The original 45-image set is development data for the proposed
head-FP32/backbone-neck-INT8 hypothesis. Bounded read-only preparation is now
complete: 40 backbone + 23 neck Conv nodes are selected; all 25 model.23
Detect-module Conv nodes are excluded (63 + 25 = 88). The existing 877-path
inventory yielded 433 eligible images after calibration/development exclusion;
one seed-1 64-image holdout was frozen, balanced 32/32 by origin and capped at
one per source ID. Scene independence remains UNKNOWN. The hypothesis does
not establish the DFL node as causal. Keep all 80 classes. This preparation
does not authorize generation, inference, profiling, benchmark, or CM5
activity.

Any later candidate requires its own explicit authorization, new checked-
absent run path, reviewed packet and predeclared criteria. The pooled
relative-to-FP32 descriptive thresholds are frozen before any future holdout
run; they are exploratory preservation criteria, not GT accuracy or milestone
criteria. The holdout is not 64 independent scenes: two images share the
known fishbowl leakage block and 62 scene labels are unresolved. M4.2 YOLOE
PASS, model priority order, and YOLO11s exclusion are unchanged. Details:
`../m4/yolo11n-static-int8-paired45-20261118.md`.

## 2026-11-19 — D012: подготовка selective runner; сохранить execution gate

Принять только ограниченную подготовку кода/тестов: guarded-runner поддерживает
зафиксированный selective config, mock-регрессии проверяют partition, QDQ,
сохранность исключённых FP32 weights и failure paths. Единственный
authoritative config — полный `proposed-quantization-config.json`,
SHA-256 `df476358818ad49105f30b769d2c152042cea3a147001765b66c62f3dd682f06`;
соседний selective JSON — только sidecar списка узлов. Исторические all-88 и
FP32 artifacts сохранены.

Последняя целевая mock-команда завершилась: 13 passed за 0.69 s. Проведены
строгая JSON-проверка с duplicate-key отказом, проверка config/partition,
основных baseline/calibration hashes и отсутствие будущего output root;
полные команды и логи сохранены в readiness evidence. Это не quantizer,
inference, numerical parity, accuracy, benchmark или CM5 evidence.
Подготовительный пакет передать на independent review. Генерацию, inference и
CM5 не выполнять; M4 не закрывать. Отчёт:
`../m4/yolo11n-selective-int8-implementation-prep-20261119.md`.

## 2026-11-19 — D013: один selective generation; передать candidate на review

Архитектор дал EXECUTE/CONTINUE для ровно одного selective 63/25 generation с
load-only checker. Фактический worker import smoke прошёл в launcher-selected
venv; Pillow отсутствует только в неиспользованном project venv. Установки и
download не выполнялись.

Единственный новый candidate:
`results/m4/yolo11n-selective-int8-generation-20261119-luna-01/output/attempt/yolo11n-int8.onnx`,
SHA-256 `084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c`.
Структурный audit прошёл: 63 выбранных Conv с валидным INT8 weight QDQ; 25
исключённых Conv с байт-идентичными FP32 weights; 0 unsupported/missing Conv;
IO signatures и 80-классовая карта неизменны. ONNX Runtime 1.31.0, только
CPUExecutionProvider session load; threads 2/1, profiling off, `run_calls=0`.
64 calibration feeds обработаны. Launcher завершился exit 0, guards passed;
время задания 13.38495 s и peak observed process-tree RSS 528,535,552 bytes —
это не inference latency/performance measurement.

Результат — только host structural PASS, **не** numerical parity, accuracy,
deployment или M4 PASS. Holdout, development inference, profiling, benchmark и
CM5 не запускались. Два preprocessing advisory warnings сохранены; frozen
параметр NONE не менялся. FP32/config/calibration/evaluation/helper/profile и
protected calibration image hashes совпали до/после. Передать полный raw
packet и candidate на review; повторную генерацию не выполнять.

## 2026-11-15 — D001: audit existing M4.2 before quantization

**Decision: continue with bounded profiler audit; defer quantization selection.**

Existing profiling code and historical CM5 results must be reused rather than duplicated. The handoff identifies missing local raw profiles and baseline masks. A report alone does not close the evidentiary gate.

Research-engineer is assigned implementation audit, safe tests and artifact/hardware discovery. Research-reviewer will independently assess the resulting code and evidence before architect acceptance. No INT8 or backend experiment is accepted yet.

The historical Conv-heavy profile justifies investigating Conv coverage, but does not justify skipping M4.3 or claiming a speedup. Subsequent candidate choice must account for actual quantizer/kernel support, dynamic vocabulary and quality.

## 2026-11-15 — D002: revise, do not close M4.2

Engineer reports potential trace-validation and parity-threshold gaps; no fresh tests or implementation changes were completed because command approval is required in that agent. Request independent read-only review now. Execution remains blocked; do not route commands through another agent to evade approval. Hardware availability remains unknown.

## 2026-11-15 — D003: accept reviewer FAIL; request revision

Independent reviewer confirmed trace-validation, acceptance-contract, test-coverage and provenance defects. Architect accepts FAIL for the current M4.2 acceptance gate and chooses **revise**, not reject the profiling hypothesis. Delegate bounded fixes through permitted tools; execution permissions remain unchanged.

Reviewer located historical raw files in the documented `results/m4/` paths, correcting the earlier availability assumption. Report excerpts support historical zero box/score differences and IoU 1.0, but no new checksum verification or execution occurred. Historical success does not cure defective acceptance logic.

## 2026-11-15 — D004: review revised code; retain execution gate

Engineer supplied profiler fixes and synthetic tests but neither pytest command executed tests: `python` unavailable and `python3` lacks pytest. No dependency installation authorized by this decision. Request independent read-only review, including whether the tests can use standard-library unittest once command execution is approved. Previous FAIL remains uncleared; no quantization selection.

## 2026-11-15 — D005: accept PARTIAL source review; revise remaining gaps

Reviewer confirms principal source corrections but identifies malformed-output shape acceptance, missing identity-path tests and incomplete provenance. Accept PARTIAL, delegate remaining bounded fixes and retain all execution/hardware gates. Pytest is unnecessary: targeted unittest is the proposed validation route, subject to command approval and existing dependencies. No installation or quantization decision is authorized.

## 2026-11-15 — D006: provisionally accept source corrections; pause for approval

Second revised-source review finds prior substantive defects addressed and returns PARTIAL. Accept these source corrections provisionally, not as executed validation. Record low-priority kernel metadata schema hardening for follow-up. Pause at command approval rather than repeatedly revise without test evidence. Ten expected test methods are not ten passing tests. Provenance, comparison configuration, complete raw-evidence validation and exact-source CM5 acceptance remain unresolved; no quantization selection.

## 2026-11-15 — D007: execute bounded validation; CONTINUE final review

Subsequent explicit authorization allowed environment discovery and an
isolated host runtime/dev environment. Ten targeted tests then passed;
the earlier missing-python/pytest/cv2 failures remain history, not passes.
B0 established CM5/input availability. B1 aborted before model spawn on
first sensor RPC timeout (0.056389587 s); no automatic retry occurred.
Separate diagnostic and actual-worker no-model safety steps preceded the
single authorized frozen-source B2.

B2 returned model exit 0, raw status `completed_unreviewed`; recovery found
23 unchanged remote artifacts and confirmed process cleanup without another
launch. The initial recovery handoff was **final review PENDING**.
Architect decision at that stage: **CONTINUE final review**, not closure.
Source/input hashes, full trace and runtime summaries were handed off;
new raw model outputs were not archived, so `parity_recomputed=false`.

## 2026-11-15 — D008: ACCEPT/PASS narrow M4.2; stop before M4.3

Independent reviewer returned **PASS** by **read-only evidence inspection**,
not independently reproduced hashes, tests, inference or raw-output parity.
Architect explicitly **ACCEPTS/PASSES** only exact FP32 CM5 N=7,
fixed 45-image ONNX operator profiling.

Acceptance records: inspected successful host 10-test log; artifact/source/
configuration linkage; full trace 50 runs with 5 warmups excluded and
45 measured, exact report reaggregation; runtime comparison reporting
240 detections, zero box/score errors and exact masks/IoU1 for 45/45 images;
model exit 0 and no cleanup errors; 513 guard samples with preflight63.9°C
and sampled max81.5°C. Report:
[M4.2 B2 final](../m4/m42-b2-final-20261115.md).

Accepted limitations remain: `parity_recomputed=false`, no new output tensor
archive, baseline effective optimization UNKNOWN, RSS NOT RECORDED, power
UNKNOWN. One pass establishes neither sustained performance, GT accuracy,
other-N behavior nor INT8 coverage. No causal overhead/speedup claim.
Raw `completed_unreviewed` artifacts are preserved, not relabeled.
`/tmp` evidence locations are not archival guarantees.

**CONTINUE only M4.2 closure/documentation. M4.3–M4.6 remain unstarted and
not validated; do not execute M4.3 now.** Future proposals may investigate
dynamic/selective kernel availability/coverage/cost in M4.3. Conv dominance
motivates considering selective static PTQ in M4.4, not skipping milestones
or guaranteeing acceleration. Protect vocabulary/segmentation paths,
separate held-out calibration/evaluation and predeclare quality acceptance
in a new authorized package. The overall M4 final report remains provisional.

## 2026-11-15 — D009: user authorizes revised model investigation order

**Decision: record a separate user-directed research track; do not rewrite
historical M4 milestone definitions or infer milestone advancement.**

The user explicitly sets this investigation order:

1. YOLO11n **detection-only** on COCO (current priority);
2. YOLOE-26n-seg Variable-N ONNX detector;
3. MobileCLIP2-B ONNX text encoder;
4. YOLOE Text Head ONNX.

YOLO11s is excluded: do not propose, export, or quantize it. This is a
research/quantization/optimization order only. The YOLOE text dataflow remains
MobileCLIP → Text Head → YOLOE detector; the investigation order does not
change that architecture.

No model is promised an INT8 success. Each model requires its own preserved
baseline, operator/backend coverage, quantized numerical and task-quality
gates, controlled performance evidence and CM5 review before any advancement
claim. A negative result or no improvement is a valid outcome. This decision
does not revise M4.2's narrow YOLOE PASS, authorize an M4 experiment, or
relabel the paused YOLOE preparation. The two earlier selective-Conv
preparation test runs remain failed historical evidence, not passes.

Current bounded work remains the recovery of the historical YOLO11n NCNN
benchmark artifacts. The 2026-11-15 read-only recovery packet is preliminary
and not independently reviewed. Current image hashes establish current bytes
only, not the bytes used in the historical run; `quantize: null` metadata is
not proof of FP32 precision. The original NCNN result is not an FP32 ONNX
baseline and not COCO ground-truth evaluation. Before COCO data acquisition,
define source/license, permitted split and annotations, storage and evaluation
protocol. No acquisition, inference, export or quantization is authorized by
this decision.

## 2026-11-16 — D010: two authorized YOLO11n NCNN attempts abort; STOP

The separate user-directed YOLO11n detection-only research track is distinct
from M4.2's accepted YOLOE FP32 N=7 operator-profile scope. It does not alter
the user-directed model order; YOLO11s remains excluded.

Two controlled NCNN baseline attempts were performed under separate explicit
authorizations. The older legacy-parser attempt stopped with 4/45 measured
records; the newer strict-parser `throttle-parser-v1` attempt stopped with
10/45. Both guards recorded a throttle warning. Neither is a completed
baseline, full-set quality evaluation, FP32 claim, COCO metric, speedup, or
scientific PASS. Preserve both raw aborts at:

- `results/m4/yolo11n-baseline-execution-20261115-mluna-01/`
- `results/m4/yolo11n-baseline-execution-20261116-luna-01/`

The second factual report corrects its earlier thread-count error: the exact
approved protocol was 640 input, **4 threads**, three zero-input warmup forwards,
45 measured forwards, 48 total. The packet and harness used 4 threads. There
is no outstanding 3-vs-4 mismatch.

The second attempt's complete captured trigger bytes are `b'50000\n'`
(`NTAwMDAK`); the frozen ABI interprets this current sample as hexadecimal
`0x50000`. Do not back-decode prior historical numeric values or infer a
physical cause from this sample alone. NCNN options included 4 threads,
FP16 storage/packing/arithmetic and INT8 inference enabled, Vulkan disabled,
packing layout/Winograd/SGEMM enabled; these options do not prove model-weight
precision. Weight precision is unknown, not FP32. The 45-image manifest is
not a COCO ground-truth evaluation; COCO quality remains unknown.

**Decision: STOP all further remote/hardware activity and inference.** No
retry, guard/parser change, firmware query, reset, governor or power change is
authorized. The frozen packet is under reviewer check. Any later hardware
attempt requires a separate explicit user authorization, after review and any
required user intervention. The two partial aborts do not change M4.2 PASS or
establish M4.3–M4.6 completion.

## 2026-11-16 — D011: separately authorized after-adapter attempt aborts; STOP

After D010, the user reported changing the power adapter and explicitly
authorized exactly one additional controlled YOLO11n NCNN attempt. Adapter
manufacturer/model/rating were not provided and the intervention was not
independently verified. Only the v03 frozen `throttle-parser-v1` profile was
used; the fresh packet differed from reviewed v03 only in run/root/local
paths and run ID. No source, model, input manifest, options or guard limits
changed.

The newly authorized attempt passed preflight (61.15°C, throttle bytes
`b'0\n'`) but later stopped at runtime with reason `throttle warning`. The
complete captured terminal sample was `b'50000\n'` (`NTAwMDAK`), parsed by
the frozen ABI as `0x50000` for that current sample only. It persisted 2/45
measured records, 8 detections, 2 nonempty raw NPZ outputs, and one zero-byte
partial NPZ; no `run.json`. Remote lifecycle/receipt checks recorded cleanup
errors empty and all observed processes absent. Unconditional retrieval
completed. This is the third NCNN abort in the series (prior counts 4/45 and
10/45). No historical throttle number is back-decoded; no physical cause or
adapter effectiveness is inferred.

**Decision: STOP.** The current attempt is ABORTED / scientific BLOCKED, not
a completed baseline, FP32 result, COCO ground-truth evaluation, speedup, or
PASS. No further remote/hardware activity, inference, retry, guard change,
firmware query, reset, governor or power change is authorized. Reviewer
packet is ready for independent review; any further attempt requires separate
explicit user authorization after review and any required user intervention.

## 2026-11-19 — D012: GT32 retrospective saved-raw metrics reviewed; INT8 promotion rejected

One authorized offline job evaluated saved outputs for the preserved FP32
baseline and selective-INT8 candidate. No inference, ONNX Runtime session, or
CM5 activity occurred. On the 32-image retrospective COCO train2017 subset,
bbox AP@[.50:.95] was 0.3671032197471169 for FP32 and 0.3142029212853451 for
selective INT8 (INT8−FP32: -0.0529002984617718 fraction, -5.2900298462 pp).
AP50 delta was -6.2825770640 pp, AP75 -8.5376278419 pp, and AR@100
-5.1248972723 pp. The proposed diagnostic 1 pp AP-loss bound failed.

**Reviewer: PASS on the actual metrics. Architect: ACCEPTs metrics as valid
for this bounded diagnostic; REJECTs selective-INT8 promotion.** Retain FP32;
do not retune this candidate. This does not automatically reverse the earlier
preservation FAIL. The worker's engineer-materialized reviewer-gate JSON is
only a machine-readable approval record, not a cryptographic signature; the
historical gate artifact/hash is preserved.

This supersedes the prior “GT/mAP unknown” statement only for this exact
subset. It is not official val2017 or independent/unbiased validation. GT:
32 images, 393 annotations, 5 crowd annotations, full 80-category COCO
mapping; 28 categories have support and 52 have zero support, with AP
undefined/null. The remaining 32 OpenImages images in the mixed holdout and
the separate mixed 45-image set still lack GT; manual QA remains blocked.
There is no CLIP-derived GT or class remapping. Local image bytes were not
attested against original COCO/Flickr.

CM5 metrics remain pending; one new diagnostic CM5 benchmark is being
prepared by the engineer, not run. M4 remains incomplete. Defer publication
finalization until relevant metric/review streams are complete; publishing
models, weights, annotations or dataset contents remains blocked on
permissions/licenses. Next planning only: baseline goals/acceptance criteria
for YOLOE, then MobileCLIP/TextHead; YOLO11s stays excluded. No experiments
are authorized by this documentation update.

Evidence: `results/m4/yolo11n-gt32-ap32-postreview-20261119-luna-02/`
(`POSTRUN-REPORT.md`, `lineage.json`, metrics JSON and category support);
review-gate source path:
`results/m4/yolo11n-gt32-chain-contract-20261119-luna-4d8b/chain-attempt01/reviewer-review.json`.
