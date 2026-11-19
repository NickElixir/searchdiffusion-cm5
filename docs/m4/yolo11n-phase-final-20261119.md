# YOLO11n bounded optimization phase — final disposition (2026-11-19)

**Architect decision: ACCEPT/PASS the bounded CM5 performance diagnostic measurement; REJECT selective-INT8 promotion; retain FP32; CLOSE this bounded YOLO11n optimization phase with a negative optimization outcome. This does not complete M4 and does not authorize implementation work on another model.**

The reviewer returned **PASS** for the CM5 performance diagnostic. The verdict was supplied for this documentation update; no reviewer artifact was created here. The review was read-only inspection of the recorded evidence, not independent reproduction of hashes, tests, inference, or measurements. The earlier execution report's `COMPLETED_UNREVIEWED` and guard `completed_unreviewed` describe the run-time state and are preserved as historical facts; they are superseded for the current review disposition, not rewritten.

## Scientific disposition

The 45-image CM5 diagnostic showed a small descriptive latency advantage for the selective INT8 artifact in one paired block. It is not a statistically meaningful, repeatability, sustained-throughput, power-efficiency, or thermal-stability result. That measurement does not establish quality or justify promotion.

The separate retrospective GT32 saved-raw metric review was PASS for metric validity; the architect accepted those metrics for that diagnostic. It is a 32-image COCO train2017 subset—not official val2017, independent validation, or an unbiased test. The proposed AP@[.50:.95] loss threshold was not met: selective INT8 is lower by 5.2900298462 percentage points. Thus the metric-review PASS does **not** mean the candidate passed the quality gate. The 32-image GT diagnostic and 45-image performance development set are different datasets/protocols and must not be combined as a paired accuracy/performance evaluation.

Selective INT8 and the earlier all-88 INT8 candidate remain **REJECTED for promotion**. Keep the original FP32 baseline and all 80 classes. No retuning or candidate loop follows this negative result. This closes only the bounded YOLO11n optimization question addressed here; it does not close all YOLO11n research questions or any M4 milestone.

## CM5 measurement

The run used the preserved FP32 and selective INT8 models, in fixed FP32-first order, with 45 timed calls per configuration after five excluded warmups. The same ordered 45 images and preprocessed-feed hashes were used for both models.

| Configuration | Measurement | n | Mean, ms | Median, ms | P95, ms | Population SD, ms | Min–max, ms |
|---|---|---:|---:|---:|---:|---:|---:|
| FP32 | `session.run` only | 45 | 305.624084 | 305.425553 | 315.938959 | 7.363258 | 295.260213–320.292424 |
| Selective INT8 | `session.run` only | 45 | 289.389598 | 289.181991 | 292.023433 | 1.343634 | 286.895572–294.173141 |
| FP32 | single-image pipeline | 45 | 442.887281 | 356.515552 | 580.462780 | 183.003831 | 329.512318–1200.302782 |
| Selective INT8 | single-image pipeline | 45 | 420.927045 | 335.281494 | 548.343251 | 175.991632 | 313.197219–1145.493498 |

P95 uses linear interpolation; standard deviations are population standard deviations. The model-only mean latency reduction is about **5.31%** (FP32/INT8 reciprocal-mean ratio **1.0561**); pipeline mean latency reduction is about **4.96%** (ratio **1.0522**). These are descriptive ratios from one fixed-order block, not inferential claims. Reciprocal mean single-call latency is not camera FPS or sustained throughput. Pipeline maximums are reported without outlier removal; the large mean/median gaps and maxima are unexplained observations, not a diagnosed cause.

ORT session initialization was 80.443354 ms for FP32 and 205.677149 ms for selective INT8; initialization is outside warmup and timed-call latency.

## Protocol, provenance, and device observations

- Raspberry Pi CM5; ONNX Runtime 1.31.0; CPUExecutionProvider; intra-op/inter-op threads 2/1; `ORT_ENABLE_ALL`; profiling disabled. Python 3.12.3, NumPy 2.2.4, Pillow 13.0.0.
- Input 640×640 RGB letterbox; confidence 0.25; class-aware NMS IoU 0.45; 80 classes; seed not applicable (`null`). Five warmups and 45 timed calls per model; FP32 first; 100 forward calls total.
- FP32 ONNX, 10,701,971 bytes: SHA-256 `baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d`.
- Selective INT8 ONNX, 4,492,610 bytes: SHA-256 `084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c`.
- Ordered 45-image manifest SHA-256 `d12ef06952c7649e1ecc30ee13ba23f361573a9013c5e208e46657dfdb828d6d`; class metadata SHA-256 `2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36`.
- Guard sampled telemetry 805 times: 60.05–74.9 °C and CPU0 1,500,000–2,400,000 kHz. Sampled current, history, and unexpected throttle masks were zero. This does not certify clean power or characterize unobserved intervals; power/supply health is **UNKNOWN**.
- Process VmHWM was **745,844 KiB = 728.36 MiB**, a cumulative whole-process high-water mark. It is not a per-configuration or per-model peak and cannot support an INT8 memory-saving claim.
- Quantized-kernel execution/coverage is **UNKNOWN**: profiling was off. Numerical parity was not independently recomputed, and the CM5 diagnostic did not archive the raw output tensors. Per-image output hashes/summary fields are not a substitute for archived tensors or a parity check.
- Git revision at run: `57352659fc13e8337ee3f0af9e0c1c9dbfc64430`, dirty working tree. Exact command, environment, source hashes, raw measurements, device telemetry, recovery and hashes are retained in [`../../results/m4/yolo11n-cm5-diagnostic-execution-20261119-luna-02/`](../../results/m4/yolo11n-cm5-diagnostic-execution-20261119-luna-02/).

Fixed FP32-first order, one block, and changing frequency/temperature leave order, cache, and device-state confounds unresolved. There is no confidence interval or repeated/ABBA block. No timing is attributed to a cause.

## GT32 diagnostic and quality decision

The accepted bounded retrospective GT32 values are:

| Metric | FP32 | Selective INT8 | INT8 − FP32 |
|---|---:|---:|---:|
| AP@[.50:.95] | 0.3671032197471169 | 0.3142029212853451 | −5.2900298462 pp |
| AP@.50 | 0.5161945285287985 | 0.4533687578885245 | −6.2825770640 pp |
| AP@.75 | 0.3909675111008248 | 0.3055912326815082 | −8.5376278419 pp |
| AR@100 | 0.5463405215344899 | 0.49509154881159106 | −5.1248972723 pp |

There were 32 images, 393 annotations, five crowd annotations, and all 80 COCO categories retained; 28 categories had support and 52 had zero support (AP undefined, not zero). The proposed absolute AP-loss limit was at most 1 pp and failed. Other mixed-holdout images and the performance-development set do not have this GT. Manual QA and local source-byte attestation are absent. See [the GT32 retrospective report](yolo11n-gt32-retrospective-diagnostic-20261119.md) and its linked raw results.

This GT result strongly argues against accepting the small single-block latency difference as a deployment tradeoff. It does not establish accuracy on COCO val2017 or generalization. The earlier 64-image selective promotion gates also had three failures and one pass; the all-88 candidate was rejected. No tuning follows either rejection.

## Scope boundaries and unresolved program work

- Historical NCNN 67.864 ms is incomparable: model/precision linkage is unknown and attempts aborted at 4/45, 10/45, and 2/45. Historical SCP failure and the earlier metadata-parser abort before inference remain preserved; later successful package preflight/run resolves those execution blockers only for this completed diagnostic and does not erase their records.
- M4.5 backend comparison was not performed; no NCNN-vs-ONNX ranking is supported. M4.6 sustained testing was not performed.
- M4.3–M4.6 remain unstarted/not validated as applicable, and the whole M4 report remains **PROVISIONAL / INCOMPLETE**. No future model implementation is part of this closeout.
- No model, dataset, annotation, or raw tensor publication/license permission is inferred. Publication rights remain separately gated.

## Evidence and review

The authoritative run record and raw evidence are in `results/m4/yolo11n-cm5-diagnostic-execution-20261119-luna-02/`, especially `analysis-summary.json`, the two per-model JSONL measurement files, `guard-01/telemetry.jsonl`, `guard-01/status.json`, `launch-receipt.json`, `per-image-timings.csv`, and hash ledgers. The GT32 source is cited above. The final CM5 reviewer verdict is PASS for the bounded performance-measurement packet, based on read-only inspection; hashes, tests, inference, parity, and performance measurements were not independently reproduced.
