# YOLO11n FP32 capture / INT8 preparation — stage A

## Disposition

**Prepared only; no real-image inference, calibration, quantization, timed
benchmark, or CM5 activity was performed.** This implements a narrow future
FP32 ONNX raw-output capture primitive and synthetic contract tests. It is not
an INT8 candidate, an accuracy result, or an acceptance decision.

The preserved baseline is
`results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/stage/yolo11n.onnx`,
SHA-256
`baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d`.
The prior host screen records verified PyTorch checkpoint
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`,
but no checkpoint loading is part of this stage.

## Scope and implementation

`scripts/yolo11n/onnx_capture.py` reuses the existing PIL letterbox
implementation, binds the capture to the exact baseline hash, archived
reference NPZ hashes, frozen 45-image manifest hash, and full 80-class mapping.
It validates all image hashes, requires CPUExecutionProvider only, input
`[1,3,640,640]` and FP32 output `[1,84,8400]`, performs five zero-input
warmups, three archived-reference comparisons, then streams 45 sequential raw
outputs to distinct `.npy` files. The external reference gate uses the exact
preprocessed input tensor equality and existing FP32 raw-output component
tolerances; a mismatch aborts. It records image/tensor/output identities,
letterbox geometry, ORT version, provider and 2/1 threads. It has no timed loop.
Outputs and JSON use exclusive creation; validation rejects pre-existing output
directories and input/hash/shape/finiteness failures.

`tests/yolo11n/test_onnx_capture.py` contains mock-only contract/failure tests;
the launcher tests are synthetic policy tests. No real model inference is run
by those tests. `host_fp32_screen_launcher.py` now provides a distinct,
not-authorized `--capture-45` supervisor path with network namespace isolation,
read-only workspace/input mounts, 600 s timeout, 4 GiB memory preflight,
2 GiB disk reserve, 512 MiB output ceiling, 2 GiB sampled RSS ceiling, and
0.1 s monitoring. The existing export defaults (300 s/256 MiB) are unchanged.
RSS monitoring is sampled, not a hard memory guarantee.

The existing FP32 export screen has been inspected and retained; no original
model, result, manifest or source was replaced. Existing `scripts/m4` profiler
and profiler tests are also retained. No quantization, ONNX operator profile,
or timed benchmark was executed or generated in this stage; candidate
generation and benchmarking remain outside this capture-only authorization.

## Immutable evaluation / unresolved calibration

The intended evaluation is the exact archived 45-image ordered manifest,
not COCO. Evaluation vocabulary remains all 80 COCO names from the exported
model metadata; no class filtering or vocabulary narrowing is authorized.
Future preprocessing must exactly reuse the verified
`host_fp32_export_screen.py` helper: PIL decode and RGB conversion (no EXIF
transpose), BILINEAR resize using `round(size * scale)`, centered integer
`left/top` padding with RGB 114, float32 `/255`, contiguous CHW, then batch
dimension. Record preprocessing source hash and tensor SHA-256; no alternate
resize, color path, or normalization.

Before the 45-image pass, compare deterministic regenerated input tensors and
raw ORT outputs on the same three images used by the prior host screen against
the archived three-image ORT arrays. This is an external reference comparison,
not a self-comparison. The arrays are
`results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/inputs.npz`
(SHA-256 `73902042b688db4a6c15a1d0f42d5c60d9bd27d1348e831876a0d9c9237d48d9`)
and `ort.npz` (SHA-256
`55d316996ec8d4cd52e5968b047ec245f1689527f44ae86638a22d5be5fa801e`).
All three regenerated input tensor hashes matched the archived arrays. The
raw arrays were confirmed finite FP32 `[1,84,8400]`. Stop on missing reference
arrays, identity mismatch, shape/nonfinite mismatch, or tolerance failure.

For descriptive postprocessing, reuse the shared decoder unchanged:
single-label argmax over all 80 scores, scores `>=0.25`, decode native xyxy,
clip to image bounds before classwise NMS at IoU `0.45`, preserve its original
`np.argsort` tie behavior and final score sort; add no detection cap. Preserve
the complete 80-name mapping. Raw numerical screening proposal: box coordinates
`atol=0.01, rtol=0.0001`, class scores `atol=0.0001, rtol=0`; these tolerances
are not an accuracy/quality gate. Deterministic class-aware IoU 0.5 matching
is one-to-one greedy matching over finite positive-area boxes: sort all
potential pairs by `(-IoU, -FP32 score, -candidate score, FP32 original index,
candidate index)`, then accept pairs with IoU `>=0.5` if neither index has
been used. Report unmatched reference/candidate as lost/added, and matched
native-coordinate box and score errors. Do not claim class flips unless a
separately labeled class-agnostic match follows this same policy. These
tolerances are descriptive only. GT is not a prerequisite for the FP32
capture packet, but the archive is not established as GT-annotated; no mAP or
one-percentage-point accuracy claim is supportable.

**Calibration dataset availability is BLOCKED.** Full inventory
`results/m4/yolo11n-local45-prep-20261116-luna-02/all-existing-data-image-files.json`
scanned 1,702 image paths under the archived `data/` tree with PIL decode and
SHA-256: 1,702 readable, 1,421 unique hashes, 149 duplicate-hash groups /
281 duplicate paths. The 45-image evaluation manifest has 45 unique hashes.
Candidate source directories total 877 paths: c3_2b 180, c3_3 expansion 336,
Roboflow test 361; 30 candidate paths overlap evaluation SHA. None of the
candidate records has confirmed source/correlation-group independence
(516 unresolved; 361 unknown), leaving zero eligible images. No sample was
selected and no calibration feed was created. Threshold: min 32, max 128,
seed 0; static PTQ is therefore blocked. Machine-readable detail is in
`calibration-eligibility-review-final.json` and
`candidate-image-inventory-reviewed.json`.

Potential later candidate (proposal only; no model produced): ORT 1.31 static
QDQ, MinMax calibration, QInt8 weights and QUInt8 activations, per-channel
weights, eligible Conv nodes with constant weights. Before generation, audit
the exact graph, enumerate eligible Conv nodes, and predeclare exact selected
nodes and exclusions; do not presume final-head exclusions. Verify quantizer
API/version and calibration preprocessing. After generation inspect graph Q/DQ
coverage, fallback/unsupported operations and runtime compatibility; do not
infer conversion coverage from configuration. Actual INT8 kernels require
separate profiling. Destination must be checked nonexistent, uniquely
run-specific, and generation requires a separately reviewed exact command.
The 512 MiB cap includes outputs, logs and temporary files (estimated raw
outputs ~121 MiB; retaining 45 input tensors adds ~211 MiB). Preserve tensor
hashes instead of duplicating input tensors where sufficient. Keep at least
2 GiB disk reserve before and during execution.

## Validation status

Exact final mock-test command:

```text
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python -m pytest -p no:cacheprovider -q tests/yolo11n/test_onnx_capture.py tests/yolo11n/test_host_fp32_screen_launcher.py
```

Outcome: **11 passed in 0.24s**, exit 0. This is synthetic/mocked contract
coverage only, not inference, profiling, quantization, benchmark, or CM5
validation. Earlier failing mock runs and the export-venv pytest import failure
are preserved alongside final stdout/stderr/exit records in the run packet.
Tests were run with the existing `.venv-m42` (Python 3.12.15, pytest 8.4.2,
NumPy 2.2.4, ORT 1.31.0); no dependencies were installed.

Exact future capture invocation for review only — **do not execute without
separate authorization**. Its destination was checked absent at packet creation:

```text
/usr/bin/python3 scripts/yolo11n/host_fp32_screen_launcher.py --capture-45 --root results/m4/yolo11n-local45-capture-20261116-luna-01 --model results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/stage/yolo11n.onnx --manifest results/m4/yolo11n-local45-prep-20261116-luna-02/current-45-image-manifest.json --images-dir results/m4/cm5-preubuntu-snapshot-audit-20261116-terra-7f3c91/extracted/searchdiffusion-cm5/data/benchmark_v1/images --reference-inputs results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/inputs.npz --reference-outputs results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/ort.npz
```

This launcher uses the existing export venv Python, bwrap network isolation and
read-only workspace with only run output writable; its actual output is under
`<root>/output/attempt`. Packet must be regenerated after review if any source
hash changes. Future run evidence must also record exact command, stdout/stderr,
exit, UTC, git revision/dirty state, versions, inputs and raw output hashes.

## Changed paths

- `scripts/yolo11n/onnx_capture.py` — bounded, non-timed capture primitive.
- `scripts/yolo11n/host_fp32_screen_launcher.py` — isolated capture supervisor mode; export defaults preserved.
- `tests/yolo11n/test_onnx_capture.py` — synthetic contracts/failure paths.
- `tests/yolo11n/test_host_fp32_screen_launcher.py` — supervisor budget regressions.
- `docs/m4/yolo11n-int8-stage-a-20261116.md` — this preparation record.
- `results/m4/yolo11n-local45-prep-20261116-luna-02/` — raw inventory, reference lookup, runtime and test evidence.

Independent review remains pending. No CM5 validation or hardware claim is
made. Actual FP32 45-image capture, static quantization, operator profiling,
numerical screening, task accuracy, and benchmark evidence remain unperformed.
