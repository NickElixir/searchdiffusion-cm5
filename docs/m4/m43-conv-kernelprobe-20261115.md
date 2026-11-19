# M4.3 — bounded tiny dynamic-Conv compatibility probe (host only)

**Disposition: host compatibility packet ready for independent review; CM5
probe not run.** This is not full-model quantization, detector inference,
accuracy evaluation, speedup evidence, or M4.3 PASS. The prior dynamic-MatMul
branch is explicitly rejected as a no-op candidate: all four real graph
MatMul B inputs are runtime activations, so ORT 1.31 default
`MatMulConstBOnly=True` quantizes none of them. No dynamic-B/constant-weight
assumption was introduced.

## Hypothesis and bounded test

**H:** A graph produced by ORT 1.31 dynamic quantization for one FP32 Conv
with constant FP32 weights/bias, input `[1,3,8,8]`, output `[1,2,8,8]`,
signed QInt8 weights and dynamic QUInt8 activation can load and run on
ORT CPUExecutionProvider on the ARM64 CM5.

This host-only stage tested graph conversion and the same tiny model on the
host CPU. It did **not** test H on ARM64. Acceptance for the compatibility
probe requires actual `ConvInteger` replacement, runtime load/run on CPU EP,
finite FP32 outputs of exact shape, and a descriptive MAE/max-absolute-error
report. There is no universal INT8 accuracy threshold and no timing claim.

One deterministic synthetic Conv only: seed `0`; ONNX opset 17, IR 10;
one `Conv` node `probe_conv`; weight shape `[2,3,3,3]`, bias `[2]`,
kernel 3×3, pads `[1,1,1,1]`, strides `[1,1]`. The converter call selects
only `Conv` and node `probe_conv`, `weight_type=QInt8`; dynamic activation
uses ORT's QUInt8 default. This is a kernel/loadability probe, not a
representative detector or accuracy set. One runtime invocation/model/pass;
two host passes total (2 runs/model); no warmup or benchmarking.

## Actual graph and host result

The host ONNX audit inspected the generated graph, rather than trusting
quantizer success alone. FP32→candidate model hashes:

| Artifact | SHA-256 |
|---|---|
| synthetic FP32 Conv | `7a68db27ac79a85ed6eb35adacc56bc9aca16f0ce6f0bf99b6a46922d3d37703` |
| ORT dynamic QInt8 Conv candidate | `c4bc7a51aee831356d9fa5822b991c1f354c774931e9cd5b9521b1378d2aba9b` |
| deterministic input NPZ | `e268dd8aba08d543dcb620219f023d76dd60e90fbb91451023d5b33b2d106bb3` |
| host graph audit JSON | `24ed71d0994443a0ed6c80e3b1ffdb59597522a43978c345244d8d78b798df76` |

Audit facts: exactly one `ConvInteger`, one `DynamicQuantizeLinear`, zero
remaining float Conv; signed INT8 weight and weight-zero-point initializers;
dynamic activation zero point UINT8. The DQL input is the real model input,
its quantized activation and zero point feed `ConvInteger`. The FP32 bias
remains on the conversion path through one `Reshape` and one `Add`, with
`Cast` and `Mul` nodes. The graph output and shapes are preserved. See
`results/m4/m43-kernelprobe-host-20261115-mluna-03/graph-audit.json` for
operator rows, initializer types/shapes, attributes, input wiring, opset and
IR version.

ORT host runtime: Python 3.12.15, ONNX 1.23.2, ONNX Runtime 1.31.0,
NumPy 2.2.4, Linux x86_64. Both graphs loaded and ran on
`CPUExecutionProvider`, ORT_ENABLE_ALL, intra/inter-op 1/1. Output shapes
were `[1,2,8,8]`, finite FP32. Descriptive output difference:

| Pass | MAE | Max absolute error | Speed/tolerance claim |
|---|---:|---:|---|
| first host run | 0.0030207929521566257 | 0.011099249124526978 | none |
| second host run, graph-audit hash-gated | 0.0030207929521566257 | 0.011099249124526978 | none |

Output NPZ hashes for the second pass:

```text
3e6a733071cced75d7db22189d4832ffc0f5d3d5cb81bc93ae9f277bb9ff5ddf  fp32_output.npz
289a9b4f61f3157374552a1c7055cc23b7a1b8b7b26c36ffd9044df6030bb8d9  candidate_output.npz
```

No runtime timing was recorded or compared. The host result does not validate
the CM5 kernel, numerical acceptance for a real model, or any model accuracy.

## Preserved failure / provenance caveat

The single host generation command returned **exit 2** and saved its stdout,
stderr and exit code under
`results/m4/m43-kernelprobe-host-20261115-mluna-02/`. The generated candidate
was valid, but a first-pass graph checker incorrectly required `Add` to take
the bias initializer directly; ORT inserts `Reshape(bias)` before `Add`.
Its report said `quantizer_noop_or_unexpected_graph`, so it was not used as
runtime evidence. A later **read-only audit-only** command on those same
already-generated artifacts correctly traced the bias path, confirmed
`replacement_confirmed=true`, and wrote the separate graph audit. The
candidate was not regenerated or overwritten.

The generator's **exact source-file SHA-256 at generation time was not
captured**. The current generator file and the ORT quantizer source are
identified in the evidence manifest, but the current generator hash must not
be misrepresented as a hash of the bytes executed for that first generation.
This is an evidence limitation for independent review.

## Harness revisions from reviewer findings

`scripts/m4/m43_benchmark.py` now separates performance and raw-quality
passes. The performance pass holds no per-image predictions/prototypes and
does not pack/archive masks inside the timed loop. It separately reports
decode, preprocessing, inference, NMS, mask postprocessing and actual elapsed
pipeline boundaries. RSS is sampled at pass/image boundaries and explicitly
not labeled peak RSS. Raw detector tensors, predictions and packed masks are
stored in a distinct untimed quality pass.

The comparator validates exact shapes, numeric dtypes, finite values,
integer class IDs and class range; it handles empty detections and calls
`np.isclose(candidate, reference, ...)`, using the reference as the relative
tolerance base. Tensor-archive key collisions are rejected before merge;
exclusive writes prevent overwrites. Mock tests verify one caller-owned
session across N=7→2→1→2, feed N/order, five warmups per pass, fixed actual
CPU EP options, no profiling, incompatible config rejection, session failure,
raw/performance separation and failure-safe archive behavior.

These are host-side synthetic tests, not candidate detector tests. Existing
M3 fake-worker contracts remain the rollback/snapshot reference; no candidate
vocabulary or detector behavior has been tested.

## Commands and raw evidence

The first generation command (exclusive new destination, host only):

```bash
timeout 60s env PYTHONDONTWRITEBYTECODE=1 \
  .venv-m42-20261115-a91c/bin/python scripts/m4/m43_conv_kernel_probe.py \
  --output results/m4/m43-kernelprobe-host-20261115-mluna-02/probe
```

It produced FP32 and one QInt8 dynamic Conv model plus input NPZ. The same
artifacts were later audited without regeneration:

```bash
env PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python \
  scripts/m4/m43_conv_kernel_probe.py --audit-existing \
  --fp32-model results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_fp32.onnx \
  --candidate-model results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_dynamic_qint8.onnx \
  --output results/m4/m43-kernelprobe-host-20261115-mluna-03/graph-audit.json
```

The host-only runtime command used for the second run:

```bash
env PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python \
  scripts/m4/m43_conv_kernel_remote.py \
  --fp32 results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_fp32.onnx \
  --candidate results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_dynamic_qint8.onnx \
  --input results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/input.npz \
  --output results/m4/m43-kernelprobe-host-20261115-mluna-03/runtime-02 \
  --graph-info results/m4/m43-kernelprobe-host-20261115-mluna-03/graph-audit.json \
  --expected-fp32 7a68db27ac79a85ed6eb35adacc56bc9aca16f0ce6f0bf99b6a46922d3d37703 \
  --expected-candidate c4bc7a51aee831356d9fa5822b991c1f354c774931e9cd5b9521b1378d2aba9b \
  --expected-input e268dd8aba08d543dcb620219f023d76dd60e90fbb91451023d5b33b2d106bb3 \
  --expected-graph-info 24ed71d0994443a0ed6c80e3b1ffdb59597522a43978c345244d8d78b798df76
```

Fresh test and CM5 discovery stdout/stderr/exit-code files are preserved in
`results/m4/m43-kernelprobe-evidence-20261115-mluna-04/`. Full reference graph
rows (117 Conv and four MatMul, including weight/B initializer membership) are
in `operator_rows.json`; the exact query is `scripts/m4/m43_graph_rows.py`.

Final host test commands and outcomes:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python -m unittest tests/m4/test_m43_benchmark.py -v
# 9 passed, exit 0
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python -m unittest tests/m4/test_m43_conv_kernel_probe.py -v
# 6 passed, exit 0
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python -m unittest tests/m3/test_runtime_detector.py -v
# 5 passed, exit 0
```

## Proposed CM5 review packet — NOT executed

No CM5 probe or file transfer has occurred. After independent review, the
following isolated location is proposed:

```text
/home/admin/projects/m43-kernelprobe-cm5-20261115-mluna-02/
```

The first SSH step must verify that the remote run directory does **not**
exist before exclusive creation; only then transfer the already-generated
FP32/candidate models, deterministic input, graph audit and the standalone
`m43_conv_kernel_remote.py`. Hash-check all five staged files and verify the
unchanged remote safety sources before any launch:

```text
safety_v3.py  ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900
watchdog_v2.py 24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf
```

The existing validated safety v3 guard is at
`$HOME/projects/m42-b2-20261115-e80a/safety_v3.py`; do not edit or replace it.
Its documented controls are preflight `<75°C`, abort `≥85°C` or missing/stale
telemetry, 120 s total model-mode deadline, 50 ms RPC and 100 ms stale-data
limit. It creates new exclusive `guard-01` receipt/log directories and
confirms child cleanup. The child runner itself uses only Python stdlib,
NumPy and ORT, one run per graph, no ONNX package, exporter or detector model.

The eventual invocation must be the only safety-wrapped CM5 command, use
new exclusive guard and `remote-results-01` paths, CPU EP / ORT_ENABLE_ALL /
1/1 threads, expected SHA-256 arguments for both ONNX files/input/graph audit,
and preserve `identity.json`, `status.json`, telemetry, child stdout/stderr,
raw arrays and `probe.json`. The packet is pending independent review; there
is deliberately no launch command executed or assertion of ARM64 support yet.

## Scope boundary

No full-model quantization or inference, no calibration, no M4.4 static PTQ,
no detector accuracy, no speedup, no CM5 kernel claim, no sustained test and
no hardware-setting change. M4.3 remains unvalidated pending reviewer
assessment and the separate authorized CM5 tiny-kernel probe.
