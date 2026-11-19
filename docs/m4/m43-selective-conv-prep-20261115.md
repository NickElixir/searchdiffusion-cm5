# M4.3 single-Conv selective dynamic INT8 — PREPARE ONLY

**Current state: bounded preparation and synthetic helper tests only.** No new
candidate was generated and no full-model quantization, inference, CM5 access,
or performance run occurred under this preparation. This is not an M4.3 PASS.
The prior tiny-CM5 compatibility packet is a distinct tiny-model result and is
not evidence for this detector graph.

## Hypothesis and boundary

**H:** one exact constant-weight backbone `Conv` may be converted by ORT
1.31 dynamic quantization to a viable signed-QInt8-weight / default dynamic
QUInt8-activation path with nonzero graph coverage. No speedup is expected or
claimed. A graph rewrite could add conversion overhead and leave the dominant
Einsum/QuickGelu/ConvTranspose paths unchanged.

The sole proposed candidate is the exact node name
`/model.0/conv/Conv`, **conditional on a fresh source-graph audit confirming
that exact node name, `Conv` op type, and constant weight initializer**. It is
not yet accepted as selected: the available M4.2 profile row names an executed
ORT optimized node, and an optimized profiling name is not proof of original
graph identity or semantic role. No actual source graph row or weight
initializer identity was available in this preparation packet. Therefore
source-node verification is a generation blocker until the read-only audit is
reviewed.

| Existing M4.2 executed-profile row | Op | Total / 45 images | Mean per image |
|---|---:|---:|---:|
| `/model.0/conv/Conv` | `Conv` | 383.5 ms | 8.52 ms |

Source: `docs/m4/onnx-operator-profiling.md`, ORT 1.31.0, CPU EP,
`ORT_ENABLE_ALL`, threads 2/1. Profile event naming may reflect ORT graph
optimization; it is **only the motivation/proposed name**, not an exact
original graph-node row. Other high-profile rows include
`/model.23/proto/cv2/conv/Conv` (33.78 ms/image),
`/model.23/cv3.0/cv3.0.2/Conv` (16.60 ms/image), and
`/model.2/cv2/conv/Conv` (10.67 ms/image); these are not alternate candidates
in this one-candidate package.

Names alone cannot classify backbone, head, or prototype/segmentation roles.
The implemented connectivity audit follows actual tensor producer-consumer
edges to graph outputs. It reports reachability but does not confer semantic
role. The generated graph must additionally prove that only the selected
Conv was quantized and that FP32 graph input/output signatures are unchanged.
All unselected Conv, head, Einsum, MatMul, QuickGelu and prototype/segmentation
nodes remain outside the quantizer allowlist and must remain structurally
unquantized. The four source MatMul nodes have dynamic B inputs, so the
previous source/API audit found zero eligible constant-B dynamic MatMuls;
that MatMul source-derived branch was a non-executed no-op and is not a
candidate here.

## Exact proposed quantization configuration

One candidate only; no calibration data (dynamic quantization):

```text
function: installed onnxruntime.quantization.quantize_dynamic
op_types_to_quantize: ["Conv"]
nodes_to_quantize: ["/model.0/conv/Conv"]
weight_type: QuantType.QInt8
activation_type: installed API default, must be verified as QuantType.QUInt8
per_channel: false
reduce_range: false
extra_options: {"MatMulConstBOnly": true}
```

The implementation records the installed callable signature, signature hash,
and quantizer-source hash before calling the API. In the inspected ORT 1.31
API, `quantize_dynamic` has **no** `activation_type` parameter; its source
passes `QuantType.QUInt8` to the dynamic quantizer (`quantize.py`, line 1007
in the installed environment). The helper verifies that source marker and
records this actual API behavior rather than adding a nonexistent keyword.
The helper performs one conversion call only; it has no retry path. Structural audit failure,
unsupported option, collision, or size violation preserves any partial
run-specific artifact and stops.

The current helper is `scripts/m4/m43_selective_conv.py`. It implements exact
node/initializer selection, tensor-connectivity audit, graph I/O signature
comparison, single-node coverage checks, installed-API configuration capture,
capacity checks, exclusive destination checks, and exclusive SHA-256
manifest writing. Candidate generation is gated by an explicit flag at the
API boundary and is **not invoked** in this preparation. The preparation tests
use synthetic graph fixtures and temporary files only.

## Planned screening protocol (not yet authorized for execution)

1. Select the first three images by filename from the sorted, hash-verified
   45-image M4.1 list:

   | filename | SHA-256 |
   |---|---|
   | `openimages__16bb316c7c76b5a5.jpg` | `3049676abe565a9f04056fb86a093087389f2f21e46b2ad9fe39d32b248bc64c` |
   | `openimages__2edc0212721c4f22.jpg` | `6a4d34cd2c0bbccb40528b3d39decd3e09a99675dbe20ed4c979e4c17db78722` |
   | `openimages__46b3ee69cede9f7c.jpg` | `366d83099a80eccd9f3abc212ef69da4d4da5d023daa61568881513b9ed4decc` |

   This is a fixed **screen/tuning subset** drawn from a historical
   deployment-evaluation set. It is not ground-truth evaluation and cannot
   support a quality claim. It is not a calibration set; dynamic quantization
   uses no calibration, and these images must not later be repurposed as a
   static-PTQ calibration set.

2. After candidate readiness and a separate authorization, use one FP32
   reference ORT session and one candidate ORT session, each configured for
   `CPUExecutionProvider`, `ORT_ENABLE_ALL`, intra/inter-op 2/1. Record
   requested and actual providers/options, session creation duration, runtime
   versions, and session/model hash linkage. Reuse each actual session through
   the ordered vocabulary lifecycle `N=7 → 2 → 1 → 2`; reorder names and
   embeddings together for the final N=2 permutation. Reuse the existing M3
   vocabulary update and rollback contract against the real candidate-backed
   runtime stage. Do not claim it was exercised until actual candidate-backed
   evidence exists; mocked unit coverage is only helper testing.

3. Use exactly the same three image bytes, preprocessing and vocabulary
   snapshots for FP32 and candidate. Capture raw `predictions`, `prototypes`,
   detection rows and packed masks in a separate untimed capture pass. Keep
   warmups outside any future timed pass; do not use this n=3 screen as the
   45-image performance benchmark.

4. Apply the existing strict FP32-relative screen from
   `scripts/m4/m43_benchmark.py`: ordered detection classes/counts, boxes
   `atol=0.01, rtol=0.0001`, scores `atol=0.0001, rtol=0`, and bit-identical
   masks. Record raw tensor errors and deterministic class-aware IoU matching
   descriptively. Any strict-screen deviation is not a quality PASS; IoU
   matching explains changes but does not waive the strict screen. This
   screen is conservative FP32-relative promotion triage, not ground-truth
   INT8 accuracy.

## Storage, paths and command gates

Proposed future host candidate run directory:

```text
results/m4/m43-selective-conv-candidate-20261115-mluna-01/
  candidate_dynamic_conv_qint8.onnx
  candidate-prep.json
  SHA256SUMS.json
  graph-audit.json
  screen/
    N7/
    N2/
    N1/
    N2-permuted/
  commands.txt
  stdout/
  stderr/
  exitcodes/
```

This path is a proposal, not created by this preparation. Before candidate
generation, check it is absent, check the candidate file is absent, verify
source model hash `c2147ccf44bec1996a1ab4a0adf42dc10335e86f0275bbf1eacdea428a2e3518`,
and check free space is at least 2 GiB. Candidate size must be strictly less
than twice the original (original 11,452,776 bytes, so candidate `<22,905,552`
bytes). Raw screen archives must be bounded to at most 1 GiB. Failure of any
bound is BLOCKED; no overwrite or cleanup/retry.

No shell-generation command is authorized now. If reviewer readiness and a
subsequent architect decision authorize host candidate generation, the
run-specific command shape is:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python \
  -m scripts.m4.m43_selective_conv generate \
  --fp32-model /tmp/opencode/m43-prereq-20261115-mluna-01/reference/yoloe26n_variable_n_v2.onnx \
  --run-dir results/m4/m43-selective-conv-candidate-20261115-mluna-01 \
  --node-name /model.0/conv/Conv \
  --raw-capture-bytes 1073741824 \
  --execute
```

This command is a frozen proposal only, **not run**. Before using it, reviewers
must inspect source-node audit output, verify source hash and path, confirm the
run directory is absent, confirm free space and raw archive bound, review the
actual API/configuration, and approve the exact command. The generator's
`--execute` is an additional technical gate, not authorization by itself.
Generation is host-only: no SSH/deployment/CM5 command and no inference.

## Preparation implementation and test evidence

Implemented in this PREPARE-only revision:

- `scripts/m4/m43_selective_conv.py`: fail-closed pure selection, connectivity,
  signature, coverage, API, capacity, destination and hash helpers; gated
  one-call host conversion function for a future separately authorized stage.
- `tests/m4/test_m43_selective_conv.py`: synthetic fixtures test exact-node
  selection, initializer requirement, wrong/duplicate node failures,
  connectivity (without role inference), one-node coverage, public signature,
  quantizer API default/config, storage bounds, exclusive destinations/hash
  manifests, and the generation authorization gate.

**Not performed:** actual detector graph node/weight verification, dynamic
quantization, generated candidate inspection, full-model session, detector
inference, N transitions, candidate rollback, raw detector capture, accuracy,
timing, or CM5 work. Existing M4.2 profiler evidence is inspected historical
evidence, not a newly reproduced graph audit.
