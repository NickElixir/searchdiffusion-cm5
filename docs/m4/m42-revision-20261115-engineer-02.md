# M4.2 engineer revision 02

Gate remains open: implementation PARTIAL; execution BLOCKED pending approval.
No fresh CM5 measurements, quantization, installations or hardware operations.

Changed in this revision:
- `scripts/m4/profile_onnx_ops.py`: require exact `(D,4)` boxes, `(D,)`
  scores/classes and boolean masks matching the three-dimensional reference
  shape with leading dimension D. Reject nonfinite actual/reference boxes and
  scores before comparisons; preserve zero-detection behavior. Record baseline
  effective graph optimization as unestablished, not equivalent by inference
  to the profiler's explicitly selected ORT_ENABLE_ALL.
- `tests/m4/test_profile_onnx_ops_contract.py`: add broadcastable malformed
  shapes, changed detection count/class order, nonfinite inputs, empty
  detections, and a one-pixel mask difference with IoU .999375. Add fully mocked
  main preflight tests for filename/hash/order and archive checksum failures;
  assert no output directory or inference session is created.

Correction to revision 01: these tests use `unittest.TestCase`; pytest is NOT
required. Earlier pytest command failures remain historical execution outcomes,
not evidence that unittest is unavailable.

Test files and direct imported helper modules were read for side effects.
Tests are synthetic or fully mocked before any output/session creation.
NumPy, OpenCV and ONNX Runtime are imported dependencies; availability is
unverified and no install is authorized.

Requested approval command (not executed):

```
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests/m4 -p 'test_profile_onnx_ops*.py' -v
```

Static expected discovery: 10 test methods (2 existing, 8 contract tests).
Actual executed count this revision: zero; no fresh test log exists.

Also request approval for read-only provenance commands:

```
git rev-parse HEAD
git status --short --untracked-files=all
git diff -- scripts/m4/profile_onnx_ops.py
sha256sum scripts/m4/profile_onnx_ops.py tests/m4/test_profile_onnx_ops_contract.py docs/m4/m42-revision-20261115-engineer-02.md
```

Git revision/dirty state and freshly computed hashes remain unknown pending
approval. Do not replace unknown metadata with historical values. Historical
evidence is preserved and is not validation of the changed source. Hardware
availability and exact-source CM5 validation remain unresolved. No
coordinator-owned `docs/research` files were edited.
