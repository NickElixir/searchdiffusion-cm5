# YOLO11n phase publication handoff

The bounded YOLO11n optimization phase is closed with a negative INT8 promotion
outcome. Retain FP32; do not treat this closeout as completion of M4 or
authorization for another model implementation. The whole M4 program remains
provisional/incomplete. See
[`docs/m4/yolo11n-phase-final-20261119.md`](../m4/yolo11n-phase-final-20261119.md)
for scope, limits, reviewer disposition and authoritative evidence references.

The bounded CM5 performance diagnostic reports one paired 45-image block:
model-only mean latency 305.624 ms FP32 versus 289.390 ms selective INT8
(reciprocal-mean ratio 1.0561, descriptive only). The separate retrospective
GT32 diagnostic reports AP@[.50:.95] 0.3671032 FP32 versus 0.3142029 selective
INT8, a 5.2900 percentage-point loss against the proposed 1 pp limit. The
candidate is rejected for promotion; keep FP32. GT32 is a 32-image COCO
train2017 diagnostic, not val2017 or unbiased validation. The 45-image CM5
performance images and GT32 split are distinct and must not be combined as a
paired quality/performance evaluation.

Publication inventory and per-file hashes are in the run-specific
`results/m4/yolo11n-publication-final-20261119-luna-01/` package. That package
is a proposed source/documentation/test allowlist, not a published release or
legal clearance. Raw run bundles, models, weights, datasets, annotations,
images, archives, virtual environments, caches, and `.opencode`/agent policy
files are deliberately excluded. Reproducing the measurements or GT metrics
requires retained raw evidence and model/data artifacts not included in the
proposed source publication; a clean clone alone cannot reproduce them.
Likewise, fixture-dependent historical tests may need archived `results/m4`
inputs. No repository-wide test-pass or clean-clone reproducibility claim is
made.

The repository root has no LICENSE file. Licensing, ownership and provenance
of reused or derived code (including upstream Ultralytics/Pillow-related
portions) are unresolved and require the owner's explicit decision. This
handoff selects no license and does not grant model, dataset or annotation
rights. Absolute local path references in documents/source were detected by a
redacted pattern scan; owner approval for public disclosure remains pending.

The current branch includes a pre-existing user commit ahead of its upstream
branch. This audit did not stage, commit or push anything. Push is explicitly
denied by the project agent policy; publication must not be represented as
complete until the owner resolves that policy boundary and performs any
permitted Git operation through an authorized process.
