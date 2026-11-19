# Reproducibility and publication scope

## Publication boundary

This repository contains research code and historical evidence, not a complete
portable release bundle. The current publication candidate inventory is
maintained separately in the run-specific `results/m4/yolo11n-publication-finalprep-20261119-luna-01/publicationlist.json`.
That file is an allowlist proposal with per-file size, SHA-256 and tracked
status; it is not an approval to stage all listed files. Do not use `git add .`
or include `.venv*`, `results/`, models, weights, datasets, archives, `.env`,
secrets or private configuration. The root has no LICENSE file located during
this bounded audit. Publication licensing remains pending; no license is
asserted here. In particular, this audit does not resolve upstream Ultralytics
licensing or provenance of reused preprocessing/letterbox code. The copied
watchdog source preserves its original header; its upstream/license provenance
is not established here.

## Historical tests and entrypoints

Many unit tests are source-level or use temporary directories/mocks, but that
does not mean every project test is self-contained or that the suite passes.
The repository's historical M4/M4.2/M4.3 and YOLO11n tests include fixture- and
snapshot-dependent cases. For example, `tests/m4/test_m43_conv_kernel_packet.py`
resolves archived tiny ONNX/NPZ/graph-audit files from `results/m4/`, while
`tests/yolo11n/test_controlled_baseline_packet.py` and
`tests/yolo11n/test_throttle_sysfs_policy_v1.py` refer to archived `image.py`,
watchdog, model/run or throttle evidence under `results/m4/`. Other test files
construct temporary fixtures and mock runtime boundaries; see their source for
per-test requirements. The archived evidence trees and their manifests are not
included as a portable fixture pack by this publication inventory. Historical
entrypoints may therefore require retained local snapshots/artifacts and may
not work from a clean clone. Test filenames alone do not establish that running
them is harmless: some integration paths can engage real runtimes or external
fixture/config dependencies. No tests were run for this publication prep, and
no repository-wide pass claim is made.

The additive `scripts/yolo11n/watchdog_v3.py` source copy is present because
`watchdog_v4.py` imports it and `m43_conv_kernel_packet_guard_profiles_v2.py`
requires the v3 profile dependency. Its bytes match the reviewed archived
source hash recorded in the baseline-after-PSU deployment packet. This restores
a source-level dependency only; the imported watchdog/profile behavior has not
been revalidated in a new run as part of publication prep.
