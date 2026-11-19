# M4.3 CM5 tiny Conv compatibility probe — launch/retrieval packet

**Статус: подготовка בלבד. НЕ deploy, НЕ запускать и НЕ делать retrieval до
отдельного решения reviewer о readiness и явной архитекторской авторизации.**
Это ровно одна попытка FP32 и одна INT8-кандидата (2 всего, бюджет ≤5);
повтор/ретрай запрещён. Full-model quantization/inference отсутствуют.

## Результат проверки source/artifact availability

Проверенные локальные derived-артефакты уже существуют, повторно их не
создавать:

```text
results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_fp32.onnx
  7a68db27ac79a85ed6eb35adacc56bc9aca16f0ce6f0bf99b6a46922d3d37703
results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_dynamic_qint8.onnx
  c4bc7a51aee831356d9fa5822b991c1f354c774931e9cd5b9521b1378d2aba9b
results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/input.npz
  e268dd8aba08d543dcb620219f023d76dd60e90fbb91451023d5b33b2d106bb3
results/m4/m43-kernelprobe-host-20261115-mluna-03/graph-audit.json
  24ed71d0994443a0ed6c80e3b1ffdb59597522a43978c345244d8d78b798df76
scripts/m4/m43_conv_kernel_remote.py
  4357a819b7bfab090ac9e4c23ad21a25e5501081a7aeaca17f4ebbe86b59bfff
scripts/m4/m43_conv_kernel_packet.py
  8172ff3417de0e7c8f01e7c612a4041519c5d35379f93225bb8fa6e777924fdf
```

Runner uses the required CM5 contract CPU EP, intra/inter-op `2/1`,
ORT_ENABLE_ALL, and records/validates actual session options. Both runner and
packet-helper hashes must be reviewed before any deploy.
Runner всё ещё использует только stdlib, NumPy и
ONNX Runtime; на CM5 не нужен `onnx` или quantizer. Он делает ровно один
`session.run` на модель, без warmup, повторов, профилирования или timing.
Для каждой сессии записывает фактический provider и фактические session
options; при несовпадении завершает запуск ошибкой. Входы/модели/graph audit
hash-проверяются до создания ORT sessions. Выходы и input hash сохраняются.
Неподдерживаемый/ошибочный candidate классифицируется в `probe.json` и не
повторяется.

Текущий Graph audit подтверждает ровно один `ConvInteger`, один
`DynamicQuantizeLinear`, signed INT8 weight и dynamic UINT8 activation. Источник
этого audit — `scripts/m4/m43_conv_kernel_probe.py`; аудит JSON привязан к
candidate SHA-256. На CM5 model quantization не выполняется.

Freeze identity: Git HEAD at packet preparation
`57352659fc13e8337ee3f0af9e0c1c9dbfc64430`; checkout has pre-existing
untracked user work and no commit was made. Durable deployment manifest
`docs/m4/m43-cm5-SHA256SUMS-20261115.txt` SHA-256:
`7bcbd0b23d546d85c259e0106bded893d7fda189a9eb2b67e255283d010bdf82`.
The historical generator-source-at-generation limitation remains unresolved:
today's generator hash is not attributed to the old generation. This packet
does not claim the general detector benchmark harness has complete actual
session/provenance linkage or is ready for full-model benchmarking; that
remains an open reviewer gate.

Safety source проверен на доступность в `/tmp/opencode`; три archived copies
совпали байт-в-байт по SHA-256 с историческим manifest:

```text
/tmp/opencode/m42-safety-v3-20261115-c68e/safety_v3.py
/tmp/opencode/m42-b2-recovery-20261115-a02c/files/safety_v3.py
/tmp/opencode/m42-b2-packet-20261115-e80a/retrieved/files/safety_v3.py
  ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900

/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py
/tmp/opencode/m42-b2-recovery-20261115-a02c/files/watchdog_v2.py
/tmp/opencode/m42-b2-packet-20261115-e80a/retrieved/files/watchdog_v2.py
  24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf
```

Remote archived source path `/home/admin/projects/m42-b2-20261115-e80a/`
was not reachable as a local path and was not inspected remotely in this
preparation. The archived local recovery copies are hash-verified trusted
candidate sources, not permission to edit the prior guard or deploy them. The guard
imports `watchdog_v2.py` from its own deployment directory; it will be staged
without modification beside `safety_v3.py`.

## Frozen locations and expected CM5 settings

Remote exclusive deployment root (same proposed path as the preceding report;
no existence claim until preflight):

```text
/home/admin/projects/m43-kernelprobe-cm5-20261115-mluna-02
```

Remote new paths, each checked absent before its one-time creation/use:

```text
guard-01/                 safety v3 identity/status/telemetry/child logs
remote-results-01/        probe.json and raw FP32/candidate output NPZs
launch.stdout
launch.stderr
launch.exitcode
launch-receipt.json        detached guard PID/start_ticks/command
```

Local retrieval destination, to be checked absent before mkdir:

```text
results/m4/m43-kernelprobe-retrieved-20261115-mluna-01/
```

Local launch-observer logs, also exclusive and run-specific:

```text
results/m4/m43-kernelprobe-launch-20261115-mluna-01/
  observer.stdout
  observer.stderr
  observer.exitcode
```

No path above has been created remotely or locally by this packet. Preserve
the previous run-specific host/evidence directories as-is.

Runtime protocol: Python 3.12.3 and ORT 1.31.0 from the already-provisioned
CM5 runtime venv; provider request and actual provider must both be exactly
`CPUExecutionProvider`; ORT_ENABLE_ALL; intra/inter-op threads `2/1`;
one FP32 run and one candidate run, zero warmup runs, zero retries, no
benchmark timing. The guard remains the unchanged safety v3 source with
watchdog v2: preflight strictly below 75°C; abort at ≥85°C, missing sensor,
stale sample (>100 ms), or nonzero readable throttle; 50 ms RPC; 2 s/worker
startup ceiling; 120 s total model-mode deadline including cleanup reserve.
No thermal, clock, governor, power, fan or other device settings change.

## Exact deployment command (proposal; DO NOT EXECUTE)

From checkout root, first inspect the no-network argv plan. Host is explicit,
and the helper constructs SCP destinations as `drone:<remote-root>/...`.
The dry/mock regression test checks this destination; it does not contact CM5:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python \
  scripts/m4/m43_conv_kernel_packet.py plan-deploy \
  --host drone \
  --remote-root /home/admin/projects/m43-kernelprobe-cm5-20261115-mluna-02 \
  --repo-root "$PWD"
```

Only after reviewer readiness and separate architect authorization, the
helper's exclusive deployment command may be run:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python \
  scripts/m4/m43_conv_kernel_packet.py deploy \
  --host drone \
  --remote-root /home/admin/projects/m43-kernelprobe-cm5-20261115-mluna-02 \
  --repo-root "$PWD" --execute
```

It verifies the local allowlisted files against the frozen manifest, then
uses argv-based SSH/SCP (no shell for local orchestration). Remote root
creation requires absence first; all copy destinations include `drone:`.
The last step validates remote SHA-256s. Deployment never launches a model.
Any collision/hash mismatch aborts; never repair or retry in place.

The durable, versioned manifest is `docs/m4/m43-cm5-SHA256SUMS-20261115.txt`.
It is transferred as `SHA256SUMS` in the command above:

```text
ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900  safety_v3.py
24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf  watchdog_v2.py
4357a819b7bfab090ac9e4c23ad21a25e5501081a7aeaca17f4ebbe86b59bfff  m43_conv_kernel_remote.py
8172ff3417de0e7c8f01e7c612a4041519c5d35379f93225bb8fa6e777924fdf  m43_conv_kernel_packet.py
7a68db27ac79a85ed6eb35adacc56bc9aca16f0ce6f0bf99b6a46922d3d37703  artifacts/tiny_conv_fp32.onnx
c4bc7a51aee831356d9fa5822b991c1f354c774931e9cd5b9521b1378d2aba9b  artifacts/tiny_conv_dynamic_qint8.onnx
e268dd8aba08d543dcb620219f023d76dd60e90fbb91451023d5b33b2d106bb3  artifacts/input.npz
24ed71d0994443a0ed6c80e3b1ffdb59597522a43978c345244d8d78b798df76  artifacts/graph-audit.json
```

The detached Python helper follows the accepted B2 pattern: one
`Popen(start_new_session=True)`, exclusive receipt with the guard PID and
`/proc/<pid>/stat` start ticks, then one bounded `wait(timeout=120)`. Receipt
PID/start ticks must match guard `identity.json` and `status.json` parent
identity. On observer timeout/disconnect, do not relaunch; retrieval still
runs and records UNKNOWN where warranted.

Exact one-shot CLI, only after both gates:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python \
  scripts/m4/m43_conv_kernel_packet.py launch \
  --host drone \
  --remote-root /home/admin/projects/m43-kernelprobe-cm5-20261115-mluna-02 \
  --python /home/admin/projects/searchdiffusion-yoloe/.venv-yoloe/bin/python \
  --log-dir results/m4/m43-kernelprobe-launch-20261115-mluna-01 \
  --execute
```

`launch.exitcode=0` plus runner
status `runtime_compatible_numeric_comparison_recorded` means only
compatibility for these tiny inputs. If the candidate is unsupported, the
runner preserves its exception, traceback, FP32 output and `probe.json`, then
returns 2; treat this as a terminal result and do not repeat. A guard abort,
missing status, timeout, or nonzero cleanup error is not compatibility PASS.

## Exact retrieval command (proposal; DO NOT EXECUTE)

Raw retrieval is independent of lifecycle PASS and remains allowed after
preflight abort, before-model abort, missing status/identity, or missing worker
records. The helper first runs a **read-only** remote assessment, stores its
stdout/stderr/exit code, then attempts SCP regardless of assessment outcome.
Neither stage modifies remote outputs and neither retries.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python \
  scripts/m4/m43_conv_kernel_packet.py retrieve \
  --host drone \
  --remote-root /home/admin/projects/m43-kernelprobe-cm5-20261115-mluna-02 \
  --python /home/admin/projects/searchdiffusion-yoloe/.venv-yoloe/bin/python \
  --helper /home/admin/projects/m43-kernelprobe-cm5-20261115-mluna-02/m43_conv_kernel_packet.py \
  --destination results/m4/m43-kernelprobe-retrieved-20261115-mluna-01
```

The lifecycle assessor treats the receipt PID/start ticks as the guard process
returned by `Popen`, and compares it with guard identity/status parent
PID/start ticks. It checks only process identities actually recorded: receipt,
guard parent, model (if started), and worker spawn events that exist. Missing
records and reused PIDs are explicitly represented as uncertainty; it never
infers missing workers absent. Such outcomes are UNKNOWN/BLOCKED (or a
non-PASS abort classification), but do not block raw copying. Lifecycle
stdout/stderr/exitcode and retrieval stdout/stderr/exitcode are saved in the
new local retrieval directory. Missing raw files are listed rather than
interpreted as success. Retrieved remote snapshot is not modified.

After retrieval, validate model/input/audit and output hashes, preserve
identity/status/telemetry, logs and raw arrays, and hand the unmodified
snapshot and uncertainty report to reviewer. Unsupported candidate remains a
terminal result; no retry, accuracy threshold, or speedup claim.

## Explicit launch gate

No SSH deployment, model launch, or retrieval has been performed while the
reviewer is evaluating. The runner hash is
`4357a819b7bfab090ac9e4c23ad21a25e5501081a7aeaca17f4ebbe86b59bfff`;
the packet helper hash is
`8172ff3417de0e7c8f01e7c612a4041519c5d35379f93225bb8fa6e777924fdf`.
Both sources and this corrected packet require reviewer readiness
confirmation. **Only subsequent explicit architect authorization permits
any CM5 action.**
