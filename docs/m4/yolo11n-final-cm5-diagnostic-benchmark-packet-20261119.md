# YOLO11n CM5 paired performance diagnostic — preparation packet

**Status: PREPARATION ONLY; no model transfer, model load, inference, or
benchmark has been authorized or performed by this packet.**

This packet proposes one paired FP32/selective-INT8 *performance diagnostic*.
The selective model remains a rejected quality/promotion candidate. A result
cannot overturn that disposition, establish accuracy, or justify deployment.
No GT evaluation, quantization, tuning, retries, sustained testing, or NCNN
comparison is in scope.

## Device discovery and source review

### Verified read-only device evidence

One bounded discovery succeeded via the configured `drone` identity with a
temporary `HostName=192.168.31.180` override. `ssh -G` showed that direct
`admin@192.168.31.180` selected different identities and `IdentitiesOnly=no`;
the successful override retained the alias's configured identity, user, port,
known-host files, and host-key checking. No SSH configuration was modified.

At `2026-11-19T09:22:30Z` the device reported:

- Raspberry Pi Compute Module 5 Rev 1.0; Linux `6.8.0-1068-raspi`,
  build `#72-Ubuntu`, aarch64; Python 3.12.3.
- Thermal zone 0: 58.4 °C; CPU0 scaling frequency: 2,400,000 kHz.
  These are single passive observations, not benchmark or sustained readings.
- Existing runtime import-only check: NumPy 2.2.4, ONNX Runtime 1.31.0,
  available providers Azure and CPU. No session was created.
- No matching YOLO/benchmark/profile process was found by the bounded
  `/proc` scan at that instant.
- The device-reported filesystem had 9,393,590,272 bytes free at `/`.

The user-reported MOTD warns that the supply is not capable of 5 A and
peripheral power will be restricted. That message was not re-read in the
discovery and is **not** evidence by itself that undervoltage is currently
asserted. It is retained as a supply-risk warning; power health remains
UNKNOWN. No voltage, power, firmware, governor, or thermal changes are
permitted.

Raw `get_throttled` was deliberately not read during discovery because the
kernel changed from the previously reviewed build. Official Ubuntu Launchpad
lists source package `linux-raspi 6.8.0-1068.72`; the observed kernel release
and `#72-Ubuntu` build suffix match that package version. This is source-version
corroboration from the release/build identity, not a read of installed dpkg
metadata or a binary/source reproducibility claim.

The corresponding official Launchpad-tagged sources were inspected:

- [`drivers/firmware/raspberrypi.c`, Ubuntu `6.8.0-1068.72`](https://git.launchpad.net/~ubuntu-kernel/ubuntu/+source/linux-raspi/+git/noble/plain/drivers/firmware/raspberrypi.c?h=Ubuntu-raspi-6.8.0-1068.72):
  `get_throttled_show()` formats `fw->get_throttled` with `%x`; the attribute
  is `DEVICE_ATTR_RO`. The show path returns the driver's cached field; it
  does not itself issue a firmware property request. Probe initializes the
  cached value with a firmware request.
- [`drivers/hwmon/raspberrypi-hwmon.c`, same source tag](https://git.launchpad.net/~ubuntu-kernel/ubuntu/+source/linux-raspi/+git/noble/plain/drivers/hwmon/raspberrypi-hwmon.c?h=Ubuntu-raspi-6.8.0-1068.72):
  the independent hwmon worker requests `GET_THROTTLED` with `value=0xffff`
  and comments that this clears sticky bits; it schedules the poll every
  `2 * HZ`. This background activity can clear history independently of a
  read-only sysfs observer.
- [Launchpad source-package version record](https://launchpad.net/ubuntu/+source/linux-raspi/6.8.0-1068.72)
  identifies the official Noble source version.

**Conclusion:** a bounded read of the legacy `get_throttled` sysfs attribute
is a read of a cached, lowercase-hex `%x` representation in the reviewed
source; that read does not itself make a firmware transaction. Background
hwmon polling can clear sticky history, so a clean/zero observation cannot
prove clean power or absence of a prior warning. This supports only a
fail-closed diagnostic observer; it does not validate supply condition.
Keep the existing exact parsing policy: max 64 bytes, lowercase hex plus LF,
current mask `0x0000000f` aborts, history mask `0x000f0000` is recorded, and
unexpected/malformed/missing data is UNKNOWN/abort. Do not silently broaden
the parser or mask.

### Frozen model and data identities

The latest successful device discovery verified:

| Artifact | Device path / availability | SHA-256 |
|---|---|---|
| YOLOE-26n Variable-N FP32 | `/home/admin/projects/searchdiffusion-yoloe/results/dynamic_vocabulary/e2_12/yoloe26n_variable_n_v2.onnx`, present, 11,452,776 bytes | `c2147ccf44bec1996a1ab4a0adf42dc10335e86f0275bbf1eacdea428a2e3518` |
| YOLOE N=7 vocabulary | `/home/admin/projects/searchdiffusion-yoloe/models/yoloe26n/seven_classes_26n.npz`, present, 14,101 bytes | `468d83bedf9a7806d0609a2a229fcd45694e80d16ac322a428f15d661acafbdc` |
| YOLO11n FP32 ONNX | Not present at the two inspected expected YOLO11n paths | Expected source SHA `baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d` |
| YOLO11n selective INT8 ONNX | Not present at the two inspected expected YOLO11n paths | Expected candidate SHA `084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c` |

The 45-image development manifest SHA is
`d12ef06952c7649e1ecc30ee13ba23f361573a9013c5e208e46657dfdb828d6d`.
The paired host evidence reports equal FP32/INT8 feed-tensor hashes for all
45 pairs. Device-side availability and hashes of those 45 source images have
not been freshly verified. The user-provided device discovery found 9.39 GB
free at that time; capacity must be rechecked before any separately authorized
transfer. No artifact or input transfer is included here.

## Proposed single diagnostic block

### Scope and execution order

At most one paired block, in a new exclusive run-specific device directory:

1. Recheck read-only prerequisites immediately before launch. Require exact
   model/input/source hashes and the accepted safety values below; any unknown
   or mismatch stops before model creation.
2. Use one fresh FP32 ORT session, then destroy it; then one fresh selective
   INT8 session. CPUExecutionProvider only, `ORT_ENABLE_ALL`, intra/inter
   threads 2/1, profiling disabled.
3. For each session, execute 5 explicit warmups on a zero tensor, excluded
   from timing, then 45 evaluation forwards in the frozen manifest order.
   This is 100 forward calls total. No timing of initialization or warmup.
4. Prepare/letterbox the same 45 RGB images to `[1,3,640,640]` FP32 outside
   the model-only timer. Record each feed SHA-256 and require FP32/candidate
   feed hashes to match by index. Do not run PyTorch, a quantizer, or a
   profiler.
5. The only timed interval is the individual synchronous `session.run()` call
   measured with `perf_counter_ns`; tensor validation, hashing, image IO, and
   postprocessing are outside that interval. Record each of the 45 raw times,
   shape/dtype/finiteness, output hash, and exact session options.
6. Preserve raw run-specific per-image timings and all failure output. Report
   for each model N=45, units, mean, median, p95 using linear interpolation,
   population standard deviation, min/max, and descriptive per-image paired
   deltas. Do not claim independent repeats, confidence intervals,
   sustained performance, or camera-to-result FPS.

The fixed development set remains development data. There is no GT scoring,
accuracy inference, post-NMS comparison, or reinterpretation of the rejected
candidate. The result label must remain **PERFORMANCE_DIAGNOSTIC_ONLY; not
promotion, quality validation, or deployment acceptance**.

### Safety and provenance requirements

Reuse `safety_v5.py`, `watchdog_v4.py`, `watchdog_v3.py`, and
`throttle_sysfs_policy_v1.py` only after exact source hashes are frozen and
reviewed. Preserve the implementation settings:

- temperature preflight strictly below 75 °C; abort at or above 85 °C;
- one sensor/logger worker startup deadline 2 s; sensor RPC 50 ms; sample age
  at most 100 ms; polling period 50 ms;
- overall 120 s deadline with 6.5 s cleanup reserve;
- stop before model spawn on missing/unparseable sensor data, nonzero current
  warning, unexpected throttle bits, or any source/provider/input mismatch;
- store each raw throttle/frequency reading and per-read timestamps; power
  status remains UNKNOWN. A history mask is descriptive only.

One 120 s guarded block is the cap; timeout/abort is terminal. No retry,
automatic next attempt, cancellation of unrelated processes, or changes to
power/thermal settings. `completed_unreviewed` is not a scientific PASS.

The packet/lifecycle code must not reuse the NCNN retrieval helper's default
legacy required-file list. Source inspection confirms the versioned profile
v2 API is `assess_lifecycle(root, *, proc_root, expected_guard_sources)` and
delegates to the existing v1 `assess_lifecycle`; v1 also defines
`_inspect_process(pid, start_ticks, proc_root)`. The frozen expected source map
is exactly `safety_v5.py`, `watchdog_v4.py`, `watchdog_v3.py`, and
`throttle_sysfs_policy_v1.py`. Use the explicit API and its matching run-root
layout, preserve uncertainty on absent identities, and always retrieve raw
logs/partial output regardless of lifecycle classification. Do not start a
replacement assessor/framework or repair the unrelated known orchestration
defects in this bounded packet.

The future evidence bundle must include exact command argv, UTC start/end,
exit codes and raw stdout/stderr; Git revision and dirty status; Python/NumPy/
ORT versions; device/kernel/build/provider/thread settings; model, source,
manifest, image and feed hashes; timings and safety telemetry; termination/
cleanup status; and final source/input hashes. Create paths exclusively; never
overwrite baseline, candidate, manifests, or prior results.

## Readiness decision

**SOURCE REVIEW: PARTIAL PASS for cached `get_throttled` read semantics at
Ubuntu source version 6.8.0-1068.72.** The kernel release/build suffix match
the official source package version and source confirms `%x` cached sysfs
format plus separate background sticky-bit clearing. Exact installed package
metadata and binary/source reproducibility were not captured. The power-supply
warning remains unresolved.

**BENCHMARK: BLOCKED / packet-only.** No timed paired runner implementing the
above contract has been added or reviewed; the existing `onnx_capture.py` is
explicitly untimed and pins legacy/all-88 or selective-holdout capture
profiles, so it is not a suitable drop-in timing harness. Device-side YOLO11n
models and 45-image data identities are not verified. The standalone import
check did not test Pillow or preprocessing dependencies. Existing guard
integration defects have not been independently re-reviewed. No transfer or
execution is authorized by this packet. A bounded implementation + mock
regression review, followed by a separate execution decision, is required.

No tests were run for this packet. Existing project state was already dirty
(revision `57352659fc13e8337ee3f0af9e0c1c9dbfc64430`); this note is additive.
No reviewer is represented as having independently verified this packet.

## Evidence locations

- Successful read-only device discovery and exact raw evidence:
  `results/m4/yolo11n-final-cm5-discovery-20261119-luna-03-corrected-attempt-01/`
- Non-secret SSH option comparison:
  `results/m4/yolo11n-final-cm5-discovery-20261119-luna-03/`
- Prior one-shot connection failures (preserved):
  `results/m4/yolo11n-final-cm5-discovery-20261119-luna-01/` and
  `results/m4/yolo11n-final-cm5-discovery-20261119-luna-02/`
- Existing paired host report:
  `docs/m4/yolo11n-static-int8-paired45-20261118.md`
- Existing final selective disposition:
  `docs/m4/yolo11n-local-int8-final-20261119.md`
- Existing guard policy source:
  `scripts/yolo11n/safety_v5.py`,
  `scripts/yolo11n/throttle_sysfs_policy_v1.py`,
  `scripts/yolo11n/m43_conv_kernel_packet_guard_profiles_v2.py`, and
  `scripts/yolo11n/m43_conv_kernel_packet_guard_profiles_v1.py`.

## Addendum — timed runner implementation and metadata-hash correction

This additive correction supersedes the earlier readiness sentence stating
that no timed runner exists. `scripts/yolo11n/cm5_diagnostic_benchmark.py`
and its 11 synthetic mock tests were added after the original packet text.
The runner uses the shared helper and implements the previously specified
5-warmup + 45-timed-call pair, model-only and single-image pipeline timers,
per-image JSONL, exact source/input hashes, and failure evidence. Its output
label remains performance-diagnostic-only. Neither real ORT inference nor
device transfer/launch is implied.

The implementation's initial class-metadata SHA literal was wrong. The
actual frozen metadata file
`results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json`
was independently hashed read-only and the recorded actual SHA is
`2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36`.
The runner now pins that exact value. A new mock regression independently
pins the literal, hashes the actual metadata file, and checks the 80-class
mapping without ONNX Runtime or model loading.

The older `scripts/yolo11n/onnx_capture.py` constant still contains the
historical transposition typo; it was inspected and intentionally not changed
in this narrowly scoped runner correction. Do not use that constant as the
class-metadata identity for the new diagnostic.

Final targeted mock-test evidence for this correction is stored under
`results/m4/yolo11n-cm5-timed-runner-prep-20261119-luna-04/`, including the
exact command, UTC, stdout/stderr, exit code, Git revision/status, before/
after source hashes, and result SHA ledger. This successful mock suite does
not resolve device-side model/input identity, Pillow readiness, reviewer
assessment, supply risk, or guard lifecycle integration. The packet remains
PREP ONLY; no copy, model session, or benchmark has occurred.

## Addendum — executable guarded packet and current readiness

The runner-preparation addendum above is superseded for packet readiness by
`scripts/yolo11n/cm5_diagnostic_packet.py`. This small package and its mock
tests use the actual public `m43_conv_kernel_packet_guard_profiles_v2.
assess_lifecycle` API (which delegates to v1); they do not call the missing
private `inspect_process` API and pass the explicit new current/history/frequency
source map instead of v1's legacy default. Recovery always attempts raw SCP
even when lifecycle SSH raises/fails, and derives expected output paths from
the newly generated stage manifest. Mock evidence includes clean completion,
abort-before-model, missing receipt, hash drift, launch observer receipt,
preflight-without-models, and unconditional retrieval.

The current guarded packet and generated command plan are under
`results/m4/yolo11n-cm5-guarded-packet-prep-20261119-luna-07/`. Final mock
command:

```text
PYTHONDONTWRITEBYTECODE=1 .venv-m42-20261115-a91c/bin/python -m pytest -q -p no:cacheprovider tests/yolo11n/test_cm5_diagnostic_packet.py
```

Outcome: **14 passed**. The generated `packet/stage-manifest.json` pins every
source/artifact hash; `packet/command-plan.json` separates source/package
transfer and a model-free device preflight from the two model copies. The FP32
and selective model copies are separate, exclusive-name SCP commands intended
only after package-preflight review. The plan separates these command phases;
the model-transfer commands have not been run. The launch command invokes the unchanged
`safety_v5.py` guard, exact receipt PID/start ticks, 120-second guard limit,
and scoped `PYTHONPATH` for the existing Pillow 13 vendor; no session or
inference ran while preparing this packet. It preserves the rejected-quality
label and reports model-only and full-pipeline latencies/FPS as distinct
quantities.

Pillow readiness is now recorded as externally closed by the authorized
dependency setup: existing worker venv, NumPy 2.2.4, ORT 1.31.0 and Pillow
13.0.0 in the separate vendor directory; wheel SHA-256
`8bf295fe459343bc6093c8e5e0df60bfa189e0fcb775a22e2c2488fdeccc6c0d`.
The supplied evidence location is
`results/m4/yolo11n-cm5-pillow-recovery-20261119-luna-01/`. No second
installation was attempted by this packet preparation.

**State remains PREP ONLY / awaiting independent review and the architect's
execution authorization.** No model or source was copied to CM5; no real ORT
session, inference, or benchmark was run; no YOLOE work was started. The last
documented telemetry sample was 62.8 C, CPU0 2,400,000 kHz, raw cached
`get_throttled` `0\n` parsed as `0x0`; power supply health remains UNKNOWN.
