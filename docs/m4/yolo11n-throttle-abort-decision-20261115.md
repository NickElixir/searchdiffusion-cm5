# YOLO11n NCNN abort — read-only follow-up preparation

## Decision and boundary

Architect decision: **REVISE / STOP hardware inference**. Reviewer classification:
**ABORTED; scientific result BLOCKED; cleanup OK**. Do not relaunch this benchmark.
This document prepares a separate read-only diagnostic only. No remote read,
diagnostic invocation, `vcgencmd`, shell command on CM5, model operation, or
hardware-setting change is authorized here.

The frozen one-attempt result remains unchanged:
`results/m4/yolo11n-baseline-execution-20261115-mluna-01/partial-run-summary.json`.
Guard aborted with `reason="throttle warning"` and raw status value `50000`.
Only four of 45 measured images have persisted raw outputs and detection/timing
rows. Preserve those four; they are not a completed benchmark. Final `run.json`
is absent. Weight precision remains unknown.

## What the code and source establish

The exact frozen guard source is archived at
`results/m4/yolo11n-baseline-implementation-20261115-mluna-03/guard-sources/safety_v3.py`
(SHA-256 `ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900`).
Its `reading()` function reads the path as text then applies `int(text, 0)`;
parse failures become `None`, and any nonzero value aborts as `"throttle warning"`.
The resulting numeric `50000` is present in guard `status.json`, while the
per-sample `telemetry.jsonl` persisted zero-valued samples. The status field is
the last telemetry snapshot, not a telemetry JSONL sample. Neither source nor
existing evidence justifies converting 50000 to hex, decimal, or any firmware
bit interpretation.

Local historical code `scripts/m4/profile_fp32.py` uses the same
`int(text, 0)` conversion. Existing M4/M3 documentation explicitly says
`vcgencmd get_throttled` was unavailable and the sysfs field was not independently
validated. That documents an old limitation, not the current CM5 kernel ABI.

Official Raspberry Pi Linux source was inspected read-only:

- `raspberrypi/linux`, branch `rpi-6.6.y`,
  [`drivers/firmware/raspberrypi.c`](https://github.com/raspberrypi/linux/blob/rpi-6.6.y/drivers/firmware/raspberrypi.c):
  legacy sysfs show formats cached `fw->get_throttled` with `%x`; the attribute
  is `DEVICE_ATTR_RO`. Its show function returns cached state rather than
  issuing a firmware property request. `GET_THROTTLED` property activity also
  occurs during device setup.
- `raspberrypi/linux`, branch `rpi-6.6.y`,
  [`drivers/hwmon/raspberrypi-hwmon.c`](https://github.com/raspberrypi/linux/blob/rpi-6.6.y/drivers/hwmon/raspberrypi-hwmon.c):
  the background hwmon poll calls `GET_THROTTLED` with `value=0xffff` and
  explicitly comments “Request firmware to clear sticky bits”; it polls every
  two seconds.
- The same paths were inspected on `rpi-6.12.y`:
  [firmware driver](https://github.com/raspberrypi/linux/blob/rpi-6.12.y/drivers/firmware/raspberrypi.c)
  and [hwmon driver](https://github.com/raspberrypi/linux/blob/rpi-6.12.y/drivers/hwmon/raspberrypi-hwmon.c).
  That branch similarly contains background sticky-bit clearing, while its
  legacy sysfs exposure differs from the 6.6 source.

These are **branch source observations, not exact-build evidence**. The aborted
run did not capture `uname -r`, kernel build string, or matching kernel source
revision. Therefore the current sysfs format and read semantics are **not
established for this CM5**. The upstream code indicates that a legacy cached
attribute read itself need not issue the clear request, but a kernel background
poll can independently clear firmware sticky history. A raw attribute read
also cannot establish when a bit arose. Do not use zero as proof that no
warning occurred.

## Blocker before any remote diagnostic

First request one narrowly scoped, non-privileged, read-only identity capture
and match the exact kernel build to its source package/revision. Proposed
identity command (not executed):

```sh
uname -a; uname -r; cat /proc/version; cat /etc/os-release
```

Until exact build source confirms the attribute path/show implementation and
its side effects, `get_throttled` reads remain **blocked**. If source shows that
the read itself clears firmware history, do not read it without new explicit
side-effect approval. `vcgencmd get_throttled` is likewise excluded until its
semantics and interface effects are separately reviewed. No sudo/root,
power/thermal changes, reboot, or clearing warnings.

## Prepared capture script (not executed)

`scripts/yolo11n/throttle_diagnostic_capture.py` is stdlib-only and has unit
tests in `tests/yolo11n/test_throttle_diagnostic_capture.py`. It records UTC and
monotonic timing; exact bytes as hex/Base64/repr; resolved path; bounded
failures; `uname` identity; bounded `/proc/version` and `/etc/os-release`;
and only matching throttle/voltage/firmware lines from a `journalctl -k`
five-minute, at-most-100-line query. It never numerically parses the sysfs bytes.
Evidence output uses exclusive create. It enforces a 19-second alarm deadline
(the required budget is at most 20 seconds) and caps throttle-attribute reads
at three; the two bounded identity-file reads are separate. Throttle reads default to zero and require the explicit
`--abi-reviewed-nonclearing` switch after source review.

Candidate command **for reviewer approval only, after exact ABI review**:

```sh
python3 /path/to/throttle_diagnostic_capture.py \
  --output /path/to/new-exclusive-evidence.json \
  --throttled-reads 1 --abi-reviewed-nonclearing
```

Do not run this command under this preparation-only package. The output path
must be new and exclusive. A later package must supply the verified kernel
build/source references, exact one-shot command and an explicit authorization
for the remote diagnostic.

## Read-only evidence reviewed

- Guard status and abort: `results/m4/yolo11n-baseline-controlled-20261115-mluna-07/retrieved/raw-snapshot/guard-01/status.json`.
- Raw sensor telemetry: `.../retrieved/raw-snapshot/guard-01/telemetry.jsonl`.
- Frozen guard implementation: `results/m4/yolo11n-baseline-implementation-20261115-mluna-03/guard-sources/`.
- Partial result: `results/m4/yolo11n-baseline-execution-20261115-mluna-01/partial-run-summary.json`.
- Existing sysfs caveats: `docs/m4/fp32-baseline.md`, `docs/m4/onnx-operator-profiling.md`,
  `docs/m3/cm5-runtime-validation.md`.

No test execution is claimed in this preparation note. No independent review of
the new capture script is claimed. No hardware diagnostic or CM5 validation
occurred.
