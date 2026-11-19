# YOLO11n cached throttle policy v1 — reference and limits

This policy is a conservative interpretation of the documented Raspberry Pi
`GET_THROTTLED` bit field. It does not establish current power health.

## Immutable reference table (Raspberry Pi firmware documentation)

Reference: Raspberry Pi firmware documentation, “Under-voltage warnings”,
`https://www.raspberrypi.com/documentation/computers/configuration.html#under-voltage-warnings`
(read 2026-11-16). The table in the cited documentation identifies current
flags at bits 0–3 and corresponding sticky/history flags at bits 16–19:

| Bit | Mask | Meaning |
|---:|---:|---|
| 0 | `0x00000001` | under-voltage detected |
| 1 | `0x00000002` | frequency capped |
| 2 | `0x00000004` | throttling |
| 3 | `0x00000008` | soft temperature limit |
| 16 | `0x00010000` | under-voltage has occurred |
| 17 | `0x00020000` | frequency capping has occurred |
| 18 | `0x00040000` | throttling has occurred |
| 19 | `0x00080000` | soft temperature limit has occurred |

The table above is retained as an immutable policy reference; future policy
changes require a new version and review, not edits to this record.

## Decision rule

- Current mask: `0x0000000f`. Any set bit aborts before/while inference.
- History mask: `0x000f0000`. Archive and report it; never clear, filter, or
  treat it as proof of clean power. A history-only value may proceed under the
  scoped rule, but status must say power health is unknown.
- Any bit outside `0x000f000f` is unrecognized and therefore UNKNOWN/ABORT.
- Parser remains exact cached sysfs lowercase ASCII `[0-9a-f]{1,8}\n`,
  unsigned 32-bit hexadecimal. Missing, malformed, truncated, stale, or
  transport-uncertain samples abort. Preserve exact raw bytes and timestamps.
- This attribute is cached and polled; a transient current event between reads
  may not be observed. Sticky history may itself be cleared asynchronously by
  kernel/firmware polling. No result may claim “power clean”.

There are no firmware queries, warning resets, reboot, or hardware setting
changes in this protocol.

## Read-only CPU frequency observation

The Linux kernel CPUFreq guide documents `scaling_cur_freq` in kHz and states
that it usually represents the last requested frequency, which may differ from
actual hardware frequency: <https://www.kernel.org/doc/html/latest/admin-guide/pm/cpufreq.html#policy-interface-in-sysfs>.
The planned observation path is
`/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq`, read-only. Record exact
bytes, monotonic start/end, UTC, resolved path and parsed positive integer kHz.
Require a valid, fresh (at most 100 ms old) reading for this research run;
missing, malformed or stale frequency is UNKNOWN and aborts. No minimum
frequency threshold is imposed. This signal is descriptive only, not a
power-health diagnostic. Do not write CPUFreq controls.

## Guard and experiment boundary

Retain existing preflight temperature `<75°C`, runtime abort `>=85°C`, sensor
RPC 50 ms, staleness 100 ms, startup ceiling 2 s, and 120 s overall deadline
including reserved cleanup. Keep model-first cleanup, bounded framed records,
no retry and unconditional raw retrieval. Benchmark remains one fixed 45-image
NCNN detector attempt, 640 input, 4 threads, 3 all-zero float32 warmups and 45
measured forwards (48 configured total), confidence 0.25, class-wise NMS IoU
0.45. Weight precision is unknown, and the fixed image set has no COCO GT
accuracy claim.
