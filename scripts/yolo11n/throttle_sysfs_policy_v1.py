"""Fail-closed classifier for cached Raspberry Pi GET_THROTTLED and cpufreq."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import time

GET_THROTTLED_PATH = "/sys/devices/platform/soc/soc:firmware/get_throttled"
CPU_FREQUENCY_PATH = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
READ_BYTES = 64
CURRENT_MASK = 0x0000000F
HISTORY_MASK = 0x000F0000
KNOWN_MASK = CURRENT_MASK | HISTORY_MASK
HEX_LINE = re.compile(rb"[0-9a-f]{1,8}\n")
DECIMAL_LINE = re.compile(rb"[0-9]+\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def classify_get_throttled(raw: bytes, *, limit_reached=False):
    """Classify exact cached lowercase-hex sysfs bytes; history is descriptive only."""
    if not isinstance(raw, bytes):
        raise TypeError("raw sysfs input must be bytes")
    if limit_reached or len(raw) >= READ_BYTES:
        raise ValueError("sysfs input reached byte limit; possible truncation")
    if HEX_LINE.fullmatch(raw) is None:
        raise ValueError("expected exact lowercase ASCII hex plus LF")
    value = int(raw[:-1], 16)
    current = value & CURRENT_MASK
    history = value & HISTORY_MASK
    unexpected = value & ~KNOWN_MASK
    return {
        "raw_value": value,
        "current_mask": current,
        "history_mask": history,
        "unexpected_mask": unexpected,
        "decision": (
            "ABORT_CURRENT_WARNING" if current else
            "UNKNOWN_UNEXPECTED_BITS" if unexpected else
            "ALLOW_WITH_HISTORY" if history else
            "ALLOW_NO_REPORTED_BITS"
        ),
        "historical_warning_present": bool(history),
        "power_health": "unknown",
        "interpretation": (
            "cached snapshot only; current bits can be missed between reads; "
            "sticky history is not proof of current or clean power"
        ),
    }


def _read(path, parser):
    started = time.monotonic()
    started_utc = utc_now()
    resolved = None
    raw = None
    error = None
    fd = None
    attempted = False
    try:
        resolved = str(Path(path).resolve(strict=True))
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        attempted = True
        raw = os.read(fd, READ_BYTES)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:160]}
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except Exception as exc:
                error = {"type": type(exc).__name__, "message": str(exc)[:160]}
    ended = time.monotonic()
    finished_utc = utc_now()
    result = {
        "path": path, "resolved_path": resolved,
        "started_utc": started_utc, "finished_utc": finished_utc,
        "started_monotonic": started,
        "ended_monotonic": ended, "elapsed_monotonic_s": ended - started,
        "raw_capture_available": raw is not None,
        "raw_stream_complete": raw is not None and len(raw) < READ_BYTES,
        "raw_bytes_hex": raw.hex() if raw is not None else None,
        "raw_base64": base64.b64encode(raw).decode("ascii") if raw is not None else None,
        "raw_repr": repr(raw) if raw is not None else None,
        "read_calls": int(attempted), "read_max_bytes": READ_BYTES,
        "limit_reached": raw is not None and len(raw) == READ_BYTES,
        "error": error,
    }
    if raw is not None and error is None:
        try:
            result["parsed"] = parser(raw, limit_reached=len(raw) == READ_BYTES)
        except (TypeError, ValueError) as exc:
            result["parsed"] = None
            result["error"] = {"type": type(exc).__name__, "message": str(exc)[:160]}
    else:
        result["parsed"] = None
    return result


def read_get_throttled():
    return _read(GET_THROTTLED_PATH, classify_get_throttled)


def parse_frequency_khz(raw: bytes, *, limit_reached=False):
    """Parse documented CPUFreq kHz integer without imposing an arbitrary floor."""
    if not isinstance(raw, bytes):
        raise TypeError("frequency input must be bytes")
    if limit_reached or len(raw) >= READ_BYTES:
        raise ValueError("frequency input reached byte limit; possible truncation")
    if DECIMAL_LINE.fullmatch(raw) is None:
        raise ValueError("frequency must be unsigned decimal ASCII plus LF")
    value = int(raw[:-1], 10)
    if value <= 0:
        raise ValueError("frequency must be a positive integer kHz")
    return value


def read_cpu_frequency_khz():
    return _read(CPU_FREQUENCY_PATH, parse_frequency_khz)
