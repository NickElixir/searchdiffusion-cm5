"""Strict byte-preserving reader for the known Raspberry Pi cached sysfs ABI."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import time


GET_THROTTLED_PATH = (
    "/sys/devices/platform/soc/soc:firmware/get_throttled"
)
MAX_READ_BYTES = 64
MAX_ERROR_MESSAGE_CHARS = 256
HEX_LINE = re.compile(rb"[0-9a-f]{1,8}\n")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_cached_get_throttled(raw: bytes, *, limit_reached: bool = False) -> int:
    """Parse exact ASCII lowercase `%x\\n` output in the unsigned-u32 range."""
    if not isinstance(raw, bytes):
        raise TypeError("raw sysfs input must be bytes")
    if limit_reached or len(raw) >= MAX_READ_BYTES:
        raise ValueError("sysfs input reached byte limit; possible truncation")
    if HEX_LINE.fullmatch(raw) is None:
        raise ValueError(
            "sysfs input must be 1-8 lowercase ASCII hex digits plus one LF"
        )
    return int(raw[:-1], 16)


def _error_record(exc: BaseException) -> dict:
    message = str(exc)
    return {
        "type": type(exc).__name__,
        "message": message[:MAX_ERROR_MESSAGE_CHARS],
        "message_truncated": len(message) > MAX_ERROR_MESSAGE_CHARS,
    }


def read_cached_get_throttled() -> dict:
    """Perform one bounded binary read and preserve both bytes and parse result."""
    path = GET_THROTTLED_PATH
    started_utc = utc_now()
    started_ns = time.monotonic_ns()
    resolved_path = None
    raw = None
    error = None
    fd = None
    read_attempted = False
    try:
        resolved_path = str(Path(path).resolve(strict=True))
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        read_attempted = True
        raw = os.read(fd, MAX_READ_BYTES)  # one read call only
    except Exception as exc:
        error = _error_record(exc)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except Exception as exc:
                if error is None:
                    error = _error_record(exc)

    finished_utc = utc_now()
    elapsed_ns = time.monotonic_ns() - started_ns
    if raw is None:
        return {
            "abi": "raspberrypi-get_throttled-cached-unprefixed-hex-v1",
            "original_path": path,
            "resolved_path": resolved_path,
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "elapsed_monotonic_ns": elapsed_ns,
            "read_calls": int(read_attempted),
            "read_max_bytes": MAX_READ_BYTES,
            "raw_capture_available": False,
            "raw_stream_complete": False,
            "limit_reached": False,
            "byte_length": None,
            "raw_base64": None,
            "raw_repr": None,
            "parsed_value": None,
            "error": error or {
                "type": "ReadError", "message": "no bytes returned",
                "message_truncated": False,
            },
        }

    limit_reached = len(raw) == MAX_READ_BYTES
    parse_error = None
    parsed_value = None
    if error is None:
        try:
            parsed_value = parse_cached_get_throttled(
                raw, limit_reached=limit_reached,
            )
        except (TypeError, ValueError) as exc:
            parse_error = _error_record(exc)
    return {
        "abi": "raspberrypi-get_throttled-cached-unprefixed-hex-v1",
        "original_path": path,
        "resolved_path": resolved_path,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_monotonic_ns": elapsed_ns,
        "read_calls": 1,
        "read_max_bytes": MAX_READ_BYTES,
        "raw_capture_available": True,
        "raw_stream_complete": not limit_reached,
        "byte_length": len(raw),
        "raw_base64": base64.b64encode(raw).decode("ascii"),
        "raw_repr": repr(raw),
        "limit_reached": limit_reached,
        "parsed_value": parsed_value,
        "error": error or parse_error,
    }
