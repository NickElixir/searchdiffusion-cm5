#!/usr/bin/env python3
"""Prepare a bounded, read-only throttle diagnostic capture (never run inference)."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time


THROTTLED_PATH = Path(
    "/sys/devices/platform/soc/soc:firmware/get_throttled"
)
MAX_RAW_BYTES = 128
MAX_RAW_READS = 3
MAX_RUNTIME_SECONDS = 20


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def capture_raw(path: Path, *, read_index: int) -> dict:
    """Capture bytes without numeric interpretation; failures remain explicit."""
    started_utc = timestamp_utc()
    started_ns = time.monotonic_ns()
    resolved = None
    try:
        resolved = str(path.resolve(strict=True))
        with path.open("rb") as stream:
            raw = stream.read(MAX_RAW_BYTES + 1)
        if len(raw) > MAX_RAW_BYTES:
            return {
                "read_index": read_index,
                "path": str(path),
                "resolved_path": resolved,
                "started_utc": started_utc,
                "finished_utc": timestamp_utc(),
                "elapsed_ns": time.monotonic_ns() - started_ns,
                "error": f"read exceeded {MAX_RAW_BYTES}-byte bound",
                "numeric_interpretation": None,
            }
        return {
            "read_index": read_index,
            "path": str(path),
            "resolved_path": resolved,
            "started_utc": started_utc,
            "finished_utc": timestamp_utc(),
            "elapsed_ns": time.monotonic_ns() - started_ns,
            "raw_hex": raw.hex(),
            "raw_base64": base64.b64encode(raw).decode("ascii"),
            "raw_repr": repr(raw),
            "byte_count": len(raw),
            "numeric_interpretation": None,
            "error": None,
        }
    except OSError as exc:
        return {
            "read_index": read_index,
            "path": str(path),
            "resolved_path": resolved,
            "started_utc": started_utc,
            "finished_utc": timestamp_utc(),
            "elapsed_ns": time.monotonic_ns() - started_ns,
            "error": f"{type(exc).__name__}: {exc}",
            "numeric_interpretation": None,
        }


def bounded_command(argv: list[str], *, timeout: float = 2.0) -> dict:
    """Run one fixed read-only identity command; preserve bounded raw streams."""
    started = timestamp_utc()
    try:
        result = subprocess.run(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False, timeout=timeout,
            env={**os.environ, "LC_ALL": "C"},
        )
        return {
            "argv": argv,
            "started_utc": started,
            "finished_utc": timestamp_utc(),
            "exitcode": result.returncode,
            "stdout_hex": result.stdout[:4096].hex(),
            "stderr_hex": result.stderr[:4096].hex(),
            "truncated": len(result.stdout) > 4096 or len(result.stderr) > 4096,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "argv": argv,
            "started_utc": started,
            "finished_utc": timestamp_utc(),
            "exitcode": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def collect(*, throttled_reads: int, abi_reviewed_nonclearing: bool) -> dict:
    if type(throttled_reads) is not int or not 0 <= throttled_reads <= MAX_RAW_READS:
        raise ValueError(f"throttled_reads must be in [0, {MAX_RAW_READS}]")
    if throttled_reads and not abi_reviewed_nonclearing:
        raise PermissionError(
            "get_throttled capture blocked until exact running-kernel ABI is "
            "reviewed as non-clearing"
        )
    wall_start = time.monotonic()
    capture_started_utc = timestamp_utc()
    identity = {
        "python": sys.version,
        "platform": platform.platform(),
        "uname_release": bounded_command(["uname", "-r"]),
        "uname_all": bounded_command(["uname", "-a"]),
        "proc_version": capture_raw(Path("/proc/version"), read_index=0),
        "os_release": capture_raw(Path("/etc/os-release"), read_index=0),
    }
    throttle = [
        capture_raw(THROTTLED_PATH, read_index=index)
        for index in range(1, throttled_reads + 1)
    ]
    # Only retain matching lines from a short, bounded kernel-log window.
    logs = bounded_command([
        "journalctl", "-k", "--since=-5min", "-n", "100", "--no-pager",
        "-o", "short-iso",
    ], timeout=3.0)
    if "stdout_hex" in logs:
        import re
        lines = bytes.fromhex(logs.pop("stdout_hex")).decode(
            "utf-8", errors="replace"
        ).splitlines()
        selected = [
            line for line in lines
            if re.search(r"thrott|under.?voltage|voltage normal|firmware", line, re.I)
        ]
        logs["matching_lines"] = selected[:100]
        logs["matching_line_count"] = len(selected)
        logs["full_log_retained"] = False
    runtime = time.monotonic() - wall_start
    return {
        "schema": "throttle-diagnostic-capture-v1",
        "capture_started_utc": capture_started_utc,
        "capture_finished_utc": timestamp_utc(),
        "runtime_s": runtime,
        "runtime_within_20s": runtime <= MAX_RUNTIME_SECONDS,
        "identity": identity,
        "get_throttled_raw_reads": throttle,
        "kernel_log_query": logs,
        "interpretation": (
            "raw bytes only; no decimal/hex conversion, bit decoding, or "
            "historical/current-state inference"
        ),
        "remote_configuration_writes": [],
        "evidence_output_write": "one exclusive-create JSON file",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--throttled-reads", type=int, default=0)
    parser.add_argument("--abi-reviewed-nonclearing", action="store_true")
    args = parser.parse_args(argv)
    previous_handler = signal.getsignal(signal.SIGALRM)

    def alarm_handler(_signum, _frame):
        raise TimeoutError("diagnostic exceeded 19-second capture deadline")

    try:
        signal.signal(signal.SIGALRM, alarm_handler)
        signal.alarm(19)
        result = collect(
            throttled_reads=args.throttled_reads,
            abi_reviewed_nonclearing=args.abi_reviewed_nonclearing,
        )
        signal.alarm(0)
        # Exclusive create: refuse to replace any existing evidence.
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    except (OSError, ValueError, PermissionError, TimeoutError) as exc:
        signal.alarm(0)
        print(f"BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGALRM, previous_handler)
    print(json.dumps({
        "output": str(args.output),
        "runtime_s": result["runtime_s"],
        "runtime_within_20s": result["runtime_within_20s"],
        "throttled_raw_reads": len(result["get_throttled_raw_reads"]),
    }, sort_keys=True))
    return 0 if result["runtime_within_20s"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
