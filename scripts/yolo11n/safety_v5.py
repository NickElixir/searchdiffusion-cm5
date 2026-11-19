#!/usr/bin/env python3
"""Versioned fail-closed YOLO11n guard with current/history and cpufreq records."""
from __future__ import annotations

import hashlib
import base64
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import throttle_sysfs_policy_v1 as sensors
from watchdog_v4 import Abort, done, stop_owned

RPC_LIMIT = 0.05
STALE = 0.1
STARTUP_CEILING = 2.0
PERIOD = 0.05
OVERALL = 120.0
CLEANUP_RESERVE = 6.5
CANCEL_SIGNALS = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}


def ticks(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def _temperature():
    try:
        value = float(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
        return value if math.isfinite(value) and value >= 0 else None
    except (OSError, ValueError):
        return None


def reading():
    record = {"kind": "SAMPLE", "spans": [], "power_status": "unknown"}
    start = time.monotonic()
    record["temperature_c"] = _temperature()
    end = time.monotonic()
    record["spans"].append({"sensor": "temperature_c", "start": start, "end": end})
    start = time.monotonic()
    throttle = sensors.read_get_throttled()
    end = time.monotonic()
    record["throttle_sensor"] = throttle
    record["spans"].append({"sensor": "get_throttled", "start": start, "end": end})
    start = time.monotonic()
    frequency = sensors.read_cpu_frequency_khz()
    end = time.monotonic()
    record["cpu_frequency_sensor"] = frequency
    record["spans"].append({"sensor": "cpu_frequency_khz", "start": start, "end": end})
    return record


def worker(role, output):
    if role == "logger":
        with (output / "telemetry.jsonl").open("x") as log:
            print(json.dumps({"kind": "READY", "role": role,
                              "ready_s": time.monotonic()}), flush=True)
            for line in sys.stdin:
                request = json.loads(line)
                start = time.monotonic()
                log.write(json.dumps(request, ensure_ascii=True, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps({"kind": "ACK", "write_start_s": start,
                                  "write_end_s": time.monotonic()}), flush=True)
        return
    print(json.dumps({"kind": "READY", "role": role,
                      "ready_s": time.monotonic()}), flush=True)
    for _ in sys.stdin:
        print(json.dumps(reading(), ensure_ascii=True, allow_nan=False), flush=True)


def validate(record, receipt, now, preflight):
    spans = record.get("spans")
    if record.get("kind") != "SAMPLE" or not isinstance(spans, list) or len(spans) != 3:
        raise Abort("invalid SAMPLE/spans")
    previous = 0.0
    expected = ("temperature_c", "get_throttled", "cpu_frequency_khz")
    for span, name in zip(spans, expected):
        if (not isinstance(span, dict) or span.get("sensor") != name
                or any(type(span.get(key)) not in (int, float)
                       or not math.isfinite(span[key]) for key in ("start", "end"))
                or not previous <= span["start"] <= span["end"] <= receipt <= now):
            raise Abort("invalid sensor timestamps")
        previous = span["end"]
    if now - spans[0]["start"] > STALE:
        raise Abort("stale sensor sample")
    temp = record.get("temperature_c")
    if (type(temp) not in (float, int) or not math.isfinite(temp)
            or not 0 <= temp < (75 if preflight else 85)):
        raise Abort("temperature unavailable/threshold")

    throttle = record.get("throttle_sensor")
    if (not isinstance(throttle, dict) or throttle.get("error") is not None
            or throttle.get("raw_capture_available") is not True
            or throttle.get("raw_stream_complete") is not True
            or throttle.get("parsed") is None):
        raise Abort("GET_THROTTLED UNKNOWN")
    try:
        raw = base64.b64decode(throttle["raw_base64"], validate=True)
        parsed = sensors.classify_get_throttled(
            raw, limit_reached=throttle.get("limit_reached", False),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise Abort("GET_THROTTLED raw evidence invalid") from exc
    if (raw.hex() != throttle.get("raw_bytes_hex")
            or parsed != throttle.get("parsed")):
        raise Abort("GET_THROTTLED raw/parsed evidence mismatch")
    throttle_start = throttle.get("started_monotonic")
    throttle_end = throttle.get("ended_monotonic")
    if (type(throttle_start) not in (float, int)
            or type(throttle_end) not in (float, int)
            or not spans[1]["start"] <= throttle_start <= throttle_end <= spans[1]["end"]):
        raise Abort("GET_THROTTLED read span mismatch")
    if parsed["decision"] == "ABORT_CURRENT_WARNING":
        raise Abort("current GET_THROTTLED warning")
    if parsed["decision"] == "UNKNOWN_UNEXPECTED_BITS":
        raise Abort("unexpected GET_THROTTLED bits UNKNOWN")
    if parsed["decision"] not in ("ALLOW_NO_REPORTED_BITS", "ALLOW_WITH_HISTORY"):
        raise Abort("GET_THROTTLED decision UNKNOWN")

    frequency = record.get("cpu_frequency_sensor")
    if (not isinstance(frequency, dict) or frequency.get("error") is not None
            or frequency.get("raw_capture_available") is not True
            or frequency.get("raw_stream_complete") is not True
            or type(frequency.get("parsed")) is not int
            or frequency["parsed"] <= 0):
        raise Abort("CPU frequency UNKNOWN")
    try:
        raw_frequency = base64.b64decode(frequency["raw_base64"], validate=True)
        parsed_frequency = sensors.parse_frequency_khz(
            raw_frequency, limit_reached=frequency.get("limit_reached", False),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise Abort("CPU frequency raw evidence invalid") from exc
    if (raw_frequency.hex() != frequency.get("raw_bytes_hex")
            or parsed_frequency != frequency["parsed"]):
        raise Abort("CPU frequency raw/parsed evidence mismatch")
    started = frequency.get("started_monotonic")
    ended = frequency.get("ended_monotonic")
    if (type(started) not in (int, float) or type(ended) not in (int, float)
            or now - started > STALE or ended < started
            or not spans[2]["start"] <= started <= ended <= spans[2]["end"]):
        raise Abort("CPU frequency stale/invalid")


class Channel:
    def __init__(self, proc, clock=time.monotonic, cancelled=lambda: False):
        self.proc, self.clock, self.cancelled = proc, clock, cancelled
        os.set_blocking(proc.stdin.fileno(), False)
        os.set_blocking(proc.stdout.fileno(), False)

    def receive(self, deadline):
        data = b""
        while True:
            if self.cancelled() or self.clock() >= deadline:
                raise Abort("worker RPC timeout/cancel")
            ready = select.select(
                [self.proc.stdout], [], [], max(0, deadline - self.clock()),
            )[0]
            if self.cancelled() or self.clock() >= deadline:
                raise Abort("worker RPC timeout/cancel")
            if not ready:
                raise Abort("worker RPC timeout")
            block = os.read(self.proc.stdout.fileno(), 4096)
            if self.cancelled() or self.clock() >= deadline:
                raise Abort("worker RPC timeout/cancel")
            if not block:
                raise Abort("worker EOF")
            data += block
            if len(data) > 4096:
                raise Abort("worker frame >4096 bytes")
            if b"\n" in data:
                if data.count(b"\n") != 1:
                    raise Abort("multiple worker frames")
                record = json.loads(data)
                if self.cancelled() or self.clock() >= deadline:
                    raise Abort("worker RPC timeout/cancel")
                receipt = self.clock()
                if self.cancelled() or receipt >= deadline:
                    raise Abort("worker RPC timeout/cancel")
                return record, receipt

    def call(self, payload, deadline):
        if self.cancelled() or self.clock() >= deadline:
            raise Abort("worker RPC timeout/cancel")
        data = (json.dumps(payload, allow_nan=False) + "\n").encode()
        if len(data) > 4096 or os.write(self.proc.stdin.fileno(), data) != len(data):
            raise Abort("worker request overflow/write failure")
        if self.cancelled() or self.clock() >= deadline:
            raise Abort("worker RPC timeout/cancel")
        return self.receive(deadline)


def _publish(output, state):
    with (output / "status.json").open("x", encoding="utf-8") as stream:
        json.dump(state, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _publish_final(output, state, cancelled, clock):
    """Finalize status while cancellation signals are blocked, as in v4."""
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, CANCEL_SIGNALS)
    try:
        state["finalized_s"] = clock()
        if cancelled() or signal.sigpending() & CANCEL_SIGNALS:
            state.update(status="aborted", reason="late cancel before finalization")
        _publish(output, state)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def run(command, output, *, spawn=subprocess.Popen, channel_factory=Channel,
        clock=time.monotonic, sleep=time.sleep, finished=done,
        terminate=stop_owned, cancelled=lambda: False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = clock()
    operation_end = start + OVERALL - CLEANUP_RESERVE
    source_paths = [Path(__file__), Path(__file__).with_name("watchdog_v4.py"),
                    Path(sys.modules["watchdog_v3"].__file__),
                    Path(sensors.__file__)]
    state = {
        "status": "aborted", "reason": "incomplete", "command": command,
        "parent_pid": os.getpid(), "parent_start_ticks": ticks(os.getpid()),
        "overall_s": OVERALL, "rpc_s": RPC_LIMIT, "stale_s": STALE,
        "startup_emergency_ceiling_s": STARTUP_CEILING,
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in source_paths},
        "power_status": "unknown; cached current flags can be missed between reads",
    }
    with (output / "identity.json").open("x") as stream:
        json.dump(state, stream, sort_keys=True)
    children = []
    events = []
    try:
        with (output / "child.stdout").open("x") as stdout, \
                (output / "child.stderr").open("x") as stderr:
            channels = {}
            for role in ("sensor", "logger"):
                before = clock()
                proc = spawn(
                    [sys.executable, str(Path(__file__).resolve()),
                     "--worker", role, "--output", str(output)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                    start_new_session=True,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
                children.append(proc)
                event = {"kind": "SPAWN", "role": role, "pid": proc.pid,
                         "start_ticks": ticks(proc.pid), "spawn_start_s": before}
                events.append(event)
                channel = channel_factory(proc, clock=clock, cancelled=cancelled)
                ready, receipt = channel.receive(min(before + STARTUP_CEILING, operation_end))
                if (ready.get("kind") != "READY" or ready.get("role") != role
                        or receipt - before > STARTUP_CEILING):
                    raise Abort("worker startup >2s or invalid READY")
                channels[role] = channel

            def observe(preflight, index):
                if cancelled() or clock() >= operation_end:
                    raise Abort("120s deadline/cancel with cleanup reserve")
                sent = clock()
                record, receipt = channels["sensor"].call(
                    {}, min(sent + RPC_LIMIT, operation_end),
                )
                state["last_telemetry"] = record
                sensor_throttle = record.get("throttle_sensor")
                parsed_throttle = (
                    sensor_throttle.get("parsed")
                    if isinstance(sensor_throttle, dict) else None
                )
                history = (
                    parsed_throttle.get("history_mask")
                    if isinstance(parsed_throttle, dict) else None
                )
                previous_history = state.get("last_history_mask")
                state.setdefault("history_observations", []).append({
                    "index": index, "previous_sample_mask": previous_history,
                    "current_sample_mask": history,
                    "changed": (
                        type(previous_history) is int and type(history) is int
                        and previous_history != history
                    ),
                    "interpretation": "descriptive sticky/history only; no health inference",
                })
                if type(history) is int and 0 <= history <= 0xFFFFFFFF:
                    state["last_history_mask"] = history
                validate(record, receipt, clock(), preflight)
                log_sent = clock()
                ack, ack_receipt = channels["logger"].call(
                    {"index": index, "preflight": preflight, **record},
                    min(log_sent + RPC_LIMIT, operation_end),
                )
                ack_start, ack_end = ack.get("write_start_s"), ack.get("write_end_s")
                ack_now = clock()
                if (ack.get("kind") != "ACK"
                        or any(type(value) not in (int, float) or not math.isfinite(value)
                               for value in (ack_start, ack_end, ack_receipt))
                        or not log_sent <= ack_start <= ack_end <= ack_receipt <= ack_now
                        or ack_now - record["spans"][0]["start"] > STALE):
                    raise Abort("logger ACK invalid or sample became stale")
                events.append({"kind": "PAIR", "index": index,
                               "preflight": preflight, "sample": record,
                               "sensor_receipt_s": receipt,
                               "log_send_s": log_sent, "ack_receipt_s": ack_receipt})

            observe(True, 0)
            if cancelled() or clock() >= operation_end:
                raise Abort("deadline/cancel before model spawn")
            model = spawn(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                          start_new_session=True,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            children.append(model)
            state["model_pid"] = model.pid
            state["model_start_ticks"] = ticks(model.pid)
            index = 1
            while True:
                observe(False, index)
                index += 1
                if finished(model):
                    rc = terminate(model)
                    children.remove(model)
                    state["returncode"] = rc
                    if rc:
                        raise Abort("model child returned nonzero")
                    state.update(status="completed_unreviewed", reason="requires review")
                    break
                sleep(min(PERIOD, max(0.0, operation_end - clock())))
    except (Exception, KeyboardInterrupt) as exc:
        state.update(status="aborted", reason=str(exc) or type(exc).__name__)
    finally:
        errors = []
        for proc in reversed(children):
            try:
                terminate(proc)
            except Exception as exc:
                errors.append(str(exc))
        state["cleanup_errors"] = errors
        if errors or clock() - start >= OVERALL or cancelled():
            state.update(status="aborted", reason="cleanup/deadline/cancel")
        state["elapsed_s"] = clock() - start
        state["events"] = events
        _publish_final(output, state, cancelled, clock)
    return 0 if state["status"] == "completed_unreviewed" else 2


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("sensor", "logger"))
    parser.add_argument("--mode", choices=("model",))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.output)
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.mode != "model" or not command:
        parser.error("model command required")
    requested = []
    for sig in CANCEL_SIGNALS:
        signal.signal(sig, lambda signum, _frame: requested.append(signum))
    return run(command, args.output, cancelled=lambda: bool(requested))


if __name__ == "__main__":
    raise SystemExit(main())
