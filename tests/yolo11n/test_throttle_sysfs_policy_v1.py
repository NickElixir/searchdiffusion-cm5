"""Offline policy tests: sysfs bytes and fake worker protocol only."""
import base64
import importlib.util
import json
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.yolo11n import throttle_sysfs_policy_v1 as policy
from scripts.yolo11n import controlled_baseline_packet as packet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/yolo11n"))
LEGACY_GUARD_DIR = (
    ROOT / "results/m4/yolo11n-throttle-parser-fix-20261115-mluna-01"
    / "guard-sources"
)


def load_safety():
    sys.path.insert(0, str(LEGACY_GUARD_DIR))
    path = ROOT / "scripts/yolo11n/safety_v5.py"
    spec = importlib.util.spec_from_file_location("safety_v5_policy_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class BitPolicyTests(unittest.TestCase):
    def test_channel_late_sensor_and_logger_reply_abort_and_late_preflight_never_spawns_model(self):
        safety = load_safety()

        class Clock:
            value = 1.0

            def __call__(self):
                return self.value

        class Pipe:
            def fileno(self):
                return 7

        class Proc:
            stdin = Pipe()
            stdout = Pipe()

        for role in ("sensor", "logger"):
            clock = Clock()
            channel = safety.Channel(Proc(), clock=clock)
            with mock.patch.object(safety.os, "set_blocking"), \
                    mock.patch.object(safety.os, "write", side_effect=lambda _fd, data: len(data)), \
                    mock.patch.object(safety.select, "select",
                                      side_effect=lambda *_: (clock.__setattr__("value", 2.0) or [Proc.stdout])), \
                    mock.patch.object(safety.os, "read", return_value=b'{"kind":"ACK"}\n'):
                with self.subTest(role=role), self.assertRaisesRegex(
                        safety.Abort, "timeout"):
                    channel.call({}, deadline=2.0)

        # The same late preflight reply must abort before the model spawn point.
        with tempfile.TemporaryDirectory() as tmp:
            clock = _Clock()
            spawned = []

            class Process:
                pid, role, returncode = 901, "", 0

            class LateChannel:
                def __init__(self, process, **_kwargs):
                    self.role = process.role

                def receive(self, deadline):
                    return {"kind": "READY", "role": self.role}, clock()

                def call(self, _payload, _deadline):
                    raise safety.Abort("worker RPC timeout")

            def spawn(command, **_kwargs):
                p = Process()
                p.role = command[command.index("--worker") + 1] if "--worker" in command else "model"
                spawned.append(p)
                return p

            with mock.patch.object(safety, "ticks", return_value="123"):
                rc = safety.run(["/mock/model"], Path(tmp) / "guard", spawn=spawn,
                                channel_factory=LateChannel, clock=clock,
                                terminate=lambda _p: 0)
            status = json.loads((Path(tmp) / "guard/status.json").read_text())
            self.assertEqual(rc, 2)
            self.assertNotIn("model", [p.role for p in spawned])
            self.assertEqual(status["status"], "aborted")

    def test_channel_cancel_at_parse_boundary_aborts(self):
        safety = load_safety()
        class Pipe:
            def fileno(self):
                return 7
        class Proc:
            stdin, stdout = Pipe(), Pipe()
        checks = iter((False, False, False, True))
        channel = safety.Channel(Proc(), clock=lambda: 1.0,
                                cancelled=lambda: next(checks, True))
        with mock.patch.object(safety.os, "set_blocking"), \
                mock.patch.object(safety.select, "select", return_value=([Proc.stdout], [], [])), \
                mock.patch.object(safety.os, "read", return_value=b'{"ok":true}\n'):
            with self.assertRaisesRegex(safety.Abort, "timeout/cancel"):
                channel.receive(2.0)

    def test_channel_rechecks_cancel_after_read_and_deadline_after_read_and_parse(self):
        safety = load_safety()
        class Pipe:
            def fileno(self):
                return 7
        class Proc:
            stdin, stdout = Pipe(), Pipe()

        # Cancellation delivered while os.read is returning bytes.
        for cancel_at in (3, 4):  # post-read and post-JSON-parse checks
            checks = iter([False] * (cancel_at - 1) + [True])
            channel = safety.Channel(Proc(), clock=lambda: 1.0,
                                     cancelled=lambda: next(checks, True))
            with mock.patch.object(safety.os, "set_blocking"), \
                    mock.patch.object(safety.select, "select", return_value=([Proc.stdout], [], [])), \
                    mock.patch.object(safety.os, "read", return_value=b'{"ok":true}\n'):
                with self.subTest(cancel_at=cancel_at), self.assertRaisesRegex(
                        safety.Abort, "timeout/cancel"):
                    channel.receive(2.0)

        # A readable descriptor is insufficient if the bounded scheduler reaches
        # the RPC deadline during the read or JSON decode.
        real_loads = json.loads
        for boundary in ("read", "parse"):
            class Clock:
                value = 1.0
                def __call__(self):
                    return self.value
            clock = Clock()
            channel = safety.Channel(Proc(), clock=clock)
            read = lambda _fd, _limit: (
                setattr(clock, "value", 2.0) or b'{"ok":true}\n'
            )
            decode = lambda data: (
                setattr(clock, "value", 2.0) or real_loads(data)
            )
            if boundary == "read":
                read_fn, decode_fn = read, real_loads
            else:
                read_fn, decode_fn = lambda *_: b'{"ok":true}\n', decode
            with mock.patch.object(safety.os, "set_blocking"), \
                    mock.patch.object(safety.select, "select", return_value=([Proc.stdout], [], [])), \
                    mock.patch.object(safety.os, "read", side_effect=read_fn), \
                    mock.patch.object(safety.json, "loads", side_effect=decode_fn):
                with self.subTest(boundary=boundary), self.assertRaisesRegex(
                        safety.Abort, "timeout"):
                    channel.receive(2.0)

    def test_pending_cancel_during_cleanup_and_final_publish_forces_abort(self):
        safety = load_safety()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            state = {"status": "completed_unreviewed", "reason": "requires review"}
            with mock.patch.object(safety.signal, "pthread_sigmask", return_value=set()), \
                    mock.patch.object(safety.signal, "sigpending",
                                      return_value={safety.signal.SIGTERM}):
                safety._publish_final(output, state, lambda: False, lambda: 5.0)
            saved = json.loads((output / "status.json").read_text())
            self.assertEqual(saved["status"], "aborted")
            self.assertNotEqual(saved["status"], "completed_unreviewed")

        with tempfile.TemporaryDirectory() as tmp:
            safety = load_safety()
            clock, spawned, stopped, sensor_calls = _Clock(), [], [], []
            class Process:
                pid, role, returncode = 902, "", 0
            class Channel:
                def __init__(self, process, **_kwargs):
                    self.role = process.role
                def receive(self, _deadline):
                    now = clock()
                    return {"kind": "READY", "role": self.role}, now
                def call(self, _payload, _deadline):
                    now = clock()
                    if self.role == "sensor":
                        raw = b"50000\n" if not sensor_calls else b"1\n"
                        sensor_calls.append(raw)
                        receipt = now + .00001
                        clock.value = receipt + .00001
                        return _sample(raw, now), receipt
                    return {"kind": "ACK", "write_start_s": now,
                            "write_end_s": now}, now
            def spawn(command, **_kwargs):
                p = Process()
                p.role = command[command.index("--worker") + 1] if "--worker" in command else "model"
                spawned.append(p)
                return p
            def terminate(process):
                stopped.append(process.role)
                return 0
            def cancellation():
                return len(stopped) >= 1
            with mock.patch.object(safety, "ticks", return_value="123"), \
                    mock.patch.object(safety.signal, "pthread_sigmask", return_value=set()), \
                    mock.patch.object(safety.signal, "sigpending", return_value=set()):
                rc = safety.run(["/mock/model"], Path(tmp) / "guard", spawn=spawn,
                                channel_factory=Channel, clock=clock,
                                finished=lambda _p: True, terminate=terminate,
                                cancelled=cancellation)
            state = json.loads((Path(tmp) / "guard/status.json").read_text())
            self.assertEqual(rc, 2)
            self.assertEqual(state["status"], "aborted")
            self.assertEqual([p.role for p in spawned], ["sensor", "logger", "model"])
            self.assertEqual(sensor_calls, [b"50000\n", b"1\n"])
            self.assertEqual([e["preflight"] for e in state["events"]
                              if e["kind"] == "PAIR"], [True])
            self.assertEqual(state["reason"], "late cancel before finalization")
            self.assertEqual(stopped, ["model", "logger", "sensor"])

    def test_zero_and_each_current_bit_abort(self):
        self.assertEqual(policy.classify_get_throttled(b"0\n")["decision"],
                         "ALLOW_NO_REPORTED_BITS")
        for bit in range(4):
            with self.subTest(bit=bit):
                row = policy.classify_get_throttled(f"{1 << bit:x}\n".encode())
                self.assertEqual(row["decision"], "ABORT_CURRENT_WARNING")
                self.assertEqual(row["current_mask"], 1 << bit)

    def test_each_historical_bit_is_reported_but_not_clean_power(self):
        for bit in range(16, 20):
            with self.subTest(bit=bit):
                row = policy.classify_get_throttled(f"{1 << bit:x}\n".encode())
                self.assertEqual(row["decision"], "ALLOW_WITH_HISTORY")
                self.assertTrue(row["historical_warning_present"])
                self.assertEqual(row["power_health"], "unknown")

    def test_current_plus_history_aborts_and_reserved_bits_unknown(self):
        row = policy.classify_get_throttled(b"50001\n")
        self.assertEqual(row["decision"], "ABORT_CURRENT_WARNING")
        self.assertEqual(row["history_mask"], 0x00050000)
        self.assertEqual(policy.classify_get_throttled(b"10\n")["decision"],
                         "UNKNOWN_UNEXPECTED_BITS")

    def test_raw_parser_is_exact_lowercase_hex_and_fails_closed(self):
        for raw in (b"0", b"0\r\n", b"0x1\n", b"F\n", b"1 \n", b"\xff\n"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                policy.classify_get_throttled(raw)
        with self.assertRaises(ValueError):
            policy.classify_get_throttled(b"0" * 64, limit_reached=True)
        self.assertEqual(policy.classify_get_throttled(b"ffffffff\n")["raw_value"],
                         0xFFFFFFFF)

    def test_frequency_documented_unsigned_positive_khz_and_unknown_paths(self):
        self.assertEqual(policy.parse_frequency_khz(b"1500000\n"), 1500000)
        for raw in (b"0\n", b"-1\n", b"1.2\n", b"1 kHz\n", b""):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                policy.parse_frequency_khz(raw)
        with self.assertRaises(ValueError):
            policy.parse_frequency_khz(b"1" * 64, limit_reached=True)

    def test_sensor_failures_are_explicit_unknown_with_raw_provenance(self):
        with mock.patch.object(policy, "CPU_FREQUENCY_PATH", "/no/such/cpufreq"):
            record = policy.read_cpu_frequency_khz()
        self.assertIsNone(record["parsed"])
        self.assertIsNotNone(record["error"])
        self.assertIn("started_utc", record)
        self.assertIn("started_monotonic", record)
        self.assertIn("ended_monotonic", record)
        self.assertFalse(record["raw_capture_available"])
        with mock.patch.object(policy, "GET_THROTTLED_PATH", "/no/such/throttle"):
            unknown = policy.read_get_throttled()
        self.assertIsNone(unknown["parsed"])
        self.assertIsNotNone(unknown["error"])

    def test_guard_accepts_history_only_but_requires_valid_fresh_frequency(self):
        safety = load_safety()
        base = self._record(b"50000\n", 1500000)
        safety.validate(base, receipt=4.0, now=4.001, preflight=True)
        self.assertEqual(base["throttle_sensor"]["parsed"]["history_mask"], 0x50000)
        missing_frequency = self._record(b"0\n", None)
        with self.assertRaisesRegex(safety.Abort, "CPU frequency UNKNOWN"):
            safety.validate(missing_frequency, 4.0, 4.001, True)
        malformed = self._record(b"0\n", 0, frequency_error=True)
        with self.assertRaisesRegex(safety.Abort, "CPU frequency UNKNOWN"):
            safety.validate(malformed, 4.0, 4.001, True)
        stale = self._record(b"0\n", 1500000)
        stale["cpu_frequency_sensor"]["started_monotonic"] = 3.0
        with self.assertRaisesRegex(safety.Abort, "CPU frequency stale"):
            safety.validate(stale, 4.0, 4.001, True)

    def test_guard_aborts_current_and_reserved_bits_and_bounds_frame(self):
        safety = load_safety()
        for raw, expected in (
            (b"1\n", "current GET_THROTTLED"),
            (b"10\n", "unexpected GET_THROTTLED"),
        ):
            record = self._record(raw, 1500000)
            encoded = (json.dumps(record, ensure_ascii=True) + "\n").encode()
            self.assertLessEqual(len(encoded), 4096)
            with self.subTest(raw=raw), self.assertRaisesRegex(safety.Abort, expected):
                safety.validate(record, 4.0, 4.001, False)

    def test_positive_history_spawns_once_and_runtime_current_cleans_model_first(self):
        for runtime_warning in (False, True):
            with self.subTest(runtime_warning=runtime_warning), tempfile.TemporaryDirectory() as tmp:
                safety = load_safety()
                clock = _Clock()
                spawned = []
                terminated = []
                samples = [b"50000\n", b"1\n" if runtime_warning else b"0\n"]
                sensor_calls = []

                class Process:
                    pid = 900
                    role = ""
                    returncode = 0

                class FakeChannel:
                    def __init__(self, process, **_kwargs):
                        self.role = process.role

                    def receive(self, _deadline):
                        now = clock()
                        return {"kind": "READY", "role": self.role, "ready_s": now}, now

                    def call(self, _payload, _deadline):
                        if self.role == "sensor":
                            raw = samples[min(len(sensor_calls), len(samples) - 1)]
                            sensor_calls.append(raw)
                            now = clock()
                            receipt = now + .00001
                            clock.value = receipt + .00001
                            return _sample(raw, now), receipt
                        start = clock()
                        return {"kind": "ACK", "write_start_s": start,
                                "write_end_s": start + .000001}, start + .000002

                def spawn(command, **_kwargs):
                    process = Process()
                    if "--worker" in command:
                        process.role = command[command.index("--worker") + 1]
                    else:
                        process.role = "model"
                    spawned.append(process)
                    return process

                def terminate(process):
                    terminated.append(process.role)
                    return 0

                with mock.patch.object(safety, "ticks", return_value="123"):
                    rc = safety.run(
                        ["/mock/model"], Path(tmp) / "guard",
                        spawn=spawn, channel_factory=FakeChannel, clock=clock,
                        sleep=lambda seconds: setattr(clock, "value", clock.value + seconds),
                        finished=lambda process: process.role == "model",
                        terminate=terminate,
                    )
                status = json.loads((Path(tmp) / "guard/status.json").read_text())
                self.assertEqual(sum(p.role == "model" for p in spawned), 1,
                                 status["reason"])
                if runtime_warning:
                    self.assertEqual(rc, 2)
                    self.assertIn("current GET_THROTTLED", status["reason"])
                    self.assertEqual(terminated, ["model", "logger", "sensor"])
                    self.assertEqual(status["last_telemetry"]["throttle_sensor"]["raw_repr"],
                                     "b'1\\n'")
                    self.assertTrue(status["history_observations"][1]["changed"])
                else:
                    self.assertEqual(rc, 0)
                    self.assertEqual(status["status"], "completed_unreviewed")
                    self.assertEqual(terminated, ["model", "logger", "sensor"])
                    self.assertTrue(status["history_observations"][1]["changed"])
                    self.assertEqual(
                        status["history_observations"][1]["interpretation"],
                        "descriptive sticky/history only; no health inference",
                    )

    def test_new_profile_packet_and_real_versioned_lifecycle_binding(self):
        profile = "current-history-cpufreq-v1"
        expected_sources = dict(packet.GUARD_PROFILES[profile])
        helper = packet._reviewed_packet_helper(profile)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guard = root / "guard-01"
            guard.mkdir()
            record = {
                "parent_pid": 11, "parent_start_ticks": "110",
                "sources": expected_sources,
            }
            (root / "launch-receipt.json").write_text(json.dumps({
                "pid": 11, "start_ticks": "110",
            }))
            (guard / "identity.json").write_text(json.dumps(record))
            (guard / "status.json").write_text(json.dumps({
                **record, "status": "completed_unreviewed",
                "cleanup_errors": [], "model_pid": 12, "model_start_ticks": "120",
                "events": [
                    {"kind": "SPAWN", "role": "sensor", "pid": 13, "start_ticks": "130"},
                    {"kind": "SPAWN", "role": "logger", "pid": 14, "start_ticks": "140"},
                ],
            }))
            proc = root / "proc"
            proc.mkdir()
            good = helper.assess_lifecycle(
                root, proc_root=proc, expected_guard_sources=expected_sources,
            )
            self.assertEqual(good["classification"], "LIFECYCLE_CLEAN_UNREVIEWED")
            drift = dict(expected_sources)
            drift["safety_v5.py"] = "0" * 64
            bad = helper.assess_lifecycle(
                root, proc_root=proc, expected_guard_sources=drift,
            )
            self.assertEqual(bad["classification"], "UNKNOWN_BLOCKED")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "images.json"
            manifest.write_text(json.dumps({"images": [
                {"filename": f"image-{i:02}.jpg", "sha256": f"{i:064x}"}
                for i in range(45)
            ]}))
            guard_archive = (
                ROOT / "results/m4/yolo11n-throttle-parser-fix-20261115-mluna-01"
                / "guard-sources"
            )
            plan = packet.build_packet(
                host="drone",
                remote_root="/home/admin/projects/m4-yolo11n-current-history-policy-unique",
                local_run_dir=root / "local-run",
                harness=ROOT / "scripts/yolo11n/controlled_ncnn_baseline.py",
                image_helper=ROOT / "results/m4/yolo11n-baseline-prep-20261115-mluna-01/snapshot/image.py",
                safety_v3=guard_archive / "watchdog_v3.py",
                watchdog_v2=ROOT / "results/m4/yolo11n-baseline-implementation-20261115-mluna-03/guard-sources/watchdog_v2.py",
                expected_images=manifest, run_id="policy-unique",
                guard_profile=profile,
                safety_v4=ROOT / "scripts/yolo11n/safety_v5.py",
                watchdog_v3=ROOT / "scripts/yolo11n/watchdog_v4.py",
                throttle_sysfs_helper=ROOT / "scripts/yolo11n/throttle_sysfs_policy_v1.py",
                reviewed_m43_profile_helper=ROOT / "scripts/yolo11n/m43_conv_kernel_packet_guard_profiles_v2.py",
            )
            self.assertTrue(plan["no_command_executed"])
            self.assertEqual(plan["run_contract"]["threads"], 4)
            self.assertEqual(plan["run_contract"]["warmup_forwards"], 3)
            self.assertEqual(plan["run_contract"]["measured_images"], 45)
            self.assertEqual(plan["run_contract"]["total_forwards"], 48)
            self.assertEqual(plan["guard_contract"]["current_warning_mask"], "0x0000000f; any set current bit aborts")
            self.assertEqual(plan["guard_contract"]["historical_warning_mask"],
                             "0x000f0000; descriptive/archive only; never a clean-power claim")
            self.assertTrue(plan["guard_contract"]["cpu_frequency"]["required"])
            self.assertFalse(any(
                "model.ncnn.bin" in item
                for item in plan["source_deploy_commands"][1]
            ))

    @staticmethod
    def _record(throttle_raw, frequency, frequency_error=False):
        throttle_parsed = policy.classify_get_throttled(throttle_raw)
        throttle = {
            "error": None, "raw_capture_available": True,
            "raw_stream_complete": True, "parsed": throttle_parsed,
            "raw_repr": repr(throttle_raw),
            "raw_bytes_hex": throttle_raw.hex(),
            "raw_base64": base64.b64encode(throttle_raw).decode(),
            "started_monotonic": 3.9982,
            "ended_monotonic": 3.9983,
        }
        frequency_raw = b"1500000\n" if frequency is not None else b""
        f = {
            "error": ({"type": "ValueError"} if frequency_error else None),
            "raw_capture_available": frequency is not None and not frequency_error,
            "raw_stream_complete": True,
            "parsed": frequency,
            "raw_bytes_hex": frequency_raw.hex(),
            "raw_base64": base64.b64encode(frequency_raw).decode(),
            "started_monotonic": 3.999,
            "ended_monotonic": 4.000,
        }
        start = 3.998
        return {
            "kind": "SAMPLE", "temperature_c": 60.0,
            "throttle_sensor": throttle, "cpu_frequency_sensor": f,
            "spans": [
                {"sensor": "temperature_c", "start": start, "end": start + .0001},
                {"sensor": "get_throttled", "start": start + .0002, "end": start + .0003},
                {"sensor": "cpu_frequency_khz", "start": start + .0004, "end": 4.000},
            ],
        }


class _Clock:
    def __init__(self):
        self.value = 10.0

    def __call__(self):
        self.value += .00001
        return self.value


def _sample(throttle_raw, now):
    throttle = policy.classify_get_throttled(throttle_raw)
    return {
        "kind": "SAMPLE", "temperature_c": 60.0,
        "throttle_sensor": {
            "error": None, "raw_capture_available": True,
            "raw_stream_complete": True, "parsed": throttle,
            "raw_repr": repr(throttle_raw),
            "raw_bytes_hex": throttle_raw.hex(),
            "raw_base64": base64.b64encode(throttle_raw).decode(),
            "started_monotonic": now + .000002,
            "ended_monotonic": now + .000003,
        },
        "cpu_frequency_sensor": {
            "error": None, "raw_capture_available": True,
            "raw_stream_complete": True, "parsed": 1500000,
            "raw_bytes_hex": b"1500000\n".hex(),
            "raw_base64": base64.b64encode(b"1500000\n").decode(),
            "started_monotonic": now + .000004,
            "ended_monotonic": now + .00001,
        },
        "spans": [
            {"sensor": "temperature_c", "start": now, "end": now + .000001},
            {"sensor": "get_throttled", "start": now + .000002, "end": now + .000003},
            {"sensor": "cpu_frequency_khz", "start": now + .000004, "end": now + .00001},
        ],
    }


if __name__ == "__main__":
    unittest.main()
