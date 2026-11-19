import base64
import hashlib
import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.yolo11n.throttle_sysfs_hex_v1 import (
    MAX_READ_BYTES,
    parse_cached_get_throttled,
    read_cached_get_throttled,
)


ROOT = Path(__file__).resolve().parents[2]
GUARD_DIR = (
    ROOT / "results/m4/yolo11n-throttle-parser-fix-20261115-mluna-01"
    / "guard-sources"
)


def load_safety_v4():
    sys.path.insert(0, str(GUARD_DIR))
    spec = importlib.util.spec_from_file_location(
        "m4_yolo11n_safety_v4_test", GUARD_DIR / "safety_v4.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class CachedHexParserTests(unittest.TestCase):
    def sensor_record(self, raw, parsed, error=None):
        return {
            "abi": "raspberrypi-get_throttled-cached-unprefixed-hex-v1",
            "original_path": "/sys/devices/platform/soc/soc:firmware/get_throttled",
            "resolved_path": "/sys/devices/platform/soc/soc:firmware/get_throttled",
            "read_calls": 1, "read_max_bytes": 64,
            "raw_capture_available": True, "raw_stream_complete": True,
            "byte_length": len(raw), "limit_reached": False,
            "raw_base64": base64.b64encode(raw).decode(),
            "raw_repr": repr(raw), "parsed_value": parsed, "error": error,
        }

    def test_zero_requires_exact_lf(self):
        self.assertEqual(parse_cached_get_throttled(b"0\n"), 0)

    def test_decimal_looking_bytes_are_hex_not_decimal(self):
        self.assertEqual(parse_cached_get_throttled(b"50000\n"), 0x50000)
        self.assertNotEqual(parse_cached_get_throttled(b"50000\n"), 50000)

    def test_hex_letters_and_case(self):
        self.assertEqual(parse_cached_get_throttled(b"c350\n"), 0xC350)

    def test_rejects_uppercase_prefix_sign_empty_invalid_whitespace_and_no_lf(self):
        for raw in (
            b"C350\n", b"0x1\n", b"-1\n", b"", b"\n", b"1  \n",
            b"1\r\n", b"1\n\n", b"g\n", b"1", b"\xff\n",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_cached_get_throttled(raw)

    def test_rejects_more_than_u32(self):
        with self.assertRaises(ValueError):
            parse_cached_get_throttled(b"100000000\n")
        self.assertEqual(parse_cached_get_throttled(b"ffffffff\n"), 0xFFFFFFFF)

    def test_truncated_or_limit_filled_input_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "limit"):
            parse_cached_get_throttled(b"1" * MAX_READ_BYTES, limit_reached=True)
        with self.assertRaisesRegex(ValueError, "limit"):
            parse_cached_get_throttled(b"1" * MAX_READ_BYTES)

    def test_old_parser_mismatch_is_demonstrated_without_device_read(self):
        raw = b"c350\n"
        with self.assertRaises(ValueError):
            int(raw.decode("ascii").strip(), 0)
        raw_decimal_looking = b"50000\n"
        self.assertEqual(int(raw_decimal_looking.decode().strip(), 0), 50000)
        self.assertEqual(parse_cached_get_throttled(raw_decimal_looking), 0x50000)
        self.assertNotEqual(parse_cached_get_throttled(b"0\n"), 50000)

    def test_single_read_preserves_exact_bytes_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sysfs-fixture"
            raw = b"c350\n"
            path.write_bytes(raw)
            with mock.patch(
                "scripts.yolo11n.throttle_sysfs_hex_v1.GET_THROTTLED_PATH",
                str(path),
            ):
                result = read_cached_get_throttled()
        self.assertEqual(result["read_calls"], 1)
        self.assertEqual(result["byte_length"], len(raw))
        self.assertEqual(base64.b64decode(result["raw_base64"]), raw)
        self.assertEqual(result["raw_repr"], repr(raw))
        self.assertEqual(result["parsed_value"], 0xC350)
        self.assertEqual(result["error"], None)
        self.assertIsNotNone(result["resolved_path"])

    def test_sensor_error_is_unknown_with_no_decoded_value(self):
        with mock.patch(
            "scripts.yolo11n.throttle_sysfs_hex_v1.GET_THROTTLED_PATH",
            "/missing/cached-throttle-fixture",
        ):
            result = read_cached_get_throttled()
        self.assertIsNone(result["parsed_value"])
        self.assertIsNone(result["raw_base64"])
        self.assertIn(result["error"]["type"], ("FileNotFoundError", "OSError"))
        self.assertEqual(result["read_calls"], 0)

    def test_os_read_and_close_failures_are_unknown_and_preserve_any_bytes(self):
        for failure in ("read", "close"):
            with self.subTest(failure=failure), mock.patch(
                "scripts.yolo11n.throttle_sysfs_hex_v1.Path.resolve",
                return_value=Path("/fixture"),
            ), mock.patch(
                "scripts.yolo11n.throttle_sysfs_hex_v1.os.open", return_value=123,
            ), mock.patch(
                "scripts.yolo11n.throttle_sysfs_hex_v1.os.read",
                side_effect=OSError("read failed") if failure == "read" else None,
                return_value=None if failure == "read" else b"0\n",
            ), mock.patch(
                "scripts.yolo11n.throttle_sysfs_hex_v1.os.close",
                side_effect=OSError("close failed") if failure == "close" else None,
            ), mock.patch(
                "scripts.yolo11n.throttle_sysfs_hex_v1.GET_THROTTLED_PATH", "/fixture",
            ):
                result = read_cached_get_throttled()
            self.assertIsNone(result["parsed_value"])
            self.assertIsNotNone(result["error"])
            if failure == "read":
                self.assertFalse(result["raw_capture_available"])
            else:
                self.assertTrue(result["raw_capture_available"])
                self.assertEqual(base64.b64decode(result["raw_base64"]), b"0\n")

    def test_exactly_one_os_read_even_when_full_buffer_is_returned(self):
        fake_fd = 123
        with mock.patch(
            "scripts.yolo11n.throttle_sysfs_hex_v1.Path.resolve",
            return_value=Path("/fixture"),
        ), mock.patch(
            "scripts.yolo11n.throttle_sysfs_hex_v1.os.open",
            return_value=fake_fd,
        ), mock.patch(
            "scripts.yolo11n.throttle_sysfs_hex_v1.os.read",
            return_value=b"f" * MAX_READ_BYTES,
        ) as read_once, mock.patch(
            "scripts.yolo11n.throttle_sysfs_hex_v1.os.close",
        ):
            with mock.patch(
                "scripts.yolo11n.throttle_sysfs_hex_v1.GET_THROTTLED_PATH",
                "/fixture",
            ):
                result = read_cached_get_throttled()
        read_once.assert_called_once_with(fake_fd, MAX_READ_BYTES)
        self.assertTrue(result["limit_reached"])
        self.assertIsNone(result["parsed_value"])
        self.assertIn("limit", result["error"]["message"])

    def test_adversarial_sensor_record_stays_inside_4096_byte_worker_frame(self):
        raw = b"\xff" * MAX_READ_BYTES
        error = {"type": "ValueError", "message": "x" * 256,
                 "message_truncated": True}
        record = {
            "kind": "SAMPLE", "temperature_c": 60.0, "throttled_raw": None,
            "throttled_sensor": self.sensor_record(raw, None, error),
            "power_status": "unknown",
            "spans": [
                {"sensor": "temperature_c", "start": 1.0, "end": 1.001},
                {"sensor": "throttled_raw", "start": 1.002, "end": 1.003},
            ],
        }
        record["throttled_sensor"]["raw_stream_complete"] = False
        record["throttled_sensor"]["limit_reached"] = True
        encoded = (json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n").encode()
        self.assertLessEqual(len(encoded), 4096)
        self.assertFalse(record["throttled_sensor"]["raw_stream_complete"])

    def test_guard_abort_status_retains_triggering_raw_sample(self):
        safety = load_safety_v4()
        sample = {
            "kind": "SAMPLE",
            "temperature_c": 60.0,
            "throttled_raw": None,
            "throttled_sensor": self.sensor_record(
                b"0x1\n", None, {"type": "ValueError", "message": "invalid ABI bytes"},
            ),
            "spans": [
                {"sensor": "temperature_c", "start": 1.0, "end": 1.001},
                {"sensor": "throttled_raw", "start": 1.002, "end": 1.003},
            ],
        }
        state = {}
        with self.assertRaises(safety.Abort):
            safety.preserve_and_validate(
                state, sample, receipt=1.004, current=1.005, preflight=False,
            )
        self.assertEqual(state["last_telemetry"], sample)
        self.assertEqual(
            state["last_telemetry"]["throttled_sensor"]["raw_base64"],
            base64.b64encode(b"0x1\n").decode(),
        )

    def test_preflight_malformed_sensor_aborts_before_model_spawn_and_cleans_workers(self):
        result = self._run_fake_guard(
            malformed=True, logger_failure=False,
        )
        self.assertEqual(result["reason"], "get_throttled sensor UNKNOWN/invalid ABI")

    def test_any_nonzero_cached_value_aborts_before_model_spawn(self):
        result = self._run_fake_guard(
            malformed=False, logger_failure=False, nonzero=True,
        )
        self.assertEqual(result["reason"], "throttle warning")

    def test_logger_failure_keeps_triggering_raw_sample_and_cleans_workers(self):
        result = self._run_fake_guard(
            malformed=False, logger_failure=True,
        )
        self.assertEqual(result["reason"], "synthetic logger failure")

    def test_valid_zero_preflight_logs_and_spawns_model_then_cleans_normally(self):
        result = self._run_fake_guard(
            malformed=False, logger_failure=False, run_model=True,
        )
        self.assertEqual(result["rc"], 0)
        self.assertEqual(result["logger_calls"], 2)
        self.assertEqual(result["model_spawn_count"], 1)
        self.assertEqual(result["terminated"], ["model", "logger", "sensor"])

    def test_runtime_zero_to_nonzero_aborts_once_and_cleans_model_first(self):
        result = self._run_fake_guard(
            malformed=False, logger_failure=False, run_model=True,
            runtime_nonzero=True,
        )
        self.assertEqual(result["rc"], 2)
        self.assertEqual(result["reason"], "throttle warning")
        self.assertEqual(result["model_spawn_count"], 1)
        self.assertEqual(result["sensor_calls"], 2)
        self.assertEqual(result["logger_calls"], 1)
        self.assertEqual(result["terminated"], ["model", "logger", "sensor"])
        self.assertEqual(result["trigger_raw"], base64.b64encode(b"1\n").decode())

    def test_runtime_and_cleanup_guardrails_remain_unchanged(self):
        safety = load_safety_v4()
        self.assertEqual(safety.RPC_LIMIT, 0.05)
        self.assertEqual(safety.STALE, 0.1)
        self.assertEqual(safety.STARTUP_CEILING, 2.0)
        source = (GUARD_DIR / "safety_v4.py").read_text()
        self.assertIn('overall=20. if mode=="no-model" else 120.', source)
        self.assertIn("for proc in reversed(children):", source)
        original_safety = (
            ROOT / "results/m4/yolo11n-baseline-implementation-20261115-mluna-03"
            / "guard-sources/safety_v3.py"
        )
        original_watchdog = original_safety.with_name("watchdog_v2.py")
        self.assertEqual(
            hashlib.sha256(original_safety.read_bytes()).hexdigest(),
            "ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900",
        )
        self.assertEqual(
            hashlib.sha256(original_watchdog.read_bytes()).hexdigest(),
            "24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf",
        )
        old_spec = importlib.util.spec_from_file_location(
            "m4_old_watchdog_v2_test", original_watchdog,
        )
        old_watchdog = importlib.util.module_from_spec(old_spec)
        assert old_spec.loader is not None
        old_spec.loader.exec_module(old_watchdog)
        new_watchdog = sys.modules["watchdog_v3"]
        for name in ("stop_owned", "done"):
            self.assertEqual(
                inspect.getsource(getattr(old_watchdog, name)),
                inspect.getsource(getattr(new_watchdog, name)),
            )

    def _run_fake_guard(self, *, malformed, logger_failure, nonzero=False,
                        run_model=False, runtime_nonzero=False):
        safety = load_safety_v4()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "guard-output"
            spawned_model_commands = []
            logger_calls = []
            sensor_calls = []
            terminated = []
            worker_roles = {}

            class Clock:
                value = 10.0
                def __call__(self):
                    self.value += 0.001
                    return self.value

            clock = Clock()

            class Process:
                next_pid = 2000
                def __init__(self, role):
                    Process.next_pid += 1
                    self.pid = Process.next_pid
                    self.role = role

            def spawn(command, **_kwargs):
                if "--worker" in command:
                    role = command[command.index("--worker") + 1]
                    process = Process(role)
                    worker_roles[process.pid] = role
                    return process
                spawned_model_commands.append(command)
                return Process("model")

            sample_time = 10.2
            if malformed:
                raw_bytes = b"0x1\n"
                sensor_data = self.sensor_record(
                    raw_bytes, None, {"type": "ValueError", "message": "bad ABI"},
                )
            elif nonzero:
                raw_bytes = b"00000001\n"
                sensor_data = self.sensor_record(raw_bytes, 1)
            else:
                sensor_data = self.sensor_record(b"0\n", 0)

            class Channel:
                def __init__(self, role):
                    self.role = role
                def receive(self, _deadline):
                    ready_at = clock()
                    return {
                        "kind": "READY", "role": self.role,
                        "ready_s": ready_at,
                    }, ready_at
                def call(self, _record, _deadline):
                    if self.role == "sensor":
                        sensor_calls.append(1)
                        current_sensor = sensor_data
                        if runtime_nonzero and len(sensor_calls) == 2:
                            current_sensor = self_fixture.sensor_record(b"1\n", 1)
                        start = clock()
                        sample = {
                            "kind": "SAMPLE", "temperature_c": 60.0,
                            "throttled_raw": current_sensor["parsed_value"],
                            "throttled_sensor": dict(current_sensor),
                            "power_status": "unknown",
                            "spans": [
                                {"sensor": "temperature_c",
                                 "start": start, "end": start + .0001},
                                {"sensor": "throttled_raw",
                                 "start": start + .0002, "end": start + .0003},
                            ],
                        }
                        return sample, clock()
                    logger_calls.append(1)
                    if logger_failure:
                        raise OSError("synthetic logger failure")
                    return {"kind": "ACK", "write_start_s": clock(),
                            "write_end_s": clock()}, clock()

            self_fixture = self

            def channel_factory(process, **_kwargs):
                return Channel(process.role)

            def terminate(process):
                terminated.append(process.role)
                return 0

            with mock.patch.object(safety, "ticks", return_value="123"):
                rc = safety.run(
                    "model" if run_model else "model",
                    ["synthetic-model-command"], output,
                    clock=clock, sleep=lambda _seconds: None,
                    spawn=spawn, channel_factory=channel_factory,
                    terminate=terminate,
                    finished=lambda proc: run_model and proc.role == "model",
                )
            if not run_model or runtime_nonzero or malformed or nonzero or logger_failure:
                self.assertEqual(rc, 2)
            if not run_model:
                self.assertEqual(spawned_model_commands, [])
            if run_model and rc == 0:
                self.assertEqual(len(spawned_model_commands), 1)
            elif run_model:
                self.assertEqual(len(spawned_model_commands), 1)
            expected_terminated = (
                ["model", "logger", "sensor"] if run_model else ["logger", "sensor"]
            )
            self.assertEqual(terminated, expected_terminated)
            status = __import__("json").loads((output / "status.json").read_text())
            identity = __import__("json").loads((output / "identity.json").read_text())
            if rc == 2:
                self.assertEqual(status["status"], "aborted")
            self.assertIn("last_telemetry", status)
            self.assertIn("throttle_sysfs_hex_v1.py", identity["sources"])
            trigger = status["last_telemetry"]["throttled_sensor"]["raw_base64"]
            if not runtime_nonzero:
                self.assertEqual(trigger, sensor_data["raw_base64"])
            return {
                "reason": status["reason"], "rc": rc,
                "logger_calls": len(logger_calls),
                "model_spawn_count": len(spawned_model_commands),
                "sensor_calls": len(sensor_calls),
                "terminated": terminated, "trigger_raw": trigger,
            }


if __name__ == "__main__":
    unittest.main()
