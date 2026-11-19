"""No-network deployment packet tests with synthetic image manifests."""
import json
import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.yolo11n.controlled_baseline_packet import (
    EXPECTED_IMAGE_HELPER_SHA256,
    GUARD_HASHES,
    assess_yolo_lifecycle,
    build_lifecycle_command,
    build_packet,
    launch_detached_observer,
    observe_guard,
    run_one_shot_launch,
    run_unconditional_retrieval,
    validate_archived_remote_lifecycle,
    verify_remote_preflight,
)
from scripts.yolo11n import controlled_baseline_packet as packet_module


REPO = Path(__file__).resolve().parents[2]


def image_manifest(path):
    rows = [
        {"filename": f"image-{index:02d}.jpg", "sha256": f"{index:064x}"}
        for index in range(45)
    ]
    path.write_text(json.dumps({"images": rows}))
    return path


class PacketBuilderTests(unittest.TestCase):
    def _build(self, root, *, host="drone",
               remote_root="/home/admin/projects/yolo11n-baseline-run-mock"):
        manifest = image_manifest(root / "images.json")
        return build_packet(
            host=host, remote_root=remote_root,
            local_run_dir=root / "local-run",
            harness=REPO / "scripts/yolo11n/controlled_ncnn_baseline.py",
            image_helper=REPO / "results/m4/yolo11n-baseline-prep-20261115-mluna-01/snapshot/image.py",
            safety_v3=Path("/tmp/opencode/m42-safety-v3-20261115-c68e/safety_v3.py"),
            watchdog_v2=Path("/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py"),
            expected_images=manifest,
            run_id="mock-01",
        )

    def test_exact_plan_is_explicit_no_network_and_model_is_not_deployed(self):
        with tempfile.TemporaryDirectory() as tmp:
            packet = self._build(Path(tmp))
            self.assertEqual(packet["status"], "plan_only_not_executed")
            self.assertTrue(packet["no_command_executed"])
            self.assertEqual(packet["host"], "drone")
            self.assertIn("/home/admin/projects/yolo11n-baseline-run-mock",
                          packet["remote_root"])
            self.assertEqual(packet["model_fixed_hashes"]["model.ncnn.bin"],
                             "473134686ff9f37d94486736e61e0dd56bf0e5a9851e205c923b201ac80146ee")
            source_commands = packet["source_deploy_commands"]
            scp_names = [arg for arg in source_commands[1] if isinstance(arg, str)]
            self.assertTrue(any(arg.endswith("controlled_ncnn_baseline.py") for arg in scp_names))
            self.assertTrue(any(arg.endswith("m43_conv_kernel_packet.py") for arg in scp_names))
            self.assertTrue(any(arg.endswith("image.py") for arg in scp_names))
            self.assertFalse(any(arg.endswith("model.ncnn.bin") for arg in scp_names))
            self.assertIn("sha256sum --check", source_commands[3][-1])
            self.assertIn("preflight-remote", packet["prelaunch_hash_and_image_check"][-1])
            launch = packet["launch_command"][-1]
            self.assertIn("launch-remote", launch)
            self.assertIn("safety_v3.py", launch)
            self.assertIn("observer", packet["observer_contract"]["observer_receipt"])
            self.assertNotIn("--mode model", launch)
            self.assertNotIn("--warmup", launch)
            self.assertIn("--expected-images", launch)
            self.assertNotIn("--threads", launch)
            self.assertEqual(packet["guard_contract"]["safety_v3_sha256"],
                             GUARD_HASHES["safety_v3.py"])
            self.assertEqual(packet["run_contract"]["total_forwards"], 48)
            self.assertEqual(packet["run_contract"]["raw_output_limit_bytes"], 256 * 1024**2)
            self.assertTrue(packet["retrieval_contract"]["order"][1].startswith("unconditional"))
            self.assertEqual(packet["retrieval_commands"]["unconditional_scp"][0], "scp")
            self.assertNotIn("precondition", packet["retrieval_commands"])
            self.assertTrue(packet["no_command_executed"])
            self.assertEqual(packet["expected_image_helper_sha256"],
                             EXPECTED_IMAGE_HELPER_SHA256)
            self.assertEqual(packet["observer_contract"]["timeout_behavior"],
                             "record uncertainty; no kill and no retry")

    def test_unsafe_host_root_and_invalid_run_id_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = image_manifest(root / "images.json")
            base = dict(
                remote_root="/home/admin/projects/safe-run",
                local_run_dir=root / "out",
                harness=REPO / "scripts/yolo11n/controlled_ncnn_baseline.py",
                image_helper=REPO / "results/m4/yolo11n-baseline-prep-20261115-mluna-01/snapshot/image.py",
                safety_v3=Path("/tmp/opencode/m42-safety-v3-20261115-c68e/safety_v3.py"),
                watchdog_v2=Path("/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py"),
                expected_images=manifest, run_id="safe",
            )
            for overrides in (
                {"host": "drone;touch /tmp/x"},
                {"remote_root": "/home/admin/projects/../unsafe"},
                {"run_id": "../bad"},
            ):
                args = {**base, **overrides}
                args.setdefault("host", "drone")
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    build_packet(**args)

    def test_guard_hash_and_manifest_count_are_verified_before_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = image_manifest(root / "images.json")
            bad_guard = root / "safety_v3.py"
            bad_guard.write_text("# changed guard")
            with self.assertRaisesRegex(ValueError, "Frozen safety source hash"):
                build_packet(
                    host="drone", remote_root="/home/admin/projects/safe-run",
                    local_run_dir=root / "out",
                    harness=REPO / "scripts/yolo11n/controlled_ncnn_baseline.py",
                    image_helper=REPO / "results/m4/yolo11n-baseline-prep-20261115-mluna-01/snapshot/image.py",
                    safety_v3=bad_guard,
                    watchdog_v2=Path("/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py"),
                    expected_images=manifest, run_id="safe",
                )

    def test_versioned_parser_profile_is_frozen_and_all_sources_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = image_manifest(root / "images.json")
            source = REPO / "results/m4/yolo11n-throttle-parser-fix-20261115-mluna-01/guard-sources"
            args = dict(
                host="drone", remote_root="/home/admin/projects/parser-review-plan",
                local_run_dir=root / "local",
                harness=REPO / "scripts/yolo11n/controlled_ncnn_baseline.py",
                image_helper=REPO / "results/m4/yolo11n-baseline-prep-20261115-mluna-01/snapshot/image.py",
                safety_v3=source / "safety_v4.py",
                watchdog_v2=source / "watchdog_v3.py",
                safety_v4=source / "safety_v4.py",
                watchdog_v3=source / "watchdog_v3.py",
                throttle_sysfs_helper=source / "throttle_sysfs_hex_v1.py",
                guard_profile="throttle-parser-v1",
                expected_images=manifest, run_id="parser-review",
            )
            plan = build_packet(**args)
            self.assertTrue(plan["no_command_executed"])
            contract = plan["guard_contract"]
            self.assertEqual(contract["profile"], "throttle-parser-v1")
            self.assertEqual(
                contract["frozen_source_manifest"],
                packet_module.GUARD_PROFILES["throttle-parser-v1"],
            )
            self.assertEqual(
                set(contract["source_hashes"]),
                {"safety_v4.py", "watchdog_v3.py", "throttle_sysfs_hex_v1.py"},
            )
            self.assertNotIn("model.ncnn.bin", plan["sources"])
            self.assertIn("safety_v4.py", plan["launch_command"][-1])
            self.assertIn("--guard-profile throttle-parser-v1",
                          plan["lifecycle_assessment_command"][-1])
            self.assertIn("--guard-profile", plan["retrieval_executor_command"])
            self.assertIn("throttle-parser-v1", plan["retrieval_executor_command"])
            self.assertEqual(
                contract["lifecycle_helper"]["sha256"],
                packet_module.GUARD_PROFILE_HELPERS["throttle-parser-v1"]["sha256"],
            )
            helper_name = packet_module.GUARD_PROFILE_HELPERS[
                "throttle-parser-v1"
            ]["filename"]
            self.assertIn(helper_name, plan["sources"])
            self.assertTrue(any(arg.endswith(helper_name)
                                for arg in plan["source_deploy_commands"][1]))

            with self.assertRaisesRegex(ValueError, "requires all three"):
                build_packet(**{**args, "throttle_sysfs_helper": None})

            wrong = root / "wrong.py"
            wrong.write_text("not the frozen source")
            with self.assertRaisesRegex(ValueError, "Frozen safety source hash mismatch"):
                build_packet(**{**args, "safety_v4": wrong})
            with self.assertRaisesRegex(ValueError, "Frozen lifecycle helper hash mismatch"):
                build_packet(**{**args, "reviewed_m43_profile_helper": wrong})

    def test_generated_assess_remote_command_uses_trusted_new_profile_end_to_end(self):
        profile = "throttle-parser-v1"
        sources = dict(packet_module.GUARD_PROFILES[profile])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_lifecycle_fixture(root, sources)
            command = build_lifecycle_command(
                "drone", "/home/admin/projects/parser-review",
                "/remote/python", "/remote/code/packet.py", profile,
            )
            self.assertIn("--guard-profile throttle-parser-v1", command[-1])
            context = {
                "source": "remote:/proc", "host_identity": "fake-remote",
                "pid_namespace": "pid:[4026534001]",
                "remote_host_expected": True,
                "observed_at_utc": "2026-11-15T20:00:00Z",
            }
            fake_proc = root / "proc"
            fake_proc.mkdir()
            with mock.patch.object(
                packet_module, "remote_proc_observation_context", return_value=context,
            ), mock.patch.object(
                packet_module, "remote_proc_root", return_value=fake_proc,
            ), mock.patch("builtins.print") as printed:
                rc = packet_module._run_remote_action([
                    "assess-remote", "--root", str(root),
                    "--guard-profile", profile,
                ])
            self.assertEqual(rc, 0)
            assessed = json.loads(printed.call_args.args[0])
            self.assertEqual(assessed["classification"], "LIFECYCLE_CLEAN_UNREVIEWED")
            self.assertEqual(assessed["uncertainties"], [])
            self.assertFalse(assessed["scientific_pass"])

            for changed_name in ("safety_v4.py", "throttle_sysfs_hex_v1.py"):
                changed = dict(sources)
                changed[changed_name] = "0" * 64
                self._write_lifecycle_fixture(root, changed, replace=True)
                with mock.patch.object(
                    packet_module, "remote_proc_observation_context", return_value=context,
                ), mock.patch.object(
                    packet_module, "remote_proc_root", return_value=fake_proc,
                ), mock.patch("builtins.print") as printed:
                    rc = packet_module._run_remote_action([
                        "assess-remote", "--root", str(root),
                        "--guard-profile", profile,
                    ])
                self.assertEqual(rc, 2)
                assessed = json.loads(printed.call_args.args[0])
                self.assertEqual(assessed["classification"], "UNKNOWN_BLOCKED")
                self.assertTrue(any("source hashes differ" in item
                                    for item in assessed["uncertainties"]))

            self._write_lifecycle_fixture(root, sources, replace=True)
            bad_receipt = json.loads((root / "launch-receipt.json").read_text())
            bad_receipt["start_ticks"] = "wrong"
            (root / "launch-receipt.json").write_text(json.dumps(bad_receipt))
            with mock.patch.object(
                packet_module, "remote_proc_observation_context", return_value=context,
            ), mock.patch.object(
                packet_module, "remote_proc_root", return_value=fake_proc,
            ), mock.patch("builtins.print") as printed:
                rc = packet_module._run_remote_action([
                    "assess-remote", "--root", str(root),
                    "--guard-profile", profile,
                ])
            self.assertEqual(rc, 2)
            assessed = json.loads(printed.call_args.args[0])
            self.assertEqual(assessed["classification"], "UNKNOWN_BLOCKED")
            self.assertTrue(any("PID/start_ticks" in item
                                for item in assessed["uncertainties"]))

            with self.assertRaises(SystemExit):
                packet_module._remote_parser().parse_args([
                    "assess-remote", "--root", str(root),
                    "--guard-profile", "untrusted-manifest",
                ])
            blocked = packet_module.assess_yolo_lifecycle(
                root, proc_root=Path(tmp), proc_observation=context,
                guard_profile="untrusted-manifest",
            )
            self.assertEqual(blocked["classification"], "UNKNOWN_BLOCKED")
            self.assertTrue(any("frozen allowlist" in item
                                for item in blocked["uncertainties"]))
            helper_profile = dict(packet_module.GUARD_PROFILE_HELPERS[profile])
            helper_profile["sha256"] = "0" * 64
            with mock.patch.dict(
                packet_module.GUARD_PROFILE_HELPERS,
                {profile: helper_profile},
            ), mock.patch.object(
                packet_module, "remote_proc_observation_context", return_value=context,
            ), mock.patch.object(
                packet_module, "remote_proc_root", return_value=fake_proc,
            ), mock.patch("builtins.print") as printed:
                rc = packet_module._run_remote_action([
                    "assess-remote", "--root", str(root),
                    "--guard-profile", profile,
                ])
            self.assertEqual(rc, 2)
            assessed = json.loads(printed.call_args.args[0])
            self.assertEqual(assessed["classification"], "UNKNOWN_BLOCKED")
            self.assertTrue(any("trusted lifecycle helper" in item
                                for item in assessed["uncertainties"]))

    @staticmethod
    def _write_lifecycle_fixture(root, sources, *, replace=False):
        guard = root / "guard-01"
        guard.mkdir(exist_ok=True)
        payloads = {
            "observer-receipt.json": {"pid": 42, "start_ticks": "420"},
            "observer-identity.json": {"pid": 42, "start_ticks": "420"},
            "observer-result.json": {
                "observer_pid": 42, "observer_start_ticks": "420",
                "guard_pid": 41, "guard_start_ticks": "410",
            },
            "launch-receipt.json": {
                "pid": 41, "start_ticks": "410",
                "parent_observer_pid": 42, "parent_observer_start_ticks": "420",
            },
            "guard-01/identity.json": {
                "parent_pid": 41, "parent_start_ticks": "410",
                "sources": dict(sources),
            },
            "guard-01/status.json": {
                "status": "completed_unreviewed",
                "parent_pid": 41, "parent_start_ticks": "410",
                "sources": dict(sources), "cleanup_errors": [],
                "model_pid": 50, "model_start_ticks": "500",
                "events": [
                    {"kind": "SPAWN", "role": "sensor", "pid": 51, "start_ticks": "510"},
                    {"kind": "SPAWN", "role": "logger", "pid": 52, "start_ticks": "520"},
                ],
            },
        }
        for relative, payload in payloads.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and not replace:
                path.unlink()
            path.write_text(json.dumps(payload))
        for name in ("launch-command.exitcode", "guard.exitcode", "observer.exitcode"):
            (root / name).write_text("0\n")

    def test_packet_builder_rejects_changed_snapshot_helper_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = image_manifest(root / "images.json")
            helper = root / "image.py"
            helper.write_text("# drifted helper\n")
            with self.assertRaisesRegex(ValueError, "exact reviewed snapshot hash"):
                build_packet(
                    host="drone", remote_root="/home/admin/projects/safe-run",
                    local_run_dir=root / "out",
                    harness=REPO / "scripts/yolo11n/controlled_ncnn_baseline.py",
                    image_helper=helper,
                    safety_v3=Path("/tmp/opencode/m42-safety-v3-20261115-c68e/safety_v3.py"),
                    watchdog_v2=Path("/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py"),
                    expected_images=manifest, run_id="safe",
                )
            manifest.write_text(json.dumps({"images": []}))
            with self.assertRaisesRegex(ValueError, "exactly 45"):
                build_packet(
                    host="drone", remote_root="/home/admin/projects/safe-run",
                    local_run_dir=root / "out",
                    harness=REPO / "scripts/yolo11n/controlled_ncnn_baseline.py",
                    image_helper=REPO / "results/m4/yolo11n-baseline-prep-20261115-mluna-01/snapshot/image.py",
                    safety_v3=Path("/tmp/opencode/m42-safety-v3-20261115-c68e/safety_v3.py"),
                    watchdog_v2=Path("/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py"),
                    expected_images=manifest, run_id="safe",
                )

    def test_source_preflight_helper_drift_and_current_image_drift_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            rows = []
            for i in range(45):
                path = images / f"img-{i:02d}.jpg"
                path.write_bytes(f"image-{i}".encode())
                rows.append({
                    "filename": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                })
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"images": rows}))
            source_root = root / "code"
            source_root.mkdir()
            (source_root / "image.py").write_bytes(
                (REPO / "results/m4/yolo11n-baseline-prep-20261115-mluna-01/snapshot/image.py").read_bytes()
            )
            (source_root / "harness.py").write_text("original")
            hashes = {
                "image.py": EXPECTED_IMAGE_HELPER_SHA256,
                "harness.py": hashlib.sha256(b"changed").hexdigest(),
            }
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                verify_remote_preflight(
                    repo_root=root, model_dir=root / "no-model-load",
                    images_dir=images, manifest_path=manifest,
                    source_root=source_root,
                    expected_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    expected_source_hashes=hashes,
                )
            hashes["harness.py"] = hashlib.sha256(b"original").hexdigest()
            (images / "img-00.jpg").write_bytes(b"drifted")
            with self.assertRaisesRegex(ValueError, "Input image hash mismatch"):
                verify_remote_preflight(
                    repo_root=root, model_dir=root / "no-model-load",
                    images_dir=images, manifest_path=manifest,
                    source_root=source_root,
                    expected_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    expected_source_hashes=hashes,
                )

    def test_detached_observer_records_receipt_and_never_waits_in_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            root.mkdir()
            proc_root = Path(tmp) / "proc"
            stat = proc_root / "234" / "stat"
            stat.parent.mkdir(parents=True)
            fields = ["S"] + ["0"] * 19
            fields[19] = "987"
            stat.write_text("234 (observer) " + " ".join(fields))
            calls = []

            class FakePopen:
                pid = 234

            def fake_popen(command, **kwargs):
                calls.append((command, kwargs))
                return FakePopen()

            receipt = launch_detached_observer(
                root, "/venv/python", "/code/packet.py", ["guard", "args"],
                popen=fake_popen, proc_root=proc_root,
            )
            self.assertEqual(receipt["pid"], 234)
            self.assertEqual(receipt["start_ticks"], "987")
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0][1]["start_new_session"])
            self.assertEqual((root / "launch-command.exitcode").read_text(), "0\n")
            self.assertTrue((root / "observer-receipt.json").is_file())
            with self.assertRaises(FileExistsError):
                launch_detached_observer(
                    root, "/venv/python", "/code/packet.py", ["guard", "args"],
                    popen=fake_popen, proc_root=proc_root,
                )
            self.assertEqual(len(calls), 1)

    def test_disconnect_is_one_launch_attempt_and_logs_unknown_remote_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            def disconnect(command, **kwargs):
                calls.append(command)
                raise ConnectionError("SSH disconnected after send")
            evidence = Path(tmp) / "launch"
            rc = run_one_shot_launch(["ssh", "drone", "launch-remote"], evidence,
                                     runner=disconnect)
            self.assertEqual(rc, 255)
            self.assertEqual(len(calls), 1)
            record = json.loads((evidence / "launch-command.json").read_text())
            self.assertEqual(record["attempt_count"], 1)
            self.assertFalse(record["retry"])
            self.assertIn("unknown", record["remote_outcome_after_disconnect"])
            self.assertEqual((evidence / "launch.exitcode").read_text(), "255\n")

    def test_observer_receipt_mismatch_aborts_before_guard_spawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root = Path(tmp) / "proc"
            stat = proc_root / str(os.getpid()) / "stat"
            stat.parent.mkdir(parents=True)
            fields = ["S"] + ["0"] * 19
            fields[19] = "1234"
            stat.write_text(f"{os.getpid()} (observer) " + " ".join(fields))
            (root / "observer-receipt.json").write_text(json.dumps({
                "pid": os.getpid(), "start_ticks": "wrong",
            }))
            calls = []
            def should_not_spawn(*_args, **_kwargs):
                calls.append(True)
                raise AssertionError("guard must not spawn on receipt mismatch")
            rc = observe_guard(
                root, "/venv/python", ["guard"], popen=should_not_spawn,
                proc_root=proc_root, sleep=lambda _: None,
            )
            self.assertEqual(rc, 2)
            self.assertEqual(calls, [])
            self.assertEqual(json.loads((root / "observer-result.json").read_text())["status"],
                             "uncertain_receipt_mismatch")

    def test_guard_observer_timeout_records_uncertainty_without_kill_or_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root = Path(tmp) / "proc"
            own_stat = proc_root / str(os.getpid()) / "stat"
            own_stat.parent.mkdir(parents=True)
            fields = ["S"] + ["0"] * 19
            fields[19] = "1234"
            own_stat.write_text(f"{os.getpid()} (observer) " + " ".join(fields))
            (root / "observer-receipt.json").write_text(json.dumps({
                "pid": os.getpid(), "start_ticks": "1234",
            }))
            guard_stat = proc_root / "234" / "stat"
            guard_stat.parent.mkdir(parents=True)
            fields[19] = "5678"
            guard_stat.write_text("234 (guard) " + " ".join(fields))
            calls = []

            class TimeoutProcess:
                pid = 234
                def wait(self, *, timeout):
                    self.timeout = timeout
                    raise subprocess.TimeoutExpired(["guard"], timeout)

            def fake_popen(command, **kwargs):
                calls.append((command, kwargs))
                return TimeoutProcess()

            rc = observe_guard(
                root, "/venv/python", ["safety-v3", "--mode", "model"],
                popen=fake_popen, proc_root=proc_root, timeout_seconds=125,
            )
            self.assertEqual(rc, 124)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1]["start_new_session"], True)
            self.assertEqual((root / "observer.exitcode").read_text(), "124\n")
            self.assertFalse((root / "guard.exitcode").exists())
            result = json.loads((root / "observer-result.json").read_text())
            self.assertEqual(result["status"], "guard_wait_timeout_uncertain")
            self.assertIn("no kill", result["policy"])

    def test_postrun_identity_mismatch_and_reused_observer_pid_are_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guard = root / "guard-01"
            guard.mkdir()
            base_receipt = {"pid": 41, "start_ticks": "410"}
            (root / "launch-receipt.json").write_text(json.dumps(base_receipt))
            sources = dict(GUARD_HASHES)
            (guard / "identity.json").write_text(json.dumps({
                "parent_pid": 41, "parent_start_ticks": "410", "sources": sources,
            }))
            (guard / "status.json").write_text(json.dumps({
                "status": "completed_unreviewed",
                "parent_pid": 41, "parent_start_ticks": "410",
                "sources": sources, "cleanup_errors": [],
                "model_pid": 50, "model_start_ticks": "500",
                "events": [
                    {"kind": "SPAWN", "role": "sensor", "pid": 51, "start_ticks": "510"},
                    {"kind": "SPAWN", "role": "logger", "pid": 52, "start_ticks": "520"},
                ],
            }))
            (root / "observer-receipt.json").write_text(json.dumps({
                "pid": 42, "start_ticks": "420",
            }))
            (root / "observer-identity.json").write_text(json.dumps({
                "pid": 42, "start_ticks": "421",
            }))
            (root / "observer-result.json").write_text(json.dumps({
                "guard_pid": 41, "guard_start_ticks": "wrong",
                "observer_pid": 42, "observer_start_ticks": "420",
            }))
            for name in ("launch-command.exitcode", "guard.exitcode", "observer.exitcode"):
                (root / name).write_text("0\n")
            proc_context = {
                "source": "remote:/proc", "host_identity": "drone-test",
                "remote_host_expected": True,
                "pid_namespace": "pid:[4026533001]",
                "observed_at_utc": "2026-11-15T19:25:27Z",
            }
            report = assess_yolo_lifecycle(
                root, proc_root=root / "empty-proc",
                proc_observation=proc_context,
            )
            self.assertEqual(report["classification"], "UNKNOWN_BLOCKED")
            self.assertFalse(report["scientific_pass"])
            self.assertTrue(any("mismatch" in row for row in report["uncertainties"]))

            (root / "observer-identity.json").write_text(json.dumps({
                "pid": 42, "start_ticks": "420",
            }))
            reused = root / "proc" / "42" / "stat"
            reused.parent.mkdir(parents=True)
            fields = ["S"] + ["0"] * 19
            fields[19] = "999"
            reused.write_text("42 (reused) " + " ".join(fields))
            report = assess_yolo_lifecycle(
                root, proc_root=root / "proc",
                proc_observation=proc_context,
            )
            self.assertEqual(report["classification"], "UNKNOWN_BLOCKED")
            self.assertEqual(report["observer_process_observation"]["state"],
                             "pid_reused_original_absent")

    def test_host_proc_namespace_cannot_confirm_remote_pid_absence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guard = root / "guard-01"
            guard.mkdir()
            guard_receipt = {
                "pid": 41, "start_ticks": "410",
                "parent_observer_pid": 42, "parent_observer_start_ticks": "420",
            }
            observer_receipt = {"pid": 42, "start_ticks": "420"}
            (root / "launch-receipt.json").write_text(json.dumps(guard_receipt))
            (root / "observer-receipt.json").write_text(json.dumps(observer_receipt))
            (root / "observer-identity.json").write_text(json.dumps(observer_receipt))
            (root / "observer-result.json").write_text(json.dumps({
                "guard_pid": 41, "guard_start_ticks": "410",
                "observer_pid": 42, "observer_start_ticks": "420",
            }))
            (guard / "identity.json").write_text(json.dumps({
                "parent_pid": 41, "parent_start_ticks": "410",
                "sources": dict(GUARD_HASHES),
            }))
            (guard / "status.json").write_text(json.dumps({
                "status": "completed_unreviewed",
                "parent_pid": 41, "parent_start_ticks": "410",
                "sources": dict(GUARD_HASHES), "cleanup_errors": [],
                "model_pid": 50, "model_start_ticks": "500",
                "events": [
                    {"kind": "SPAWN", "role": "sensor", "pid": 51, "start_ticks": "510"},
                    {"kind": "SPAWN", "role": "logger", "pid": 52, "start_ticks": "520"},
                ],
            }))
            for name in ("launch-command.exitcode", "guard.exitcode", "observer.exitcode"):
                (root / name).write_text("0\n")
            observations = [
                {"role": role, "pid": pid, "start_ticks": ticks, "state": "absent"}
                for role, pid, ticks in (
                    ("receipt_guard_process", 41, "410"),
                    ("guard_parent", 41, "410"),
                    ("status_guard_parent", 41, "410"),
                    ("probe_model", 50, "500"),
                    ("worker:sensor", 51, "510"),
                    ("worker:logger", 52, "520"),
                )
            ]
            remote_assessment = {
                "classification": "LIFECYCLE_CLEAN_UNREVIEWED",
                "scientific_pass": False,
                "receipt_parent_identity_matches": True,
                "observed_process_identities": observations,
                "observer_process_observation": {
                    "pid": 42, "start_ticks": "420", "state": "absent",
                },
                "proc_observation": {
                    "source": "remote:/proc", "host_identity": "drone",
                    "remote_host_expected": True,
                    "pid_namespace": "pid:[4026534001]",
                    "observed_at_utc": "2026-11-15T20:00:00Z",
                },
            }
            report = validate_archived_remote_lifecycle(root, remote_assessment)
            self.assertEqual(report["classification"],
                             "REMOTE_LIFECYCLE_OBSERVED_UNREVIEWED")
            self.assertFalse(report["scientific_pass"])
            versioned_sources = dict(packet_module.GUARD_PROFILES["throttle-parser-v1"])
            for relative in ("guard-01/identity.json", "guard-01/status.json"):
                path = root / relative
                payload = json.loads(path.read_text())
                payload["sources"] = versioned_sources
                path.write_text(json.dumps(payload))
            report = validate_archived_remote_lifecycle(root, remote_assessment)
            self.assertEqual(report["classification"],
                             "REMOTE_LIFECYCLE_OBSERVED_UNREVIEWED")
            versioned_sources["throttle_sysfs_hex_v1.py"] = "0" * 64
            for relative in ("guard-01/identity.json", "guard-01/status.json"):
                path = root / relative
                payload = json.loads(path.read_text())
                payload["sources"] = versioned_sources
                path.write_text(json.dumps(payload))
            report = validate_archived_remote_lifecycle(root, remote_assessment)
            self.assertEqual(report["classification"], "UNKNOWN_BLOCKED")
            self.assertTrue(any("frozen profile" in row for row in report["uncertainties"]))

            # Same numeric PID and "absent" state from the development host
            # namespace must not be used as evidence about the drone.
            local_namespace_claim = json.loads(json.dumps(remote_assessment))
            local_namespace_claim["proc_observation"].update({
                "source": "host:/proc", "host_identity": "development-host",
                "pid_namespace": "pid:[4026531836]",
            })
            report = validate_archived_remote_lifecycle(root, local_namespace_claim)
            self.assertEqual(report["classification"], "UNKNOWN_BLOCKED")
            self.assertTrue(any("remote proc observation" in row
                                for row in report["uncertainties"]))

    def test_remote_lifecycle_command_disables_bytecode_without_ssh_execution(self):
        argv = build_lifecycle_command(
            "drone", "/home/admin/projects/unique",
            "/remote/.venv/bin/python", "/remote/code/packet.py",
        )
        self.assertEqual(argv[0], "ssh")
        remote = argv[-1]
        self.assertIn("export PYTHONDONTWRITEBYTECODE=1", remote)
        self.assertIn("exec /remote/.venv/bin/python", remote)
        self.assertLess(remote.index("PYTHONDONTWRITEBYTECODE=1"),
                        remote.index("/remote/.venv/bin/python"))
        self.assertIn("assess-remote", remote)

    def test_remote_assessment_sets_dont_write_bytecode_before_helper_import(self):
        class Helper:
            @staticmethod
            def assess_lifecycle(*_args, **_kwargs):
                return {
                    "classification": "UNKNOWN_BLOCKED",
                    "uncertainties": [], "observed_process_identities": [],
                    "receipt_parent_identity_matches": False,
                }
            @staticmethod
            def _inspect_process(*_args, **_kwargs):
                return {"state": "absent"}
        observed = []
        def helper_factory():
            observed.append(packet_module.sys.dont_write_bytecode)
            return Helper()
        previous = packet_module.sys.dont_write_bytecode
        try:
            packet_module.sys.dont_write_bytecode = False
            with mock.patch.object(packet_module, "_reviewed_packet_helper",
                                   side_effect=helper_factory), \
                    mock.patch("builtins.print"):
                rc = packet_module._run_remote_action([
                    "assess-remote", "--root", "/tmp/mock-remote-root",
                ])
            self.assertEqual(rc, 2)
            self.assertEqual(observed, [True])
        finally:
            packet_module.sys.dont_write_bytecode = previous

    def test_missing_status_still_performs_recursive_raw_retrieval_and_hash_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            destination = root / "retrieved"
            calls = []
            def fake_run(command, **kwargs):
                calls.append(command)
                if command[0] == "ssh":
                    return SimpleNamespace(
                        stdout=b'{"classification":"UNKNOWN_BLOCKED"}\n',
                        stderr=b"guard status missing\n", returncode=2,
                    )
                snapshot = Path(command[-1]).resolve()
                snapshot.mkdir(parents=True, exist_ok=True)
                staged = snapshot / "input/current-45-image-manifest.json"
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_text(json.dumps({"images": []}))
                source = snapshot / "code/controlled_ncnn_baseline.py"
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text("retrieved source")
                return SimpleNamespace(stdout=b"copied raw tree\n", stderr=b"", returncode=0)
            index = run_unconditional_retrieval(
                "drone", "/home/admin/projects/unique", "/venv/python",
                "/remote/code/controlled_baseline_packet.py", destination,
                runner=fake_run,
            )
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][0], "ssh")
            self.assertEqual(calls[1][0], "scp")
            self.assertEqual((destination / "lifecycle.exitcode").read_text(), "2\n")
            self.assertEqual((destination / "retrieval.exitcode").read_text(), "0\n")
            self.assertIn("guard-01/status.json", index["missing_required_files"])
            self.assertEqual(index["status"], "UNKNOWN_BLOCKED")
            self.assertTrue(index["retrieval_attempted_regardless_of_lifecycle_result"])
            self.assertTrue(any(row["path"] == "code/controlled_ncnn_baseline.py"
                                for row in index["files"]))

    def test_preflight_abort_does_not_gate_attempted_raw_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            def fake_run(command, **kwargs):
                calls.append(command)
                if command[0] == "ssh":
                    return SimpleNamespace(
                        stdout=b'{"classification":"ABORTED_BEFORE_MODEL"}\n',
                        stderr=b"", returncode=0,
                    )
                return SimpleNamespace(
                    stdout=b"", stderr=b"partial root not fully readable\n",
                    returncode=1,
                )
            destination = Path(tmp) / "recovery"
            index = run_unconditional_retrieval(
                "drone", "/home/admin/projects/unique", "/venv/python",
                "/remote/code/controlled_baseline_packet.py", destination,
                runner=fake_run,
            )
            self.assertEqual([command[0] for command in calls], ["ssh", "scp"])
            self.assertTrue(index["retrieval_attempted_regardless_of_lifecycle_result"])
            self.assertEqual(index["lifecycle_stdout_json"]["classification"],
                             "ABORTED_BEFORE_MODEL")
            self.assertEqual(index["retrieval_command"]["exitcode"], 1)
            self.assertIn(b"partial root", (destination / "retrieval.stderr").read_bytes())
            self.assertEqual(index["status"], "UNKNOWN_BLOCKED")


if __name__ == "__main__":
    unittest.main()
