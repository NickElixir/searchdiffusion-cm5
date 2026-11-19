"""Synthetic packet helper tests; no SSH, file deployment, or CM5 access."""
import json
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.m4.m43_conv_kernel_packet import (
    assess_lifecycle,
    build_deployment_commands,
    execute_deployment,
    launch_guard,
    run_retrieval,
    verify_local_manifest,
    write_evidence_exclusive,
)


class PacketTests(unittest.TestCase):
    def test_current_local_manifest_and_archived_guard_hashes_verify(self):
        repo_root = Path(__file__).resolve().parents[2]
        actual = verify_local_manifest(repo_root)
        self.assertEqual(
            actual["safety_v3.py"],
            "ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900",
        )
        self.assertEqual(
            actual["watchdog_v2.py"],
            "24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf",
        )

    def _files(self, root, *, status=True, workers=()):
        receipt = {"pid": 41, "start_ticks": "410"}
        identity = {
            "parent_pid": 41, "parent_start_ticks": "410",
            "sources": {
                "safety_v3.py": "ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900",
                "watchdog_v2.py": "24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf",
            },
        }
        files = {
            root / "launch-receipt.json": receipt,
            root / "guard-01" / "identity.json": identity,
        }
        if status:
            state = {
                "status": "aborted", "reason": "preflight failed",
                "parent_pid": 41, "parent_start_ticks": "410",
                "sources": identity["sources"], "events": [
                    {"kind": "SPAWN", **event} for event in workers
                ], "cleanup_errors": [],
            }
            files[root / "guard-01" / "status.json"] = state
        for path, value in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        return receipt, identity, files.get(root / "guard-01" / "status.json")

    def test_deploy_commands_use_explicit_remote_host_targets(self):
        commands = build_deployment_commands(
            "drone", "/home/admin/run-unique",
            "/archive/safety_v3.py", "/archive/watchdog_v2.py",
            "scripts/m43_conv_kernel_remote.py", "scripts/m43_conv_kernel_packet.py",
            "fp32.onnx", "candidate.onnx", "input.npz", "graph.json", "SHA256SUMS",
        )
        self.assertEqual(commands[0][0:4], ["ssh", "-o", "BatchMode=yes", "-o"])
        self.assertEqual(commands[0][-2], "drone")
        self.assertIn("test ! -e /home/admin/run-unique", commands[0][-1])
        self.assertEqual(commands[1][-1], "drone:/home/admin/run-unique/")
        self.assertEqual(commands[2][-1], "drone:/home/admin/run-unique/artifacts/")
        self.assertEqual(commands[3][-1], "drone:/home/admin/run-unique/SHA256SUMS")
        self.assertEqual(commands[4][-2], "drone")
        self.assertTrue(all(not arg.startswith("/home/admin/run-unique/")
                            for arg in commands[1][:-1]))
        with self.assertRaises(ValueError):
            build_deployment_commands(
                "", "/tmp/x", "a", "b", "c", "d", "e", "f", "g", "h", "i",
            )
        with self.assertRaises(ValueError):
            build_deployment_commands(
                "drone", "/home/admin/unsafe path", "a", "b", "c", "d",
                "e", "f", "g", "h", "i",
            )

    def test_mocked_deploy_executes_only_argv_with_explicit_drone_destination(self):
        calls = []
        def fake_run(command, *, check):
            calls.append((command, check))
        with mock.patch(
            "scripts.m4.m43_conv_kernel_packet.verify_local_manifest",
            return_value={"frozen": "hash"},
        ):
            execute_deployment(
                "drone", "/home/admin/run-unique", "/repo",
                execute=True, runner=fake_run,
            )
        self.assertEqual(len(calls), 5)
        self.assertTrue(all(check for _, check in calls))
        self.assertEqual(calls[1][0][-1], "drone:/home/admin/run-unique/")
        self.assertEqual(calls[2][0][-1], "drone:/home/admin/run-unique/artifacts/")
        self.assertEqual(calls[3][0][-1], "drone:/home/admin/run-unique/SHA256SUMS")
        self.assertTrue(all(any(arg == "drone" or arg.startswith("drone:")
                                for arg in command) for command, _ in calls))
        with self.assertRaises(PermissionError):
            execute_deployment("drone", "/home/admin/run-unique", "/repo", execute=False,
                               runner=fake_run)

    def test_launch_receipt_is_guard_popen_pid_and_start_ticks(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote-run"
            (root / "artifacts").mkdir(parents=True)
            files = {
                "safety_v3.py": Path("/tmp/opencode/m42-safety-v3-20261115-c68e/safety_v3.py"),
                "watchdog_v2.py": Path("/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py"),
                "m43_conv_kernel_remote.py": repo / "scripts/m4/m43_conv_kernel_remote.py",
                "m43_conv_kernel_packet.py": repo / "scripts/m4/m43_conv_kernel_packet.py",
                "artifacts/tiny_conv_fp32.onnx": repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_fp32.onnx",
                "artifacts/tiny_conv_dynamic_qint8.onnx": repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_dynamic_qint8.onnx",
                "artifacts/input.npz": repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/input.npz",
                "artifacts/graph-audit.json": repo / "results/m4/m43-kernelprobe-host-20261115-mluna-03/graph-audit.json",
            }
            manifest = []
            for relative, source in files.items():
                target = root / relative
                shutil.copyfile(source, target)
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
                manifest.append(f"{digest}  {relative}")
            (root / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
            proc_root = Path(tmp) / "proc"
            proc_stat = proc_root / "123" / "stat"
            proc_stat.parent.mkdir(parents=True)
            fields = ["S"] + ["0"] * 19
            fields[19] = "456"
            proc_stat.write_text("123 (mock guard) " + " ".join(fields))

            class FakePopen:
                pid = 123
                def __init__(self):
                    self.wait_timeout = None
                def wait(self, *, timeout):
                    self.wait_timeout = timeout
                    return 0

            fake = FakePopen()
            captured = {}
            def spawn(command, **kwargs):
                captured["command"] = command
                captured["kwargs"] = kwargs
                return fake

            rc = launch_guard(root, "/venv/python", popen=spawn,
                              proc_root=proc_root)
            receipt = json.loads((root / "launch-receipt.json").read_text())
            self.assertEqual(rc, 0)
            self.assertEqual(receipt["pid"], 123)
            self.assertEqual(receipt["start_ticks"], "456")
            self.assertEqual(fake.wait_timeout, 120)
            self.assertTrue(captured["kwargs"]["start_new_session"])
            self.assertIn("--mode", captured["command"])
            self.assertEqual((root / "launch.exitcode").read_text(), "0\n")

    def test_preflight_abort_without_model_or_workers_allows_raw_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._files(root)
            report = assess_lifecycle(root, proc_root=root / "empty-proc")
            self.assertEqual(report["classification"], "ABORTED_BEFORE_MODEL")
            self.assertTrue(report["retrieval_allowed"])
            self.assertFalse(report["scientific_pass"])
            self.assertIn("model process identity absent", " ".join(report["uncertainties"]))
            self.assertTrue(any("worker spawn records incomplete" in x
                                for x in report["uncertainties"]))

    def test_missing_status_is_unknown_but_raw_retrieval_still_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._files(root, status=False)
            report = assess_lifecycle(root, proc_root=root / "empty-proc")
            self.assertEqual(report["classification"], "UNKNOWN_BLOCKED")
            self.assertTrue(report["retrieval_allowed"])
            self.assertFalse(report["scientific_pass"])
            self.assertTrue(any("status missing" in x for x in report["uncertainties"]))

    def test_missing_identity_is_unknown_not_pass_and_does_not_gate_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._files(root)
            (root / "guard-01" / "identity.json").unlink()
            report = assess_lifecycle(root, proc_root=root / "empty-proc")
            self.assertEqual(report["classification"], "UNKNOWN_BLOCKED")
            self.assertTrue(report["retrieval_allowed"])
            self.assertFalse(report["scientific_pass"])
            self.assertTrue(any("identity missing" in x for x in report["uncertainties"]))

    def test_missing_worker_event_is_not_inferred_as_clean_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, identity, status = self._files(root)
            status.update(
                status="completed_unreviewed", model_pid=50, model_start_ticks="500",
                events=[{"kind": "SPAWN", "role": "sensor", "pid": 51, "start_ticks": "510"}],
            )
            (root / "guard-01" / "status.json").write_text(json.dumps(status))
            report = assess_lifecycle(root, proc_root=root / "empty-proc")
            self.assertEqual(report["classification"], "LIFECYCLE_UNVERIFIED")
            self.assertFalse(report["scientific_pass"])
            self.assertTrue(any("lacks both worker" in x for x in report["uncertainties"]))

    def test_receipt_identity_mismatch_is_uncertain_not_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt, _, _ = self._files(root)
            receipt["pid"] = 42
            (root / "launch-receipt.json").write_text(json.dumps(receipt))
            report = assess_lifecycle(root, proc_root=root / "empty-proc")
            self.assertFalse(report["receipt_parent_identity_matches"])
            self.assertEqual(report["classification"], "UNKNOWN_BLOCKED")
            self.assertTrue(any("PID/start_ticks differ" in x
                                for x in report["uncertainties"]))
            self.assertFalse(report["scientific_pass"])

    def test_reused_pid_is_distinguished_from_same_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._files(root)
            proc = root / "proc"
            process = proc / "41"
            process.mkdir(parents=True)
            fields = ["S"] + ["0"] * 19
            fields[19] = "999"
            (process / "stat").write_text("41 (reused) " + " ".join(fields))
            report = assess_lifecycle(root, proc_root=proc)
            row = next(x for x in report["observed_process_identities"]
                       if x["role"] == "receipt_guard_process")
            self.assertEqual(row["state"], "pid_reused_original_absent")
            self.assertFalse(report["scientific_pass"])

    def test_evidence_writer_preserves_available_bytes_and_missing_uncertainty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stdout, stderr, status = root / "stdout", root / "stderr", root / "status"
            stdout.write_bytes(b"raw stdout\n")
            stderr.write_bytes(b"raw stderr\n")
            status.write_bytes(b'{"status":"aborted"}\n')
            destination = root / "packet"
            report = write_evidence_exclusive(destination, {
                "child.stdout": stdout, "child.stderr": stderr,
                "status.json": status, "missing.json": root / "not-created",
            })
            self.assertEqual((destination / "child.stdout").read_bytes(), b"raw stdout\n")
            self.assertEqual((destination / "child.stderr").read_bytes(), b"raw stderr\n")
            self.assertIn("missing.json", report["missing"])
            self.assertEqual(json.loads((destination / "status.json").read_text())["status"],
                             "aborted")
            with self.assertRaises(FileExistsError):
                write_evidence_exclusive(destination, {})

    def test_retrieval_runs_despite_missing_lifecycle_and_preserves_command_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "retrieval"
            calls = []
            def fake_run(command, **kwargs):
                calls.append(command)
                if command[0] == "ssh":
                    return SimpleNamespace(
                        stdout=b'{"classification":"UNKNOWN_BLOCKED"}\n',
                        stderr=b"status absent\n", returncode=2,
                    )
                return SimpleNamespace(stdout=b"", stderr=b"snapshot missing\n", returncode=1)

            report = run_retrieval(
                "drone", "/remote/run", "/venv/python", "/remote/helper.py",
                destination, runner=fake_run,
            )
            self.assertEqual(len(calls), 2)
            self.assertTrue(report["retrieval_attempted_despite_lifecycle_result"])
            self.assertEqual(report["lifecycle_exitcode"], 2)
            self.assertEqual(report["retrieval_exitcode"], 1)
            self.assertIn(b"status absent", (destination / "lifecycle.stderr").read_bytes())
            self.assertIn(b"snapshot missing", (destination / "retrieval.stderr").read_bytes())
            self.assertEqual((destination / "lifecycle.exitcode").read_text(), "2\n")
            self.assertEqual((destination / "retrieval.exitcode").read_text(), "1\n")


if __name__ == "__main__":
    unittest.main()
