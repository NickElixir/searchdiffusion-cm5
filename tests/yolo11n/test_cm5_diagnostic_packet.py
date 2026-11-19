"""Offline contract tests for the guarded diagnostic deployment/recovery packet."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from collections import namedtuple
from types import SimpleNamespace

import pytest


REPO = Path(__file__).resolve().parents[2]
PACKET_PATH = REPO / "scripts/yolo11n/cm5_diagnostic_packet.py"
SPEC = importlib.util.spec_from_file_location("cm5_diagnostic_packet", PACKET_PATH)
packet = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packet)


def _lifecycle_tree(tmp_path, *, receipt=True, source_drift=False, status_name="completed_unreviewed"):
    root = tmp_path / "remote-run"
    code = root / "code"
    guard = root / "guard-01"
    code.mkdir(parents=True)
    guard.mkdir(parents=True)
    shutil.copy2(
        REPO / "scripts/yolo11n/m43_conv_kernel_packet_guard_profiles_v2.py",
        code / "m43_conv_kernel_packet_guard_profiles_v2.py",
    )
    shutil.copy2(
        REPO / "scripts/yolo11n/m43_conv_kernel_packet_guard_profiles_v1.py",
        code / "m43_conv_kernel_packet_guard_profiles_v1.py",
    )
    sources = {
        name: packet.FROZEN_SOURCE_SHA256[name]
        for name in packet.GUARD_SOURCE_NAMES
    }
    pid, ticks = 4101, "99"
    identity = {
        "parent_pid": pid, "parent_start_ticks": ticks, "sources": sources,
    }
    status = {
        "status": status_name, "parent_pid": pid, "parent_start_ticks": ticks,
        "sources": dict(sources), "cleanup_errors": [],
        "events": [
            {"kind": "SPAWN", "role": "sensor", "pid": 4102, "start_ticks": "100"},
            {"kind": "SPAWN", "role": "logger", "pid": 4103, "start_ticks": "101"},
        ],
        "model_pid": 4104, "model_start_ticks": "102",
    }
    if status_name == "aborted":
        status.pop("model_pid")
        status.pop("model_start_ticks")
    if source_drift:
        status["sources"]["safety_v5.py"] = "0" * 64
    (guard / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
    (guard / "status.json").write_text(json.dumps(status), encoding="utf-8")
    if receipt:
        (root / "launch-receipt.json").write_text(
            json.dumps({"pid": pid, "start_ticks": ticks}), encoding="utf-8")
    return root, sources


def test_stage_manifest_pins_every_deployed_asset_and_does_not_stage_images():
    manifest = packet.build_stage_manifest(REPO)
    assert manifest["models"]["fp32"]["size_bytes"] == 10_701_971
    assert manifest["models"]["selective_int8"]["size_bytes"] == 4_492_610
    assert manifest["models"]["fp32"]["sha256"] == (
        "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d")
    assert manifest["models"]["selective_int8"]["sha256"] == (
        "084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c")
    assert manifest["inputs"]["count"] == 45
    assert manifest["inputs"]["copy_images"] is False
    assert manifest["class_metadata"]["sha256"] == (
        "2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36")
    assert manifest["guard_sources"].keys() == set(packet.GUARD_SOURCE_NAMES)
    assert manifest["dependencies"]["pillow"] == "13.0.0"
    assert manifest["benchmark"]["total_forward_calls"] == 100
    assert manifest["benchmark"]["label"] == "PERFORMANCE_DIAGNOSTIC_ONLY"
    assert not any("images/" in name for name in manifest["sources"])


def test_deploy_plan_is_argv_only_exclusive_and_contains_verified_sources(tmp_path):
    manifest = packet.build_stage_manifest(REPO)
    manifest_path = tmp_path / "stage-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "SHA256SUMS").write_text("", encoding="utf-8")
    (tmp_path / "stage-manifest.sha256").write_text("", encoding="utf-8")
    (tmp_path / "PACKAGE.SHA256").write_text("", encoding="utf-8")
    (tmp_path / "MODELS.SHA256").write_text("", encoding="utf-8")
    commands = packet.build_deploy_commands(manifest, manifest_path, "a" * 64)
    assert commands["exclusive_setup"][:2] == ["timeout", "20s"]
    assert "test ! -e" in commands["exclusive_setup"][-1]
    assert commands["package_source_and_metadata_copy"][:2] == ["timeout", "60s"]
    assert commands["package_non_model_artifacts_copy"][:2] == ["timeout", "30s"]
    assert commands["package_checksum_verify"][2] == "ssh"
    assert "preflight-remote" in commands["package_preflight_no_model_copy"][-1]
    preflight_scp = (
        commands["package_source_and_metadata_copy"]
        + commands["package_non_model_artifacts_copy"]
        + commands["checksums_controls_copy"]
        + commands["stage_manifest_copy"]
        + commands["stage_manifest_hash_copy"]
    )
    assert not any("yolo11n-fp32.onnx" in arg or "yolo11n-selective-int8.onnx" in arg
                   for arg in preflight_scp)
    model_copy = commands["model_copy_after_preflight_approval_only"]
    assert len(model_copy) == 2
    assert all(command[0:3] == ["timeout", "60s", "scp"] for command in model_copy)
    assert any(command[-1].endswith("/artifacts/yolo11n-fp32.onnx")
               for command in model_copy)
    assert any(command[-1].endswith("/artifacts/yolo11n-selective-int8.onnx")
               for command in model_copy)
    assert "sha256sum --check MODELS.SHA256" in commands["model_checksum_verify"][-1]
    assert all(isinstance(argv, list) for argv in commands.values())


def test_guard_command_is_one_cpu_paired_run_with_vendor_not_global():
    root = Path(packet.REMOTE_ROOT)
    command = packet.build_guard_command(root)
    assert command[:6] == [
        packet.REMOTE_PYTHON, str(root / "code/safety_v5.py"),
        "--mode", "model", "--output", str(root / "guard-01")]
    assert command[6] == "--"
    runner_command = command[7:]
    assert runner_command[1] == str(root / "code/cm5_diagnostic_benchmark.py")
    assert runner_command.count("--model-fp32") == 1
    assert runner_command.count("--model-int8") == 1
    assert "--git-dirty-state" in runner_command
    assert runner_command[runner_command.index("--output") + 1] == str(root / "diagnostic-01")


def test_package_preflight_is_model_free_and_checks_exact_staged_files(
        tmp_path, monkeypatch):
    stage_root = tmp_path / "staged"
    images_root = tmp_path / "images"
    monkeypatch.setattr(packet, "REMOTE_ROOT", str(stage_root))
    monkeypatch.setattr(packet, "REMOTE_IMAGES", str(images_root))
    manifest = packet.build_stage_manifest(REPO)
    manifest_path = stage_root / "stage-manifest.json"
    (stage_root / "code").mkdir(parents=True)
    (stage_root / "artifacts").mkdir()
    for relative, item in manifest["sources"].items():
        if packet._is_model_asset(relative):
            continue
        target = stage_root / relative
        shutil.copyfile(item["local"], target)
    payload = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    manifest_path.write_text(payload, encoding="utf-8")
    digest = packet.hashlib.sha256(payload.encode()).hexdigest()
    monkeypatch.setattr(packet, "_verify_remote_inputs", lambda *_a: [
        {"index": i, "filename": f"dev-{i}.jpg", "sha256": "a" * 64}
        for i in range(45)
    ])
    monkeypatch.setattr(packet, "_check_runtime", lambda _vendor: {
        "python": "3.12.3", "numpy": "2.2.4", "onnxruntime": "1.31.0",
        "pillow": "13.0.0",
    })
    monkeypatch.setattr(packet, "_read_preflight_device", lambda: {
        "kernel_release": "6.8.0-1068-raspi", "temperature_c": 62.8,
        "power_status": "UNKNOWN",
    })
    usage = namedtuple("Usage", "total used free")(10**10, 1, 3 * 1024**3)
    monkeypatch.setattr(packet.shutil, "disk_usage", lambda _path: usage)
    result = packet.preflight_remote(stage_root, manifest_path, digest)
    assert result["status"] == "PACKAGE_PREFLIGHT_READY_FOR_REVIEW"
    assert result["verified_image_count"] == 45
    assert result["model_files_copied"] is False
    assert result["model_session_created"] is False
    assert result["inference_performed"] is False
    model_path = stage_root / "artifacts/yolo11n-fp32.onnx"
    model_path.write_bytes(b"must-block")
    with pytest.raises(FileExistsError, match="model exists before"):
        packet.preflight_remote(stage_root, manifest_path, digest)


def test_guarded_launch_writes_observer_receipt_and_scopes_vendor_env(
        tmp_path, monkeypatch):
    remote_root = tmp_path / "remote"
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    monkeypatch.setattr(packet, "REMOTE_ROOT", str(remote_root))
    monkeypatch.setattr(packet, "REMOTE_VENDOR", str(vendor))
    monkeypatch.setattr(packet, "REMOTE_IMAGES", str(tmp_path / "images"))
    manifest = packet.build_stage_manifest(REPO)
    manifest_path = remote_root / "stage-manifest.json"
    (remote_root / "code").mkdir(parents=True)
    (remote_root / "artifacts").mkdir()
    for relative, item in manifest["sources"].items():
        shutil.copyfile(item["local"], remote_root / relative)
    payload = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    manifest_path.write_text(payload, encoding="utf-8")
    digest = packet.hashlib.sha256(payload.encode()).hexdigest()
    (remote_root / "package-preflight-01.json").write_text(json.dumps({
        "status": "PACKAGE_PREFLIGHT_READY_FOR_REVIEW",
        "stage_manifest_sha256": digest, "verified_image_count": 45,
        "model_files_copied": False,
    }), encoding="utf-8")
    monkeypatch.setattr(packet, "_verify_remote_inputs", lambda *_a: [
        {"index": i, "filename": f"dev-{i}.jpg", "sha256": "a" * 64}
        for i in range(45)
    ])
    monkeypatch.setattr(packet, "_check_runtime", lambda _vendor: {
        "python": "3.12.3", "numpy": "2.2.4",
        "onnxruntime": "1.31.0", "pillow": "13.0.0",
    })
    monkeypatch.setattr(packet, "process_start_ticks", lambda _pid, _root: "12345")
    captured = {}

    class FakeProcess:
        pid = 7123

        def wait(self, timeout):
            assert timeout == 128.0
            return 2

    def fake_spawn(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return FakeProcess()

    rc = packet.launch_remote(
        remote_root, manifest_path, python="/test/python", vendor=vendor,
        spawn=fake_spawn, proc_root=tmp_path / "unused-proc",
        expected_manifest_sha256=digest,
    )
    assert rc == 2
    env = captured["kwargs"]["env"]
    assert env["PYTHONPATH"] == str(vendor.resolve())
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["YOLO_AUTOINSTALL"] == "false"
    assert "--mode" in captured["command"]
    assert "safety_v5.py" in captured["command"][1]
    assert (remote_root / "launch.exitcode").read_text() == (
        '{\n  "returncode": 2\n}\n')
    receipt = json.loads((remote_root / "launch-receipt.json").read_text())
    assert receipt["pid"] == 7123
    assert receipt["start_ticks"] == "12345"
    assert receipt["guard_sources"] == manifest["guard_sources"]
    assert (remote_root / "launch-preflight.json").is_file()


def test_public_v2_assessor_reports_clean_and_aborted_before_model(tmp_path):
    root, sources = _lifecycle_tree(tmp_path)
    result = packet.assess_remote(root, sources, proc_root=tmp_path / "proc-empty")
    assert result["classification"] == "LIFECYCLE_CLEAN_UNREVIEWED"
    assert result["retrieval_allowed"] is True
    assert result["scientific_pass"] is False
    assert result["receipt_parent_identity_matches"] is True
    assert {x["role"] for x in result["observed_process_identities"]} >= {
        "receipt_guard_process", "guard_parent", "status_guard_parent",
        "worker:sensor", "worker:logger", "probe_model",
    }

    aborted_root, aborted_sources = _lifecycle_tree(
        tmp_path / "aborted", status_name="aborted")
    aborted = packet.assess_remote(
        aborted_root, aborted_sources, proc_root=tmp_path / "proc-empty")
    assert aborted["classification"] == "ABORTED_BEFORE_MODEL"
    assert aborted["scientific_pass"] is False


@pytest.mark.parametrize("fault", [
    "missing_receipt", "source_hash", "pid_mismatch", "missing_status",
])
def test_missing_receipt_wrong_pid_status_or_source_is_unknown_not_clean(
        tmp_path, fault):
    root, sources = _lifecycle_tree(
        tmp_path, receipt=fault != "missing_receipt",
        source_drift=fault == "source_hash")
    if fault == "pid_mismatch":
        receipt_path = root / "launch-receipt.json"
        payload = json.loads(receipt_path.read_text())
        payload["pid"] += 1
        receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    elif fault == "missing_status":
        (root / "guard-01/status.json").unlink()
    result = packet.assess_remote(root, sources, proc_root=tmp_path / "proc-empty")
    assert result["classification"] == "UNKNOWN_BLOCKED"
    assert result["scientific_pass"] is False
    assert result["retrieval_allowed"] is True


def test_recovery_attempts_raw_retrieval_even_when_lifecycle_raises(tmp_path):
    destination = tmp_path / "recovery-new"
    calls = []

    def fake_run(command, *, capture_output, check):
        calls.append(command)
        assert capture_output is True and check is False
        if len(calls) == 1:
            raise OSError("synthetic lifecycle SSH disconnect")
        return SimpleNamespace(returncode=17, stdout=b"scp raw", stderr=b"partial")

    expected = ["launch-receipt.json", "guard-01/status.json", "diagnostic-01/run-summary.json"]
    result = packet.recover_unconditionally(
        packet.REMOTE_ROOT, packet.REMOTE_ROOT + "/stage-manifest.json",
        destination, expected, run=fake_run,
    )
    assert len(calls) == 2
    assert calls[0][0:3] == ["timeout", "20s", "ssh"]
    assert calls[1][0:3] == ["timeout", "60s", "scp"]
    assert result["lifecycle_exitcode"] == 255
    assert result["retrieval_exitcode"] == 17
    assert result["retrieval_attempted_despite_lifecycle_result"] is True
    assert result["expected_outputs_from_current_stage_manifest"] == expected
    assert result["missing"] == expected
    assert (destination / "lifecycle.stderr").read_text().startswith("OSError:")
    assert (destination / "retrieval.exitcode").read_text() == "17\n"


def test_recovery_refuses_existing_destination_without_touching_it(tmp_path):
    destination = tmp_path / "existing"
    destination.mkdir()
    sentinel = destination / "user.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        packet.recover_unconditionally(
            packet.REMOTE_ROOT, "unused", destination,
            ["guard-01/status.json"], run=lambda *_a, **_kw: pytest.fail("must not run"),
        )
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_remote_assess_command_uses_public_assessor_and_never_missing_private_api():
    command = packet._ssh_assess_command(
        packet.REMOTE_ROOT, packet.REMOTE_ROOT + "/stage-manifest.json")
    remote = command[-1]
    assert "assess_remote" in remote
    assert "inspect_process" not in remote
    assert "stage-manifest.json" in remote
    assert "p.parent/'code'" in __import__("shlex").split(remote)[-1]


def test_launcher_never_overwrites_existing_run_root_or_retries(tmp_path):
    existing = tmp_path / "not-authorized-root"
    existing.mkdir()
    with pytest.raises(ValueError, match="frozen run-specific destination"):
        packet.launch_remote(
            existing, existing / "stage-manifest.json",
            expected_manifest_sha256="0" * 64,
            spawn=lambda *_a, **_kw: pytest.fail("must not spawn"),
        )
