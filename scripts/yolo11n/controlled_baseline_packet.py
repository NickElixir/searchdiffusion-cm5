#!/usr/bin/env python3
"""Build an exact, non-executing drone launch/deploy/retrieval packet."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path


SSH_OPTIONS = [
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
    "-o", "ConnectionAttempts=1", "-o", "StrictHostKeyChecking=yes",
    "-o", "UpdateHostKeys=no",
]
MODEL_HASHES = {
    "model.ncnn.param": "a86e075ff708b84e3e0d920a37ce3e3d9c56665b7956326152a6f988f4c43911",
    "model.ncnn.bin": "473134686ff9f37d94486736e61e0dd56bf0e5a9851e205c923b201ac80146ee",
    "metadata.yaml": "6c4a8cd7d1144b954eccdf54e3b8670d3f89db0840469c0ed6e8bb9be265f849",
}
GUARD_HASHES = {
    "safety_v3.py": "ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900",
    "watchdog_v2.py": "24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf",
}
GUARD_PROFILES = {
    "legacy-v3": GUARD_HASHES,
    "throttle-parser-v1": {
        "safety_v4.py": "896f705535727703b050b53a6e9c8f36ea1f756bad054145427fb64079f3918b",
        "watchdog_v3.py": "3b964980ada025348b890fe3c582483814da794a9b5a1608233999326a5c6a76",
        "throttle_sysfs_hex_v1.py": "e98b0ef0d09731658b11341109c31428b02e759b00a00155b53484ce604e19df",
    },
    "current-history-cpufreq-v1": {
        "safety_v5.py": "a6f5ca68119094671a5d5b2abd6600304d7a10517d0d098a5f4058bcd6beb552",
        "watchdog_v4.py": "06236e708c2bf167446129aa70a8773c6cbcbc6314b2708558307d8509e180dd",
        "watchdog_v3.py": "3b964980ada025348b890fe3c582483814da794a9b5a1608233999326a5c6a76",
        "throttle_sysfs_policy_v1.py": "168aec4cbb0e9834932f3ec0b256cd1ee9ef208a82d76c8d02c6690592d798bf",
    },
}
GUARD_PROFILE_HELPERS = {
    "legacy-v3": None,
    "throttle-parser-v1": {
        "filename": "m43_conv_kernel_packet_guard_profiles_v1.py",
        "sha256": "a9ae97d2b1efb92991886f789c28b33d51dbd01e9fb0ea67b2018bb90b907bd6",
    },
    "current-history-cpufreq-v1": {
        "filename": "m43_conv_kernel_packet_guard_profiles_v2.py",
        "sha256": "ef13d7019f81c9dfa41cdbd59134295268b608589045869c440697701eb5e09e",
    },
}
REMOTE_REPO = "/home/admin/projects/searchdiffusion-cm5"
REMOTE_MODEL = f"{REMOTE_REPO}/models/yolo11n_ncnn_model"
REMOTE_IMAGES = f"{REMOTE_REPO}/data/benchmark_v1/images"
REMOTE_PYTHON = f"{REMOTE_REPO}/.venv/bin/python"
MIN_FREE_BYTES = 2 * 1024**3
EXPECTED_IMAGE_HELPER_SHA256 = (
    "20b3356842dcda7404214a03aad2868ba50f4e4ad94fa1081a718ea0583a38e2"
)
OBSERVER_WAIT_SECONDS = 125


def _reviewed_packet_helper(guard_profile="legacy-v3"):
    """Load read-only primitives from the reviewed M4.3 lifecycle helper."""
    if guard_profile not in GUARD_PROFILES:
        raise ValueError(f"Unknown frozen guard profile: {guard_profile}")
    if guard_profile in ("throttle-parser-v1", "current-history-cpufreq-v1"):
        path = Path(__file__).resolve().with_name(
            GUARD_PROFILE_HELPERS[guard_profile]["filename"],
        )
        if not path.is_file() or sha256_file(path) != GUARD_PROFILE_HELPERS[
                guard_profile]["sha256"]:
            raise RuntimeError("Frozen versioned lifecycle helper missing/hash mismatch")
        candidates = (path,)
    else:
        candidates = (
            Path(__file__).resolve().with_name("m43_conv_kernel_packet.py"),
            Path(__file__).resolve().parents[1] / "m4" / "m43_conv_kernel_packet.py",
        )
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(
                "_reviewed_m43_conv_kernel_packet", path,
            )
            module = importlib.util.module_from_spec(spec)
            if spec.loader is None:
                raise RuntimeError(f"Cannot load reviewed helper: {path}")
            spec.loader.exec_module(module)
            return module
    raise RuntimeError("Reviewed M4.3 lifecycle helper is unavailable")


def process_start_ticks(pid, proc_root=Path("/proc")):
    """Use the reviewed helper's Linux PID identity parser."""
    return _reviewed_packet_helper().process_start_ticks(pid, proc_root)


def remote_proc_observation_context(*, proc_root=Path("/proc"), host_identity=None,
                                    observed_at_utc=None):
    """Label process observations with the executing host/PID namespace and UTC time."""
    host_identity = host_identity or socket.gethostname()
    try:
        pid_namespace = os.readlink(Path(proc_root) / "self/ns/pid")
    except OSError as exc:
        pid_namespace = None
        namespace_error = f"{type(exc).__name__}: {exc}"
    else:
        namespace_error = None
    observed_at_utc = observed_at_utc or datetime.now(timezone.utc).isoformat().replace(
        "+00:00", "Z",
    )
    return {
        "source": "remote:/proc",
        "host_identity": host_identity,
        "remote_host_expected": True,
        "pid_namespace": pid_namespace,
        "observed_at_utc": observed_at_utc,
        "namespace_error": namespace_error,
    }


def remote_proc_root():
    """Return this assessor's procfs root; patchable for synthetic host tests."""
    return Path("/proc")


def _exclusive_json(path, payload):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _json_file(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def verify_remote_preflight(*, repo_root, model_dir, images_dir, manifest_path,
                            source_root, expected_manifest_sha256,
                            expected_source_hashes):
    """Read-only preflight: frozen inputs/sources/model, before any Net exists."""
    repo_root, model_dir, images_dir = map(
        Path, (repo_root, model_dir, images_dir),
    )
    manifest_path, source_root = Path(manifest_path), Path(source_root)
    if sha256_file(manifest_path) != expected_manifest_sha256:
        raise ValueError("Frozen input-manifest SHA-256 mismatch")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = payload.get("images")
    if not isinstance(rows, list) or len(rows) != 45:
        raise ValueError("Frozen input manifest must contain exactly 45 images")
    names = [row.get("filename") if isinstance(row, dict) else None for row in rows]
    if names != sorted(names) or len(set(names)) != 45:
        raise ValueError("Input manifest names must be unique and sorted")
    for row in rows:
        name, expected = row.get("filename"), row.get("sha256")
        if (not isinstance(name, str) or Path(name).name != name
                or Path(name).suffix.lower() not in (".jpg", ".jpeg", ".png")
                or not isinstance(expected, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ValueError("Invalid frozen image row")
        input_path = images_dir / name
        if not input_path.is_file() or input_path.is_symlink():
            raise ValueError(f"Input image is missing/non-regular: {name}")
        if sha256_file(input_path) != expected:
            raise ValueError(f"Input image hash mismatch: {name}")
    if set(names) != {
        path.name for path in images_dir.iterdir()
        if path.suffix.lower() in (".jpg", ".jpeg", ".png")
    }:
        raise ValueError("Current image directory differs from frozen manifest")
    for name, expected in expected_source_hashes.items():
        path = source_root / name
        if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            raise ValueError(f"Frozen deployed source hash mismatch: {name}")
    if expected_source_hashes.get("image.py") != EXPECTED_IMAGE_HELPER_SHA256:
        raise ValueError("Frozen image helper hash differs from reviewed snapshot")
    for name, expected in MODEL_HASHES.items():
        path = model_dir / name
        if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            raise ValueError(f"Frozen model artifact hash mismatch: {name}")
    return {
        "status": "preflight_verified_read_only",
        "manifest_sha256": expected_manifest_sha256,
        "image_count": len(rows),
        "source_hashes": dict(expected_source_hashes),
        "model_hashes": dict(MODEL_HASHES),
        "model_loaded": False,
    }


def _guarded_paths(root):
    root = Path(root)
    return {
        "observer.stdout": root / "observer.stdout",
        "observer.stderr": root / "observer.stderr",
        "observer.exitcode": root / "observer.exitcode",
        "observer-receipt.json": root / "observer-receipt.json",
        "observer-identity.json": root / "observer-identity.json",
        "observer-result.json": root / "observer-result.json",
        "guard.stdout": root / "guard.stdout",
        "guard.stderr": root / "guard.stderr",
        "launch-receipt.json": root / "launch-receipt.json",
        "guard.exitcode": root / "guard.exitcode",
        "launch-command.exitcode": root / "launch-command.exitcode",
    }


def launch_detached_observer(root, python, packet_script, guard_command,
                             *, popen=None, proc_root=Path("/proc")):
    """One-shot detached observer launch; no wait/retry on SSH disconnection."""
    root = Path(root)
    for name, path in {**_guarded_paths(root),
                       "guard-01": root / "guard-01",
                       "controlled-run-01": root / "controlled-run-01"}.items():
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    try:
        with (root / "observer.stdout").open("xb") as stdout, \
                (root / "observer.stderr").open("xb") as stderr:
            proc = (popen or subprocess.Popen)(
                [str(python), str(packet_script), "observe-remote",
                 "--root", str(root), "--python", str(python),
                 "--guard-command-json", json.dumps(guard_command)],
                cwd=str(root), stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, start_new_session=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
        ticks = process_start_ticks(proc.pid, proc_root)
    except Exception as exc:
        with (root / "observer.stderr").open("ab") as stream:
            stream.write(f"{type(exc).__name__}: {exc}\n".encode())
        with (root / "launch-command.exitcode").open("x", encoding="utf-8") as stream:
            stream.write("2\n")
        return {
            "status": "observer_spawn_failed_no_retry",
            "exception_type": type(exc).__name__, "exception": str(exc),
        }
    receipt = {
        "pid": proc.pid, "start_ticks": ticks,
        "command": [str(python), str(packet_script), "observe-remote"],
        "spawn_monotonic_s": time.monotonic(),
        "policy": "detached one-shot; connection loss never causes relaunch",
    }
    _exclusive_json(root / "observer-receipt.json", receipt)
    with (root / "launch-command.exitcode").open("x", encoding="utf-8") as stream:
        stream.write("0\n")
    return receipt


def run_one_shot_launch(command, evidence_dir, *, runner=None):
    """Issue exactly one remote launch call; disconnect/error never triggers retry."""
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=False)
    try:
        result = (runner or subprocess.run)(
            command, capture_output=True, check=False,
        )
        stdout, stderr, rc = result.stdout or b"", result.stderr or b"", result.returncode
    except Exception as exc:
        stdout = b""
        stderr = f"{type(exc).__name__}: {exc}".encode()
        rc = 255
    for suffix, data in (("stdout", stdout), ("stderr", stderr),
                         ("exitcode", f"{rc}\n".encode())):
        with (evidence_dir / f"launch.{suffix}").open("xb") as stream:
            stream.write(data)
    _exclusive_json(evidence_dir / "launch-command.json", {
        "argv": list(command),
        "attempt_count": 1,
        "retry": False,
        "remote_outcome_after_disconnect": "unknown until lifecycle query plus raw retrieval",
        "exitcode": rc,
    })
    return rc


def observe_guard(root, python, guard_command, *, popen=None, proc_root=Path("/proc"),
                  sleep=time.sleep, timeout_seconds=OBSERVER_WAIT_SECONDS):
    """Detached observer spawns guard exactly once and preserves its exit evidence."""
    root = Path(root)
    own_pid = os.getpid()
    own_ticks = process_start_ticks(own_pid, proc_root)
    _exclusive_json(root / "observer-identity.json", {
        "pid": own_pid, "start_ticks": own_ticks,
    })
    receipt_path = root / "observer-receipt.json"
    deadline = time.monotonic() + 5.0
    receipt = None
    while time.monotonic() < deadline:
        receipt = _json_file(receipt_path)
        if receipt is not None:
            break
        sleep(0.01)
    if (not isinstance(receipt, dict) or receipt.get("pid") != own_pid
            or receipt.get("start_ticks") != own_ticks):
        _exclusive_json(root / "observer-result.json", {
            "status": "uncertain_receipt_mismatch",
            "reason": "observer receipt missing or PID/start_ticks mismatch",
        })
        with (root / "observer.exitcode").open("x", encoding="utf-8") as stream:
            stream.write("2\n")
        return 2
    try:
        with (root / "guard.stdout").open("xb") as stdout, \
                (root / "guard.stderr").open("xb") as stderr:
            proc = (popen or subprocess.Popen)(
                guard_command, cwd=str(root), stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, start_new_session=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            guard_ticks = process_start_ticks(proc.pid, proc_root)
            _exclusive_json(root / "launch-receipt.json", {
                "pid": proc.pid, "start_ticks": guard_ticks,
                "command": list(guard_command),
                "parent_observer_pid": own_pid,
                "parent_observer_start_ticks": own_ticks,
            })
            try:
                guard_rc = proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                _exclusive_json(root / "observer-result.json", {
                    "status": "guard_wait_timeout_uncertain",
                    "guard_pid": proc.pid, "guard_start_ticks": guard_ticks,
                    "timeout_seconds": timeout_seconds,
                    "policy": "no kill, no retry; retrieve partial evidence",
                })
                with (root / "observer.exitcode").open("x", encoding="utf-8") as stream:
                    stream.write("124\n")
                return 124
        with (root / "guard.exitcode").open("x", encoding="utf-8") as stream:
            stream.write(f"{guard_rc}\n")
        _exclusive_json(root / "observer-result.json", {
            "status": "guard_exited",
            "guard_pid": proc.pid, "guard_start_ticks": guard_ticks,
            "guard_exitcode": guard_rc,
            "observer_pid": own_pid, "observer_start_ticks": own_ticks,
        })
        observer_rc = guard_rc if guard_rc != 0 else 0
    except Exception as exc:
        _exclusive_json(root / "observer-result.json", {
            "status": "observer_failure_uncertain",
            "exception_type": type(exc).__name__, "exception": str(exc),
        })
        observer_rc = 2
    with (root / "observer.exitcode").open("x", encoding="utf-8") as stream:
        stream.write(f"{observer_rc}\n")
    return observer_rc


def assess_yolo_lifecycle(root, *, proc_root, proc_observation,
                           guard_profile="legacy-v3"):
    """Run process checks only in an explicitly identified remote /proc namespace."""
    root = Path(root)
    context = dict(proc_observation) if isinstance(proc_observation, dict) else {}
    try:
        observed_at = datetime.fromisoformat(
            str(context.get("observed_at_utc", "")).replace("Z", "+00:00")
        )
        timestamp_valid = observed_at.tzinfo is not None
    except ValueError:
        timestamp_valid = False
    context_valid = (
        context.get("source") == "remote:/proc"
        and isinstance(context.get("host_identity"), str)
        and bool(context["host_identity"])
        and isinstance(context.get("pid_namespace"), str)
        and context["pid_namespace"].startswith("pid:[")
        and context.get("remote_host_expected") is True
        and timestamp_valid
    )
    if not context_valid:
        return {
            "classification": "UNKNOWN_BLOCKED",
            "scientific_pass": False,
            "retrieval_allowed": True,
            "uncertainties": [
                "remote /proc observation lacks explicit host, PID namespace, source or UTC timestamp"
            ],
            "proc_observation": context,
            "observed_process_identities": [],
            "note": "No process absence is inferred from a host-local or unlabelled /proc.",
        }
    expected_guard_sources = GUARD_PROFILES.get(guard_profile)
    if expected_guard_sources is None:
        return {
            "classification": "UNKNOWN_BLOCKED",
            "scientific_pass": False,
            "retrieval_allowed": True,
            "uncertainties": [f"guard profile is not in frozen allowlist: {guard_profile!r}"],
            "proc_observation": context,
            "observed_process_identities": [],
        }
    if guard_profile == "legacy-v3":
        helper = _reviewed_packet_helper()
        base = helper.assess_lifecycle(root, proc_root=proc_root)
    else:
        try:
            helper = _reviewed_packet_helper(guard_profile)
        except (OSError, RuntimeError, ValueError) as exc:
            return {
                "classification": "UNKNOWN_BLOCKED",
                "scientific_pass": False,
                "retrieval_allowed": True,
                "uncertainties": [
                    f"trusted lifecycle helper unavailable or invalid: {type(exc).__name__}"
                ],
                "proc_observation": context,
                "observed_process_identities": [],
            }
        base = helper.assess_lifecycle(
            root, proc_root=proc_root,
            expected_guard_sources=expected_guard_sources,
        )
    uncertainties = list(base["uncertainties"])
    receipt = _json_file(root / "observer-receipt.json")
    identity = _json_file(root / "observer-identity.json")
    result = _json_file(root / "observer-result.json")
    for name, value in (("observer receipt", receipt),
                        ("observer identity", identity),
                        ("observer result", result)):
        if value is None:
            uncertainties.append(f"{name} missing/unreadable")
    if isinstance(receipt, dict) and isinstance(identity, dict):
        if (receipt.get("pid"), receipt.get("start_ticks")) != (
                identity.get("pid"), identity.get("start_ticks")):
            uncertainties.append("observer receipt/identity PID or start_ticks mismatch")
    if isinstance(receipt, dict):
        observer_fields = (receipt.get("pid"), receipt.get("start_ticks"))
        if isinstance(identity, dict) and observer_fields != (
                identity.get("pid"), identity.get("start_ticks")):
            uncertainties.append("observer receipt identity does not match live observer record")
        observer_observation = helper._inspect_process(
            receipt.get("pid"), receipt.get("start_ticks"), proc_root,
        )
        if observer_observation["state"] != "absent":
            uncertainties.append(
                f"observer process state is not confirmed absent: {observer_observation['state']}"
            )
    else:
        observer_observation = None
    guard_receipt = _json_file(root / "launch-receipt.json")
    if isinstance(guard_receipt, dict) and isinstance(result, dict):
        if (guard_receipt.get("pid"), guard_receipt.get("start_ticks")) != (
                result.get("guard_pid"), result.get("guard_start_ticks")):
            uncertainties.append("guard receipt does not match observer result PID/start_ticks")
        if (guard_receipt.get("parent_observer_pid"),
                guard_receipt.get("parent_observer_start_ticks")) != (
                receipt.get("pid") if isinstance(receipt, dict) else None,
                receipt.get("start_ticks") if isinstance(receipt, dict) else None):
            uncertainties.append("guard/observer parent PID/start_ticks link mismatch")
    for name in ("launch-command.exitcode", "guard.exitcode", "observer.exitcode"):
        if not (root / name).is_file():
            uncertainties.append(f"{name} missing")
    classification = base["classification"]
    if uncertainties:
        classification = "UNKNOWN_BLOCKED"
    elif classification == "LIFECYCLE_CLEAN_UNREVIEWED":
        classification = "LIFECYCLE_CLEAN_UNREVIEWED"
    return {
        **base,
        "classification": classification,
        "scientific_pass": False,
        "uncertainties": uncertainties,
        "observer_receipt_identity_matches": (
            isinstance(receipt, dict) and isinstance(identity, dict)
            and (receipt.get("pid"), receipt.get("start_ticks"))
            == (identity.get("pid"), identity.get("start_ticks"))
        ),
        "observer_process_observation": observer_observation,
        "proc_observation": context,
        "proc_observations": [
            *base.get("observed_process_identities", []),
            *([{
                "role": "observer_process",
                **observer_observation,
            }] if observer_observation is not None else []),
        ],
        "guard_exitcode": (root / "guard.exitcode").read_text().strip()
        if (root / "guard.exitcode").is_file() else None,
        "observer_exitcode": (root / "observer.exitcode").read_text().strip()
        if (root / "observer.exitcode").is_file() else None,
        "note": "Lifecycle state is evidence only; never a scientific/accuracy PASS.",
    }


def validate_archived_remote_lifecycle(root, remote_assessment):
    """Validate archived receipt/status links without reading this host's /proc."""
    root = Path(root)
    uncertainties = []
    if not isinstance(remote_assessment, dict):
        return {
            "classification": "UNKNOWN_BLOCKED",
            "scientific_pass": False,
            "uncertainties": ["remote lifecycle assessment missing/unparseable"],
            "proc_observation": None,
        }
    context = remote_assessment.get("proc_observation")
    if not isinstance(context, dict):
        uncertainties.append("remote proc_observation metadata missing")
    else:
        try:
            observed_at = datetime.fromisoformat(
                str(context.get("observed_at_utc", "")).replace("Z", "+00:00")
            )
            timestamp_ok = observed_at.tzinfo is not None
        except ValueError:
            timestamp_ok = False
        if (context.get("source") != "remote:/proc"
                or not isinstance(context.get("host_identity"), str)
                or not context.get("host_identity")
                or not isinstance(context.get("pid_namespace"), str)
                or not context.get("pid_namespace", "").startswith("pid:[")
                or context.get("remote_host_expected") is not True
                or not timestamp_ok):
            uncertainties.append(
                "remote proc observation lacks verified source/host/namespace/timestamp"
            )

    observer_receipt = _json_file(root / "observer-receipt.json")
    observer_identity = _json_file(root / "observer-identity.json")
    observer_result = _json_file(root / "observer-result.json")
    guard_receipt = _json_file(root / "launch-receipt.json")
    guard_identity = _json_file(root / "guard-01/identity.json")
    guard_status = _json_file(root / "guard-01/status.json")
    for name, value in (
        ("observer receipt", observer_receipt),
        ("observer identity", observer_identity),
        ("observer result", observer_result),
        ("guard receipt", guard_receipt),
        ("guard identity", guard_identity),
        ("guard status", guard_status),
    ):
        if value is None:
            uncertainties.append(f"{name} missing/unreadable")

    if isinstance(observer_receipt, dict) and isinstance(observer_identity, dict):
        if (observer_receipt.get("pid"), observer_receipt.get("start_ticks")) != (
                observer_identity.get("pid"), observer_identity.get("start_ticks")):
            uncertainties.append("observer receipt/identity mismatch")
    if all(isinstance(x, dict) for x in
           (observer_receipt, observer_result, guard_receipt)):
        if (observer_result.get("observer_pid"), observer_result.get("observer_start_ticks")) != (
                observer_receipt.get("pid"), observer_receipt.get("start_ticks")):
            uncertainties.append("observer result does not link to observer receipt")
        if (observer_result.get("guard_pid"), observer_result.get("guard_start_ticks")) != (
                guard_receipt.get("pid"), guard_receipt.get("start_ticks")):
            uncertainties.append("observer result does not link to guard receipt")
        if (guard_receipt.get("parent_observer_pid"),
                guard_receipt.get("parent_observer_start_ticks")) != (
                observer_receipt.get("pid"), observer_receipt.get("start_ticks")):
            uncertainties.append("guard receipt parent does not link to observer receipt")
    if all(isinstance(x, dict) for x in (guard_receipt, guard_identity, guard_status)):
        guard_id = (guard_receipt.get("pid"), guard_receipt.get("start_ticks"))
        identity_id = (guard_identity.get("parent_pid"),
                       guard_identity.get("parent_start_ticks"))
        status_id = (guard_status.get("parent_pid"),
                     guard_status.get("parent_start_ticks"))
        if not (guard_id == identity_id == status_id):
            uncertainties.append("guard receipt/identity/status parent mismatch")
        if guard_identity.get("sources") != guard_status.get("sources"):
            uncertainties.append("guard identity/status source hash mismatch")
        if guard_status.get("sources") not in GUARD_PROFILES.values():
            uncertainties.append("archived safety sources differ from every frozen profile manifest")

    observations = remote_assessment.get("observed_process_identities")
    observations = observations if isinstance(observations, list) else []
    observed_by_role = {
        row.get("role"): row for row in observations if isinstance(row, dict)
    }
    expected = {}
    if isinstance(guard_receipt, dict):
        expected["receipt_guard_process"] = (
            guard_receipt.get("pid"), guard_receipt.get("start_ticks"),
        )
    if isinstance(guard_identity, dict):
        expected["guard_parent"] = (
            guard_identity.get("parent_pid"), guard_identity.get("parent_start_ticks"),
        )
    if isinstance(guard_status, dict):
        expected["status_guard_parent"] = (
            guard_status.get("parent_pid"), guard_status.get("parent_start_ticks"),
        )
        if guard_status.get("model_pid") is not None:
            expected["probe_model"] = (
                guard_status.get("model_pid"), guard_status.get("model_start_ticks"),
            )
        events = guard_status.get("events")
        if isinstance(events, list):
            for event in events:
                if isinstance(event, dict) and event.get("kind") == "SPAWN":
                    expected[f"worker:{event.get('role')}"] = (
                        event.get("pid"), event.get("start_ticks"),
                    )
    for role, identity in expected.items():
        observed = observed_by_role.get(role)
        if observed is None:
            uncertainties.append(f"remote process observation missing role {role}")
            continue
        if (observed.get("pid"), observed.get("start_ticks")) != identity:
            uncertainties.append(f"remote process observation identity mismatch for {role}")
        if observed.get("state") not in ("absent", "pid_reused_original_absent"):
            uncertainties.append(
                f"remote process {role} not confirmed absent: {observed.get('state')}"
            )
    observer_observation = remote_assessment.get("observer_process_observation")
    if isinstance(observer_receipt, dict):
        if not isinstance(observer_observation, dict):
            uncertainties.append("remote observer process observation missing")
        elif ((observer_observation.get("pid"), observer_observation.get("start_ticks"))
              != (observer_receipt.get("pid"), observer_receipt.get("start_ticks"))
              or observer_observation.get("state") not in ("absent", "pid_reused_original_absent")):
            uncertainties.append("remote observer process observation mismatch/not absent")

    if remote_assessment.get("classification") == "UNKNOWN_BLOCKED":
        uncertainties.append("remote lifecycle assessment is UNKNOWN_BLOCKED")
    if not remote_assessment.get("receipt_parent_identity_matches", False):
        uncertainties.append("remote assessment did not verify receipt/guard-parent identity")
    classification = (
        "UNKNOWN_BLOCKED" if uncertainties else
        "REMOTE_LIFECYCLE_OBSERVED_UNREVIEWED"
    )
    return {
        "classification": classification,
        "scientific_pass": False,
        "proc_observation": context,
        "remote_classification": remote_assessment.get("classification"),
        "remote_process_observations": observations,
        "uncertainties": uncertainties,
        "validation_source": "archived remote assessment + receipt/identity/status consistency only; local /proc not consulted",
    }


def build_lifecycle_command(host, remote_root, python, packet_script,
                            guard_profile="legacy-v3"):
    host = _valid_host(host)
    root = _valid_remote_root(remote_root)
    if guard_profile not in GUARD_PROFILES:
        raise ValueError(f"Unknown frozen guard profile: {guard_profile}")
    remote = " ".join((
        shlex.quote(str(python)), shlex.quote(str(packet_script)),
        "assess-remote", "--root", shlex.quote(root),
        "--guard-profile", shlex.quote(guard_profile),
    ))
    return [
        "ssh", *SSH_OPTIONS, host,
        "set -eu; export PYTHONDONTWRITEBYTECODE=1; exec " + remote,
    ]


def run_unconditional_retrieval(host, remote_root, python, packet_script,
                                destination, *, runner=None,
                                expected_paths=None, guard_profile="legacy-v3"):
    """Assess then always SCP the entire run tree; preserve per-command evidence."""
    host = _valid_host(host)
    root = _valid_remote_root(remote_root)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / "raw-snapshot"
    snapshot.mkdir(exist_ok=False)
    runner = runner or subprocess.run
    commands = [
        ("lifecycle", build_lifecycle_command(
            host, root, python, packet_script, guard_profile,
        )),
        ("retrieval", ["scp", "-r", *SSH_OPTIONS,
                       f"{host}:{root.rstrip('/')}/.",
                       str(snapshot) + "/"]),
    ]
    command_results = {}
    for label, argv in commands:
        try:
            outcome = runner(argv, capture_output=True, check=False)
            stdout = outcome.stdout or b""
            stderr = outcome.stderr or b""
            rc = outcome.returncode
        except Exception as exc:
            stdout = b""
            stderr = f"{type(exc).__name__}: {exc}".encode()
            rc = 255
        for suffix, data in (("stdout", stdout), ("stderr", stderr),
                             ("exitcode", f"{rc}\n".encode())):
            with (destination / f"{label}.{suffix}").open("xb") as stream:
                stream.write(data)
        command_results[label] = {
            "argv": argv, "exitcode": rc,
            "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
            "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
        }
    lifecycle_payload = _json_file(destination / "lifecycle.stdout")
    required = expected_paths or [
        "code/controlled_ncnn_baseline.py",
        "code/controlled_baseline_packet.py",
        "code/image.py",
        "code/safety_v3.py",
        "code/watchdog_v2.py",
        "input/current-45-image-manifest.json",
        "observer.stdout", "observer.stderr", "observer.exitcode",
        "observer-receipt.json", "observer-identity.json", "observer-result.json",
        "launch-command.exitcode", "launch-receipt.json",
        "guard.stdout", "guard.stderr", "guard.exitcode",
        "guard-01/identity.json", "guard-01/status.json",
        "guard-01/telemetry.jsonl", "guard-01/child.stdout",
        "guard-01/child.stderr", "controlled-run-01/run.json",
        "controlled-run-01/detections.jsonl",
    ]
    missing = []
    for relative in required:
        if not (snapshot / relative).is_file():
            missing.append(relative)
    manifest_path = snapshot / "input/current-45-image-manifest.json"
    if manifest_path.is_file():
        try:
            rows = json.loads(manifest_path.read_text())["images"]
            expected_raw = [f"controlled-run-01/raw_outputs/{i:02d}_{row['filename']}.npz"
                            for i, row in enumerate(rows, 1)]
            missing.extend(relative for relative in expected_raw
                           if not (snapshot / relative).is_file())
        except (OSError, ValueError, KeyError, TypeError):
            missing.append("input/current-45-image-manifest.json:valid-json")
    files = []
    if snapshot.is_dir():
        for path in sorted(snapshot.rglob("*")):
            if path.is_symlink():
                missing.append(f"{path.relative_to(snapshot)}:symlink")
            elif path.is_file():
                files.append({
                    "path": str(path.relative_to(snapshot)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                })
    # Never inspect host-local /proc for process IDs created on the remote
    # CM5. The remote lifecycle JSON is the only source of process observations;
    # local code checks only archived receipt/identity/status consistency.
    life_assessment = validate_archived_remote_lifecycle(
        snapshot, lifecycle_payload,
    )
    if lifecycle_payload is not None:
        _exclusive_json(destination / "lifecycle-assessment.remote.json",
                       lifecycle_payload)
    uncertain = bool(missing) or any(
        command_results[label]["exitcode"] != 0 for label in command_results
    ) or life_assessment.get("classification") == "UNKNOWN_BLOCKED"
    evidence_index = {
        "status": "UNKNOWN_BLOCKED" if uncertain else "RETRIEVED_UNREVIEWED",
        "scientific_pass": False,
        "lifecycle_command": command_results["lifecycle"],
        "retrieval_command": command_results["retrieval"],
        "retrieval_attempted_regardless_of_lifecycle_result": True,
        "lifecycle_stdout_json": lifecycle_payload,
        "lifecycle_assessment_from_archived_remote_observation": life_assessment,
        "missing_required_files": sorted(set(missing)),
        "files": files,
        "interpretation": "Missing or mismatched evidence is uncertainty, never PASS.",
    }
    _exclusive_json(destination / "raw-evidence-index.json", evidence_index)
    return evidence_index


def _remote_parser():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    preflight = sub.add_parser("preflight-remote")
    for name in ("repo-root", "model-dir", "images", "expected-images", "source-root",
                 "expected-manifest-sha256", "expected-source-hashes-json"):
        preflight.add_argument("--" + name, required=True)
    launch = sub.add_parser("launch-remote")
    launch.add_argument("--root", type=Path, required=True)
    launch.add_argument("--python", required=True)
    launch.add_argument("--repo-root", required=True)
    launch.add_argument("--model-dir", required=True)
    launch.add_argument("--images", required=True)
    launch.add_argument("--expected-images", required=True)
    launch.add_argument("--source-root", required=True)
    launch.add_argument("--expected-manifest-sha256", required=True)
    launch.add_argument("--expected-source-hashes-json", required=True)
    launch.add_argument("--guard-command-json", required=True)
    observe = sub.add_parser("observe-remote")
    observe.add_argument("--root", type=Path, required=True)
    observe.add_argument("--python", required=True)
    observe.add_argument("--guard-command-json", required=True)
    assess = sub.add_parser("assess-remote")
    assess.add_argument("--root", type=Path, required=True)
    assess.add_argument("--guard-profile", choices=tuple(GUARD_PROFILES),
                        default="legacy-v3")
    retrieve = sub.add_parser("retrieve")
    retrieve.add_argument("--host", required=True)
    retrieve.add_argument("--remote-root", required=True)
    retrieve.add_argument("--python", required=True)
    retrieve.add_argument("--packet-script", required=True)
    retrieve.add_argument("--destination", type=Path, required=True)
    retrieve.add_argument("--guard-profile", choices=tuple(GUARD_PROFILES),
                          default="legacy-v3")
    return parser


def _run_remote_action(argv):
    if argv and argv[0] == "launch-once":
        parser = argparse.ArgumentParser()
        parser.add_argument("action")
        parser.add_argument("--command-json", required=True)
        parser.add_argument("--evidence-dir", type=Path, required=True)
        args = parser.parse_args(argv)
        rc = run_one_shot_launch(
            json.loads(args.command_json), args.evidence_dir,
        )
        return 0 if rc == 0 else 2
    if argv and argv[0] in {
        "preflight-remote", "launch-remote", "observe-remote", "assess-remote",
    }:
        # Set this before any optional/dynamic project-helper import.
        sys.dont_write_bytecode = True
    args = _remote_parser().parse_args(argv)
    if args.action == "preflight-remote":
        outcome = verify_remote_preflight(
            repo_root=args.repo_root, model_dir=args.model_dir,
            images_dir=args.images, manifest_path=args.expected_images,
            source_root=args.source_root,
            expected_manifest_sha256=args.expected_manifest_sha256,
            expected_source_hashes=json.loads(args.expected_source_hashes_json),
        )
        print(json.dumps(outcome, sort_keys=True))
        return 0
    if args.action == "launch-remote":
        verify_remote_preflight(
            repo_root=args.repo_root, model_dir=args.model_dir,
            images_dir=args.images, manifest_path=args.expected_images,
            source_root=args.source_root,
            expected_manifest_sha256=args.expected_manifest_sha256,
            expected_source_hashes=json.loads(args.expected_source_hashes_json),
        )
        receipt = launch_detached_observer(
            args.root, args.python, Path(__file__).resolve(),
            json.loads(args.guard_command_json),
        )
        print(json.dumps({
            "status": "observer_detached_one_shot",
            "observer_pid": receipt["pid"],
            "observer_start_ticks": receipt["start_ticks"],
            "retry": False,
        }, sort_keys=True))
        return 0
    if args.action == "observe-remote":
        return observe_guard(
            args.root, args.python, json.loads(args.guard_command_json),
        )
    if args.action == "assess-remote":
        proc_root = remote_proc_root()
        result = assess_yolo_lifecycle(
            args.root, proc_root=proc_root,
            proc_observation=remote_proc_observation_context(proc_root=proc_root),
            guard_profile=args.guard_profile,
        )
        print(json.dumps(result, sort_keys=True))
        return 0 if result["classification"] != "UNKNOWN_BLOCKED" else 2
    if args.action == "retrieve":
        result = run_unconditional_retrieval(
            args.host, args.remote_root, args.python, args.packet_script,
            args.destination, guard_profile=args.guard_profile,
        )
        print(json.dumps(result, sort_keys=True))
        return 0 if result["status"] != "UNKNOWN_BLOCKED" else 2
    return 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_host(host):
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9_.@-]+", host):
        raise ValueError("Explicit safe SSH host/alias required")
    return host


def _valid_remote_root(root):
    root = str(root)
    if (not root.startswith("/home/admin/projects/")
            or not re.fullmatch(r"/[A-Za-z0-9_./-]+", root)
            or ".." in Path(root).parts):
        raise ValueError("Remote run root must be a safe new /home/admin/projects path")
    return root


def build_packet(*, host, remote_root, local_run_dir, harness, image_helper,
                 safety_v3, watchdog_v2, expected_images, run_id,
                 reviewed_m43_helper=None, guard_profile="legacy-v3",
                 safety_v4=None, watchdog_v3=None, throttle_sysfs_helper=None,
                 reviewed_m43_profile_helper=None):
    """Return reviewable argv vectors and fixed artifact identities; execute nothing."""
    host = _valid_host(host)
    remote_root = _valid_remote_root(remote_root)
    run_id = str(run_id)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", run_id):
        raise ValueError("run_id must be a short safe identifier")
    local_run_dir = Path(local_run_dir).resolve()
    harness, image_helper = Path(harness).resolve(), Path(image_helper).resolve()
    if guard_profile not in GUARD_PROFILES:
        raise ValueError(f"Unknown frozen guard profile: {guard_profile}")
    if guard_profile == "current-history-cpufreq-v1":
        if not all((safety_v4, watchdog_v3, safety_v3, throttle_sysfs_helper)):
            raise ValueError("current-history-cpufreq-v1 requires all versioned sources")
        safety_script = Path(safety_v4).resolve()
        watchdog_script = Path(watchdog_v3).resolve()
        guard_sources = {
            "safety_v5.py": safety_script,
            "watchdog_v4.py": watchdog_script,
            "watchdog_v3.py": Path(safety_v3).resolve(),
            "throttle_sysfs_policy_v1.py": Path(throttle_sysfs_helper).resolve(),
        }
        safety_entrypoint = "safety_v5.py"
    elif guard_profile == "throttle-parser-v1":
        if not all((safety_v4, watchdog_v3, throttle_sysfs_helper)):
            raise ValueError("throttle-parser-v1 requires all three versioned sources")
        safety_script = Path(safety_v4).resolve()
        watchdog_script = Path(watchdog_v3).resolve()
        throttle_helper = Path(throttle_sysfs_helper).resolve()
        guard_sources = {
            "safety_v4.py": safety_script,
            "watchdog_v3.py": watchdog_script,
            "throttle_sysfs_hex_v1.py": throttle_helper,
        }
        safety_entrypoint = "safety_v4.py"
    else:
        safety_script = Path(safety_v3).resolve()
        watchdog_script = Path(watchdog_v2).resolve()
        guard_sources = {
            "safety_v3.py": safety_script,
            "watchdog_v2.py": watchdog_script,
        }
        safety_entrypoint = "safety_v3.py"
    expected_images = Path(expected_images).resolve()
    if reviewed_m43_helper is None:
        reviewed_m43_helper = (
            Path(__file__).resolve().parents[1] / "m4" / "m43_conv_kernel_packet.py"
        )
    reviewed_m43_helper = Path(reviewed_m43_helper).resolve()
    if guard_profile in ("throttle-parser-v1", "current-history-cpufreq-v1"):
        if reviewed_m43_profile_helper is None:
            reviewed_m43_profile_helper = (
                Path(__file__).resolve().with_name(
                    GUARD_PROFILE_HELPERS[guard_profile]["filename"],
                )
            )
        reviewed_m43_profile_helper = Path(reviewed_m43_profile_helper).resolve()
    sources = {
        "controlled_ncnn_baseline.py": harness,
        "controlled_baseline_packet.py": Path(__file__).resolve(),
        "m43_conv_kernel_packet.py": reviewed_m43_helper,
        "image.py": image_helper,
        **guard_sources,
    }
    if guard_profile in ("throttle-parser-v1", "current-history-cpufreq-v1"):
        sources[GUARD_PROFILE_HELPERS[guard_profile]["filename"]] = (
            reviewed_m43_profile_helper
        )
    if guard_profile == "current-history-cpufreq-v1":
        lifecycle_v1 = Path(__file__).resolve().with_name(
            "m43_conv_kernel_packet_guard_profiles_v1.py",
        )
        if sha256_file(lifecycle_v1) != (
                "a9ae97d2b1efb92991886f789c28b33d51dbd01e9fb0ea67b2018bb90b907bd6"):
            raise ValueError("Frozen lifecycle v1 dependency hash mismatch")
        sources[lifecycle_v1.name] = lifecycle_v1
    source_rows = {}
    for name, path in sources.items():
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Source must be a regular nonsymlink file: {path}")
        actual = sha256_file(path)
        profile_helper = GUARD_PROFILE_HELPERS.get(guard_profile)
        if (profile_helper and name == profile_helper["filename"]
                and actual != profile_helper["sha256"]):
            raise ValueError("Frozen lifecycle helper hash mismatch")
        frozen_profile = GUARD_PROFILES[guard_profile]
        if name in frozen_profile and actual != frozen_profile[name]:
            raise ValueError(f"Frozen safety source hash mismatch: {name}")
        if name == "image.py" and actual != EXPECTED_IMAGE_HELPER_SHA256:
            raise ValueError("Image helper differs from exact reviewed snapshot hash")
        source_rows[name] = {"local_path": str(path), "sha256": actual,
                             "bytes": path.stat().st_size}
    if not expected_images.is_file() or expected_images.is_symlink():
        raise ValueError("Expected-image manifest must be a regular nonsymlink file")
    expected_payload = json.loads(expected_images.read_text(encoding="utf-8"))
    if len(expected_payload.get("images", [])) != 45:
        raise ValueError("Expected-image manifest must contain exactly 45 identities")
    expected_sha = sha256_file(expected_images)
    image_rows = expected_payload["images"]
    names = [row.get("filename") if isinstance(row, dict) else None for row in image_rows]
    if (names != sorted(names) or len(set(names)) != 45
            or any(not isinstance(row, dict)
                   or not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", ""))
                   or not isinstance(row.get("filename"), str)
                   or Path(row["filename"]).name != row["filename"]
                   or Path(row["filename"]).suffix.lower() not in (".jpg", ".jpeg", ".png")
                   for row in image_rows)):
        raise ValueError("Invalid filename/hash in image manifest")
    source_hashes = {name: row["sha256"] for name, row in source_rows.items()}
    manifest_sha = expected_sha
    remote_packet = remote_code = f"{remote_root}/code/controlled_baseline_packet.py"
    remote_code = f"{remote_root}/code"

    remote_guard = f"{remote_root}/guard-01"
    remote_run = f"{remote_root}/controlled-run-01"
    remote_input = f"{remote_root}/input"
    remote_manifest = f"{remote_input}/current-45-image-manifest.json"
    local_retrieval = local_run_dir / "retrieved"
    if local_retrieval.exists():
        raise FileExistsError(local_retrieval)

    setup_remote = (
        f"set -eu; FREE=$(df -B1 --output=avail /home/admin/projects | tail -n 1); "
        f"test \"$FREE\" -ge {MIN_FREE_BYTES}; "
        f"test ! -e {shlex.quote(remote_root)}; "
        f"mkdir {shlex.quote(remote_root)}; "
        f"mkdir {shlex.quote(remote_code)} {shlex.quote(remote_input)}"
    )
    setup = ["ssh", *SSH_OPTIONS, host, setup_remote]
    source_copy = [
        "scp", *SSH_OPTIONS, *[str(path) for path in sources.values()],
        f"{host}:{remote_code}/",
    ]
    manifest_copy = [
        "scp", *SSH_OPTIONS, str(expected_images),
        f"{host}:{remote_manifest}",
    ]
    code_lines = "\n".join(f"{row['sha256']}  {name}" for name, row in source_rows.items())
    model_lines = "\n".join(
        f"{digest}  {REMOTE_MODEL}/{name}" for name, digest in MODEL_HASHES.items()
    )
    verify_remote = (
        f"set -eu; cd {shlex.quote(remote_code)}; "
        f"printf '%s\\n' {shlex.quote(code_lines)} | sha256sum --check -; "
        f"printf '%s\\n' {shlex.quote(model_lines)} | sha256sum --check -; "
        f"test \"$(sha256sum {shlex.quote(remote_manifest)} | cut -d ' ' -f 1)\" = {expected_sha}"
    )
    verify = ["ssh", *SSH_OPTIONS, host, verify_remote]
    preflight_args = [
        "--repo-root", REMOTE_REPO, "--model-dir", REMOTE_MODEL,
        "--images", REMOTE_IMAGES, "--expected-images", remote_manifest,
        "--source-root", remote_code, "--expected-manifest-sha256", manifest_sha,
        "--expected-source-hashes-json", json.dumps(source_hashes, sort_keys=True),
    ]
    preflight_shell = " ".join((
        "set -eu", "&&", "PYTHONDONTWRITEBYTECODE=1",
        shlex.quote(REMOTE_PYTHON), shlex.quote(remote_packet),
        "preflight-remote", *[shlex.quote(x) for x in preflight_args],
    ))
    preflight = ["ssh", *SSH_OPTIONS, host, preflight_shell]
    guard_command = [
        REMOTE_PYTHON, f"{remote_code}/{safety_entrypoint}", "--mode", "model",
        "--output", remote_guard, "--",
        REMOTE_PYTHON, f"{remote_code}/controlled_ncnn_baseline.py", "run",
        "--model-dir", REMOTE_MODEL, "--images", REMOTE_IMAGES,
        "--expected-images", remote_manifest, "--output", remote_run,
        "--repo-root", REMOTE_REPO,
    ]
    launch_shell = " ".join((
        "set -eu", "&&", "PYTHONDONTWRITEBYTECODE=1",
        shlex.quote(REMOTE_PYTHON), shlex.quote(remote_packet),
        "launch-remote", "--root", shlex.quote(remote_root),
        "--python", shlex.quote(REMOTE_PYTHON),
        *[shlex.quote(x) for x in preflight_args],
        "--guard-command-json", shlex.quote(json.dumps(guard_command)),
    ))
    launch = ["ssh", *SSH_OPTIONS, host, launch_shell]
    lifecycle = build_lifecycle_command(
        host, remote_root, REMOTE_PYTHON, remote_packet, guard_profile,
    )
    retrieval_scp = [
        "scp", "-r", *SSH_OPTIONS, f"{host}:{remote_root}/.",
        str(local_retrieval / "raw-snapshot") + "/",
    ]
    retrieval_executor = [
        "PYTHONDONTWRITEBYTECODE=1", sys.executable,
        str(Path(__file__).resolve()), "retrieve",
        "--host", host, "--remote-root", remote_root,
        "--python", REMOTE_PYTHON, "--packet-script", remote_packet,
        "--destination", str(local_retrieval), "--guard-profile", guard_profile,
    ]
    return {
        "status": "plan_only_not_executed",
        "host": host,
        "remote_root": remote_root,
        "run_id": run_id,
        "remote_paths": {
            "code": remote_code, "input_manifest": remote_manifest,
            "guard_output": remote_guard, "baseline_output": remote_run,
            "model_dir_existing_read_only": REMOTE_MODEL,
            "images_dir_existing_read_only": REMOTE_IMAGES,
        },
        "local_retrieval_destination": str(local_retrieval),
        "sources": source_rows,
        "expected_image_manifest": {
            "path": str(expected_images), "sha256": expected_sha,
            "count": len(image_rows),
            "warning": "hashes describe current files, not historical input bytes",
        },
        "expected_image_helper_sha256": EXPECTED_IMAGE_HELPER_SHA256,
        "preflight_source_hashes": source_hashes,
        "model_fixed_hashes": MODEL_HASHES,
        "source_deploy_commands": [setup, source_copy, manifest_copy, verify],
        "prelaunch_hash_and_image_check": preflight,
        "launch_is_detached_one_shot": True,
        "launch_disconnect_policy": "observer receipt is written before launcher exits; never relaunch on SSH disconnect, timeout or missing receipt",
        "observer_contract": {
            "observer_receipt": "observer-receipt.json with PID and /proc start_ticks",
            "guard_receipt": "launch-receipt.json with safety-v3 PID and start_ticks",
            "guard_identity_link": "guard-01/identity.json and status.json parent PID/start_ticks must equal launch-receipt.json",
            "model_worker_identity_link": "guard status model PID/start_ticks and sensor/logger SPAWN identities assessed with reviewed M4.3 helper",
            "observer_logs": ["observer.stdout", "observer.stderr", "observer.exitcode", "observer-result.json"],
            "guard_logs": ["guard.stdout", "guard.stderr", "guard.exitcode"],
            "timeout_seconds": OBSERVER_WAIT_SECONDS,
            "timeout_behavior": "record uncertainty; no kill and no retry",
        },
        "local_retrieval_setup": {
            "precondition": ["test", "!", "-e", str(local_retrieval)],
            "argv": ["mkdir", str(local_retrieval)],
        },
        "lifecycle_assessment_command": lifecycle,
        "unconditional_retrieval_command": retrieval_scp,
        "retrieval_executor_command": retrieval_executor,
        "launch_executor_command": [
            "PYTHONDONTWRITEBYTECODE=1", sys.executable,
            str(Path(__file__).resolve()), "launch-once",
            "--command-json", json.dumps(launch),
            "--evidence-dir", str(local_run_dir / "launch-observer"),
        ],
        "retrieval_contract": {
            "order": ["lifecycle assessment with independent raw stdout/stderr/exitcode",
                      "unconditional recursive retrieval regardless of lifecycle result",
                      "hash every retrieved file and report missing required paths"],
            "log_files": ["lifecycle.stdout", "lifecycle.stderr", "lifecycle.exitcode",
                          "retrieval.stdout", "retrieval.stderr", "retrieval.exitcode"],
            "missing_status_interpretation": "UNKNOWN_BLOCKED; never PASS; raw retrieval still attempted",
        },
        "launch_command": launch,
        "post_launch_model_hash_recheck": [
            "ssh", *SSH_OPTIONS, host,
            f"printf '%s\\n' {shlex.quote(model_lines)} | sha256sum --check -",
        ],
        "retrieval_commands": {"lifecycle": lifecycle, "unconditional_scp": retrieval_scp},
        "guard_contract": {
            "profile": guard_profile,
            "frozen_source_manifest": frozen_profile,
            "source_hashes": {name: source_rows[name]["sha256"] for name in frozen_profile},
            "lifecycle_helper": (
                {
                    "filename": GUARD_PROFILE_HELPERS[guard_profile]["filename"],
                    "sha256": GUARD_PROFILE_HELPERS[guard_profile]["sha256"],
                }
                if GUARD_PROFILE_HELPERS[guard_profile] else None
            ),
            "throttle_abi": (
                "[0-9a-f]{1,8}\\n; exact ASCII lowercase hex plus required LF"
                if guard_profile in ("throttle-parser-v1", "current-history-cpufreq-v1") else None
            ),
            "throttle_raw_capture_cap_bytes": (
                64 if guard_profile in ("throttle-parser-v1", "current-history-cpufreq-v1") else None
            ),
            "throttle_cap_semantics": (
                "single read up to 64 bytes; cap-filled means possibly truncated, "
                "raw prefix only, parsed UNKNOWN/abort"
                if guard_profile in ("throttle-parser-v1", "current-history-cpufreq-v1") else None
            ),
            "current_warning_mask": (
                "0x0000000f; any set current bit aborts"
                if guard_profile == "current-history-cpufreq-v1" else None
            ),
            "historical_warning_mask": (
                "0x000f0000; descriptive/archive only; never a clean-power claim"
                if guard_profile == "current-history-cpufreq-v1" else None
            ),
            "unexpected_mask": (
                "value & ~0x000f000f => UNKNOWN/ABORT"
                if guard_profile == "current-history-cpufreq-v1" else None
            ),
            "cpu_frequency": (
                {
                    "path": "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
                    "required": True,
                    "unit": "kHz",
                    "max_age_ms": 100,
                    "minimum_threshold": None,
                    "missing_or_invalid": "UNKNOWN/ABORT",
                    "health_claim": False,
                }
                if guard_profile == "current-history-cpufreq-v1" else None
            ),
            "power_observability_limit": (
                "cached GET_THROTTLED can miss transient current flags between reads; "
                "history is asynchronous; no power-clean claim"
                if guard_profile == "current-history-cpufreq-v1" else None
            ),
            "safety_v3_sha256": (
                frozen_profile["safety_v3.py"]
                if guard_profile == "legacy-v3" else None
            ),
            "watchdog_v2_sha256": (
                frozen_profile["watchdog_v2.py"]
                if guard_profile == "legacy-v3" else None
            ),
            "preflight_temperature_c_strictly_below": 75,
            "abort_temperature_c_at_or_above": 85,
            "abort_on_missing_sensor": True,
            "abort_stale_ms_over": 100,
            "abort_nonzero_readable_throttle": (
                guard_profile != "current-history-cpufreq-v1"
            ),
            "abort_current_warning_bits": guard_profile == "current-history-cpufreq-v1",
            "history_only_is_power_clean": False,
            "abort_unexpected_throttle_bits": guard_profile == "current-history-cpufreq-v1",
            "rpc_timeout_ms": 50,
            "worker_startup_ceiling_s": 2,
            "model_deadline_s_including_initialization_and_cleanup": 120,
            "retries": 0,
        },
        "run_contract": {
            "image_size_px": 640,
            "confidence_threshold": 0.25,
            "classwise_nms_iou": 0.45,
            "warmup_runs": 3,
            "warmup_input": "each input is an all-zero float32 tensor [3,640,640]",
            "warmup_zero_float32_shape": [3, 640, 640],
            "warmup_forwards": 3, "measured_images": 45,
            "total_forwards": 48, "threads": 4,
            "raw_output_limit_bytes": 256 * 1024**2,
            "remote_free_space_reserve_bytes": MIN_FREE_BYTES,
            "requested_ncnn_options": {
                "num_threads": 4,
                "use_fp16_storage": True,
                "use_fp16_packed": True,
                "use_fp16_arithmetic": True,
                "use_int8_inference": True,
                "use_vulkan_compute": False,
                "use_packing_layout": True,
                "use_winograd_convolution": True,
                "use_sgemm_convolution": True,
            },
            "options_source": {
                "snapshot_runtime_version": "1.0.20260526",
                "basis": "bare-Net options read from prep snapshot and explicitly set/read back",
                "precision_proof": False,
            },
            "model_transfer": "none; use existing remote model read-only",
            "precision_label": "NCNN backend-specific; weight precision unknown",
        },
        "command_evidence_policy": {
            "deployment_steps": [
                "deploy-01.stdout", "deploy-01.stderr", "deploy-01.exitcode",
                "deploy-02.stdout", "deploy-02.stderr", "deploy-02.exitcode",
                "deploy-03.stdout", "deploy-03.stderr", "deploy-03.exitcode",
                "deploy-04.stdout", "deploy-04.stderr", "deploy-04.exitcode",
            ],
            "launch_local": "launch.stdout/stderr/exitcode and launch-command.json",
            "retrieval_local": ["lifecycle.stdout", "lifecycle.stderr", "lifecycle.exitcode",
                                "retrieval.stdout", "retrieval.stderr", "retrieval.exitcode"],
            "policy": "each step is one-shot; preserve exact argv, output streams and exit code; no retry",
        },
        "no_command_executed": True,
        "pid_evidence_policy": (
            "safety_v3 identity/status and model child PID/start_ticks are required; "
            "review child exit/cleanup evidence before analysis; do not kill or retry manually"
        ),
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    remote_actions = {
        "preflight-remote", "launch-remote", "observe-remote",
        "assess-remote", "retrieve", "launch-once",
    }
    if argv and argv[0] in remote_actions:
        return _run_remote_action(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="drone")
    parser.add_argument("--remote-root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--local-run-dir", type=Path, required=True)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--image-helper", type=Path, required=True)
    parser.add_argument("--safety-v3", type=Path, required=True)
    parser.add_argument("--watchdog-v2", type=Path, required=True)
    parser.add_argument("--guard-profile", choices=tuple(GUARD_PROFILES), default="legacy-v3")
    parser.add_argument("--safety-v4", type=Path)
    parser.add_argument("--watchdog-v3", type=Path)
    parser.add_argument("--throttle-sysfs-helper", type=Path)
    parser.add_argument("--reviewed-m43-profile-helper", type=Path)
    parser.add_argument("--expected-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    packet = build_packet(
        host=args.host, remote_root=args.remote_root,
        local_run_dir=args.local_run_dir, harness=args.harness,
        image_helper=args.image_helper, safety_v3=args.safety_v3,
        watchdog_v2=args.watchdog_v2, expected_images=args.expected_images,
        run_id=args.run_id, guard_profile=args.guard_profile,
        safety_v4=args.safety_v4, watchdog_v3=args.watchdog_v3,
        throttle_sysfs_helper=args.throttle_sysfs_helper,
        reviewed_m43_profile_helper=args.reviewed_m43_profile_helper,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(packet, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"packet_path": str(output), "status": packet["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
