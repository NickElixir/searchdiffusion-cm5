#!/usr/bin/env python3
"""Host/CM5 stdlib packet helpers; no network action unless explicitly requested."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path


SSH_OPTIONS = [
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
    "-o", "ConnectionAttempts=1", "-o", "StrictHostKeyChecking=yes",
    "-o", "UpdateHostKeys=no",
]
EXPECTED_GUARD_SOURCES = {
    "safety_v3.py": "ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900",
    "watchdog_v2.py": "24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf",
}


def _validate_host_root(host, remote_root):
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9_.@-]+", host):
        raise ValueError("An explicit safe SSH host/alias is required")
    root = str(remote_root)
    if not root.startswith("/") or not re.fullmatch(r"/[A-Za-z0-9_./-]+", root):
        raise ValueError("remote_root must be absolute and contain only safe path characters")
    return root


def build_deployment_commands(host, remote_root, guard, watchdog, runner, helper,
                              fp32, candidate, input_npz, graph_audit, sums):
    """Build (do not execute) explicit-host exclusive deployment argv vectors."""
    root = _validate_host_root(host, remote_root)
    remote_setup = f"set -eu; test ! -e {shlex.quote(root)}; " \
                   f"mkdir {shlex.quote(root)}; mkdir {shlex.quote(root + '/artifacts')}"
    setup = ["ssh", *SSH_OPTIONS, host, remote_setup]
    remote_root_target = f"{host}:{root}/"
    remote_artifact_target = f"{host}:{root}/artifacts/"
    sources = [str(guard), str(watchdog), str(runner), str(helper)]
    source_deploy = ["scp", *SSH_OPTIONS, *sources, remote_root_target]
    artifacts = [str(fp32), str(candidate), str(input_npz), str(graph_audit)]
    artifact_deploy = ["scp", *SSH_OPTIONS, *artifacts, remote_artifact_target]
    sums_deploy = ["scp", *SSH_OPTIONS, str(sums), f"{host}:{root}/SHA256SUMS"]
    verify = ["ssh", *SSH_OPTIONS, host,
              f"set -eu; cd {shlex.quote(root)}; sha256sum --check SHA256SUMS"]
    return [setup, source_deploy, artifact_deploy, sums_deploy, verify]


def default_deployment_commands(host, remote_root, repo_root):
    repo = Path(repo_root)
    return build_deployment_commands(
        host, remote_root,
        "/tmp/opencode/m42-safety-v3-20261115-c68e/safety_v3.py",
        "/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py",
        repo / "scripts/m4/m43_conv_kernel_remote.py",
        repo / "scripts/m4/m43_conv_kernel_packet.py",
        repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_fp32.onnx",
        repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_dynamic_qint8.onnx",
        repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/input.npz",
        repo / "results/m4/m43-kernelprobe-host-20261115-mluna-03/graph-audit.json",
        repo / "docs/m4/m43-cm5-SHA256SUMS-20261115.txt",
    )


def verify_local_manifest(repo_root):
    repo = Path(repo_root)
    manifest_path = repo / "docs/m4/m43-cm5-SHA256SUMS-20261115.txt"
    expected_paths = {
        "safety_v3.py": Path("/tmp/opencode/m42-safety-v3-20261115-c68e/safety_v3.py"),
        "watchdog_v2.py": Path("/tmp/opencode/m42-safety-v2-20261115-d93f/watchdog_v2.py"),
        "m43_conv_kernel_remote.py": repo / "scripts/m4/m43_conv_kernel_remote.py",
        "m43_conv_kernel_packet.py": repo / "scripts/m4/m43_conv_kernel_packet.py",
        "artifacts/tiny_conv_fp32.onnx": repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_fp32.onnx",
        "artifacts/tiny_conv_dynamic_qint8.onnx": repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/tiny_conv_dynamic_qint8.onnx",
        "artifacts/input.npz": repo / "results/m4/m43-kernelprobe-host-20261115-mluna-02/probe/input.npz",
        "artifacts/graph-audit.json": repo / "results/m4/m43-kernelprobe-host-20261115-mluna-03/graph-audit.json",
    }
    manifest = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.strip()
        if relative in manifest or len(digest) != 64:
            raise ValueError("Invalid/duplicate deployment manifest row")
        manifest[relative] = digest
    if set(manifest) != set(expected_paths):
        raise ValueError("Deployment manifest does not match exact packet allowlist")
    actual = {}
    for relative, path in expected_paths.items():
        h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if h != manifest[relative]:
            raise ValueError(f"Local deployment hash mismatch: {relative}")
        actual[relative] = h
    return actual


def verify_deployed_manifest(root):
    root = Path(root)
    expected = {
        "safety_v3.py": "ccd4293a0d596e77c8d0c92a8b7dc92de33da68da57476b871071f4e4ed7d900",
        "watchdog_v2.py": "24152ddf150fdcb60d7ffbb32bc35f0a490c2cf343bf7459bc6892544c30b7cf",
        "m43_conv_kernel_remote.py": None,
        "m43_conv_kernel_packet.py": None,
        "artifacts/tiny_conv_fp32.onnx": "7a68db27ac79a85ed6eb35adacc56bc9aca16f0ce6f0bf99b6a46922d3d37703",
        "artifacts/tiny_conv_dynamic_qint8.onnx": "c4bc7a51aee831356d9fa5822b991c1f354c774931e9cd5b9521b1378d2aba9b",
        "artifacts/input.npz": "e268dd8aba08d543dcb620219f023d76dd60e90fbb91451023d5b33b2d106bb3",
        "artifacts/graph-audit.json": "24ed71d0994443a0ed6c80e3b1ffdb59597522a43978c345244d8d78b798df76",
    }
    manifest = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.strip()
        if relative in manifest or len(digest) != 64:
            raise ValueError("Invalid deployed SHA256SUMS")
        manifest[relative] = digest
    if set(manifest) != set(expected):
        raise ValueError("Deployed manifest allowlist mismatch")
    for relative, expected_digest in expected.items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != manifest[relative] or (
            expected_digest is not None and actual != expected_digest
        ):
            raise ValueError(f"Deployed file hash mismatch: {relative}")
    return manifest


def process_start_ticks(pid, proc_root=Path("/proc")):
    fields = (Path(proc_root) / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return fields[19]


def launch_guard(root, python, *, popen=None, wait_timeout=120,
                 proc_root=Path("/proc")):
    """One detached safety-wrapper launch; no retries and no inference loop."""
    root = Path(root)
    verify_deployed_manifest(root)
    for name in ("guard-01", "remote-results-01", "launch.stdout",
                 "launch.stderr", "launch.exitcode", "launch-receipt.json"):
        if (root / name).exists():
            raise FileExistsError(root / name)
    command = [
        str(python), str(root / "safety_v3.py"), "--mode", "model",
        "--output", str(root / "guard-01"), "--",
        str(python), str(root / "m43_conv_kernel_remote.py"),
        "--fp32", str(root / "artifacts/tiny_conv_fp32.onnx"),
        "--candidate", str(root / "artifacts/tiny_conv_dynamic_qint8.onnx"),
        "--input", str(root / "artifacts/input.npz"),
        "--graph-info", str(root / "artifacts/graph-audit.json"),
        "--output", str(root / "remote-results-01"),
        "--expected-fp32", "7a68db27ac79a85ed6eb35adacc56bc9aca16f0ce6f0bf99b6a46922d3d37703",
        "--expected-candidate", "c4bc7a51aee831356d9fa5822b991c1f354c774931e9cd5b9521b1378d2aba9b",
        "--expected-input", "e268dd8aba08d543dcb620219f023d76dd60e90fbb91451023d5b33b2d106bb3",
        "--expected-graph-info", "24ed71d0994443a0ed6c80e3b1ffdb59597522a43978c345244d8d78b798df76",
    ]
    # Reserve all artifacts before spawn; exclusive opens prevent clobbering.
    with (root / "launch.stdout").open("xb") as stdout, \
            (root / "launch.stderr").open("xb") as stderr, \
            (root / "launch-receipt.json").open("x", encoding="utf-8") as receipt:
        import os
        import sys
        import time
        import subprocess as sp
        start = time.monotonic()
        spawn = popen or sp.Popen
        proc = spawn(command, cwd=root, stdin=sp.DEVNULL, stdout=stdout, stderr=stderr,
                     start_new_session=True,
                     env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        start_ticks = process_start_ticks(proc.pid, proc_root)
        json.dump({
            "pid": proc.pid, "start_ticks": start_ticks,
            "command": command, "spawn_monotonic_s": start,
            "python": sys.version,
        }, receipt, sort_keys=True)
        receipt.flush()
        os.fsync(receipt.fileno())
        try:
            returncode = proc.wait(timeout=wait_timeout)
        except sp.TimeoutExpired:
            # Do not kill/retry. Guard owns its bounded cleanup; retrieval records uncertainty.
            return 124
    with (root / "launch.exitcode").open("x", encoding="utf-8") as stream:
        stream.write(f"{returncode}\n")
        stream.flush()
    return returncode


def build_launch_command(host, remote_root, python):
    root = _validate_host_root(host, remote_root)
    remote = "set -eu; cd " + shlex.quote(root) + "; " + " ".join((
        shlex.quote(str(python)), shlex.quote(root + "/m43_conv_kernel_packet.py"),
        "launch-remote", "--root", shlex.quote(root), "--python",
        shlex.quote(str(python)),
    ))
    return ["ssh", *SSH_OPTIONS, host, remote]


def run_launch_remote(host, remote_root, python, local_log_dir, runner=None):
    """One remote launch observer; preserve command streams/status, never retry."""
    _validate_host_root(host, remote_root)
    local_log_dir = Path(local_log_dir)
    local_log_dir.mkdir(parents=True, exist_ok=False)
    command = build_launch_command(host, remote_root, python)
    runner = runner or subprocess.run
    try:
        result = runner(command, capture_output=True, check=False)
        stdout, stderr, rc = result.stdout or b"", result.stderr or b"", result.returncode
    except Exception as error:
        stdout, stderr, rc = b"", f"{type(error).__name__}: {error}".encode(), 255
    for name, data in (
        ("observer.stdout", stdout), ("observer.stderr", stderr),
        ("observer.exitcode", f"{rc}\n".encode()),
    ):
        with (local_log_dir / name).open("xb") as stream:
            stream.write(data)
    return rc


def execute_deployment(host, remote_root, repo_root, *, execute=False, runner=None):
    if execute is not True:
        raise PermissionError("Deployment requires explicit --execute authorization")
    verify_local_manifest(repo_root)
    commands = default_deployment_commands(host, remote_root, repo_root)
    run_command_vectors(commands, runner=runner)
    return commands


def run_command_vectors(commands, runner=None):
    """Execute argv vectors without a shell; injectable runner keeps tests offline."""
    runner = runner or subprocess.run
    for command in commands:
        runner(command, check=True)


def build_lifecycle_command(host, remote_root, python, helper):
    root = _validate_host_root(host, remote_root)
    remote = "set -eu; " + " ".join((
        "cd", shlex.quote(root), "&&", shlex.quote(str(python)),
        shlex.quote(str(helper)), "assess", "--root", shlex.quote(root),
    ))
    return ["ssh", *SSH_OPTIONS, host, remote]


def build_raw_retrieval_command(host, remote_root, local_snapshot):
    root = _validate_host_root(host, remote_root)
    return ["scp", *SSH_OPTIONS, "-r",
            f"{host}:{root.rstrip('/')}/.",
            str(Path(local_snapshot)) + "/"]


def run_retrieval(host, remote_root, python, helper, destination, runner=None):
    """Read-only lifecycle query then unconditional raw copy into a new local path."""
    _validate_host_root(host, remote_root)
    runner = runner or subprocess.run
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / "raw-snapshot"
    snapshot.mkdir(exist_ok=False)
    lifecycle_cmd = build_lifecycle_command(host, remote_root, python, helper)
    try:
        lifecycle = runner(lifecycle_cmd, capture_output=True, check=False)
        lifecycle_stdout = lifecycle.stdout or b""
        lifecycle_stderr = lifecycle.stderr or b""
        lifecycle_rc = lifecycle.returncode
    except Exception as error:
        lifecycle_stdout = b""
        lifecycle_stderr = f"{type(error).__name__}: {error}".encode()
        lifecycle_rc = 255
    for name, data in (
        ("lifecycle.stdout", lifecycle_stdout),
        ("lifecycle.stderr", lifecycle_stderr),
        ("lifecycle.exitcode", f"{lifecycle_rc}\n".encode()),
    ):
        with (destination / name).open("xb") as stream:
            stream.write(data)

    # Lifecycle uncertainty never gates raw retrieval; no remote output is edited.
    scp_cmd = build_raw_retrieval_command(host, remote_root, snapshot)
    try:
        copied = runner(scp_cmd, capture_output=True, check=False)
        stdout, stderr, rc = copied.stdout or b"", copied.stderr or b"", copied.returncode
    except Exception as error:
        stdout, stderr, rc = b"", f"{type(error).__name__}: {error}".encode(), 255
    for name, data in (
        ("retrieval.stdout", stdout),
        ("retrieval.stderr", stderr),
        ("retrieval.exitcode", f"{rc}\n".encode()),
    ):
        with (destination / name).open("xb") as stream:
            stream.write(data)
    expected_evidence = [
        "SHA256SUMS", "launch.stdout", "launch.stderr", "launch.exitcode",
        "launch-receipt.json", "guard-01/identity.json", "guard-01/status.json",
        "guard-01/telemetry.jsonl", "guard-01/child.stdout", "guard-01/child.stderr",
        "remote-results-01/probe.json", "remote-results-01/fp32_output.npz",
        "remote-results-01/candidate_output.npz",
    ]
    present, missing = [], []
    for relative in expected_evidence:
        path = snapshot / relative
        if path.is_file() and not path.is_symlink():
            present.append({
                "path": relative,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        else:
            missing.append(relative)
    index = {
        "retrieval_exitcode": rc,
        "present": present,
        "missing": missing,
        "interpretation": "Missing artifacts are uncertainty; raw retrieval was attempted regardless.",
    }
    with (destination / "raw-evidence-index.json").open("x", encoding="utf-8") as stream:
        json.dump(index, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return {"lifecycle_exitcode": lifecycle_rc, "retrieval_exitcode": rc,
            "retrieval_attempted_despite_lifecycle_result": True,
            "evidence_index": index}


def _read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError, TypeError):
        return None


def _inspect_process(pid, start_ticks, proc_root=Path("/proc")):
    if type(pid) is not int or pid <= 0 or not isinstance(start_ticks, str) \
            or not start_ticks.isdigit():
        return {"state": "identity_missing_or_invalid", "pid": pid,
                "start_ticks": start_ticks}
    try:
        fields = (Path(proc_root) / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        observed = fields[19]
    except FileNotFoundError:
        return {"state": "absent", "pid": pid, "start_ticks": start_ticks}
    except (OSError, IndexError):
        return {"state": "observation_unknown", "pid": pid, "start_ticks": start_ticks}
    if observed == start_ticks:
        state = "same_process_present"
    else:
        state = "pid_reused_original_absent"
    return {"state": state, "pid": pid, "start_ticks": start_ticks,
            "observed_start_ticks": observed}


def assess_lifecycle(root, proc_root=Path("/proc"), expected_guard_sources=None):
    """Read-only assessment; never blocks raw retrieval and never claims scientific PASS."""
    if expected_guard_sources is None:
        expected_guard_sources = EXPECTED_GUARD_SOURCES
    if (not isinstance(expected_guard_sources, dict)
            or not expected_guard_sources
            or any(not isinstance(name, str) or not isinstance(digest, str)
                   or not re.fullmatch(r"[0-9a-f]{64}", digest)
                   for name, digest in expected_guard_sources.items())):
        raise ValueError("expected_guard_sources must be an explicit frozen digest manifest")
    root = Path(root)
    receipt = _read_json(root / "launch-receipt.json")
    identity = _read_json(root / "guard-01" / "identity.json")
    status = _read_json(root / "guard-01" / "status.json")
    uncertainties = []
    critical_unknown = False
    if receipt is None:
        uncertainties.append("launch receipt missing/unreadable")
        critical_unknown = True
    if identity is None:
        uncertainties.append("guard identity missing/unreadable")
        critical_unknown = True
    if status is None:
        uncertainties.append("guard status missing/unreadable")
        critical_unknown = True

    identities = []
    if isinstance(receipt, dict):
        identities.append(("receipt_guard_process", receipt.get("pid"),
                           receipt.get("start_ticks")))
    if isinstance(identity, dict):
        identities.append(("guard_parent", identity.get("parent_pid"),
                           identity.get("parent_start_ticks")))
    if isinstance(status, dict):
        identities.append(("status_guard_parent", status.get("parent_pid"),
                           status.get("parent_start_ticks")))
        if "model_pid" in status or "model_start_ticks" in status:
            identities.append(("probe_model", status.get("model_pid"),
                               status.get("model_start_ticks")))
        events = status.get("events")
        if not isinstance(events, list):
            uncertainties.append("spawn event list missing/invalid")
            critical_unknown = True
        else:
            for index, event in enumerate(events):
                if not isinstance(event, dict) or event.get("kind") != "SPAWN":
                    continue
                identities.append((f"worker:{event.get('role', index)}",
                                   event.get("pid"), event.get("start_ticks")))

    if isinstance(receipt, dict) and isinstance(identity, dict) and isinstance(status, dict):
        parent = (identity.get("parent_pid"), identity.get("parent_start_ticks"))
        status_parent = (status.get("parent_pid"), status.get("parent_start_ticks"))
        receipt_parent = (receipt.get("pid"), receipt.get("start_ticks"))
        if not (parent == status_parent == receipt_parent):
            uncertainties.append("receipt, identity and status guard PID/start_ticks differ")
            critical_unknown = True
        if identity.get("sources") != status.get("sources"):
            uncertainties.append("guard source identities differ")
            critical_unknown = True
        if status.get("sources") != expected_guard_sources:
            uncertainties.append("guard source hashes differ from frozen reviewed sources")
            critical_unknown = True

    observations = []
    for role, pid, ticks in identities:
        observations.append({"role": role, **_inspect_process(pid, ticks, proc_root)})
    blocking_present = [
        item for item in observations if item["state"] == "same_process_present"
    ]
    if blocking_present:
        uncertainties.append("one or more exact process identities remain present")
        critical_unknown = True
    observation_unknown = [
        item for item in observations if item["state"] in (
            "identity_missing_or_invalid", "observation_unknown",
        )
    ]
    if observation_unknown:
        uncertainties.append("one or more recorded process identities cannot be checked")
        critical_unknown = True

    guard_status = status.get("status") if isinstance(status, dict) else None
    model_recorded = (isinstance(status, dict) and
                      type(status.get("model_pid")) is int and
                      isinstance(status.get("model_start_ticks"), str))
    spawn_roles = {
        event.get("role") for event in status.get("events", [])
        if isinstance(event, dict) and event.get("kind") == "SPAWN"
    } if isinstance(status, dict) and isinstance(status.get("events"), list) else set()
    if guard_status == "aborted" and not model_recorded:
        classification = "ABORTED_BEFORE_MODEL"
        uncertainties.append("model process identity absent; no model run is inferred")
        if spawn_roles != {"sensor", "logger"}:
            uncertainties.append(
                "worker spawn records incomplete; only recorded identities were checked"
            )
    elif guard_status == "completed_unreviewed" and model_recorded:
        if spawn_roles != {"sensor", "logger"}:
            uncertainties.append("completed status lacks both worker spawn identities")
        classification = "LIFECYCLE_UNVERIFIED"
    elif guard_status == "aborted":
        classification = "ABORTED"
    else:
        classification = "UNKNOWN_BLOCKED"
        uncertainties.append("guard status is not a recognized terminal state")
    if critical_unknown:
        classification = "UNKNOWN_BLOCKED"

    lifecycle_clean = (
        classification == "LIFECYCLE_UNVERIFIED"
        and not uncertainties
        and not blocking_present
        and not observation_unknown
        and not status.get("cleanup_errors")
    ) if isinstance(status, dict) else False
    if lifecycle_clean:
        classification = "LIFECYCLE_CLEAN_UNREVIEWED"
    return {
        "classification": classification,
        "retrieval_allowed": True,
        "scientific_pass": False,
        "guard_status": guard_status,
        "receipt_parent_identity_matches": (
            isinstance(receipt, dict) and isinstance(identity, dict)
            and isinstance(status, dict)
            and (receipt.get("pid"), receipt.get("start_ticks"))
            == (identity.get("parent_pid"), identity.get("parent_start_ticks"))
            == (status.get("parent_pid"), status.get("parent_start_ticks"))
        ),
        "observed_process_identities": observations,
        "uncertainties": uncertainties,
        "note": "Only identities actually present in receipt/identity/status/spawn events were checked.",
    }


def write_evidence_exclusive(destination, files):
    """Preserve available stdout/stderr/status bytes and missing-file uncertainty."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    copied, missing = [], []
    for relative, source in files.items():
        target = destination / relative
        if target.exists():
            raise FileExistsError(target)
        try:
            data = Path(source).read_bytes()
        except FileNotFoundError:
            missing.append(relative)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
        copied.append({"path": relative, "sha256": hashlib.sha256(data).hexdigest()})
    report = {
        "copied": copied, "missing": missing,
        "uncertainty": "Missing files are recorded, not interpreted as successful cleanup.",
    }
    with (destination / "evidence-index.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    assess = subparsers.add_parser("assess", help="read-only process/status assessment")
    assess.add_argument("--root", type=Path, required=True)
    plan = subparsers.add_parser("plan-deploy", help="print deployment argv; do not execute")
    plan.add_argument("--host", required=True)
    plan.add_argument("--remote-root", required=True)
    plan.add_argument("--repo-root", type=Path, required=True)
    deploy = subparsers.add_parser("deploy", help="exclusive deployment; never launches model")
    deploy.add_argument("--host", required=True)
    deploy.add_argument("--remote-root", required=True)
    deploy.add_argument("--repo-root", type=Path, required=True)
    deploy.add_argument("--execute", action="store_true",
                        help="explicitly authorize remote deployment; does not launch inference")
    retrieve = subparsers.add_parser("retrieve", help="read-only status and raw retrieval")
    retrieve.add_argument("--host", required=True)
    retrieve.add_argument("--remote-root", required=True)
    retrieve.add_argument("--python", required=True)
    retrieve.add_argument("--helper", required=True)
    retrieve.add_argument("--destination", type=Path, required=True)
    launch = subparsers.add_parser("launch", help="one guarded launch; explicit execution gate")
    launch.add_argument("--host", required=True)
    launch.add_argument("--remote-root", required=True)
    launch.add_argument("--python", required=True)
    launch.add_argument("--log-dir", type=Path, required=True)
    launch.add_argument("--execute", action="store_true")
    remote_launch = subparsers.add_parser("launch-remote", help=argparse.SUPPRESS)
    remote_launch.add_argument("--root", type=Path, required=True)
    remote_launch.add_argument("--python", required=True)
    args = parser.parse_args()
    if args.action == "assess":
        print(json.dumps(assess_lifecycle(args.root), indent=2, sort_keys=True))
        return 0  # Missing records do not prohibit preserving raw evidence.
    if args.action == "plan-deploy":
        commands = default_deployment_commands(args.host, args.remote_root, args.repo_root)
        print(json.dumps({"commands": commands,
                          "execution": "not performed; argv vectors only"}, indent=2))
        return 0
    if args.action == "deploy":
        commands = execute_deployment(
            args.host, args.remote_root, args.repo_root, execute=args.execute,
        )
        print(json.dumps({"commands": commands, "deployed": True}, indent=2))
        return 0
    if args.action == "retrieve":
        result = run_retrieval(
            args.host, args.remote_root, args.python, args.helper, args.destination,
        )
        print(json.dumps(result, sort_keys=True))
        return 0 if result["retrieval_exitcode"] == 0 else 2
    if args.action == "launch":
        if not args.execute:
            raise PermissionError("Launch requires reviewer readiness and explicit --execute")
        return run_launch_remote(
            args.host, args.remote_root, args.python, args.log_dir,
        )
    if args.action == "launch-remote":
        return launch_guard(args.root, args.python)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
