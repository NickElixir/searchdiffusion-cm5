#!/usr/bin/env python3
"""Prepare/execute one guarded CM5 YOLO11n diagnostic and unconditional recovery.

Preparation emits a frozen stage manifest and argv-only command plan. Device
actions require explicit subcommands; this module does not run them in tests.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time


HOST = "drone"
HOST_NAME = "192.168.31.180"
REMOTE_ROOT = (
    "/home/admin/projects/searchdiffusion-cm5/results/"
    "yolo11n-onnx-diag-20261119-luna-02"
)
REMOTE_PYTHON = "/home/admin/projects/searchdiffusion-yoloe/.venv-yoloe/bin/python"
REMOTE_IMAGES = "/home/admin/projects/searchdiffusion-cm5/data/benchmark_v1/images"
REMOTE_VENDOR = (
    "/home/admin/projects/searchdiffusion-cm5/results/"
    "yolo11n-cm5-pillow-20261119-luna-01/vendor"
)
PILLOW_WHEEL_SHA256 = (
    "8bf295fe459343bc6093c8e5e0df60bfa189e0fcb775a22e2c2488fdeccc6c0d"
)
FP32_SHA256 = "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d"
INT8_SHA256 = "084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c"
IMAGE_MANIFEST_SHA256 = (
    "d12ef06952c7649e1ecc30ee13ba23f361573a9013c5e208e46657dfdb828d6d"
)
METADATA_SHA256 = (
    "2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36"
)
HELPER_SHA256 = "579024fb364135a49e5cb2e3c2cc75fa7b456605fb2b2ccbf9897df4094398aa"
FROZEN_SOURCE_SHA256 = {
    "cm5_diagnostic_benchmark.py":
        "8300ea5ccd7de998d8fbb9a7c7ed0305ce3fcf175a5f3c934de89cdb24ae8b6e",
    "host_fp32_export_screen.py":
        "579024fb364135a49e5cb2e3c2cc75fa7b456605fb2b2ccbf9897df4094398aa",
    "safety_v5.py":
        "a6f5ca68119094671a5d5b2abd6600304d7a10517d0d098a5f4058bcd6beb552",
    "watchdog_v4.py":
        "06236e708c2bf167446129aa70a8773c6cbcbc6314b2708558307d8509e180dd",
    "watchdog_v3.py":
        "3b964980ada025348b890fe3c582483814da794a9b5a1608233999326a5c6a76",
    "throttle_sysfs_policy_v1.py":
        "168aec4cbb0e9834932f3ec0b256cd1ee9ef208a82d76c8d02c6690592d798bf",
    "m43_conv_kernel_packet_guard_profiles_v2.py":
        "ef13d7019f81c9dfa41cdbd59134295268b608589045869c440697701eb5e09e",
    "m43_conv_kernel_packet_guard_profiles_v1.py":
        "a9ae97d2b1efb92991886f789c28b33d51dbd01e9fb0ea67b2018bb90b907bd6",
}
GUARD_SOURCE_NAMES = (
    "safety_v5.py", "watchdog_v4.py", "watchdog_v3.py",
    "throttle_sysfs_policy_v1.py",
)
SSH_OPTIONS = (
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
    "-o", "ConnectionAttempts=1", "-o", "UpdateHostKeys=no",
    "-o", "ServerAliveInterval=3", "-o", "ServerAliveCountMax=1",
    "-o", "LogLevel=ERROR", "-o", f"HostName={HOST_NAME}",
)
EXPECTED_OUTPUTS = (
    "package-preflight-01.json", "launch-preflight.json", "launch.stdout",
    "launch.stderr", "launch.exitcode",
    "launch-receipt.json",
    "guard-01/identity.json", "guard-01/status.json",
    "guard-01/telemetry.jsonl", "guard-01/child.stdout", "guard-01/child.stderr",
    "diagnostic-01/run-summary.json", "diagnostic-01/failure.json",
    "diagnostic-01/fp32-measurements.jsonl",
    "diagnostic-01/selective_int8-measurements.jsonl",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _entry(path: Path, remote: str, expected: str | None = None) -> dict:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required source is not a regular file: {path}")
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError(f"source SHA mismatch: {path}: {digest}")
    return {"local": str(path.resolve()), "remote": remote, "sha256": digest,
            "size_bytes": path.stat().st_size}


def _bounded(command: list[str], seconds: int) -> list[str]:
    return ["timeout", f"{seconds}s", *command]


def build_stage_manifest(repo_root: Path) -> dict:
    """Freeze exact deploy allowlist and hashes; never copy the 45 images."""
    repo = Path(repo_root).resolve()
    code = repo / "scripts/yolo11n"
    sources = {}
    for name, digest in FROZEN_SOURCE_SHA256.items():
        sources[f"code/{name}"] = _entry(
            code / name, f"code/{name}", digest,
        )
    # The deployment helper is part of the package and is pinned separately.
    packet_path = Path(__file__).resolve()
    sources["code/cm5_diagnostic_packet.py"] = _entry(
        packet_path, "code/cm5_diagnostic_packet.py",
    )
    artifacts = {
        "artifacts/yolo11n-fp32.onnx": (
            repo / "results/m4/yolo11n-fp32-export-20261116-terra-f931/"
            "output/attempt/stage/yolo11n.onnx", FP32_SHA256),
        "artifacts/yolo11n-selective-int8.onnx": (
            repo / "results/m4/yolo11n-selective-int8-generation-20261119-luna-01/"
            "output/attempt/yolo11n-int8.onnx", INT8_SHA256),
        "artifacts/02-original.json": (
            repo / "results/m4/yolo11n-fp32-export-20261116-terra-f931/"
            "output/attempt/02-original.json", METADATA_SHA256),
        "artifacts/current-45-image-manifest.json": (
            repo / "results/m4/yolo11n-paired45-prep-20261118-luna-07/"
            "sources/manifests/current-45-image-manifest.json",
            IMAGE_MANIFEST_SHA256),
    }
    for remote, (local, digest) in artifacts.items():
        sources[remote] = _entry(local, remote, digest)
    return {
        "schema": "cm5-yolo11n-guarded-stage-manifest-v1",
        "remote_root": REMOTE_ROOT,
        "host_alias": HOST,
        "host_name_override": HOST_NAME,
        "remote_python": REMOTE_PYTHON,
        "remote_images_root": REMOTE_IMAGES,
        "remote_vendor": REMOTE_VENDOR,
        "dependencies": {
            "python": "3.12.3", "numpy": "2.2.4",
            "onnxruntime": "1.31.0", "pillow": "13.0.0",
            "pillow_official_aarch64_wheel_sha256": PILLOW_WHEEL_SHA256,
            "pillow_readiness_evidence": (
                "results/m4/yolo11n-cm5-pillow-recovery-20261119-luna-01/"
            ),
            "vendor_path_injected_only_for_guard_child": REMOTE_VENDOR,
        },
        "models": {
            "fp32": {"remote": "artifacts/yolo11n-fp32.onnx",
                     "sha256": FP32_SHA256, "size_bytes": 10701971},
            "selective_int8": {"remote": "artifacts/yolo11n-selective-int8.onnx",
                               "sha256": INT8_SHA256, "size_bytes": 4492610,
                               "quality_disposition": "REJECTED; not promotable"},
        },
        "inputs": {
            "manifest_remote": "artifacts/current-45-image-manifest.json",
            "manifest_sha256": IMAGE_MANIFEST_SHA256,
            "remote_images_root": REMOTE_IMAGES,
            "count": 45, "split": "development paired45; no GT accuracy evaluation",
            "copy_images": False,
        },
        "class_metadata": {
            "remote": "artifacts/02-original.json",
            "sha256": METADATA_SHA256, "class_count": 80,
        },
        "guard_sources": {
            name: sources[f"code/{name}"]["sha256"] for name in GUARD_SOURCE_NAMES
        },
        "sources": sources,
        "benchmark": {
            "label": "PERFORMANCE_DIAGNOSTIC_ONLY",
            "quality_disposition": "selective candidate remains rejected",
            "warmups_per_model": 5, "timed_per_model": 45, "total_forward_calls": 100,
            "session_order": ["fp32", "selective_int8"],
            "execution_provider": ["CPUExecutionProvider"],
            "intra_op_threads": 2, "inter_op_threads": 1,
            "graph_optimization": "ORT_ENABLE_ALL", "profiling": False,
            "input_shape": [1, 3, 640, 640], "output_shape": [1, 84, 8400],
            "confidence_threshold": 0.25, "nms_iou_threshold": 0.45,
            "seed": None,
        },
        "guard": {
            "implementation": "safety_v5.py; unchanged frozen current/history/frequency guard",
            "temperature_preflight_c_lt": 75, "temperature_abort_c_ge": 85,
            "rpc_limit_seconds": 0.05, "telemetry_stale_seconds": 0.1,
            "worker_startup_ceiling_seconds": 2.0,
            "overall_deadline_seconds": 120.0, "cleanup_reserve_seconds": 6.5,
            "cached_power_status": "unknown; never claim supply is clean",
            "get_throttled_profile": "lowercase hexadecimal sysfs ABI; current/history masks",
            "cpu_frequency": "CPU0 scaling_cur_freq positive decimal kHz; no arbitrary floor",
            "kernel_release_expected": "6.8.0-1068-raspi",
            "last_read_only_discovery": {
                "utc": "2026-11-19T09:45:30Z",
                "temperature_c": 62.8,
                "cpu0_frequency_khz": 2400000,
                "get_throttled_raw": "0\\n",
                "parsed_hex": "0x0",
                "interpretation": "cached sample only; power remains UNKNOWN",
            },
            "remote_root_exclusive": True, "automatic_retry": False,
        },
        "expected_outputs": list(EXPECTED_OUTPUTS),
        "never_overwrite": True,
    }


def write_stage_manifest(repo_root: Path, destination: Path) -> tuple[dict, str]:
    destination = Path(destination)
    manifest = build_stage_manifest(repo_root)
    payload = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return manifest, hashlib.sha256(payload.encode()).hexdigest()


def build_deploy_commands(manifest: dict, manifest_path: Path,
                          manifest_sha256: str | None = None):
    """Separate package preflight from model transfer; never execute here."""
    root = manifest["remote_root"]
    if not root.startswith("/home/admin/projects/searchdiffusion-cm5/results/"):
        raise ValueError("remote root is outside the approved project results tree")
    if any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-" for ch in root):
        raise ValueError("unsafe remote root")
    setup = (
        f"set -eu; test ! -e {shlex.quote(root)}; "
        f"mkdir {shlex.quote(root)}; "
        f"mkdir {shlex.quote(root + '/code')} {shlex.quote(root + '/artifacts')}"
    )
    ssh = _bounded(["ssh", *SSH_OPTIONS, HOST, setup], 20)
    code_files = [
        item["local"] for key, item in manifest["sources"].items()
        if key.startswith("code/")
    ]
    artifact_files = [
        item["local"] for key, item in manifest["sources"].items()
        if key.startswith("artifacts/") and not _is_model_asset(key)
    ]
    sums_path = Path(manifest_path).with_name("SHA256SUMS")
    package_sums = Path(manifest_path).with_name("PACKAGE.SHA256")
    model_sums = Path(manifest_path).with_name("MODELS.SHA256")
    code_copy = _bounded(
        ["scp", *SSH_OPTIONS, *code_files, f"{HOST}:{root}/code/"], 60)
    artifact_copy = _bounded(
        ["scp", *SSH_OPTIONS, *artifact_files, f"{HOST}:{root}/artifacts/"], 30)
    controls_copy = _bounded([
        "scp", *SSH_OPTIONS, str(sums_path), str(package_sums),
        str(model_sums), f"{HOST}:{root}/",
    ], 30)
    manifest_copy = _bounded([
        "scp", *SSH_OPTIONS, str(manifest_path), f"{HOST}:{root}/stage-manifest.json",
    ], 20)
    manifest_hash_copy = _bounded([
        "scp", *SSH_OPTIONS, str(manifest_path.with_name("stage-manifest.sha256")),
        f"{HOST}:{root}/stage-manifest.sha256",
    ], 20)
    package_verify = _bounded([
        "ssh", *SSH_OPTIONS, HOST,
        f"set -eu; cd {shlex.quote(root)}; sha256sum --check PACKAGE.SHA256",
    ], 20)
    preflight = build_preflight_command(manifest, manifest_sha256 or "")
    model_files = [
        (
            item["local"],
            f"{HOST}:{root}/{key}",
        ) for key, item in manifest["sources"].items()
        if _is_model_asset(key)
    ]
    model_copy = [
        _bounded(["scp", *SSH_OPTIONS, source, destination], 60)
        for source, destination in model_files
    ]
    model_verify = _bounded([
        "ssh", *SSH_OPTIONS, HOST,
        f"set -eu; cd {shlex.quote(root)}; sha256sum --check MODELS.SHA256",
    ], 20)
    full_verify = _bounded([
        "ssh", *SSH_OPTIONS, HOST,
        f"set -eu; cd {shlex.quote(root)}; "
        "sha256sum --check SHA256SUMS stage-manifest.sha256",
    ], 20)
    return {
        "exclusive_setup": ssh,
        "package_source_and_metadata_copy": code_copy,
        "package_non_model_artifacts_copy": artifact_copy,
        "checksums_controls_copy": controls_copy,
        "stage_manifest_copy": manifest_copy,
        "stage_manifest_hash_copy": manifest_hash_copy,
        "package_checksum_verify": package_verify,
        "package_preflight_no_model_copy": preflight,
        "model_copy_after_preflight_approval_only": model_copy,
        "model_checksum_verify": model_verify,
        "all_artifact_checksum_verify": full_verify,
    }


def write_sha256sums(manifest: dict, destination: Path) -> None:
    destination = Path(destination)
    with destination.open("x", encoding="utf-8") as stream:
        for remote, item in sorted(manifest["sources"].items()):
            stream.write(f"{item['sha256']}  {remote}\n")


def write_manifest_sha256(manifest_path: Path, destination: Path) -> str:
    digest = sha256(manifest_path)
    with Path(destination).open("x", encoding="utf-8") as stream:
        stream.write(f"{digest}  stage-manifest.json\n")
    return digest


def _is_model_asset(relative: str) -> bool:
    return relative in {
        "artifacts/yolo11n-fp32.onnx",
        "artifacts/yolo11n-selective-int8.onnx",
    }


def write_split_checksums(manifest: dict, package_path: Path, model_path: Path) -> None:
    with Path(package_path).open("x", encoding="utf-8") as package, \
            Path(model_path).open("x", encoding="utf-8") as models:
        for remote, item in sorted(manifest["sources"].items()):
            target = models if _is_model_asset(remote) else package
            target.write(f"{item['sha256']}  {remote}\n")


def build_preflight_command(manifest: dict, manifest_sha256: str) -> list[str]:
    root = manifest["remote_root"]
    script = str(Path(root) / "code/cm5_diagnostic_packet.py")
    remote = " ".join((
        "set -eu;",
        "env", "PYTHONDONTWRITEBYTECODE=1", "YOLO_AUTOINSTALL=false",
        "PYTHONPATH=" + shlex.quote(manifest["remote_vendor"]),
        shlex.quote(manifest["remote_python"]), "-B", shlex.quote(script),
        "preflight-remote", "--root", shlex.quote(root),
        "--manifest", shlex.quote(str(Path(root) / "stage-manifest.json")),
        "--manifest-sha256", shlex.quote(manifest_sha256),
    ))
    return _bounded(["ssh", *SSH_OPTIONS, HOST, remote], 20)


def _sha_map(manifest: dict, root: Path) -> dict[str, str]:
    source_map = {}
    for relative, item in manifest["sources"].items():
        path = Path(root) / relative
        if path.is_symlink() or not path.is_file() or sha256(path) != item["sha256"]:
            raise ValueError(f"staged source/artifact mismatch: {relative}")
        source_map[relative] = item["sha256"]
    return source_map


def _verify_remote_inputs(manifest: dict, root: Path) -> list[dict]:
    item = manifest["inputs"]
    rows_path = Path(root) / item["manifest_remote"]
    if sha256(rows_path) != item["manifest_sha256"]:
        raise ValueError("remote 45-image manifest hash mismatch")
    rows = json.loads(rows_path.read_text(encoding="utf-8")).get("images")
    if not isinstance(rows, list) or len(rows) != 45:
        raise ValueError("remote image manifest is not exactly 45 rows")
    images_root = Path(item["remote_images_root"])
    seen, verified = set(), []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"filename", "sha256"}:
            raise ValueError(f"bad manifest row {index}")
        name, digest = row["filename"], row["sha256"]
        if (not isinstance(name, str) or Path(name).name != name or name in seen
                or not isinstance(digest, str) or len(digest) != 64):
            raise ValueError(f"unsafe/duplicate image row {index}")
        seen.add(name)
        path = images_root / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"remote image missing/hash mismatch: {name}")
        verified.append({"index": index, "filename": name, "sha256": digest})
    return verified


def _check_runtime(vendor: Path) -> dict:
    # Called only by explicit guarded remote-launch, before the guard/model child.
    vendor = vendor.resolve(strict=True)
    if not vendor.is_dir():
        raise ValueError("Pillow vendor must be a directory")
    import numpy
    import onnxruntime
    from PIL import Image
    if numpy.__version__ != "2.2.4" or onnxruntime.__version__ != "1.31.0":
        raise RuntimeError("worker NumPy/ORT versions differ from frozen versions")
    worker_site = Path(
        "/home/admin/projects/searchdiffusion-yoloe/.venv-yoloe/"
        "lib/python3.12/site-packages"
    ).resolve()
    for name, module in (("numpy", numpy), ("onnxruntime", onnxruntime)):
        if worker_site not in Path(module.__file__).resolve().parents:
            raise RuntimeError(f"{name} did not import from the existing worker venv")
    if Image.__version__ != "13.0.0" or vendor not in Path(Image.__file__).resolve().parents:
        raise RuntimeError("Pillow version/path differs from approved vendor")
    if "CPUExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("CPUExecutionProvider unavailable")
    return {
        "python": sys.version, "python_executable": sys.executable,
        "numpy": numpy.__version__, "numpy_path": numpy.__file__,
        "onnxruntime": onnxruntime.__version__, "onnxruntime_path": onnxruntime.__file__,
        "available_providers": onnxruntime.get_available_providers(),
        "pillow": Image.__version__, "pillow_path": Image.__file__,
        "vendor_path": str(vendor),
    }


def _read_preflight_device() -> dict:
    """One bounded read using the frozen sysfs parser; no firmware write/call."""
    policy_path = Path(__file__).resolve().parent / "throttle_sysfs_policy_v1.py"
    spec = importlib.util.spec_from_file_location("_cm5_preflight_policy", policy_path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load frozen current/history sensor policy")
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    release = platform.release()
    if release != "6.8.0-1068-raspi":
        raise RuntimeError(f"kernel release differs from reviewed ABI: {release}")
    try:
        temperature_raw = Path("/sys/class/thermal/thermal_zone0/temp").read_bytes()
        temperature = float(temperature_raw.decode("ascii").strip()) / 1000
    except (OSError, UnicodeError, ValueError) as exc:
        raise RuntimeError(f"temperature unavailable: {exc}") from exc
    throttle = policy.read_get_throttled()
    frequency = policy.read_cpu_frequency_khz()
    if not 0 <= temperature < 75:
        raise RuntimeError("preflight temperature must be available and <75 C")
    parsed = throttle.get("parsed")
    if (throttle.get("error") is not None or not isinstance(parsed, dict)
            or parsed.get("decision") not in (
                "ALLOW_NO_REPORTED_BITS", "ALLOW_WITH_HISTORY")):
        raise RuntimeError("preflight GET_THROTTLED unknown/current/unexpected")
    if (frequency.get("error") is not None
            or type(frequency.get("parsed")) is not int
            or frequency["parsed"] <= 0):
        raise RuntimeError("preflight CPU0 frequency unknown/nonpositive")
    return {
        "kernel_release": release, "temperature_c": temperature,
        "temperature_raw": temperature_raw.decode("ascii", errors="replace"),
        "get_throttled": throttle, "cpu0_frequency": frequency,
        "power_status": "UNKNOWN; cached sysfs read cannot certify supply",
    }


def preflight_remote(root: Path, manifest_path: Path,
                     expected_manifest_sha256: str, *, vendor=REMOTE_VENDOR) -> dict:
    """Check staged package/data/runtime and device readiness before model copy."""
    root, manifest_path = Path(root), Path(manifest_path)
    if root != Path(REMOTE_ROOT):
        raise ValueError("preflight root differs from frozen destination")
    if sha256(manifest_path) != expected_manifest_sha256:
        raise ValueError("stage manifest SHA mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("remote_root") != str(root):
        raise ValueError("manifest remote root mismatch")
    package_sources = {
        key: value for key, value in manifest["sources"].items()
        if not _is_model_asset(key)
    }
    package_manifest = dict(manifest)
    package_manifest["sources"] = package_sources
    verified_sources = _sha_map(package_manifest, root)
    # Authoritative relative paths are the source map entries, not a legacy list.
    model_paths = [root / key for key in manifest["sources"] if _is_model_asset(key)]
    if any(path.exists() or path.is_symlink() for path in model_paths):
        raise FileExistsError("a model exists before package preflight approval")
    verified_images = _verify_remote_inputs(manifest, root)
    runtime = _check_runtime(Path(vendor))
    metadata_path = root / manifest["class_metadata"]["remote"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    names = metadata.get("head", {}).get("names")
    if (not isinstance(names, dict) or len(names) != 80
            or set(names) != {str(i) for i in range(80)}):
        raise ValueError("metadata is not the complete frozen 80-class map")
    free_bytes = shutil.disk_usage(root).free
    if free_bytes < 2 * 1024**3:
        raise RuntimeError("less than 2 GiB free at staged remote root")
    telemetry = _read_preflight_device()
    return {
        "status": "PACKAGE_PREFLIGHT_READY_FOR_REVIEW",
        "stage_manifest_sha256": expected_manifest_sha256,
        "verified_staged_sources": verified_sources,
        "verified_image_count": len(verified_images),
        "verified_images": verified_images, "class_count": len(names),
        "runtime": runtime, "disk_free_bytes": free_bytes,
        "telemetry": telemetry,
        "model_files_copied": False, "model_session_created": False,
        "model_loaded": False, "inference_performed": False,
        "next_action": "STOP; review package preflight before model transfer",
    }


def process_start_ticks(pid: int, proc_root: Path = Path("/proc")) -> str:
    fields = (Path(proc_root) / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    if len(fields) <= 19 or not fields[19].isdigit():
        raise ValueError("invalid /proc process start tick")
    return fields[19]


def build_guard_command(root: Path, python=REMOTE_PYTHON) -> list[str]:
    """Construct the one runner command passed beneath the frozen guard."""
    root = Path(root)
    helper = root / "code/host_fp32_export_screen.py"
    runner = root / "code/cm5_diagnostic_benchmark.py"
    result_dir = root / "diagnostic-01"
    return [
        str(python), str(root / "code/safety_v5.py"),
        "--mode", "model", "--output", str(root / "guard-01"), "--",
        str(python), str(runner),
        "--model-fp32", str(root / "artifacts/yolo11n-fp32.onnx"),
        "--model-fp32-sha256", FP32_SHA256,
        "--model-int8", str(root / "artifacts/yolo11n-selective-int8.onnx"),
        "--model-int8-sha256", INT8_SHA256,
        "--images-root", REMOTE_IMAGES,
        "--manifest", str(root / "artifacts/current-45-image-manifest.json"),
        "--manifest-sha256", IMAGE_MANIFEST_SHA256,
        "--helper", str(helper), "--helper-sha256", HELPER_SHA256,
        "--class-metadata", str(root / "artifacts/02-original.json"),
        "--class-metadata-sha256", METADATA_SHA256,
        "--git-revision", "57352659fc13e8337ee3f0af9e0c1c9dbfc64430",
        "--git-dirty-state", "dirty",
        "--output", str(result_dir),
    ]


def _load_assessor(code_root: Path):
    module_path = Path(code_root) / "m43_conv_kernel_packet_guard_profiles_v2.py"
    spec = importlib.util.spec_from_file_location("_cm5_guard_profile_v2", module_path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load reviewed current/history lifecycle assessor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "assess_lifecycle", None)):
        raise ImportError("reviewed lifecycle assessor lacks public assess_lifecycle API")
    return module


def assess_remote(root: Path, expected_guard_sources: dict, proc_root=Path("/proc")) -> dict:
    """Use the reviewed public v2 assessor; never call its absent private helper."""
    if set(expected_guard_sources) != set(GUARD_SOURCE_NAMES):
        raise ValueError("expected current/history guard source map has wrong names")
    assessor = _load_assessor(Path(root) / "code")
    result = assessor.assess_lifecycle(
        Path(root), proc_root=proc_root, expected_guard_sources=expected_guard_sources,
    )
    if not isinstance(result, dict):
        raise TypeError("lifecycle assessor returned non-object")
    return result


def launch_remote(root: Path, manifest_path: Path, *, python=REMOTE_PYTHON,
                  vendor=REMOTE_VENDOR, spawn=subprocess.Popen, clock=time.monotonic,
                  proc_root=Path("/proc"), wait_timeout=128.0,
                  expected_manifest_sha256: str | None = None) -> int:
    """One explicit remote launch, guarded by safety_v5; never retries."""
    root, manifest_path = Path(root), Path(manifest_path)
    if root != Path(REMOTE_ROOT):
        raise ValueError("launch root differs from frozen run-specific destination")
    if expected_manifest_sha256 is None or sha256(manifest_path) != expected_manifest_sha256:
        raise ValueError("stage manifest hash absent or mismatched")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    package_preflight_path = root / "package-preflight-01.json"
    if not package_preflight_path.is_file() or package_preflight_path.is_symlink():
        raise RuntimeError("package preflight is missing; launch is blocked")
    package_preflight = json.loads(package_preflight_path.read_text(encoding="utf-8"))
    if (package_preflight.get("status") != "PACKAGE_PREFLIGHT_READY_FOR_REVIEW"
            or package_preflight.get("stage_manifest_sha256") != expected_manifest_sha256
            or package_preflight.get("verified_image_count") != 45
            or package_preflight.get("model_files_copied") is not False):
        raise RuntimeError("package preflight evidence is incomplete/mismatched")
    source_hashes = _sha_map(manifest, root)
    verified_images = _verify_remote_inputs(manifest, root)
    runtime = _check_runtime(Path(vendor))
    if sha256(root / "artifacts/yolo11n-fp32.onnx") != FP32_SHA256:
        raise ValueError("FP32 artifact hash mismatch")
    if sha256(root / "artifacts/yolo11n-selective-int8.onnx") != INT8_SHA256:
        raise ValueError("selective INT8 artifact hash mismatch")
    guard_sources = {name: source_hashes[f"code/{name}"] for name in GUARD_SOURCE_NAMES}
    guard_dir, result_dir = root / "guard-01", root / "diagnostic-01"
    if guard_dir.exists() or guard_dir.is_symlink() or result_dir.exists() or result_dir.is_symlink():
        raise FileExistsError("guard/result destination already exists; no retry/overwrite")
    for name in ("launch.stdout", "launch.stderr", "launch.exitcode", "launch-receipt.json"):
        if (root / name).exists() or (root / name).is_symlink():
            raise FileExistsError(root / name)
    guard_command = build_guard_command(root, python)
    # Runtime metadata and exact input identities are preserved before spawn.
    _exclusive_write(root / "launch-preflight.json", {
        "source_hashes": source_hashes, "guard_sources": guard_sources,
        "verified_images": verified_images, "runtime": runtime,
        "status": "PREFLIGHT_COMPLETE; launch imminent",
        "model_session_created": False, "inference_performed": False,
    })
    env = dict(os.environ)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "YOLO_AUTOINSTALL": "false",
        "PYTHONPATH": str(Path(vendor).resolve(strict=True)),
    })
    stdout_path, stderr_path = root / "launch.stdout", root / "launch.stderr"
    start = clock()
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr, \
            (root / "launch-receipt.json").open("x", encoding="utf-8") as receipt:
        proc = spawn(
            guard_command, cwd=str(root), stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=stderr, start_new_session=True, env=env,
        )
        ticks = process_start_ticks(proc.pid, proc_root)
        json.dump({
            "pid": proc.pid, "start_ticks": ticks, "command": guard_command,
            "spawn_monotonic_s": start, "python": sys.version,
            "python_executable": str(python), "guard_sources": guard_sources,
            "observer": "cm5_diagnostic_packet.launch_remote",
        }, receipt, sort_keys=True, allow_nan=False)
        receipt.flush()
        os.fsync(receipt.fileno())
        try:
            code = proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            # No kill/relaunch. Guard owns cleanup; lifecycle remains uncertain.
            code = 124
    _exclusive_write(root / "launch.exitcode", {"returncode": code})
    return code


def _exclusive_write(path: Path, value: dict) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _ssh_assess_command(root: str, manifest_remote: str) -> list[str]:
    code = (
        "import json,sys; "
        "from pathlib import Path; "
        f"p=Path({manifest_remote!r}); "
        "m=json.loads(p.read_text()); "
        "sys.path.insert(0,str(p.parent/'code')); "
        "import cm5_diagnostic_packet as x; "
        f"r=x.assess_remote(Path({root!r}),m['guard_sources']); "
        "print(json.dumps(r,sort_keys=True))"
    )
    remote = (
        f"cd {shlex.quote(root)} && "
        f"{shlex.quote(REMOTE_PYTHON)} -B -c {shlex.quote(code)}"
    )
    return _bounded(["ssh", *SSH_OPTIONS, HOST, remote], 20)


def _scp_raw_command(root: str, destination: Path) -> list[str]:
    return _bounded([
        "scp", *SSH_OPTIONS, "-r",
        f"{HOST}:{root.rstrip('/')}/.",
        str(destination) + "/",
    ], 60)


def recover_unconditionally(root: str, manifest_remote: str, destination: Path,
                            expected_outputs: list[str], *,
                            run=subprocess.run) -> dict:
    """Assessment is informative only; raw SCP is attempted in every failure path."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=False)
    snapshot = destination / "raw-snapshot"
    snapshot.mkdir(exist_ok=False)
    lifecycle_cmd = _ssh_assess_command(root, manifest_remote)
    try:
        lifecycle = run(lifecycle_cmd, capture_output=True, check=False)
        life_out = lifecycle.stdout or b""
        life_err = lifecycle.stderr or b""
        life_rc = lifecycle.returncode
    except Exception as exc:
        life_out = b""
        life_err = f"{type(exc).__name__}: {exc}".encode()
        life_rc = 255
    for name, data in (
        ("lifecycle.stdout", life_out), ("lifecycle.stderr", life_err),
        ("lifecycle.exitcode", f"{life_rc}\n".encode()),
    ):
        with (destination / name).open("xb") as stream:
            stream.write(data)
    retrieval_cmd = _scp_raw_command(root, snapshot)
    try:
        result = run(retrieval_cmd, capture_output=True, check=False)
        out, err, rc = result.stdout or b"", result.stderr or b"", result.returncode
    except Exception as exc:
        out, err, rc = b"", f"{type(exc).__name__}: {exc}".encode(), 255
    for name, data in (
        ("retrieval.stdout", out), ("retrieval.stderr", err),
        ("retrieval.exitcode", f"{rc}\n".encode()),
    ):
        with (destination / name).open("xb") as stream:
            stream.write(data)
    if (not isinstance(expected_outputs, list)
            or any(not isinstance(path, str) or path.startswith("/")
                   or ".." in Path(path).parts for path in expected_outputs)):
        raise ValueError("expected output paths must be manifest-derived safe relatives")
    expected = list(expected_outputs)
    present, missing = [], []
    for relative in expected:
        path = snapshot / relative
        if path.is_file() and not path.is_symlink():
            present.append({"path": relative, "sha256": sha256(path)})
        else:
            missing.append(relative)
    report = {
        "lifecycle_exitcode": life_rc, "retrieval_exitcode": rc,
        "retrieval_attempted_despite_lifecycle_result": True,
        "expected_outputs_from_current_stage_manifest": expected,
        "present": present, "missing": missing,
        "interpretation": "missing files/status are uncertainty, never success evidence",
    }
    _exclusive_write(destination / "raw-evidence-index.json", report)
    return report


def _write_plan(repo: Path, out: Path) -> dict:
    manifest, digest = write_stage_manifest(repo, out / "stage-manifest.json")
    write_sha256sums(manifest, out / "SHA256SUMS")
    write_split_checksums(manifest, out / "PACKAGE.SHA256", out / "MODELS.SHA256")
    write_manifest_sha256(
        out / "stage-manifest.json", out / "stage-manifest.sha256",
    )
    commands = build_deploy_commands(
        manifest, out / "stage-manifest.json", digest,
    )
    preflight = build_preflight_command(manifest, digest)
    remote_launch_argv = [
        "env", "PYTHONDONTWRITEBYTECODE=1", "YOLO_AUTOINSTALL=false",
        "PYTHONPATH=" + REMOTE_VENDOR,
        REMOTE_PYTHON, str(Path(REMOTE_ROOT) / "code/cm5_diagnostic_packet.py"),
        "launch-remote", "--root", REMOTE_ROOT, "--manifest",
        str(Path(REMOTE_ROOT) / "stage-manifest.json"),
        "--manifest-sha256", digest, "--execute",
    ]
    host_launch_remote = (
        "set -eu; " + shlex.join(remote_launch_argv)
    )
    host_launch_argv = _bounded(
        ["ssh", *SSH_OPTIONS, HOST, host_launch_remote], 140,
    )
    plan = {
        "status": "PREP_ONLY_READY_FOR_INDEPENDENT_REVIEW",
        "stage_manifest_sha256": digest,
        "remote_root": REMOTE_ROOT,
        "deployment_commands_by_gate_argv_only": commands,
        "package_preflight_command_argv": preflight,
        "remote_launch_command_argv": remote_launch_argv,
        "host_guarded_launch_command_argv": host_launch_argv,
        "recovery_command": [
            sys.executable, "scripts/yolo11n/cm5_diagnostic_packet.py",
            "recover", "--root", REMOTE_ROOT, "--manifest",
            str(out / "stage-manifest.json"), "--destination",
            str(out / "recovery-01"),
        ],
        "safety": "NO deployment/launch/recovery commands executed by prepare",
    }
    _exclusive_write(out / "command-plan.json", plan)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--repo-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    launch = sub.add_parser("launch-remote")
    launch.add_argument("--root", type=Path, required=True)
    launch.add_argument("--manifest", type=Path, required=True)
    launch.add_argument("--manifest-sha256", required=True)
    launch.add_argument("--execute", action="store_true")
    preflight = sub.add_parser("preflight-remote")
    preflight.add_argument("--root", type=Path, required=True)
    preflight.add_argument("--manifest", type=Path, required=True)
    preflight.add_argument("--manifest-sha256", required=True)
    recover = sub.add_parser("recover")
    recover.add_argument("--root", required=True)
    recover.add_argument("--manifest", type=Path, required=True)
    recover.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        args.output.mkdir(parents=True, exist_ok=False)
        print(json.dumps(_write_plan(args.repo_root, args.output), indent=2))
        return 0
    if args.action == "launch-remote":
        if not args.execute:
            raise PermissionError("guarded launch requires explicit --execute")
        return launch_remote(
            args.root, args.manifest,
            expected_manifest_sha256=args.manifest_sha256,
        )
    if args.action == "preflight-remote":
        report = preflight_remote(
            args.root, args.manifest, args.manifest_sha256,
        )
        _exclusive_write(args.root / "package-preflight-01.json", report)
        print(json.dumps(report, sort_keys=True))
        return 0
    if args.action == "recover":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        report = recover_unconditionally(
            args.root, str(Path(args.root) / "stage-manifest.json"),
            args.destination, manifest["expected_outputs"],
        )
        print(json.dumps(report, sort_keys=True))
        return 0 if report["retrieval_exitcode"] == 0 else 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
