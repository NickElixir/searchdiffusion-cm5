"""Host launcher for the bounded screen; default is smoke, never export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


WORKSPACE = Path(__file__).resolve().parents[2]
RUNNER = WORKSPACE / "scripts/yolo11n/host_fp32_export_screen.py"
CAPTURE_RUNNER = WORKSPACE / "scripts/yolo11n/onnx_capture.py"
QUANTIZE_RUNNER = WORKSPACE / "scripts/yolo11n/quantize_static_packet.py"
SCREEN_HELPER = WORKSPACE / "scripts/yolo11n/host_fp32_export_screen.py"
SCREEN_HELPER_SHA256 = "579024fb364135a49e5cb2e3c2cc75fa7b456605fb2b2ccbf9897df4094398aa"
PAIRED_INT8_MODEL_SHA256 = "57201bbaa5e34229c1b4cc05d591dcfea14443c1d84cbddcc42b991e6b2fcc65"
SELECTIVE_INT8_MODEL_SHA256 = "084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c"
SELECTIVE_HOLDOUT64_MANIFEST_SHA256 = "de1db5b190bf38a6a955455220d0376fbe565fe1891a269000894d2805a22430"
PYTHON = WORKSPACE / ".venv-yolo11-export-20261116-terra-b761/bin/python"
CHECKPOINT = WORKSPACE / "results/m4/yolo11n-checkpoint-provenance-20261116-terra-94b6e2/official/yolo11n.pt"
MANIFEST = WORKSPACE / "results/m4/yolo11n-host-screen-cli-20261116-terra-fc44/inputs.json"
OUTPUT_LIMIT = 256 * 1024**2
CAPTURE_OUTPUT_LIMIT = 512 * 1024**2
RSS_LIMIT = 2 * 1024**3
FREE_LIMIT = 2 * 1024**3


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable unavailable")


def process_tree_rss(root_pid, proc=Path("/proc")):
    """Sum VmRSS for the still-visible descendants, shared pages included."""
    entries = {}
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        try:
            fields = {}
            for line in (p / "status").read_text().splitlines():
                if line.startswith(("PPid:", "VmRSS:")):
                    k, v = line.split(":", 1)
                    fields[k] = int(v.split()[0])
            entries[int(p.name)] = (fields["PPid"], fields.get("VmRSS", 0) * 1024)
        except (FileNotFoundError, ProcessLookupError, PermissionError, KeyError):
            continue
    found = {root_pid}
    while True:
        expanded = found | {pid for pid, (ppid, _) in entries.items() if ppid in found}
        if expanded == found:
            break
        found = expanded
    return sum(entries[pid][1] for pid in found if pid in entries)


def tree_bytes(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def descendants(root_pid):
    """Snapshot PID and starttime to avoid signalling recycled unrelated PIDs."""
    entries = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            raw = (p / "stat").read_text()
            fields = raw[raw.rfind(")") + 2:].split()
            entries[int(p.name)] = (int(fields[1]), fields[19])
        except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError, ValueError):
            continue
    found = {root_pid}
    while True:
        expanded = found | {pid for pid, (parent, _) in entries.items() if parent in found}
        if expanded == found:
            break
        found = expanded
    return {pid: entries[pid][1] for pid in found if pid in entries}


def signal_snapshot(snapshot, sig):
    for pid, start in snapshot.items():
        try:
            raw = Path(f"/proc/{pid}/stat").read_text()
            if raw[raw.rfind(")") + 2:].split()[19] == start:
                os.kill(pid, sig)
        except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError):
            continue


def terminate_group(proc, grace=3):
    """Signal only the captured own process tree, including separate sessions."""
    if proc.poll() is not None:
        return
    snapshot = descendants(proc.pid)
    signal_snapshot(snapshot, signal.SIGTERM)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    signal_snapshot(snapshot, signal.SIGKILL)
    if proc.poll() is None:
        proc.wait(timeout=grace)


def supervise(proc, root, timeout=300, interval=0.1, output_limit=OUTPUT_LIMIT):
    start = time.monotonic()
    peak = 0
    reason = None
    while proc.poll() is None:
        rss = process_tree_rss(proc.pid)
        peak = max(peak, rss)
        if rss >= RSS_LIMIT:
            reason = "rss_limit"
        elif time.monotonic() - start >= timeout:
            reason = "deadline"
        elif tree_bytes(root) > output_limit:
            reason = "output_limit"
        elif shutil.disk_usage(root).free < FREE_LIMIT:
            reason = "free_space"
        if reason:
            terminate_group(proc)
            break
        time.sleep(interval)
    code = proc.wait(timeout=3)
    return {"exit": code, "reason": reason, "elapsed_seconds": time.monotonic() - start,
            "peak_observed_tree_rss_bytes": peak, "rss_note": "sum RSS counts shared pages multiple times"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="new exclusive result directory")
    parser.add_argument("--execute-export", action="store_true", help="requires later separate approval")
    parser.add_argument("--capture-45", action="store_true",
                        help="prepare (not authorize) frozen 45-image ONNX capture")
    parser.add_argument("--paired-45", action="store_true",
                        help="paired FP32/INT8 fixed-45 raw capture; no timing")
    parser.add_argument("--paired-holdout64", action="store_true",
                        help="paired capture for the one frozen selective artifact/holdout64 allowlist")
    parser.add_argument("--quantize-static", action="store_true",
                        help="one guarded exploratory static-QDQ generation and load-only audit")
    parser.add_argument("--model")
    parser.add_argument("--paired-model")
    parser.add_argument("--manifest")
    parser.add_argument("--images-dir")
    parser.add_argument("--reference-inputs")
    parser.add_argument("--reference-outputs")
    parser.add_argument("--calibration-manifest")
    parser.add_argument("--evaluation-manifest")
    parser.add_argument("--screen-helper")
    parser.add_argument("--config")
    parser.add_argument("--class-metadata")
    args = parser.parse_args(argv)
    if sum((args.execute_export, args.capture_45, args.paired_45,
            args.paired_holdout64,
            args.quantize_static)) > 1:
        raise ValueError("export, capture, paired-capture and quantize-static modes are mutually exclusive")
    if args.execute_export and os.environ.get("APPROVED_CHECKPOINT_DESERIALIZATION") != "YES":
        raise RuntimeError("checkpoint deserialization not separately approved")
    if args.capture_45 and not all((args.model, args.manifest, args.images_dir,
                                    args.reference_inputs, args.reference_outputs)):
        raise ValueError("capture mode requires model, manifest, images-dir and both archived references")
    if args.paired_45 and not all((
            args.model, args.paired_model, args.manifest, args.images_dir,
            args.reference_inputs, args.reference_outputs)):
        raise ValueError("paired-45 requires FP32/candidate models, manifest, images-dir and both FP32 reference archives")
    if args.paired_holdout64 and not all((
            args.model, args.paired_model, args.manifest,
            args.reference_inputs, args.reference_outputs)):
        raise ValueError(
            "paired-holdout64 requires frozen models/manifest and archived FP32 controls")
    if args.quantize_static and not all((args.model, args.calibration_manifest,
                                         args.evaluation_manifest, args.screen_helper,
                                         args.config, args.class_metadata)):
        raise ValueError("quantize-static requires model, calibration/evaluation manifests, helper, config and class metadata")
    quant_inputs = None
    if args.quantize_static:
        quant_inputs = tuple(Path(value).absolute() for value in (
            args.model, args.calibration_manifest, args.evaluation_manifest,
            args.screen_helper, args.config, args.class_metadata))
        if any(path.is_symlink() or not path.is_file() for path in quant_inputs):
            raise ValueError("quantize-static protected inputs must be regular non-symlink files")
    paired_inputs = None
    selective_paired_inputs = None
    if args.paired_45:
        paired_inputs = tuple(Path(value).absolute() for value in (
            args.model, args.paired_model, args.manifest,
            args.reference_inputs, args.reference_outputs))
        if any(path.is_symlink() or not path.is_file() for path in paired_inputs):
            raise ValueError("paired-45 model/manifest/archive inputs must be regular non-symlink files")
        if sha(paired_inputs[0]) != "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d":
            raise ValueError("paired-45 FP32 baseline identity mismatch")
        if sha(paired_inputs[1]) != PAIRED_INT8_MODEL_SHA256:
            raise ValueError("paired-45 INT8 candidate identity mismatch")
        images_dir = Path(args.images_dir).absolute()
        if images_dir.is_symlink() or not images_dir.is_dir():
            raise ValueError("paired-45 image directory must be a regular directory")
    if args.paired_holdout64:
        selective_paired_inputs = tuple(Path(value).absolute() for value in (
            args.model, args.paired_model, args.manifest,
            args.reference_inputs, args.reference_outputs))
        if any(path.is_symlink() or not path.is_file()
               for path in selective_paired_inputs):
            raise ValueError("paired-holdout64 protected inputs must be regular non-symlink files")
        if sha(selective_paired_inputs[0]) != \
                "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d":
            raise ValueError("selective holdout FP32 baseline identity mismatch")
        if sha(selective_paired_inputs[1]) != SELECTIVE_INT8_MODEL_SHA256:
            raise ValueError("selective holdout candidate identity mismatch")
        if sha(selective_paired_inputs[2]) != SELECTIVE_HOLDOUT64_MANIFEST_SHA256:
            raise ValueError("selective holdout manifest identity mismatch")
    root = Path(args.root).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    if root.parent.resolve() != (WORKSPACE / "results/m4").resolve():
        raise ValueError("root must be a new direct child of results/m4")
    paired_mode = args.paired_45 or args.paired_holdout64
    bounded_mode = args.capture_45 or paired_mode or args.quantize_static
    timeout = (1200 if paired_mode else 600) if bounded_mode else 300
    output_limit = CAPTURE_OUTPUT_LIMIT if bounded_mode else OUTPUT_LIMIT
    if (mem_available() < 4 * 1024**3
            or shutil.disk_usage(root.parent).free < FREE_LIMIT + output_limit):
        raise RuntimeError("insufficient memory or disk")
    root.mkdir(mode=0o700)
    for name in ("output", "config", "cache", "home", "tmp"):
        (root / name).mkdir(mode=0o700)
    env = {
        "PATH": "/usr/bin:/bin", "HOME": "/tmp/screen/home", "TMPDIR": "/tmp/screen/tmp",
        "XDG_CACHE_HOME": "/tmp/screen/cache", "YOLO_CONFIG_DIR": "/tmp/screen/config",
        "YOLO_AUTOINSTALL": "False", "YOLO_OFFLINE": "True", "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        "PARENT_NETNS": os.readlink("/proc/self/ns/net"),
    }
    if args.execute_export:
        env["APPROVED_CHECKPOINT_DESERIALIZATION"] = "YES"
    if args.quantize_static:
        env["YOLO_QUANTIZE_STATIC_GUARDED"] = "YES"
    cmd = ["/usr/bin/bwrap", "--die-with-parent", "--unshare-user", "--unshare-net", "--new-session",
           "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
           "--dir", "/tmp/screen"]
    for name in ("output", "config", "cache", "home", "tmp"):
        cmd += ["--bind", str(root / name), "/tmp/screen/" + name]
    runner = (CAPTURE_RUNNER if args.capture_45 or paired_mode else
              QUANTIZE_RUNNER if args.quantize_static else RUNNER)
    cmd += ["--chdir", str(WORKSPACE), str(PYTHON), str(runner)]
    helper_hash = None
    if args.capture_45:
        model = Path(args.model).absolute()
        manifest = Path(args.manifest).absolute()
        images_dir = Path(args.images_dir).absolute()
        ref_inputs = Path(args.reference_inputs).absolute()
        ref_outputs = Path(args.reference_outputs).absolute()
        helper_hash = sha(SCREEN_HELPER)
        if images_dir.is_symlink() or not images_dir.is_dir():
            raise ValueError(f"capture image directory must be a regular directory: {images_dir}")
        for p in (model, manifest, ref_inputs, ref_outputs):
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"capture input must be a regular file: {p}")
        cmd += ["--model", str(model), "--manifest", str(manifest), "--images-dir", str(images_dir),
                "--reference-inputs", str(ref_inputs), "--reference-outputs", str(ref_outputs),
                "--screen-helper-sha256", helper_hash,
                "--output", "/tmp/screen/output/attempt"]
    elif args.paired_45:
        model, paired_model, manifest, ref_inputs, ref_outputs = paired_inputs
        images_dir = Path(args.images_dir).absolute()
        helper_hash = sha(SCREEN_HELPER)
        if helper_hash != SCREEN_HELPER_SHA256:
            raise ValueError("paired-45 requires the frozen shared preprocessing helper")
        cmd += ["--model", str(model), "--paired-model", str(paired_model),
                "--manifest", str(manifest), "--images-dir", str(images_dir),
                "--reference-inputs", str(ref_inputs),
                "--reference-outputs", str(ref_outputs),
                "--screen-helper-sha256", helper_hash,
                "--output", "/tmp/screen/output/attempt"]
    elif args.paired_holdout64:
        model, paired_model, manifest, ref_inputs, ref_outputs = selective_paired_inputs
        helper_hash = sha(SCREEN_HELPER)
        if helper_hash != SCREEN_HELPER_SHA256:
            raise ValueError("paired-holdout64 requires the frozen shared preprocessing helper")
        cmd += ["--model", str(model), "--paired-model", str(paired_model),
                "--manifest", str(manifest),
                "--reference-inputs", str(ref_inputs),
                "--reference-outputs", str(ref_outputs),
                "--screen-helper-sha256", helper_hash,
                "--profile", "selective_holdout64",
                "--output", "/tmp/screen/output/attempt"]
    elif args.quantize_static:
        model, calibration, evaluation, helper, config, class_metadata = quant_inputs
        helper_hash = sha(helper)
        if helper.resolve() != SCREEN_HELPER.resolve() or helper_hash != SCREEN_HELPER_SHA256:
            raise ValueError("quantize-static requires the frozen preprocessing helper path/hash")
        cmd += ["--model", str(model),
                "--calibration-manifest", str(calibration),
                "--evaluation-manifest", str(evaluation),
                "--screen-helper", str(helper),
                "--screen-helper-sha256", helper_hash,
                "--config", str(config),
                "--class-metadata", str(class_metadata),
                "--run-output", "/tmp/screen/output/attempt"]
    elif args.execute_export:
        cmd += ["--execute-export", "--run-root", "/tmp/screen/output/attempt",
                "--checkpoint", str(CHECKPOINT), "--image-manifest", str(MANIFEST)]
    else:
        cmd += ["--smoke", "--run-root", "/tmp/screen/output/attempt"]
    capture_hashes = None
    if args.capture_45 or paired_mode or args.quantize_static:
        input_values = ((args.model, args.manifest, args.reference_inputs, args.reference_outputs)
                        if args.capture_45 else
                        (args.model, args.paired_model, args.manifest,
                         args.reference_inputs, args.reference_outputs)
                        if paired_mode else
                        (args.model, args.calibration_manifest, args.evaluation_manifest,
                         args.screen_helper, args.config, args.class_metadata))
        capture_hashes = {
            str(Path(x).absolute()): sha(Path(x).absolute())
            for x in input_values
        }
        if args.capture_45 or paired_mode:
            capture_hashes[str(SCREEN_HELPER)] = helper_hash
        else:
            capture_hashes[str(Path(args.screen_helper).absolute())] = helper_hash
    if args.capture_45 or paired_mode:
        class_metadata = (WORKSPACE /
                          "results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json")
        capture_hashes[str(class_metadata)] = sha(class_metadata)
    packet = {"argv": cmd, "env": env,
              "mode": ("paired-capture-selective-holdout64" if args.paired_holdout64 else
                       "paired-capture-45" if args.paired_45 else
                       "capture-45" if args.capture_45 else
                       "quantize-static" if args.quantize_static else
                       "export" if args.execute_export else "smoke"),
              "checkpoint_sha256_expected": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
               "runner_sha256": sha(runner), "launcher_sha256": sha(Path(__file__).resolve()),
                "manifest_sha256": (
                    sha(Path(args.manifest).absolute()) if args.capture_45 or paired_mode else
                    sha(Path(args.calibration_manifest).absolute()) if args.quantize_static else
                    sha(MANIFEST)),
               "mem_available_before": mem_available(),
                "free_before": shutil.disk_usage(root).free, "deadline_seconds": timeout,
                "deadline_basis": ("1200s total for one sequential 72+69-call selective holdout capture"
                                   if args.paired_holdout64 else
                                   "1200s total for one sequential 103-call paired capture"
                                   if args.paired_45 else
                                   "600s single capture configuration"
                                   if args.capture_45 or args.quantize_static else
                                   "300s default bounded smoke/export launcher"),
                "paired_stage_call_budget": (
                    {"fp32": {"warmups": 5, "controls": 3, "evaluation": 45,
                              "total": 53},
                     "int8": {"warmups": 5, "controls": 0, "evaluation": 45,
                              "total": 50},
                     "total_calls": 103}
                    if args.paired_45 else
                    {"fp32": {"warmups": 5, "controls": 3, "evaluation": 64,
                              "total": 72},
                     "int8": {"warmups": 5, "controls": 0, "evaluation": 64,
                              "total": 69},
                     "total_calls": 141} if args.paired_holdout64 else None),
               "tree_rss_limit_bytes": RSS_LIMIT, "output_limit_bytes": output_limit,
               "poll_interval_seconds": 0.1, "network_namespace": "unshare-net",
               "capture_input_sha256": capture_hashes,
                 "capture_inputs": ([str(Path(x).absolute()) for x in
                                    (args.model, args.manifest, args.images_dir,
                                     args.reference_inputs, args.reference_outputs)]
                                   if args.capture_45 else
                                   [str(Path(x).absolute()) for x in
                                    (args.model, args.paired_model, args.manifest,
                                     args.images_dir, args.reference_inputs,
                                     args.reference_outputs)]
                                   if args.paired_45 else
                                   [str(Path(x).absolute()) for x in
                                    (args.model, args.paired_model, args.manifest,
                                     args.reference_inputs, args.reference_outputs)]
                                   if args.paired_holdout64 else
                                   [str(path) for path in quant_inputs]
                                   if args.quantize_static else None)}
    with (root / "packet.json").open("x") as f:
        json.dump(packet, f, indent=2)
    proc = None
    try:
        with (root / "child.stdout").open("xb") as out, (root / "child.stderr").open("xb") as err:
            proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, close_fds=True, start_new_session=True)
            result = supervise(proc, root, timeout=timeout, interval=0.1,
                               output_limit=output_limit)
            final_resources = {
                "free_bytes": shutil.disk_usage(root).free,
                "output_bytes": tree_bytes(root),
                "tree_rss_bytes": process_tree_rss(proc.pid),
                "mem_available_bytes": mem_available(),
            }
            final_resources["passed"] = (
                final_resources["free_bytes"] >= FREE_LIMIT
                and final_resources["output_bytes"] <= output_limit
                and final_resources["tree_rss_bytes"] < RSS_LIMIT
            )
            result["final_resource_check"] = final_resources
            if not final_resources["passed"] and result["reason"] is None:
                result["reason"] = "final_resource_check"
                result["exit"] = 2
    except Exception as exc:
        if proc is not None:
            terminate_group(proc)
        result = {"status": "launcher_failure", "type": type(exc).__name__, "error": str(exc)}
        with (root / "launcher-result.json").open("x") as f:
            json.dump(result, f, indent=2)
        raise
    with (root / "launcher-result.json").open("x") as f:
        json.dump(result, f, indent=2)
    return 0 if result["exit"] == 0 and result["reason"] is None else 2


if __name__ == "__main__":
    sys.exit(main())
