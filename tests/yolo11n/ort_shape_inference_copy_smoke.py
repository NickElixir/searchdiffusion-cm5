"""One bounded real-ORT smoke for shape-inference writes beside its input.

The parent creates a deterministic synthetic Conv model. Its worker is run in
bwrap with a read-only source mount and a single writable output mount.
No quantizer, calibration reader, session, or inference is used.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


WORKSPACE = Path(__file__).resolve().parents[2]
PYTHON = WORKSPACE / ".venv-yolo11-export-20261116-terra-b761/bin/python"
LAUNCHER = WORKSPACE / "scripts/yolo11n/host_fp32_screen_launcher.py"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def signatures(model):
    def signature(value):
        tensor = value.type.tensor_type
        dims = [dim.dim_value if dim.dim_value else dim.dim_param
                for dim in tensor.shape.dim]
        return {"name": value.name, "shape": dims, "elem_type": tensor.elem_type}
    return {
        "inputs": [signature(value) for value in model.graph.input],
        "outputs": [signature(value) for value in model.graph.output],
    }


def worker(source_path, writable_root):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization.quant_utils import load_model_with_shape_infer

    source_path = Path(source_path)
    writable_root = Path(writable_root)
    source_hash_before = sha256(source_path)
    stage = writable_root / "ort-input-stage"
    stage.mkdir(mode=0o700)
    copy_path = stage / "tiny-conv-working-copy.onnx"
    with source_path.open("rb") as src, copy_path.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    copy_hash = sha256(copy_path)
    if copy_hash != source_hash_before:
        raise AssertionError("staged synthetic ONNX is not byte-identical")

    inferred = load_model_with_shape_infer(copy_path)
    if not isinstance(inferred, onnx.ModelProto):
        raise AssertionError("ORT shape loader did not return ModelProto")
    onnx.checker.check_model(inferred)
    actual_signatures = signatures(inferred)
    expected_signatures = {
        "inputs": [{"name": "images", "shape": [1, 1, 5, 5], "elem_type": 1}],
        "outputs": [{"name": "detections", "shape": [1, 1, 3, 3], "elem_type": 1}],
    }
    if actual_signatures != expected_signatures:
        raise AssertionError(f"unexpected inferred signatures: {actual_signatures}")
    source_hash_after = sha256(source_path)
    if source_hash_after != source_hash_before:
        raise AssertionError("read-only synthetic source changed")
    outside_inferred = source_path.with_name(source_path.stem + "-inferred" + source_path.suffix)
    if outside_inferred.exists():
        raise AssertionError("shape inference left sibling scratch beside read-only source")
    stage_files = sorted(path.name for path in stage.iterdir())
    if any("inferred" in name for name in stage_files):
        raise AssertionError(f"shape-inference scratch was not cleaned in stage: {stage_files}")
    if any(path.resolve().is_relative_to(writable_root.resolve()) is False
           for path in stage.iterdir()):
        raise AssertionError("stage output escaped controlled writable root")
    record = {
        "status": "PASS",
        "started_utc": utc_now(),
        "source_path": str(source_path),
        "source_sha256_before": source_hash_before,
        "source_sha256_after": source_hash_after,
        "working_copy_path": str(copy_path),
        "working_copy_sha256": copy_hash,
        "working_copy_byte_identical": copy_hash == source_hash_before,
        "inferred_sibling_outside_writable_root": str(outside_inferred),
        "inferred_sibling_outside_exists": outside_inferred.exists(),
        "ort_version": ort.__version__,
        "onnx_version": onnx.__version__,
        "loader": "onnxruntime.quantization.quant_utils.load_model_with_shape_infer",
        "loader_returned_model_proto": True,
        "checker": "onnx.checker.check_model passed",
        "inferred_signatures": actual_signatures,
        "stage_files_after_loader": stage_files,
        "inference_session_created": False,
        "inference_calls": 0,
        "calibration_images": 0,
    }
    with (writable_root / "worker-result.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps(record, indent=2))


def make_synthetic(source_path):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    rng = np.random.default_rng(0)
    weights = rng.normal(size=(1, 1, 3, 3)).astype(np.float32)
    graph = helper.make_graph(
        nodes=[helper.make_node("Conv", ["images", "weights"], ["detections"],
                                name="synthetic_conv")],
        name="seed0_tiny_conv_shape_inference",
        inputs=[helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT,
                                              [1, 1, 5, 5])],
        outputs=[helper.make_tensor_value_info("detections", onnx.TensorProto.FLOAT,
                                               [1, 1, 3, 3])],
        initializer=[numpy_helper.from_array(weights, name="weights")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    source_path.parent.mkdir(mode=0o700)
    onnx.save_model(model, str(source_path))


def load_launcher_monitor():
    spec = importlib.util.spec_from_file_location(
        "_bounded_host_launcher_for_ort_copy_smoke", LAUNCHER)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load existing resource monitor {LAUNCHER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RSS_LIMIT = 512 * 1024**2
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--source")
    parser.add_argument("--writable-root")
    args = parser.parse_args()
    if args.worker:
        if not args.source or not args.writable_root:
            parser.error("--worker requires --source and --writable-root")
        worker(args.source, args.writable_root)
        return 0

    root = Path(args.root).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"smoke evidence root must be new: {root}")
    root.mkdir(mode=0o700)
    source_path = root / "source" / "tiny-conv-seed0.onnx"
    output_root = root / "writable"
    output_root.mkdir(mode=0o700)
    make_synthetic(source_path)
    source_hash = sha256(source_path)
    argv = [
        "/usr/bin/bwrap", "--die-with-parent", "--unshare-user", "--unshare-net",
        "--new-session", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp", "--dir", "/tmp/ort-copy-smoke",
        "--dir", "/tmp/ort-copy-smoke/source", "--dir", "/tmp/ort-copy-smoke/writable",
        "--ro-bind", str(source_path), "/tmp/ort-copy-smoke/source/tiny-conv-seed0.onnx",
        "--bind", str(output_root), "/tmp/ort-copy-smoke/writable",
        "--chdir", str(WORKSPACE), str(PYTHON), str(Path(__file__).resolve()),
        "--root", "/tmp/ort-copy-smoke/writable", "--worker",
        "--source", "/tmp/ort-copy-smoke/source/tiny-conv-seed0.onnx",
        "--writable-root", "/tmp/ort-copy-smoke/writable",
    ]
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp/ort-copy-smoke/writable",
        "TMPDIR": "/tmp/ort-copy-smoke/writable",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    (root / "sandbox.argv.json").write_text(json.dumps(argv, indent=2) + "\n")
    (root / "sandbox.env.json").write_text(json.dumps(env, indent=2) + "\n")
    (root / "source.sha256.before").write_text(source_hash + "\n")
    (root / "started-utc").write_text(utc_now() + "\n")
    monitor = load_launcher_monitor()
    with (root / "sandbox.stdout").open("xb") as stdout, \
            (root / "sandbox.stderr").open("xb") as stderr:
        proc = subprocess.Popen(
            argv, env=env, stdout=stdout, stderr=stderr, close_fds=True,
            start_new_session=True)
        monitored = monitor.supervise(
            proc, root, timeout=60, interval=0.1,
            output_limit=64 * 1024**2)
    source_hash_after = sha256(source_path)
    (root / "source.sha256.after").write_text(source_hash_after + "\n")
    record = {
        "status": "PASS" if monitored["exit"] == 0 and monitored["reason"] is None else "FAIL",
        "started_utc": (root / "started-utc").read_text().strip(),
        "finished_utc": utc_now(),
        "exact_bwrap_argv": argv,
        "clean_environment": env,
        "source_sha256_before": source_hash,
        "source_sha256_after": source_hash_after,
        "source_unchanged": source_hash == source_hash_after,
        "execution_monitor": monitored,
        "limits": {"deadline_seconds": 60, "sample_interval_seconds": 0.1,
                   "sampled_tree_rss_limit_bytes": 512 * 1024**2,
                   "output_limit_bytes": 64 * 1024**2},
        "network_namespace": "bwrap --unshare-net",
        "workspace_mount": "read-only",
        "source_model_mount": "read-only bind",
        "writable_mount": str(output_root),
        "synthetic_model": {
            "seed": 0, "op": "Conv", "input": [1, 1, 5, 5],
            "output": [1, 1, 3, 3], "source_sha256": source_hash,
        },
    }
    with (root / "smoke-record.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps(record, indent=2))
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
