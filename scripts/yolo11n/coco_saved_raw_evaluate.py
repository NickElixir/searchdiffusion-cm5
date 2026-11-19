"""Prepare and, only after explicit review, evaluate saved YOLO raw outputs.

The prepare and synthetic-smoke modes never load a model, run inference, or
compute metrics on the 32-image GT packet.  Actual evaluation is an offline,
review-gated mode using the already captured raw tensors.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
GT_RUN = ROOT / "results/m4/yolo11n-gt32-annotations-20261119-luna-7d2c"
GT_SUBSET = GT_RUN / "coco_train_gt32_subset.json"
GT_REPORT = GT_RUN / "GT_REPORT.json"
GT_JOIN = GT_RUN / "image-join.json"
GT_OFFICIAL_CHECK = GT_RUN / "official-image-metadata-check.json"
MANIFEST = ROOT / "results/m4/yolo11n-selective-prep-20261118-luna-01/proposed-holdout64-manifest.json"
CALIBRATION = ROOT / "results/m4/yolo11n-local45-int8-prep-20261118-luna-03/calibration-selection.json"
FP32_MODEL = ROOT / "results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/stage/yolo11n.onnx"
INT8_MODEL = ROOT / "results/m4/yolo11n-selective-int8-generation-20261119-luna-01/output/attempt/yolo11n-int8.onnx"
CLASS_METADATA = ROOT / "results/m4/yolo11n-fp32-export-20261116-terra-f931/output/attempt/02-original.json"
CAPTURE_ROOT = ROOT / "results/m4/yolo11n-selective-paired64-capture-20261119-luna-01/output/attempt"
PAIRED_CAPTURE = CAPTURE_ROOT / "paired-capture.json"
FP_CAPTURE = CAPTURE_ROOT / "fp32/capture.json"
INT8_CAPTURE = CAPTURE_ROOT / "int8/capture.json"
FP_RAW_DIR = CAPTURE_ROOT / "fp32"
INT8_RAW_DIR = CAPTURE_ROOT / "int8"
WHEEL = ROOT / "results/m4/yolo11n-coco-pycoco-20261116-terra-d18e/wheel/pycocotools-2.0.10-cp312-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
WHEEL_MANIFEST = ROOT / "results/m4/yolo11n-coco-pycoco-20261116-terra-d18e/wheel-manifest.json"
PYCOCO_TARGET = ROOT / "results/m4/yolo11n-gt32-metric-prep-20261119-luna-a6c1/pycocotools-target"

FP32_SHA = "baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d"
INT8_SHA = "084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c"
MANIFEST_SHA = "de1db5b190bf38a6a955455220d0376fbe565fe1891a269000894d2805a22430"
CALIBRATION_SHA = "d9edd37531973f82e2e9f9d12971373d2bd88ddd919a6a4d250731ce4af5fbdc"
FP_CAPTURE_SHA = "520a6b56276f16c7cea5b51379fc278686bd7ae104a995f5638f4679adac2478"
INT8_CAPTURE_SHA = "b5f9c6c8da914a8f7f590b815a96c8962d9ec52174c8da456cc01062ecd2d575"
PAIRED_CAPTURE_SHA = "58492d689401af9c996702212b8d74dc0acc20db2ca490f8f59947d7eff7cc50"
CLASS_METADATA_SHA = "2cd5be6ee2b25be4a9a4e1bac7e04e699f561527df327bf71ea4ab9ccd1ebb36"
GT_SUBSET_SHA = "c964a623aed320d65c85e7e65df79d5d0cf15cfa63ef13baf52acb79540dce01"
GT_ARCHIVE_SHA = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
WHEEL_SHA = "4539d8b29230de042f574012edd0b5227528da083c4f12bbd6488567aabd3920"
PYCOCO_PACKAGE_FILES = {
    "pycocotools/__init__.py": "d02e91fe125b82e6e5f0642b897f7439094506d06f32771b40d00170deb8eae1",
    "pycocotools/coco.py": "07f29665283eeb84deb940e7f28caabc0863f521089e1075165b9b32693a3f16",
    "pycocotools/cocoeval.py": "988485f79624cd42ceed9335d284df4cdcdf7b3d583e052fcbed2dd6bccf0267",
    "pycocotools/mask.py": "4d4788f995971c97c5548f0bd19941f6ec1faaf5d0d7fb6ec489256ff872c617",
    "pycocotools/_mask.abi3.so": "c3c9fd274562157d28c18253b19a3b2fe629f8cc8b93ce9fee0144025a4c0952",
    "pycocotools/__pycache__/__init__.cpython-312.pyc": "776680efd75bd033bebd4b611eea973171bc0acdfaade060bd254363ad3806f9",
    "pycocotools/__pycache__/coco.cpython-312.pyc": "4d4aaa4501f912ffef2f1d9ae3144116a64704c069fb7914208b8737cb3ec140",
    "pycocotools/__pycache__/cocoeval.cpython-312.pyc": "6291217d2b22c3c4c88e13da934c2ad09958650721399b64cbfd0a2816eb2e20",
    "pycocotools/__pycache__/mask.cpython-312.pyc": "e87e37cc6f6a5faaddce0e541db68d3070c2abae71cb0953a8dc26fe844642e3",
}
EXPECTED_RAW_SHAPE = (1, 84, 8400)
INPUT_SIZE = 640
OUTPUT_CAP = 64 * 1024**2
RSS_CAP = 2 * 1024**3
DEADLINE_SECONDS = 600
COCO_STATS = [
    "AP@[.50:.95]", "AP@.50", "AP@.75", "AP-small", "AP-medium", "AP-large",
    "AR@1", "AR@10", "AR@100", "AR-small", "AR-medium", "AR-large",
]
np = PIL = Image = prep = coco_eval = None


def ensure_core_libraries():
    """Lazy imports keep the actual-metrics parent limited to light preflight."""
    global np, PIL, Image, prep, coco_eval
    if np is None:
        import numpy
        import PIL as pil
        from PIL import Image as pil_image
        import coco_eval_prep
        import coco_fp32_evaluate
        np, PIL, Image = numpy, pil, pil_image
        prep, coco_eval = coco_eval_prep, coco_fp32_evaluate


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json_new(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def require_hash(path: Path, expected: str, label: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} is missing, symlinked or not regular: {path}")
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}; got {actual}")
    return actual


def verify_pycocotools_files():
    """Pin every installed package .py/.pyc/.so byte before importing it."""
    if not sys.dont_write_bytecode:
        raise RuntimeError("run Python with -B / PYTHONDONTWRITEBYTECODE=1")
    if PYCOCO_TARGET.is_symlink() or not PYCOCO_TARGET.is_dir():
        raise ValueError("approved pycocotools target absent or symlinked")
    package_root = PYCOCO_TARGET / "pycocotools"
    if package_root.is_symlink() or not package_root.is_dir():
        raise ValueError("approved pycocotools package absent or symlinked")
    actual = {}
    for path in package_root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlink in approved pycocotools package: {path}")
        if path.is_file():
            if len(actual) >= 16:
                raise ValueError("pycocotools package file-count cap exceeded")
            actual[path.relative_to(PYCOCO_TARGET).as_posix()] = sha256(path)
    if set(actual) != set(PYCOCO_PACKAGE_FILES):
        raise ValueError(
            "pycocotools package file set drift: "
            f"missing={sorted(set(PYCOCO_PACKAGE_FILES)-set(actual))}, "
            f"extra={sorted(set(actual)-set(PYCOCO_PACKAGE_FILES))}"
        )
    if actual != PYCOCO_PACKAGE_FILES:
        raise ValueError("approved pycocotools package bytes drifted")
    return actual


def import_verified_pycocotools(expected_files=None):
    """Verify frozen dependency payload before import and bind imports to it."""
    before = verify_pycocotools_files()
    if expected_files is not None and before != expected_files:
        raise ValueError("pycocotools dependency manifest differs from reviewed raw chain")
    if importlib.metadata.version("pycocotools") != "2.0.10":
        raise RuntimeError("pycocotools 2.0.10 required")
    modules = {
        name: importlib.import_module(name)
        for name in ("pycocotools", "pycocotools.coco", "pycocotools.cocoeval",
                     "pycocotools.mask", "pycocotools._mask")
    }
    expected = {
        "pycocotools": PYCOCO_TARGET / "pycocotools/__init__.py",
        "pycocotools.coco": PYCOCO_TARGET / "pycocotools/coco.py",
        "pycocotools.cocoeval": PYCOCO_TARGET / "pycocotools/cocoeval.py",
        "pycocotools.mask": PYCOCO_TARGET / "pycocotools/mask.py",
        "pycocotools._mask": PYCOCO_TARGET / "pycocotools/_mask.abi3.so",
    }
    for name, path in expected.items():
        if Path(modules[name].__file__).resolve() != path.resolve():
            raise RuntimeError(f"{name} imported from unexpected path: {modules[name].__file__}")
    if verify_pycocotools_files() != before:
        raise RuntimeError("pycocotools bytes changed during import")
    return modules, before


def category_mapping(class_names, categories):
    """Exact names only; unknown/ambiguous aliases are a hard failure."""
    ensure_core_libraries()
    return prep.category_map(class_names, categories)


def validate_gt(dataset, expected_images=32, expected_categories=80):
    """Validate structure without mutating GT, clipping boxes or recomputing area."""
    ensure_core_libraries()
    images = dataset.get("images")
    annotations = dataset.get("annotations")
    categories = dataset.get("categories")
    if not all(isinstance(v, list) for v in (images, annotations, categories)):
        raise ValueError("GT images/annotations/categories arrays required")
    image_sizes = prep.validate_images(images)
    if len(images) != expected_images:
        raise ValueError(f"expected exactly {expected_images} GT images, got {len(images)}")
    ids = set(image_sizes)
    filenames = [x.get("file_name") for x in images]
    if any(not isinstance(x, str) or Path(x).name != x for x in filenames):
        raise ValueError("GT has invalid file_name")
    if len(filenames) != len(set(filenames)):
        raise ValueError("duplicate GT file_name")
    catids = [x.get("id") for x in categories]
    names = [x.get("name") for x in categories]
    if (len(categories) != expected_categories or len(catids) != len(set(catids))
            or len(names) != len(set(names))):
        raise ValueError(f"GT must contain {expected_categories} uniquely named/ID'd categories")
    category_ids = set(catids)
    annotation_ids = []
    crowd_count = 0
    bounds_flags = []
    for a in annotations:
        ident = a.get("id")
        if type(ident) is not int or ident < 0:
            raise ValueError("invalid annotation id")
        annotation_ids.append(ident)
        if type(a.get("image_id")) is not int or a["image_id"] not in ids:
            raise ValueError("annotation references unknown image")
        if type(a.get("category_id")) is not int or a["category_id"] not in category_ids:
            raise ValueError("annotation references unknown category")
        box = a.get("bbox")
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
            raise ValueError("malformed/nonfinite annotation bbox")
        x, y, w, h = map(float, box)
        if w <= 0 or h <= 0:
            raise ValueError("nonpositive annotation bbox")
        area = a.get("area")
        if type(area) not in (int, float) or not math.isfinite(area) or area < 0:
            raise ValueError("malformed/nonfinite/negative official area")
        if type(a.get("iscrowd")) is not int or a["iscrowd"] not in (0, 1):
            raise ValueError("malformed iscrowd")
        crowd_count += a["iscrowd"]
        iw, ih = image_sizes[a["image_id"]]
        if x < 0 or y < 0 or x + w > iw or y + h > ih:
            bounds_flags.append({"annotation_id": ident, "image_id": a["image_id"],
                                 "bbox": list(box), "native_width": iw, "native_height": ih})
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError("duplicate annotation IDs")
    return image_sizes, category_ids, crowd_count, bounds_flags


def expected_coco_id(row):
    match = re.fullmatch(r"coco_2017:train2017:(\d+)", row.get("source_id", ""))
    filename = re.fullmatch(r"coco_train2017_(\d+)\.jpg", row.get("filename", ""))
    if not match or not filename or match.group(1) != filename.group(1):
        raise ValueError(f"COCO numeric ID/filename/source_id mismatch: {row}")
    return int(match.group(1))


def validate_stage_rows(stage_name, capture, manifest_by_source, gt_image_by_id,
                        model_sha, raw_dir, recalc_tensor_hashes):
    if capture.get("stage") != stage_name.upper():
        raise ValueError(f"{stage_name}: unexpected stage name")
    if capture.get("profile") != "selective_holdout64":
        raise ValueError(f"{stage_name}: wrong capture profile")
    if capture.get("model_sha256") != model_sha:
        raise ValueError(f"{stage_name}: capture references wrong model")
    if capture.get("manifest_sha256") != MANIFEST_SHA:
        raise ValueError(f"{stage_name}: manifest SHA mismatch")
    rows = capture.get("images")
    if not isinstance(rows, list) or len(rows) != 64:
        raise ValueError(f"{stage_name}: expected 64 saved evaluation rows")
    by_source = {}
    indices = set()
    for row in rows:
        source = row.get("source_id")
        if not isinstance(source, str) or source in by_source:
            raise ValueError(f"{stage_name}: missing/duplicate source_id")
        idx = row.get("index")
        if type(idx) is not int or idx < 0 or idx >= 64 or idx in indices:
            raise ValueError(f"{stage_name}: invalid/duplicate capture index")
        indices.add(idx)
        manifest_row = manifest_by_source.get(source)
        if manifest_row is None:
            raise ValueError(f"{stage_name}: capture source not in locked manifest: {source}")
        if row.get("filename") != manifest_row.get("filename"):
            raise ValueError(f"{stage_name}: source filename mismatch: {source}")
        if row.get("image_sha256") != manifest_row.get("sha256"):
            raise ValueError(f"{stage_name}: source image hash mismatch: {source}")
        if row.get("image") != manifest_row.get("path") and str(ROOT / manifest_row.get("path", "")) != row.get("image"):
            raise ValueError(f"{stage_name}: capture image path differs from manifest: {source}")
        by_source[source] = row
    if set(by_source) != set(manifest_by_source) or indices != set(range(64)):
        raise ValueError(f"{stage_name}: capture rows do not cover exact holdout64")

    mapped = {}
    for source, manifest_row in manifest_by_source.items():
        row = by_source[source]
        if manifest_row.get("origin") != "coco_2017":
            continue
        image_id = expected_coco_id(manifest_row)
        gt_image = gt_image_by_id.get(image_id)
        if gt_image is None:
            raise ValueError(f"{stage_name}: source COCO ID absent from GT: {image_id}")
        image_id_expected_name = f"{image_id:012d}.jpg"
        if gt_image.get("file_name") != image_id_expected_name:
            raise ValueError(f"{stage_name}: official GT filename mismatch for {image_id}")
        geom = row.get("letterbox")
        if not isinstance(geom, dict):
            raise ValueError(f"{stage_name}: saved letterbox geometry missing")
        native = geom.get("image_size")
        if native != [gt_image.get("width"), gt_image.get("height")]:
            raise ValueError(f"{stage_name}: saved native geometry differs from official GT")
        w, h = native
        scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
        resized_w, resized_h = round(w * scale), round(h * scale)
        expected_left, expected_top = (INPUT_SIZE - resized_w) // 2, (INPUT_SIZE - resized_h) // 2
        if (not math.isclose(float(geom.get("scale", float("nan"))), scale, rel_tol=0, abs_tol=1e-12)
                or geom.get("left") != expected_left or geom.get("top") != expected_top):
            raise ValueError(f"{stage_name}: saved letterbox transform is inconsistent with native dimensions")
        if (row.get("shape") != list(EXPECTED_RAW_SHAPE) or row.get("dtype") != "float32"
                or row.get("raw_file") != f"raw-{row['index']:02d}.npy"):
            raise ValueError(f"{stage_name}: invalid raw output identity/shape metadata")
        if len(row.get("tensor_sha256", "")) != 64:
            raise ValueError(f"{stage_name}: malformed input-tensor SHA")
        raw_path = raw_dir / row["raw_file"]
        raw_digest = require_hash(raw_path, row.get("raw_sha256", ""), f"{stage_name} raw[{row['index']}]")
        if raw_path.stat().st_size != row.get("raw_bytes"):
            raise ValueError(f"{stage_name}: raw byte size mismatch")
        raw = np.load(raw_path, allow_pickle=False)
        if raw.dtype != np.float32 or raw.shape != EXPECTED_RAW_SHAPE or not np.isfinite(raw).all():
            raise ValueError(f"{stage_name}: raw output wrong shape/dtype or contains nonfinite values")
        del raw
        if recalc_tensor_hashes:
            image_path = Path(row["image"])
            require_hash(image_path, row["image_sha256"], f"{stage_name} source image")
            with Image.open(image_path) as src:
                image = src.convert("RGB")
                if list(image.size) != native:
                    raise ValueError(f"{stage_name}: current source image geometry mismatch")
                tensor, scale2, left2, top2 = coco_eval.letterbox(image)
            feed = tensor.astype(np.float32, copy=False)
            tensor_digest = hashlib.sha256(feed.tobytes()).hexdigest()
            if (tensor_digest != row["tensor_sha256"] or
                    (scale2, left2, top2) != (geom["scale"], geom["left"], geom["top"])):
                raise ValueError(f"{stage_name}: recomputed input tensor/geometry differs from capture")
        else:
            tensor_digest = row["tensor_sha256"]
        mapped[source] = {
            "capture_index": row["index"],
            "source_id": source,
            "official_coco_image_id": image_id,
            "filename": row["filename"],
            "source_path": row["image"],
            "source_image_sha256": row["image_sha256"],
            "native_width": w,
            "native_height": h,
            "input_tensor_sha256": tensor_digest,
            "scale": geom["scale"],
            "left": geom["left"],
            "top": geom["top"],
            "raw_file": str(raw_path.relative_to(ROOT)),
            "raw_sha256": raw_digest,
            "raw_shape": row["shape"],
            "raw_dtype": row["dtype"],
        }
    return by_source, mapped


def inspect_inputs(recompute_tensors=True):
    ensure_core_libraries()
    input_hashes = {}
    expected = [
        (FP32_MODEL, FP32_SHA, "fp32 model"),
        (INT8_MODEL, INT8_SHA, "INT8 model"),
        (MANIFEST, MANIFEST_SHA, "holdout manifest"),
        (CALIBRATION, CALIBRATION_SHA, "calibration manifest"),
        (FP_CAPTURE, FP_CAPTURE_SHA, "FP32 capture metadata"),
        (INT8_CAPTURE, INT8_CAPTURE_SHA, "INT8 capture metadata"),
        (PAIRED_CAPTURE, PAIRED_CAPTURE_SHA, "paired capture metadata"),
        (CLASS_METADATA, CLASS_METADATA_SHA, "class metadata"),
        (GT_SUBSET, GT_SUBSET_SHA, "GT subset"),
        (WHEEL, WHEEL_SHA, "pycocotools wheel"),
    ]
    for path, digest, name in expected:
        input_hashes[str(path.relative_to(ROOT))] = require_hash(path, digest, name)
    if WHEEL.stat().st_size > 32 * 1024**2:
        raise ValueError("pycocotools wheel exceeds 32 MiB")
    wheel_meta = read_json(WHEEL_MANIFEST)
    if (wheel_meta.get("sha256") != WHEEL_SHA or wheel_meta.get("published_sha256") != WHEEL_SHA
            or wheel_meta.get("bytes") != WHEEL.stat().st_size
            or wheel_meta.get("pypi_url") != "https://pypi.org/pypi/pycocotools/2.0.10/json"
            or not str(wheel_meta.get("filename", "")).startswith("pycocotools-2.0.10-")):
        raise ValueError("saved PyPI wheel provenance metadata mismatch")
    if not PYCOCO_TARGET.is_dir() or PYCOCO_TARGET.is_symlink():
        raise ValueError("run-specific pycocotools target absent")
    pycocotools_files = verify_pycocotools_files()
    input_hashes.update({
        f"{PYCOCO_TARGET.relative_to(ROOT)}/{name}": digest
        for name, digest in pycocotools_files.items()
    })
    for path in (GT_REPORT, GT_JOIN, GT_OFFICIAL_CHECK,
                 ROOT / "scripts/yolo11n/coco_saved_raw_evaluate.py",
                 ROOT / "scripts/yolo11n/coco_fp32_evaluate.py",
                 ROOT / "scripts/yolo11n/coco_eval_prep.py",
                 ROOT / "scripts/yolo11n/host_fp32_export_screen.py",
                 ROOT / "scripts/yolo11n/host_fp32_screen_launcher.py"):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"required provenance/source file absent: {path}")
        input_hashes[str(path.relative_to(ROOT))] = sha256(path)

    manifest = read_json(MANIFEST)
    calibration = read_json(CALIBRATION)
    dataset = read_json(GT_SUBSET)
    gt_report = read_json(GT_REPORT)
    official_check = read_json(GT_OFFICIAL_CHECK)
    gt_join = read_json(GT_JOIN)
    if (gt_report.get("status") != "STRUCTURAL_QA_COMPLETE"
            or gt_report.get("matched_count") != 32
            or official_check.get("status") != "PASS"
            or len(gt_join.get("records", [])) != 32):
        raise ValueError("GT source/join review packet is not structurally complete")
    gt_image_sizes, gt_categories, crowd_count, bbox_bounds_flags = validate_gt(dataset)
    gt_by_id = {x["id"]: x for x in dataset["images"]}
    join_rows = gt_join.get("records", [])
    join_by_id = {x.get("image_id"): x for x in join_rows}
    check_rows = official_check.get("records", [])
    check_by_id = {x.get("image_id"): x for x in check_rows}
    if len(join_by_id) != 32 or len(check_by_id) != 32:
        raise ValueError("GT source metadata join has duplicate/missing IDs")
    target_rows = manifest["images"]
    if len(target_rows) != 64:
        raise ValueError("frozen evaluation manifest must contain 64 rows")
    manifest_by_source = {}
    for item in target_rows:
        source = item.get("source_id")
        if not isinstance(source, str) or source in manifest_by_source:
            raise ValueError("locked manifest source IDs missing or duplicate")
        manifest_by_source[source] = item
    gt_sources = [x for x in target_rows if x.get("origin") == "coco_2017"]
    if len(gt_sources) != 32:
        raise ValueError("expected exactly 32 COCO-origin holdout rows")
    target_source_ids = {x["source_id"] for x in gt_sources}
    target_ids = {expected_coco_id(x) for x in gt_sources}
    if len(target_ids) != 32 or target_ids != set(gt_by_id):
        raise ValueError("COCO source IDs do not cover exactly the GT subset IDs")
    for row in gt_sources:
        image_id = expected_coco_id(row)
        gt_image = gt_by_id[image_id]
        if (gt_image["file_name"] != f"{image_id:012d}.jpg"
                or [gt_image["width"], gt_image["height"]] != [row["width"], row["height"]]):
            raise ValueError(f"manifest-to-official-GT join mismatch: {row['source_id']}")
        join = join_by_id.get(image_id)
        official = check_by_id.get(image_id)
        coco_url = f"http://images.cocodataset.org/train2017/{image_id:012d}.jpg"
        if (join is None or join.get("join_status") != "matched"
                or join.get("local_sha256") != row["sha256"]
                or join.get("manifest_sha256") != row["sha256"]):
            raise ValueError(f"GT source image join/hash evidence mismatch: {row['source_id']}")
        if (official is None or official.get("source_id") != row["source_id"]
                or official.get("annotation_file_name") != gt_image["file_name"]
                or official.get("annotation_width") != gt_image["width"]
                or official.get("annotation_height") != gt_image["height"]
                or official.get("annotation_coco_url") != coco_url
                or not all(official.get("checks", {}).values())):
            raise ValueError(f"official COCO image metadata checks incomplete: {row['source_id']}")
    for record in dataset["annotations"]:
        if record["image_id"] not in target_ids or record["category_id"] not in gt_categories:
            raise ValueError("GT subset contains annotation outside selected image/category IDs")
    calibration_rows = calibration.get("images")
    if not isinstance(calibration_rows, list) or len(calibration_rows) != 64:
        raise ValueError("expected frozen calibration manifest with 64 records")
    cal_ids = {x.get("source_id") for x in calibration_rows}
    cal_shas = {x.get("sha256") for x in calibration_rows}
    holdout_ids = {x.get("source_id") for x in target_rows}
    holdout_shas = {x.get("sha256") for x in target_rows}
    if cal_ids & holdout_ids or cal_shas & holdout_shas:
        raise ValueError("calibration/evaluation source-ID or image-SHA leakage")

    original = read_json(CLASS_METADATA)
    names_object = original.get("head", {}).get("names")
    if not isinstance(names_object, dict) or set(names_object) != {str(i) for i in range(80)}:
        raise ValueError("model metadata names are not an exact 0..79 map")
    class_names = [names_object[str(i)] for i in range(80)]
    mapping = category_mapping(class_names, dataset["categories"])
    paired = read_json(PAIRED_CAPTURE)
    raw_names = paired.get("class_mapping")
    if not isinstance(raw_names, dict) or len(raw_names) != 80:
        raise ValueError("paired capture class mapping missing")
    if [raw_names.get(str(i)) for i in range(80)] != class_names:
        raise ValueError("paired capture and original model class names differ")

    fp_capture, int_capture = read_json(FP_CAPTURE), read_json(INT8_CAPTURE)
    fp_rows, fp_mapped = validate_stage_rows(
        "fp32", fp_capture, manifest_by_source, gt_by_id, FP32_SHA, FP_RAW_DIR, recompute_tensors)
    int_rows, int_mapped = validate_stage_rows(
        "int8", int_capture, manifest_by_source, gt_by_id, INT8_SHA, INT8_RAW_DIR, recompute_tensors)
    if set(fp_rows) != set(int_rows):
        raise ValueError("FP32/INT8 saved source ID sets differ")
    for source in fp_rows:
        a, b = fp_rows[source], int_rows[source]
        if (a.get("index") != b.get("index")
                or a.get("tensor_sha256") != b.get("tensor_sha256")
                or a.get("image_sha256") != b.get("image_sha256")):
            raise ValueError(f"paired capture source/index/input hash mismatch: {source}")
    if set(fp_mapped) != target_source_ids or set(int_mapped) != target_source_ids:
        raise ValueError("paired GT32 raw maps do not exactly cover target source IDs")
    rows = []
    for source in sorted(target_source_ids, key=lambda x: expected_coco_id(manifest_by_source[x])):
        f, q = fp_mapped[source], int_mapped[source]
        if f["input_tensor_sha256"] != q["input_tensor_sha256"]:
            raise ValueError(f"GT32 input tensor SHA mismatch between models: {source}")
        rows.append({
            "source_id": source,
            "official_coco_image_id": f["official_coco_image_id"],
            "capture_index": f["capture_index"],
            "native_width": f["native_width"],
            "native_height": f["native_height"],
            "input_tensor_sha256": f["input_tensor_sha256"],
            "letterbox": {"scale": f["scale"], "left": f["left"], "top": f["top"]},
            "source_image_sha256": f["source_image_sha256"],
            "fp32": {"model_sha256": FP32_SHA, "raw_file": f["raw_file"], "raw_sha256": f["raw_sha256"]},
            "selective_int8": {"model_sha256": INT8_SHA, "raw_file": q["raw_file"], "raw_sha256": q["raw_sha256"]},
            "official_file_name": gt_by_id[f["official_coco_image_id"]]["file_name"],
        })
    if len(rows) != 32 or len({r["capture_index"] for r in rows}) != 32:
        raise ValueError("GT32 chain must resolve to 32 unique saved capture indices")
    return {
        "status": "PASS_PREP_ONLY_NO_GT_METRICS",
        "scope": "offline input/source/raw-chain verification; no model inference and no GT32 predictions/AP",
        "git_revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                                       capture_output=True, text=True).stdout.strip(),
        "git_dirty": subprocess.run(["git", "status", "--short", "--untracked-files=normal"],
                                    cwd=ROOT, check=True, capture_output=True, text=True).stdout,
        "runtime": {"python": sys.version, "numpy": np.__version__, "Pillow": PIL.__version__,
                    "onnxruntime": importlib.metadata.version("onnxruntime"),
                    "pycocotools": importlib.metadata.version("pycocotools")},
        "data": {
            "holdout_manifest_sha256": MANIFEST_SHA,
            "holdout_split": "proposed selective64; 32 COCO train2017 + 32 OpenImages; seed=1 for holdout selection",
            "calibration_manifest_sha256": CALIBRATION_SHA,
            "calibration_seed": calibration.get("selection", {}).get("seed"),
            "calibration_count": len(calibration_rows),
            "calibration_evaluation_source_id_overlap": 0,
            "calibration_evaluation_image_sha_overlap": 0,
            "gt_subset_sha256": GT_SUBSET_SHA,
            "gt_archive_sha256_local_bytes_only": GT_ARCHIVE_SHA,
            "gt_image_count": len(dataset["images"]),
            "gt_annotation_count": len(dataset["annotations"]),
            "gt_category_count": len(dataset["categories"]),
            "gt_iscrowd_1_count": crowd_count,
            "gt_bbox_native_bounds_flags_count": len(bbox_bounds_flags),
            "gt_bbox_native_bounds_flags": bbox_bounds_flags,
            "gt_ignore_fields_present": sum("ignore" in a for a in dataset["annotations"]),
            "gt_area_preserved_without_recomputation": True,
            "gt_category_names_authoritative": True,
            "human_verified": False,
            "retrospective_train_subset_not_independent": True,
            "image_byte_to_original_coco_provenance_limit": (
                "source inventory/capture hashes and official filename/dimensions are joined; "
                "independent byte identity to original Flickr/COCO image was not proven"
            ),
        },
        "models": {
            "fp32": {"path": str(FP32_MODEL.relative_to(ROOT)), "sha256": FP32_SHA},
            "selective_int8": {"path": str(INT8_MODEL.relative_to(ROOT)), "sha256": INT8_SHA},
        },
        "captures": {
            "paired_capture_sha256": PAIRED_CAPTURE_SHA,
            "fp32_capture_sha256": FP_CAPTURE_SHA,
            "int8_capture_sha256": INT8_CAPTURE_SHA,
            "holdout64_complete_source_id_sets_equal": True,
            "holdout64_paired_input_tensor_hashes_equal": True,
            "gt32_covered_by_source_id_not_row_position": True,
            "gt32_pair_input_tensor_sha_match": True,
            "all_32_input_tensors_recomputed_from_saved_source_images": recompute_tensors,
            "onnxruntime_sessions_created": False,
            "inference_calls": 0,
        },
        "category_mapping": [
            {"class_index": i, "name": class_names[i], "category_id": mapping[i]}
            for i in range(80)
        ],
        "raw_chain": rows,
        "protocol_predeclared": {
            "input": "[1,84,8400] float32 saved output; no inference",
            "preprocess_source": "capture metadata native image_size/scale/left/top, verified against native official dimensions",
            "confidence_strict_gt": 0.001,
            "multi_label": True,
            "nms_iou": 0.7,
            "nms_classwise": True,
            "max_nms_candidates": 30000,
            "max_detections_per_image": 300,
            "coordinate_conversion": "decode with saved native transform, then clip via frozen coco_eval_prep.detection_to_coco",
            "coco_iou_thresholds": "0.50:0.05:0.95",
            "coco_recall_thresholds": 101,
            "coco_max_dets": [1, 10, 100],
            "no_threshold_tuning": True,
            "unknown_per_class_ap": None,
            "confidence_intervals": "none; n=32 retrospective diagnostic subset",
        },
        "input_hashes": input_hashes,
        "pycocotools_files": pycocotools_files,
    }


def stable_chain_digest(chain):
    """Git dirt is recorded as evidence but cannot perturb the frozen data hash."""
    stable = dict(chain)
    stable.pop("git_dirty", None)
    return hashlib.sha256(json.dumps(
        stable, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()).hexdigest()


def mini_eval(COCO, COCOeval, gt_data, detections):
    coco_gt = COCO()
    coco_gt.dataset = json.loads(json.dumps(gt_data))
    coco_gt.createIndex()
    if detections:
        coco_dt = coco_gt.loadRes(detections)
    else:
        coco_dt = coco_eval.empty_coco_results(coco_gt, COCO)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.imgIds = [gt_data["images"][0]["id"]]
    ev.params.catIds = [gt_data["categories"][0]["id"]]
    ev.params.maxDets = [1, 10, 100]
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def run_synthetic_smoke(output: Path):
    """Real pycocotools ABI/metric oracle tests on fabricated, one-image data only."""
    ensure_core_libraries()
    modules, dependency_files = import_verified_pycocotools()
    COCO = modules["pycocotools.coco"].COCO
    COCOeval = modules["pycocotools.cocoeval"].COCOeval
    info = {"description": "synthetic ABI/AP smoke; not project GT or model results"}
    mini_gt = {
        "info": info,
        "licenses": [],
        "images": [{"id": 900001, "file_name": "synthetic.jpg", "width": 640, "height": 480}],
        "categories": [{"id": 67, "name": "dining table", "supercategory": "furniture"}],
        "annotations": [{
            "id": 910001, "image_id": 900001, "category_id": 67,
            "bbox": [10.0, 20.0, 100.0, 80.0], "area": 8000.0, "iscrowd": 0,
        }, {
            "id": 910002, "image_id": 900001, "category_id": 67,
            "bbox": [500.0, 400.0, 20.0, 20.0], "area": 400.0, "iscrowd": 1,
        }],
    }
    before = json.dumps(mini_gt, sort_keys=True)
    perfect = [{"image_id": 900001, "category_id": 67, "bbox": [10, 20, 100, 80], "score": 0.9}]
    gt_sizes, _, crowd, _ = validate_gt(mini_gt, expected_images=1, expected_categories=1)
    if gt_sizes != {900001: (640, 480)} or crowd != 1:
        raise AssertionError("synthetic crowd/native-size invariant failed")
    ap1 = mini_eval(COCO, COCOeval, mini_gt, perfect)
    if not math.isclose(float(ap1.stats[0]), 1.0, abs_tol=1e-12):
        raise AssertionError(f"synthetic perfect-detection AP oracle not 1: {ap1.stats[0]}")
    empty = mini_eval(COCO, COCOeval, mini_gt, [])
    if not math.isclose(float(empty.stats[0]), 0.0, abs_tol=1e-12):
        raise AssertionError(f"synthetic empty-result AP oracle not 0: {empty.stats[0]}")

    # Category index -> sparse COCO ID, exact category names, no alias guessing.
    mapped = category_mapping(["dining table"], mini_gt["categories"])
    if mapped != {0: 67}:
        raise AssertionError(f"sparse category mapping failed: {mapped}")
    expect_raises_reason(lambda: category_mapping(["dining-table"], mini_gt["categories"]),
                         "model/annotation category names differ",
                         "unknown category must fail for intended reason")
    expect_raises_reason(lambda: category_mapping(["dining table", "dining table"], mini_gt["categories"]),
                         "invalid model names", "duplicate names must fail for intended reason")
    expect_raises_reason(
        lambda: validate_gt({**mini_gt, "images": mini_gt["images"] * 2},
                            expected_images=2, expected_categories=1),
        "invalid or duplicate image id", "duplicate image IDs must fail for intended reason")
    bad_bbox = json.loads(json.dumps(mini_gt))
    bad_bbox["annotations"][0]["bbox"][0] = float("nan")
    expect_raises_reason(lambda: validate_gt(bad_bbox, expected_images=1, expected_categories=1),
                         "malformed/nonfinite annotation bbox",
                         "nonfinite bbox must fail for intended reason")
    bad_area = json.loads(json.dumps(mini_gt))
    bad_area["annotations"][0]["area"] = float("nan")
    expect_raises_reason(lambda: validate_gt(bad_area, expected_images=1, expected_categories=1),
                         "malformed/nonfinite/negative official area",
                         "nonfinite area must fail for intended reason")
    bad_crowd = json.loads(json.dumps(mini_gt))
    bad_crowd["annotations"][0]["iscrowd"] = 2
    expect_raises_reason(lambda: validate_gt(bad_crowd, expected_images=1, expected_categories=1),
                         "malformed iscrowd", "invalid crowd must fail for intended reason")
    expect_raises(lambda: check_pair_hashes({"a": {"tensor_sha256": "x"}},
                                             {"a": {"tensor_sha256": "y"}}),
                  "paired input hash mismatch must fail")
    expect_raises(lambda: validate_raw_array(np.zeros((1, 83, 8400), dtype=np.float32)),
                  "malformed raw class dimension must fail")
    expect_raises(lambda: validate_raw_array(np.full(EXPECTED_RAW_SHAPE, np.nan, dtype=np.float32)),
                  "nonfinite raw tensor must fail")
    if json.dumps(mini_gt, sort_keys=True) != before:
        raise AssertionError("synthetic test mutated GT, area or crowd metadata")

    write_json_new(output, {
        "status": "PASS_SYNTHETIC_PYCOCOTOOLS_SMOKE_ONLY",
        "pycocotools_version": importlib.metadata.version("pycocotools"),
        "numpy_version": np.__version__,
        "python_version": sys.version,
        "pycocotools_files": dependency_files,
        "mini_image_id": 900001,
        "mini_sparse_category_id": 67,
        "perfect_bbox_ap": float(ap1.stats[0]),
        "empty_bbox_ap": float(empty.stats[0]),
        "checks": {
            "extension_import_and_ABI": "PASS",
            "perfect_bbox_ap_exact_1": "PASS",
            "empty_result_bbox_ap_exact_0": "PASS",
            "sparse_category_name_map": "PASS",
            "unknown_name_and_duplicates_fail_closed": "PASS",
            "duplicate_image_id_fail_closed": "PASS",
            "nonfinite_bbox_and_area_fail_closed": "PASS",
            "invalid_iscrowd_fail_closed": "PASS",
            "pair_tensor_sha_mismatch_fail_closed": "PASS",
            "malformed_and_nonfinite_raw_fail_closed": "PASS",
            "GT_area_and_crowd_not_mutated": "PASS",
        },
        "actual_gt32_predictions_or_metrics": False,
        "model_or_onnxruntime_loaded": False,
    })


def expect_raises(function, label):
    try:
        function()
    except (ValueError, TypeError, KeyError):
        return
    raise AssertionError(label)


def expect_raises_reason(function, expected_text, label):
    try:
        function()
    except (ValueError, TypeError, KeyError) as exc:
        if expected_text not in str(exc):
            raise AssertionError(
                f"{label}: expected {expected_text!r}, got {str(exc)!r}"
            ) from exc
        return
    raise AssertionError(f"{label}: expected exception was not raised")


def check_pair_hashes(fp_rows, int_rows):
    if set(fp_rows) != set(int_rows):
        raise ValueError("paired source IDs differ")
    for source in fp_rows:
        if fp_rows[source].get("tensor_sha256") != int_rows[source].get("tensor_sha256"):
            raise ValueError(f"paired tensor SHA mismatch: {source}")


def validate_raw_array(array):
    if not isinstance(array, np.ndarray) or array.shape != EXPECTED_RAW_SHAPE or array.dtype != np.float32:
        raise ValueError("expected raw float32 [1,84,8400]")
    if not np.isfinite(array).all():
        raise ValueError("raw tensor contains nonfinite values")


def metric_worker(output: Path, expected_chain_sha: str):
    """Worker, only started by the bounded/offline parent after review acceptance."""
    chain = inspect_inputs(recompute_tensors=True)
    actual_chain_sha = stable_chain_digest(chain)
    if actual_chain_sha != expected_chain_sha:
        raise ValueError("frozen raw-chain SHA changed after review")
    modules, _ = import_verified_pycocotools(chain["pycocotools_files"])
    COCO = modules["pycocotools.coco"].COCO
    COCOeval = modules["pycocotools.cocoeval"].COCOeval
    gt = read_json(GT_SUBSET)
    images = {x["id"]: (x["width"], x["height"]) for x in gt["images"]}
    # Use exact class-name->sparse-category mapping, not sorted category assumptions.
    names = [row["name"] for row in chain["category_mapping"]]
    category_by_index = category_mapping(names, gt["categories"])
    records_by_model = {}
    raw_chain = {x["source_id"]: x for x in chain["raw_chain"]}
    for model_key in ("fp32", "selective_int8"):
        predictions = []
        per_image = []
        for row in chain["raw_chain"]:
            link = row[model_key]
            raw_path = ROOT / link["raw_file"]
            require_hash(raw_path, link["raw_sha256"], f"{model_key} raw output")
            raw = np.load(raw_path, allow_pickle=False)
            validate_raw_array(raw)
            input_meta = row["letterbox"]
            detections = coco_eval.decode(
                raw, input_meta["scale"], input_meta["left"], input_meta["top"],
                row["official_coco_image_id"], images, category_by_index,
            )
            predictions.extend(detections)
            per_image.append({
                "source_id": row["source_id"],
                "image_id": row["official_coco_image_id"],
                "capture_index": row["capture_index"],
                "raw_sha256": link["raw_sha256"],
                "input_tensor_sha256": row["input_tensor_sha256"],
                "detections": len(detections),
            })
            del raw
        records_by_model[model_key] = (predictions, per_image)

    for model_key, (predictions, per_image) in records_by_model.items():
        sub = output / model_key
        sub.mkdir(mode=0o700)
        # Prediction output is run-specific, exclusive, and bounded by the parent.
        prediction_path = sub / "predictions.json"
        write_json_new(prediction_path, predictions)
        write_json_new(sub / "per-image.json", per_image)
        coco_gt = COCO()
        # COCOeval annotates in-memory GT dictionaries with private ignore flags;
        # keep the source packet and the next model's GT view unchanged.
        coco_gt.dataset = json.loads(json.dumps(gt))
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(str(prediction_path)) if predictions else \
            coco_eval.empty_coco_results(coco_gt, COCO)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = sorted(images)
        evaluator.params.catIds = [cat["id"] for cat in gt["categories"]]
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            evaluator.summarize()
        precision = evaluator.eval["precision"]
        class_ap = {}
        for index, category_id in enumerate(evaluator.params.catIds):
            values = precision[:, :, index, 0, 2]
            valid = values[values >= 0]
            class_ap[str(category_id)] = None if not valid.size else float(valid.mean())
        metrics = {
            "status": "complete",
            "model": model_key,
            "model_sha256": FP32_SHA if model_key == "fp32" else INT8_SHA,
            "gt_subset_sha256": GT_SUBSET_SHA,
            "predictions_sha256": sha256(prediction_path),
            "protocol": chain["protocol_predeclared"],
            "stats_names": COCO_STATS,
            "stats": evaluator.stats.tolist(),
            "per_category_ap": class_ap,
            "image_count": 32,
            "prediction_count": len(predictions),
            "per_image_sha256": sha256(sub / "per-image.json"),
            "category_mapping": chain["category_mapping"],
            "confidence_intervals": None,
            "interpretation": "retrospective 32-image COCO train subset; not official val and not independent confirmation",
        }
        write_json_new(sub / "metrics.json", metrics)
    write_json_new(output / "lineage.json", {
        "status": "complete",
        "raw_chain_sha256": actual_chain_sha,
        "gt_subset_sha256": GT_SUBSET_SHA,
        "paired_models": {"fp32": FP32_SHA, "selective_int8": INT8_SHA},
        "data_split": "32-image COCO train2017 retrospective diagnostic subset",
        "model_inference": False,
        "outputs": {
            name: {
                "predictions_sha256": sha256(output / name / "predictions.json"),
                "metrics_sha256": sha256(output / name / "metrics.json"),
                "per_image_sha256": sha256(output / name / "per-image.json"),
            }
            for name in records_by_model
        },
    })


def run_bounded_metric(output: Path, reviewer_file: Path):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"metric output must be a new path: {output}")
    if not output.is_absolute():
        output = ROOT / output
    if output.parent.resolve() != (ROOT / "results/m4").resolve():
        raise ValueError("metric output must be a direct child of results/m4")
    if reviewer_file.is_symlink() or not reviewer_file.is_file():
        raise ValueError("reviewer acceptance report is required")
    review = read_json(reviewer_file)
    if (review.get("status") not in ("PASS", "PARTIAL")
            or review.get("official_gt_use") is not True
            or not isinstance(review.get("raw_chain_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", review["raw_chain_sha256"])
            or review.get("gt_subset_sha256") != GT_SUBSET_SHA):
        raise ValueError("reviewer approval lacks accepted status or exact raw-chain/GT hashes")
    from host_fp32_screen_launcher import mem_available, supervise
    from host_fp32_screen_launcher import terminate_group, process_tree_rss, tree_bytes
    import shutil
    # Do only cheap parent preflight before launching the supervised worker.
    if mem_available() < 4 * 1024**3:
        raise RuntimeError("MemAvailable < 4 GiB preflight")
    if shutil.disk_usage(output.parent).free < 2 * 1024**3 + OUTPUT_CAP:
        raise RuntimeError("insufficient free disk/reserve")
    if (supervise.__globals__.get("RSS_LIMIT") != RSS_CAP
            or supervise.__globals__.get("FREE_LIMIT") != 2 * 1024**3):
        raise RuntimeError("existing supervisor resource limits do not match approved limits")
    output.mkdir(mode=0o700)
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp/gt32metric-home",
        "TMPDIR": "/tmp/gt32metric-tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONPATH": f"{PYCOCO_TARGET}:{ROOT / 'scripts/yolo11n'}",
        "PYTHONPYCACHEPREFIX": "/tmp/gt32metric-pycache",
    }
    worker_output = "/tmp/gt32metric/out"
    command = [
        "/usr/bin/bwrap", "--die-with-parent", "--unshare-user", "--unshare-net", "--new-session",
        "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--dir", "/tmp/gt32metric", "--dir", "/tmp/gt32metric-home", "--dir", "/tmp/gt32metric-tmp",
        "--dir", "/tmp/gt32metric-pycache",
        "--bind", str(output), worker_output,
        "--chdir", str(ROOT), sys.executable, "-B", str(Path(__file__).resolve()),
        "--mode", "metric-worker", "--output", worker_output,
        "--chain-sha256", review["raw_chain_sha256"],
    ]
    started = time.monotonic()
    child = None
    monitored = None
    worker_error = None
    try:
        with (output / "worker.stdout").open("xb") as stdout, (output / "worker.stderr").open("xb") as stderr:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                                     close_fds=True, start_new_session=True)
            monitored = supervise(child, output, timeout=DEADLINE_SECONDS, interval=0.1,
                                  output_limit=OUTPUT_CAP)
    except BaseException as exc:
        worker_error = {"type": type(exc).__name__, "error": str(exc)}
    finally:
        if child is not None and child.poll() is None:
            terminate_group(child)
            child.wait()
    # Always report the final resource state, including worker/supervisor failures.
    final_bytes_before_record = tree_bytes(output)
    final_free_before_record = shutil.disk_usage(output.parent).free
    final_rss = 0 if child is None else process_tree_rss(child.pid)
    result = {
        "status": "pending_final_resource_check",
        "reviewer_file_sha256": sha256(reviewer_file),
        "raw_chain_sha256_expected_from_review": review["raw_chain_sha256"],
        "command": command,
        "execution_provider": "saved raw tensors only; no ONNX Runtime session",
        "model_inference": False,
        "deadline_seconds": DEADLINE_SECONDS,
        "tree_rss_limit_bytes": RSS_CAP,
        "rss_sampling_interval_seconds": 0.1,
        "output_cap_bytes": OUTPUT_CAP,
        "free_space_reserve_bytes": 2 * 1024**3,
        "mem_available_preflight_bytes": mem_available(),
        "elapsed_seconds_including_supervision": time.monotonic() - started,
        "supervisor": monitored,
        "worker_error": worker_error,
    }
    # Include this final evidence file in the output cap and conservatively
    # account for one filesystem block when checking remaining free space.
    record_bytes = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    projected_output_bytes = final_bytes_before_record + len(record_bytes) + 4096
    projected_free_bytes = final_free_before_record - len(record_bytes) - 4096
    final_resources = {
        "checked": True,
        "output_tree_bytes_including_this_record": projected_output_bytes,
        "output_cap_bytes": OUTPUT_CAP,
        "free_bytes_before_record": final_free_before_record,
        "free_bytes_after_conservative_record_reserve": projected_free_bytes,
        "free_space_reserve_bytes": 2 * 1024**3,
        "final_process_tree_rss_bytes": final_rss,
        "rss_cap_bytes": RSS_CAP,
        "passed": bool(projected_output_bytes <= OUTPUT_CAP
                       and projected_free_bytes >= 2 * 1024**3
                       and final_rss < RSS_CAP),
    }
    result["final_resource_check"] = final_resources
    result["status"] = "complete" if (
        worker_error is None and monitored is not None
        and monitored.get("exit") == 0 and monitored.get("reason") is None
        and final_resources["passed"]
    ) else "failed"
    write_json_new(output / "bounded-run.json", result)
    if result["status"] != "complete":
        raise RuntimeError(f"bounded worker or final resource check failed: {result}")


def make_plan(output: Path, chain_sha: str):
    output = output.resolve()
    future_review = output / "reviewer-review.json"
    future_output = ROOT / "results/m4/yolo11n-gt32-ap32-postreview-20261119-luna-02"
    cmd = [
        ".venv-yolo11-export-20261116-terra-b761/bin/python",
        "-B",
        "scripts/yolo11n/coco_saved_raw_evaluate.py",
        "--mode", "actual-metrics",
        "--review-file", str(future_review.relative_to(ROOT)),
        "--output", str(future_output.relative_to(ROOT)),
    ]
    env = {
        "PYTHONPATH": "results/m4/yolo11n-gt32-metric-prep-20261119-luna-a6c1/pycocotools-target:scripts/yolo11n",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/gt32metric-pycache",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    return {
        "status": "PREPARED_NOT_AUTHORIZED_TO_RUN",
        "exact_future_command_after_reviewer_approval": (
            " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
            + " " + shlex.join(cmd)
        ),
        "future_output_path_must_still_be_checked_nonexistent": str(future_output.relative_to(ROOT)),
        "review_file_must_accept_exact_hashes": {
            "reviewer_report_path": str(future_review.relative_to(ROOT)),
            "raw_chain_sha256": chain_sha,
            "gt_subset_sha256": GT_SUBSET_SHA,
            "official_gt_use": True,
            "status": ["PASS", "PARTIAL"],
        },
        "no_metric_run_in_this_work_package": True,
        "no_model_inference": True,
        "host_only_not_cm5_validation": True,
    }


def cli(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prepare", "synthetic-smoke", "actual-metrics",
                                           "metric-worker"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-file", type=Path)
    parser.add_argument("--chain-sha256")
    args = parser.parse_args(argv)
    if args.mode == "metric-worker":
        if not args.chain_sha256:
            raise ValueError("internal worker requires frozen chain hash")
        metric_worker(args.output, args.chain_sha256)
        return 0
    if args.mode == "actual-metrics":
        if args.review_file is None:
            raise ValueError("--review-file is mandatory for actual metrics")
        run_bounded_metric(args.output, args.review_file)
        return 0
    if args.mode == "prepare":
        chain = inspect_inputs(recompute_tensors=True)
        chain_sha = stable_chain_digest(chain)
        write_json_new(args.output / "raw-chain.json", chain)
        write_json_new(args.output / "future-evaluation-plan.json", make_plan(args.output, chain_sha))
        write_json_new(args.output / "preparation-summary.json", {
            "status": "PREP_COMPLETE_NO_GT32_METRICS",
            "raw_chain_sha256": chain_sha,
            "raw_chain_path": str((args.output / "raw-chain.json").relative_to(ROOT)),
            "future_plan_path": str((args.output / "future-evaluation-plan.json").relative_to(ROOT)),
            "actual_predictions_generated": False,
            "actual_gt32_metrics_computed": False,
            "model_inference_or_session": False,
        })
        return 0
    if args.mode == "synthetic-smoke":
        run_synthetic_smoke(args.output)
        return 0
    raise AssertionError(args.mode)


if __name__ == "__main__":
    try:
        raise SystemExit(cli())
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise
