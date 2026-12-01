#!/usr/bin/env python3
"""Y0.2 diagnostics using frozen annotations and existing model artifacts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import re

from capture_reference import sha, unique_json
from evaluate_container_recall import MODEL_SHA, iou

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/y02-ibadas-klt-20261201-01"
AUDIT = ROOT / "experiments/Y0.1-b0-cpu-audit-20261201T161643Z-imac"
SPEC = ROOT / "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md"
PROMPTS = ["plastic tote", "open plastic storage container", "plastic storage bin",
           "plastic crate", "KLT container"]
SPECIAL = {
    "Handbag/Satchel": ("partial", [12], [], "Coverage of satchel not verified."),
    "Bowl/Basin": ("partial", [29], [], "Coverage of basin not verified."),
    "Monitor/TV": ("partial", [23], [], "Coverage of computer monitors not verified."),
    "Orange/Tangerine": ("merge", [106, 128], [], "Two named channels; post-decode only."),
    "Stuffed Toy": ("ambiguous", [], [47, 70], "toy is broader; teddy bear is narrower."),
    "Other Balls": ("ambiguous", [], [194], "Tennis ball is only a possible member, not the full residual class."),
    "Wallet/Purse": ("missing", [], [], "No corresponding V1 name; handbag is not a substitute."),
    "Flask": ("missing", [], [], "No flask/thermos V1 name; bottle/kettle are not substitutes."),
}


def load(path):
    return json.loads(path.read_bytes())


def dataset():
    manifest = load(DATA / "manifest.json")
    annotations = DATA / "container_annotations.json"
    assert sha(annotations) == manifest["annotation_sha256"]
    return manifest["images"], load(annotations)["images"]


def native():
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(4)
    model_path = AUDIT / "yolo26n-objv1-150.pt"
    assert sha(model_path) == MODEL_SHA
    model = YOLO(str(model_path), task="detect")
    names = {int(i): n for i, n in model.names.items()}
    assert names == {int(i): n for i, n in load(AUDIT / "names.json")["model_names"].items()}
    return model, names, {"checkpoint_sha256": MODEL_SHA, "torch": torch.__version__,
                          "ultralytics": ultralytics.__version__, "platform": platform.platform()}


def mapping(out, names):
    spec = SPEC.read_text().split("objects365_classes:\n", 1)[1].split("```", 1)[0]
    rows = []
    for reduced, (v2, canonical) in enumerate(re.findall(r"^  (\d+): (.+)$", spec, re.M)):
        if canonical in SPECIAL:
            status, ids, candidates, note = SPECIAL[canonical]
        else:
            ids = [idx for idx, name in names.items() if name.casefold() == canonical.casefold()]
            assert len(ids) == 1, (canonical, ids)
            status, candidates, note = "name_match", [], "Unique case-insensitive name; no annotation-boundary equivalence claim."
        rows.append(dict(canonical_class_name=canonical, approved_v2_index=int(v2),
                         approved_v2_json_category_id=int(v2)+1, proposed_reduced_model_class_index=reduced,
                         source_dataset="Objects365 v1", source_category_id=None, relationship=status, note=note,
                         source_model_outputs=[dict(index=i, original_class_name=names[i]) for i in ids],
                         candidate_outputs=[dict(index=i, original_class_name=names[i]) for i in candidates]))
    assert len(rows) == 65 and len({r["canonical_class_name"] for r in rows}) == 65
    assert all(r["source_model_outputs"] or r["relationship"] in {"ambiguous", "missing"} for r in rows)
    unique_json(out / "objects365_65_corrected_mapping.json", {
        "status": "audited; not deployable as a complete V1 mapping", "source_checkpoint_sha256": MODEL_SHA,
        "spec_sha256": sha(SPEC), "counts": dict(Counter(r["relationship"] for r in rows)),
        "source_category_id_note": "V1 checkpoint channel indices are known; V1 annotation IDs not inferred. V2 IDs refer to the prior DaTaSeg validation metadata audit.",
        "classes": rows})


def analyze(detections, gt):
    ordered = []
    for box in gt["xyxy"]:
        ranked = sorted((dict(p, iou=iou(p["xyxy"], box)) for p in detections),
                        key=lambda p: (-p["iou"], -p["score"], p["class_id"]))
        ordered.append(dict(gt_xyxy=box, best=ranked[0] if ranked else None,
                            count_iou50=sum(p["iou"] >= .5 for p in ranked),
                            at_conf25_iou50=[p for p in ranked if p["iou"] >= .5 and p["score"] >= .25]))
    return ordered


def all_classes(out):
    rows, truth = dataset()
    captures = {640: DATA / "b0-640"}
    more = DATA.parent / "y02-ibadas-klt-section25-20261201-01"
    captures.update({n: more / f"b0-{n}" for n in (320, 416) if (more / f"b0-{n}/summary.json").exists()})
    runs = {}
    for size, capture in captures.items():
        config, summary = load(capture / "config.json"), load(capture / "summary.json")
        preds = capture / "predictions.jsonl"
        assert sha(preds) == summary["prediction_sha256"]
        assert config["dataset_manifest_sha256"] == sha(DATA / "manifest.json")
        assert len(config["class_names"]) == 365
        per_image, counts = [], []
        for row, line in zip(rows, preds.read_text().splitlines(), strict=True):
            entry = json.loads(line)
            assert all(row[k] == entry[k] for k in ("id", "sha256", "width", "height"))
            assert all(p["name"] == config["class_names"][str(p["class_id"])] for p in entry["detections"])
            counts.append(len(entry["detections"]))
            per_image.append(dict(id=row["id"], targets=analyze(entry["detections"], truth[row["id"]])))
        targets = [t for r in per_image for t in r["targets"]]
        runs[size] = dict(prediction_sha256=sha(preds), predict_kwargs=config["predict_kwargs"],
                          max_detections_observed=max(counts), at_cap=sum(n == config["predict_kwargs"]["max_det"] for n in counts),
                          captured_iou50=sum(t["count_iou50"] > 0 for t in targets),
                          conf25_iou50=sum(bool(t["at_conf25_iou50"]) for t in targets),
                          best_class_histogram=dict(Counter(t["best"]["name"] for t in targets if t["best"])),
                          per_image=per_image)
    unique_json(out / "all_class_analysis.json", runs)


def reference(out, controls):
    model, names, provenance = native()
    default_model, _, _ = native()
    rows, truth = dataset()
    saved = {p["id"]: p["detections"] for p in
             map(json.loads, (DATA / "b0-640/predictions.jsonl").read_text().splitlines())}
    old = load(DATA / "b0-640/config.json")["predict_kwargs"]
    settings = {k: v for k, v in old.items() if k != "nms"}

    def predict(predictor, path, kwargs):
        result, = predictor.predict(str(path), **kwargs)
        return [dict(class_id=int(c), name=names[int(c)], score=s, xyxy=b) for c, s, b in
                zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist(), strict=True)]

    cases = []
    for row in rows[::5]:
        path, key = DATA / row["image_path"], row["id"]
        assert sha(path) == row["sha256"]
        # Explicit nms=True reproduces the saved run; package defaults are checked separately.
        compatible = predict(model, path, dict(settings, nms=True))
        default = predict(default_model, path, settings)
        equal = saved[key] == compatible
        cases.append(dict(id=key, hash=row["sha256"], exact_same_settings=equal,
                          same_settings=compatible, default_nms=default,
                          default_nms_targets=analyze(default, truth[key])))
    controls_result = []
    if controls:
        for path in sorted(controls.glob("*.jpg")):
            controls_result.append(dict(file=path.name, sha256=sha(path), predictions=predict(default_model, path, settings)))
    unique_json(out / "reference.json", dict(**provenance, explicit_nms_kwargs=old,
                                             package_default_nms_kwargs=settings, cases=cases, controls=controls_result))


def yoloe(out, text_dir):
    import clip
    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    files = [text_dir / "mobileclip2_b_ts2ep_n1.onnx", text_dir / "yoloe26n_text_head_standalone.onnx",
             ROOT / "results/dynamic_vocabulary/e2_12/yoloe26n_variable_n_v2.onnx"]
    encoder, head, detector = [ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]) for p in files]

    def embeddings(names):
        raw = np.concatenate([encoder.run(["raw_text_embeddings"],
                              {"tokens": clip.tokenize([name]).numpy().astype(np.int32)})[0] for name in names])[None]
        return head.run(["text_embeddings"], {"raw_text_embeddings": raw})[0]

    with np.load(ROOT / "models/yoloe26n/seven_classes_26n.npz", allow_pickle=False) as vocab:
        parity = float(np.max(np.abs(embeddings(vocab["names"].tolist()) - vocab["embeddings"])))
    assert parity < 1e-4, parity
    emb = embeddings(PROMPTS)
    np.savez(out / "prompt_embeddings.npz", embeddings=emb, names=PROMPTS)
    rows, truth = dataset()
    predictions = []
    for row in rows:
        path = DATA / row["image_path"]
        assert sha(path) == row["sha256"]
        bgr = cv2.imread(str(path))
        im = LetterBox(new_shape=(640, 640), auto=False, stride=32)(image=bgr)
        x = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)[None]).astype(np.float32) / 255
        raw, _ = detector.run(None, {"images": x, "text_embeddings": emb})
        assert raw.shape == (1, 36 + len(PROMPTS), 8400) and np.isfinite(raw).all()
        boxes, = non_max_suppression(torch.from_numpy(raw), conf_thres=.001, iou_thres=.70, nc=len(PROMPTS), max_det=300)
        boxes[:, :4] = scale_boxes(im.shape[:2], boxes[:, :4], bgr.shape[:2])
        detections = [dict(xyxy=b, score=s, class_id=int(c), name=PROMPTS[int(c)])
                      for *b, s, c in boxes[:, :6].tolist()]
        predictions.append(dict(id=row["id"], detections=detections))
    metrics = {}
    for name in [*PROMPTS, "union"]:
        cases = []
        for entry in predictions:
            key = entry["id"]
            detections = [p for p in entry["detections"] if name == "union" or p["name"] == name]
            targets = analyze(detections, truth[key])
            assert len(targets) == 1  # one publisher-labelled foreground tote per frame
            cases.append(dict(id=key, **targets[0]))
        matched = [max(p["iou"] for p in case["at_conf25_iou50"]) for case in cases if case["at_conf25_iou50"]]
        metrics[name] = dict(matched=len(matched), total=len(rows), recall=len(matched)/len(rows),
                             mean_best_operating_iou=sum(matched)/len(matched) if matched else None, cases=cases)
    unique_json(out / "yoloe.json", dict(runtime=ort.__version__, artifacts={str(p.relative_to(ROOT)): sha(p) for p in files},
                                        embedding_parity_max_abs=parity, manifest_sha256=sha(DATA / "manifest.json"),
                                        prompts=PROMPTS, confidence_floor=.001, confidence_operating=.25, iou=.50,
                                        metrics=metrics, predictions=predictions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["mapping", "all", "reference", "yoloe"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--text-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "mapping":
        mapping(args.out, native()[1])
    elif args.mode == "all":
        all_classes(args.out)
    elif args.mode == "reference":
        reference(args.out, args.controls)
    else:
        yoloe(args.out, args.text_dir.resolve())
