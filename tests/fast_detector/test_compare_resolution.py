import json
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/fast_detector"))
from compare_resolution import compare, sha, verify


class CompareResolutionTests(unittest.TestCase):
    def test_intermediate_deltas_and_protocol_check(self):
        config_fields = ("checkpoint_sha256", "class_names", "python", "versions", "cv2",
                         "torch_intra_threads", "torch_interop_threads", "opencv_threads")
        metric_fields = ("mapping", "pycocotools", "fixed_point_iou",
                         "fixed_point_min_confidence", "small_operating_point")

        def fake_verify(capture, metrics_file, variant, size, manifest):
            config = dict.fromkeys(config_fields, "same")
            config["predict_kwargs"] = dict.fromkeys(
                ("rect", "device", "conf", "iou", "max_det", "agnostic_nms", "augment", "nms", "quantize"), "same")
            metrics = {**dict.fromkeys(metric_fields, "same"), "fixed_point_micro": {"gt": 1100}}
            metrics.update(dict.fromkeys(("mAP50_95", "mAP50", "small_AR50_95"), {320: .1, 416: .2, 640: .4}[size]))
            return config, metrics

        source = [("A0", Path("low"), Path("high"), Path("high/metrics.json"))]
        with patch("compare_resolution.verify", side_effect=fake_verify):
            result = compare(Path("manifest.json"), source, intermediate=Path("mid"))
        self.assertAlmostEqual(result["A0"]["mAP50_95"]["delta_pp_416_minus_320"], 10)
        self.assertAlmostEqual(result["A0"]["small_AR50_95"]["delta_pp_416_minus_640"], -20)

        def changed_verify(capture, metrics_file, variant, size, manifest):
            config, metrics = fake_verify(capture, metrics_file, variant, size, manifest)
            if size == 416:
                config["predict_kwargs"]["nms"] = False
            return config, metrics

        with patch("compare_resolution.verify", side_effect=changed_verify):
            with self.assertRaisesRegex(ValueError, "unpaired 416"):
                compare(Path("manifest.json"), source, intermediate=Path("mid"))

    def test_artifact_checks_and_resolution_guard(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"id": str(i), "sha256": str(i), "width": 640, "height": 480} for i in range(240)]
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"images": rows}))
            annotations = root / "annotations.json"
            annotations.write_text("{}")
            predictions = root / "predictions.jsonl"
            predictions.write_text("".join(json.dumps(row) + "\n" for row in rows))
            (root / "config.json").write_text(json.dumps({
                "variant": "A0", "dataset_manifest_sha256": sha(manifest), "head_end2end": False,
                "predict_kwargs": {"imgsz": 320, "device": "cpu", "quantize": 32},
            }))
            metrics = root / "metrics.json"
            content = {"variant": "A0", "scope": "common21", "manifest_sha256": sha(manifest),
                       "annotation_sha256": sha(annotations), "predictions_sha256": sha(predictions),
                       "per_class": [None] * 21, "images": 240}
            metrics.write_text(json.dumps(content))
            self.assertEqual(verify(root, metrics, "A0", 320, manifest)[1]["images"], 240)
            with self.assertRaisesRegex(ValueError, "resolution or precision"):
                verify(root, metrics, "A0", 640, manifest)
            predictions.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                verify(root, metrics, "A0", 320, manifest)
            content["predictions_sha256"] = sha(predictions)
            metrics.write_text(json.dumps(content))
            with self.assertRaisesRegex(ValueError, "prediction/frame mismatch"):
                verify(root, metrics, "A0", 320, manifest)
