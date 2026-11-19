"""Synthetic contract tests; no model/image inference or artifact writes."""
import importlib.util
from pathlib import Path
import tempfile
import types
import unittest
import json
from unittest.mock import MagicMock, Mock, patch

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/yolo11n/onnx_capture.py"
spec = importlib.util.spec_from_file_location("onnx_capture", SCRIPT)
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


class CaptureContractTests(unittest.TestCase):
    def test_fixed_contract(self):
        self.assertEqual(capture.OUTPUT_SHAPE, (1, 84, 8400))
        self.assertEqual(capture.MAX_CAPTURE_BYTES, 512 * 1024**2)

    def test_rejects_existing_output_before_creation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "exists"
            p.mkdir()
            with self.assertRaises(FileExistsError):
                capture.validate("unused", "unused", p, "unused", "unused", "unused")

    def test_manifest_requires_exactly_45_and_all_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model, manifest, out = root / "model", root / "manifest.json", root / "new"
            images = root / "images"
            images.mkdir()
            model.write_bytes(b"model")
            rows = []
            for i in range(45):
                p = images / f"{i}.jpg"
                p.write_bytes(str(i).encode())
                rows.append({"filename": p.name, "sha256": "good"})
            manifest.write_text(json.dumps({"images": rows}))
            def fake_sha(path):
                path = Path(path)
                if path == model:
                    return capture.MODEL_SHA256
                if path == manifest:
                    return capture.EVAL45_MANIFEST_SHA256
                if path.name in ("ref-inputs.npz", "ref-outputs.npz"):
                    return (capture.REFERENCE_INPUTS_SHA256 if path.name.startswith("ref-inputs")
                            else capture.REFERENCE_ORT_SHA256)
                return "wrong" if path.name == "0.jpg" else "good"
            refs = root / "ref-inputs.npz", root / "ref-outputs.npz"
            for ref in refs:
                ref.write_bytes(b"reference")
            with patch.object(capture, "sha256", side_effect=fake_sha):
                with self.assertRaisesRegex(ValueError, "image hash mismatch"):
                    capture.validate(model, manifest, out, *refs, images)
            with patch.object(capture, "sha256", side_effect=fake_sha):
                rows.pop()
                manifest.write_text(json.dumps({"images": rows}))
                with self.assertRaisesRegex(ValueError, "exactly 45"):
                    capture.validate(model, manifest, out, *refs, images)

    def test_selective_profile_requires_exact_frozen_manifest_and_64_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model, manifest, out = root / "model", root / "manifest.json", root / "new"
            refs = root / "inputs.npz", root / "outputs.npz"
            model.write_bytes(b"model")
            for ref in refs:
                ref.write_bytes(b"archive")
            rows = []
            for i in range(64):
                image = root / f"{i}.jpg"
                image.write_bytes(b"image")
                rows.append({
                    "path": str(image), "filename": image.name,
                    "sha256": "b" * 64, "source_id": f"origin:source-{i}",
                    "origin": "coco_2017" if i < 32 else "openimages_v7",
                    "selection_order": i + 1,
                })
            metadata = {
                "selection": {
                    "status": "FROZEN_PROPOSED_UNLABELED_HOLDOUT",
                    "seed": 1, "selected_count": 64,
                    "balanced_origin_counts": {
                        "coco_2017": 32, "openimages_v7": 32}},
                "images": rows,
            }
            manifest.write_text(json.dumps(metadata))
            def fake_sha(path):
                path = Path(path)
                if path == model:
                    return capture.MODEL_SHA256
                if path == manifest:
                    return capture.SELECTIVE_HOLDOUT64_MANIFEST_SHA256
                if path == refs[0]:
                    return capture.REFERENCE_INPUTS_SHA256
                if path == refs[1]:
                    return capture.REFERENCE_ORT_SHA256
                return "b" * 64
            with patch.object(capture, "sha256", side_effect=fake_sha):
                _, validated, _ = capture.validate(
                    model, manifest, out, *refs, None,
                    profile=capture.SELECTIVE_HOLDOUT_PROFILE)
            self.assertEqual(len(validated), 64)
            with patch.object(capture, "sha256", side_effect=lambda p:
                              "f" * 64 if Path(p) == manifest else fake_sha(p)):
                with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                    capture.validate(model, manifest, out, *refs, None,
                                     profile=capture.SELECTIVE_HOLDOUT_PROFILE)
            with patch.object(capture, "sha256", side_effect=fake_sha):
                rows.pop()
                manifest.write_text(json.dumps({**metadata, "images": rows}))
                with self.assertRaisesRegex(ValueError, "exactly 64"):
                    capture.validate(model, manifest, out, *refs, None,
                                     profile=capture.SELECTIVE_HOLDOUT_PROFILE)

    def test_reference_output_component_tolerances_and_contract(self):
        ref = np.zeros((1, 84, 8400), np.float32)
        same = ref.copy()
        self.assertTrue(capture.compare_reference(ref, same, 0)["pass"])
        same[0, 4, 0] = 0.00011
        with self.assertRaisesRegex(ValueError, "parity failed"):
            capture.compare_reference(ref, same, 0)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            capture.compare_reference(ref[:, :, :1], ref, 0)
        bad = ref.copy()
        bad[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            capture.compare_reference(ref, bad, 0)

    def test_exclusive_json_never_replaces(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            capture.exclusive_json(p, {"status": "ok"})
            with self.assertRaises(FileExistsError):
                capture.exclusive_json(p, {"status": "replace"})

    def test_invalid_raw_shape_and_nonfinite_rejected_by_capture(self):
        class Input:
            name, shape = "images", [1, 3, 640, 640]
            type = "tensor(float)"
        class Output:
            type = "tensor(float)"
        class Session:
            def get_providers(self): return ["CPUExecutionProvider"]
            def get_inputs(self): return [Input()]
            def get_outputs(self): return [Output()]
            def run(self, *args): return [np.zeros((1, 84, 10), np.float32)]
        class Runtime:
            class GraphOptimizationLevel:
                ORT_ENABLE_ALL = object()
            class SessionOptions:
                intra_op_num_threads = 0
                inter_op_num_threads = 0
                enable_profiling = True
            InferenceSession = lambda *a, **k: Session()
        pil = types.ModuleType("PIL")
        pil.Image = types.SimpleNamespace(open=MagicMock())
        with tempfile.TemporaryDirectory() as d, \
             patch.dict("sys.modules", {"onnxruntime": Runtime, "PIL": pil}), \
             patch.object(capture, "letterbox", return_value=(
                 np.zeros((3, 640, 640), np.float32), 1, 0, 0)):
            input_ref, output_ref = Path(d) / "inputs.npz", Path(d) / "outputs.npz"
            np.savez(input_ref, image0=np.zeros((1, 3, 640, 640), np.float32))
            np.savez(output_ref, image0=np.zeros((1, 84, 8400), np.float32))
            image_path = Path(d) / "image.jpg"
            image_path.write_bytes(b"synthetic")
            # Fail before decoding the placeholder image: mock PIL's loader.
            image = type("Image", (), {"size": (640, 640)})()
            pil.Image.open.return_value.__enter__.return_value.convert.return_value = image
            with patch.object(capture, "sha256", return_value="unused"):
              with self.assertRaisesRegex(ValueError, "invalid reference output shape"):
                capture.capture(Path("model.onnx"), [
                    {"path": str(image_path), "sha256": "unused"}] * 3, Path(d),
                    reference_inputs=input_ref, reference_outputs=output_ref,
                    warmups=0)


if __name__ == "__main__":
    unittest.main()
