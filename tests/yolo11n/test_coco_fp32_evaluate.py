"""Synthetic tests only: no model/session, annotations or dataset files."""
import importlib.util
import pathlib
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

S = pathlib.Path(__file__).resolve().parents[2] / "scripts/yolo11n"
sys.path.insert(0, str(S))
spec = importlib.util.spec_from_file_location("coco_eval", S / "coco_fp32_evaluate.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class SyntheticTests(unittest.TestCase):
    def test_count_duplicates_and_filenames(self):
        row = {"id": 1, "width": 4, "height": 4, "file_name": "1.jpg"}
        self.assertEqual(len(m.val_images([row], expected=1)[0]), 1)
        with self.assertRaises(ValueError):
            m.val_images([row], expected=5000)
        with self.assertRaises(ValueError):
            m.val_images([row, row], expected=2)
        with self.assertRaises(ValueError):
            m.val_images([{**row, "file_name": "../x"}], expected=1)

    def test_empty_and_multilabel_clipping(self):
        raw = np.zeros((1, 84, 2), np.float32)
        images, categories = {7: (100, 50)}, {0: 1, 1: 18}
        self.assertEqual(m.decode(raw, 1, 0, 0, 7, images, categories), [])
        raw[0, :4, 0] = [20, 10, 60, 40]
        raw[0, 4:6, 0] = [.9, .8]
        rows = m.decode(raw, 1, 0, 0, 7, images, categories)
        self.assertEqual([r["category_id"] for r in rows], [1, 18])
        self.assertEqual(rows[0]["bbox"], [0., 0., 50., 30.])

    def test_inverse_letterbox(self):
        tensor, scale, left, top = m.letterbox(Image.new("RGB", (100, 50)))
        self.assertEqual((tensor.shape, scale, left, top), ((1, 3, 640, 640), 6.4, 0, 160))
        raw = np.zeros((1, 84, 1), np.float32)
        raw[0, :4, 0] = [320, 320, 320, 160]
        raw[0, 4, 0] = .8
        row = m.decode(raw, scale, left, top, 1, {1: (100, 50)}, {0: 9})[0]
        self.assertEqual(row["bbox"], [25., 12.5, 50., 25.])

    def test_bad_output(self):
        arr = np.zeros((1, 84, 1), np.float32)
        arr[0, 4, 0] = np.nan
        with self.assertRaises(ValueError):
            m.decode(arr, 1, 0, 0, 1, {1: (10, 10)}, {0: 1})
        with self.assertRaises(ValueError):
            m.decode(np.zeros((1, 83, 1), np.float32), 1, 0, 0, 1, {1: (10, 10)}, {0: 1})

    def test_empty_coco_without_loadres(self):
        class COCO:
            def createIndex(self):
                self.called = True
        gt = COCO()
        gt.dataset = {"images": [{"id": 1}], "categories": [{"id": 9}]}
        dt = m.empty_coco_results(gt, COCO)
        self.assertEqual(dt.dataset["annotations"], [])
        self.assertTrue(dt.called)

    def test_dry_run_does_not_evaluate(self):
        with patch.object(m, "evaluate", side_effect=AssertionError("forbidden")):
            self.assertEqual(m.main(["--model", "a", "--annotations", "b", "--images", "c", "--output", "d"]), 0)

    def test_no_confidence_in_mapping(self):
        self.assertNotIn("confidence", m.CONFIG.get("category_map", {}))
        with self.assertRaises(ValueError):
            m.validate_model_names("{0: 'person'}", [{"id": 1, "name": "person"}])
