from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/fast_detector"))
from filter_reference import filter_row, load_vocabulary


class OutputFilterTests(unittest.TestCase):
    def test_filter_preserves_source_index_score_geometry_and_order(self):
        names = {1: "keep", 4: "drop"}
        first = {"class_id": 1, "name": "keep", "score": .23, "xyxy": [1, 2, 3, 4]}
        second = {"class_id": 1, "name": "keep", "score": .17, "xyxy": [4, 3, 8, 4]}
        original = {"id": "test", "detections": [first, {"class_id": 4, "name": "drop"}, second]}
        self.assertEqual(filter_row(original, names, {1}), {"id": "test", "detections": [first, second]})
        self.assertEqual(len(original["detections"]), 3)

    def test_even_excluded_indices_require_valid_source_class_mapping(self):
        with self.assertRaises(ValueError):
            filter_row({"detections": [{"class_id": 4, "name": "incorrect"}]}, {4: "drop"}, {1})

    def test_approved_names_and_sizes(self):
        spec = ROOT / "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md"
        self.assertEqual(len(load_vocabulary(spec, "A0")), 25)
        objects = load_vocabulary(spec, "B0")
        self.assertEqual(len(objects), 65)
        self.assertEqual(objects[20], "Storage box")
