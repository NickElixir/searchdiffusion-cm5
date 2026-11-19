"""Pure synthetic fixtures; no dataset/model access or side effects."""
import importlib.util
import pathlib
import unittest

P = pathlib.Path(__file__).resolve().parents[2] / "scripts/yolo11n/coco_eval_prep.py"
spec = importlib.util.spec_from_file_location("coco_prep", P)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.images = c.validate_images([{"id": 5, "width": 100, "height": 50}])
        self.mapping = c.category_map(["person", "dog"], [{"id": 1, "name": "person"}, {"id": 18, "name": "dog"}])

    def test_sparse_category_and_clipping(self):
        d = c.detection_to_coco(5, 1, .8, [-3, 5, 110, 80], self.images, self.mapping)
        self.assertEqual(d, {"image_id": 5, "category_id": 18, "bbox": [0., 5., 100., 45.], "score": .8})

    def test_empty(self):
        self.assertEqual(c.convert_detections(5, [], self.images, self.mapping), [])

    def test_invalid_detections(self):
        for box in ([1, 2, 0, 4], [0, 0, float("nan"), 4], [-10, 0, -1, 4]):
            with self.assertRaises(ValueError):
                c.detection_to_coco(5, 0, .5, box, self.images, self.mapping)
        for image, category, score in [(6, 0, .5), (5, 7, .5), (5, 0, float("inf")), (5, 0, -1)]:
            with self.assertRaises(ValueError):
                c.detection_to_coco(image, category, score, [0, 0, 1, 1], self.images, self.mapping)

    def test_duplicate_and_mismatched_ids(self):
        with self.assertRaises(ValueError):
            c.validate_images([{"id": 5, "width": 1, "height": 1}] * 2)
        with self.assertRaises(ValueError):
            c.category_map(["dog"], [{"id": 2, "name": "cat"}])
        with self.assertRaises(ValueError):
            c.category_map(["cat", "dog"], [{"id": 2, "name": "cat"}, {"id": 2, "name": "dog"}])

    def test_calibration_leakage(self):
        c.reject_split_leakage([1, 2], [3, 4])
        with self.assertRaises(ValueError):
            c.reject_split_leakage([1, 2], [2, 3])
