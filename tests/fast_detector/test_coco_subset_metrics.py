import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/fast_detector"))
from evaluate_coco_subset import COMMON, scores

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError:
    COCO = COCOeval = None


class COCOMetricsTests(unittest.TestCase):
    def test_comparison_excludes_non_bijective_categories(self):
        self.assertEqual(len(COMMON), 21)
        self.assertFalse({"handbag", "sports ball", "bowl", "orange"} & set(COMMON))

    @unittest.skipIf(COCO is None, "optional pycocotools is not present")
    def test_fixed_operating_point_counts_false_positive(self):
        gt = COCO()
        gt.dataset = {"info": {}, "images": [{"id": 1}, {"id": 2}], "categories": [{"id": 3, "name": "item"}],
                      "annotations": [
                          {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0, 0, 8, 8],
                           "area": 64, "iscrowd": 0}
                      ]}
        gt.createIndex()
        dt = gt.loadRes([
            {"image_id": 1, "category_id": 3, "bbox": [0, 0, 8, 8], "score": 0.9},
            {"image_id": 2, "category_id": 3, "bbox": [0, 0, 8, 8], "score": 0.5},
            {"image_id": 2, "category_id": 3, "bbox": [8, 8, 8, 8], "score": 0.2},
        ])
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        result = scores(ev, {3: "item"})
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["fixed_point_micro"], {"tp": 1, "fp": 1, "gt": 1,
                                                       "precision": 0.5, "recall": 1.0})
        self.assertAlmostEqual(result["mAP50_95"], 1.0)
        self.assertAlmostEqual(result["small_AR50_95"], 1.0)


if __name__ == "__main__":
    unittest.main()
