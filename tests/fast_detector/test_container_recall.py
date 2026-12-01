from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/fast_detector"))
from evaluate_container_recall import iou, score_image, valid_box


class ContainerRecallTests(unittest.TestCase):
    def test_match_only_storage_box_and_match_each_gt_once(self):
        gt = [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]]
        detections = [
            {"class_id": 41, "score": .99, "xyxy": gt[1]},
            {"class_id": 44, "score": .99, "xyxy": gt[2]},
            {"class_id": 24, "score": .24, "xyxy": gt[1]},
            {"class_id": 24, "score": .95, "xyxy": gt[0]},
            {"class_id": 24, "score": .90, "xyxy": gt[0]},
            {"class_id": 24, "score": .25, "xyxy": [20, 20, 25, 30]},
        ]
        self.assertEqual(score_image(gt, detections),
                         [{"gt_index": 0, "iou": 1.0, "score": .95},
                          {"gt_index": 1, "iou": .5, "score": .25}])

    def test_iou_below_threshold_and_nonfinite_coordinates(self):
        self.assertEqual(iou([0, 0, 8, 8], [9, 0, 10, 8]), 0)
        self.assertEqual(score_image([[0, 0, 10, 10]], [
            {"class_id": 24, "score": 1.0, "xyxy": [0, 0, 4, 10]}
        ]), [])
        self.assertFalse(valid_box([0, 0, float("nan"), 10], 20, 20))
