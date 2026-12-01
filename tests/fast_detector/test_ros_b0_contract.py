import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "fast_detector"))
from ros_b0_pilot import decode
from verify_ros_b0_pilot import verify_frame_identity


class RosB0ContractTest(unittest.TestCase):
    def test_inverse_letterbox_known_camera_coordinates(self):
        # 640x480 content occupies x=[0,320], y=[40,280] on the model canvas.
        # The oracle is fixed coordinates, not a round trip through preprocess/decode.
        cases = (
            ((100, 100, 100, 60), (100, 60, 300, 180), (200, 120)),
            ((160, 160, 320, 240), (0, 0, 640, 480), (320, 240)),
            ((10, 270, 40, 40), (0, 420, 60, 480), (30, 450)),
            ((310, 45, 80, 40), (540, 0, 640, 50), (590, 25)),
        )
        for model_xywh, source_xyxy, source_center in cases:
            with self.subTest(model_xywh=model_xywh):
                raw = np.array([*model_xywh, .8], dtype=np.float32)[:, None]
                (box,) = decode(raw, 640, 480, {"0": "fixture"})
                np.testing.assert_array_equal(box["xyxy"], source_xyxy)
                np.testing.assert_array_equal(box["center_xy"], source_center)

    def test_padding_only_box_is_discarded(self):
        raw = np.array([100, 15, 20, 10, .8], dtype=np.float32)[:, None]
        self.assertEqual(decode(raw, 640, 480, {"0": "fixture"}), [])

    def test_header_identity_allows_unprocessed_receipts(self):
        first = {"id": 0, "frame_id": "camera_optical_frame", "stamp_ns": 10}
        second = dict(first, id=1, stamp_ns=20)
        summary = verify_frame_identity([first, second], [second], first["frame_id"])
        self.assertEqual(summary["matching_processed_headers"], 1)

    def test_header_identity_rejects_mismatches(self):
        source = {"id": 0, "frame_id": "camera_optical_frame", "stamp_ns": 10}
        for change in ({"frame_id": "other"}, {"stamp_ns": 11}, {"id": 1}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "source header mismatch"):
                verify_frame_identity([source], [dict(source, **change)], source["frame_id"])
        with self.assertRaisesRegex(ValueError, "subscriber frame_id"):
            verify_frame_identity([{"id": 0, "stamp_ns": 10}], [source], source["frame_id"])
