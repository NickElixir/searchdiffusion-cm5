"""Use native Humble messages when available. Run with unittest discover."""
import unittest
from array import array
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec('rclpy') and find_spec('vision_msgs'), 'requires ROS 2 + vision_msgs')
class RosMessages(unittest.TestCase):
    def test_roundtrip(self):
        from rclpy.serialization import serialize_message, deserialize_message
        from sensor_msgs.msg import Image
        from vision_msgs.msg import Detection2DArray
        from searchdiffusion_universal.node import bgr, messages
        msg = Image(height=1, width=2, encoding='rgb8', step=8, data=array('B', range(8)))
        np.testing.assert_array_equal(bgr(msg), [[[2, 1, 0], [5, 4, 3]]])
        msg.header.frame_id = 'optical_frame'
        msg.header.stamp.sec = 9
        frame = np.zeros((90, 160, 3), np.uint8)
        out, image = messages(msg.header, frame, 'remote',
                              [(1, (10., 20., 40., 60.), .6), (2, (90., 20., 120., 60.), .5)])
        restored = deserialize_message(serialize_message(out), Detection2DArray)
        self.assertEqual(restored.header, msg.header)
        self.assertEqual([d.id for d in restored.detections], ['1', '2'])
        for d, x in zip(restored.detections, [25., 105.]):
            point = getattr(d.bbox.center, 'position', d.bbox.center)
            self.assertEqual((point.x, point.y), (x, 40.))
            self.assertEqual(d.results[0].hypothesis.class_id, 'remote')
        restored_image = deserialize_message(serialize_message(image), Image)
        self.assertEqual(restored_image.header, msg.header)
        self.assertTrue(bgr(restored_image).any())
        self.assertFalse(messages(msg.header, frame, 'remote', [])[0].detections)
