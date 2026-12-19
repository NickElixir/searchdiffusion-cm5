"""Offline Humble wire-format test. Point at the vision_msgs 4.1.1 msg directory."""
from array import array
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

store = get_typestore(Stores.ROS2_HUMBLE)
names = ['Detection2D', 'Detection2DArray', 'ObjectHypothesisWithPose',
         'ObjectHypothesis', 'BoundingBox2D', 'Pose2D', 'Point2D']
definitions = {}
for name in names:
    text = (Path(sys.argv[1]) / (name+'.msg')).read_text()
    definitions.update(get_types_from_msg(text, 'vision_msgs/msg/'+name))
store.register(definitions)


def make(name, **kwargs):
    # rosbags constructors have no default values, unlike generated rclpy messages.
    values = {}
    for field, (kind, spec) in store.fielddefs[name][1]:
        if field in kwargs:
            values[field] = kwargs[field]
        elif kind.name == 'NAME':
            values[field] = make(spec)
        elif kind.name == 'ARRAY':
            values[field] = np.zeros(spec[1], np.float64)
        elif kind.name == 'SEQUENCE':
            values[field] = []
        else:
            values[field] = '' if spec[0] == 'string' else 0
    if name == 'sensor_msgs/msg/Image':
        values['data'] = np.frombuffer(values['data'], np.uint8)
    return store.types[name](**values)


def roundtrip(msg):
    return store.deserialize_cdr(store.serialize_cdr(msg, msg.__msgtype__), msg.__msgtype__)


# Adapt imports only. No DDS node or ROS executor runs in this test.
with patch.dict(sys.modules, {
    'rclpy': SimpleNamespace(), 'rclpy.node': SimpleNamespace(Node=object),
    'rclpy.qos': SimpleNamespace(QoSProfile=None, ReliabilityPolicy=None),
    'std_msgs.msg': SimpleNamespace(String=None),
    'sensor_msgs.msg': SimpleNamespace(Image=partial(make, 'sensor_msgs/msg/Image')),
    'vision_msgs.msg': SimpleNamespace(**{n: partial(make, 'vision_msgs/msg/'+n) for n in names})
}):
    from searchdiffusion_universal.node import bgr, messages

msg = make('sensor_msgs/msg/Image', height=1, width=2, encoding='rgb8', step=8, data=array('B', range(8)))
np.testing.assert_array_equal(bgr(msg), [[[2, 1, 0], [5, 4, 3]]])
msg.header.frame_id = 'optical_frame'
msg.header.stamp.sec = 9
frame = np.zeros((90, 160, 3), np.uint8)
out, image = messages(msg.header, frame, 'remote',
                      [(1, (10., 20., 40., 60.), .6), (2, (90., 20., 120., 60.), .5)])
restored = roundtrip(out)
assert restored.header == msg.header
assert [d.id for d in restored.detections] == ['1', '2']
for d, x in zip(restored.detections, [25., 105.], strict=True):
    point = d.bbox.center.position
    assert (point.x, point.y) == (x, 40.)
    assert d.results[0].hypothesis.class_id == 'remote'
assert roundtrip(image).header == msg.header and bgr(roundtrip(image)).any()
assert not roundtrip(messages(msg.header, frame, 'remote', [])[0]).detections
print('Humble CDR round trip passed: padded RGB, two detections, annotated BGR and empty array')
