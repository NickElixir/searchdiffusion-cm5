"""Single-threaded callbacks serialize target changes and frame publication."""
from array import array
import os

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from . import __version__
from .pipeline import Pipeline


def bgr(message):
    h, w, step = message.height, message.width, message.step
    if message.encoding not in ('bgr8', 'rgb8') or min(h, w) <= 0 or step < w*3:
        raise ValueError(f'Expected RGB8 or BGR8, got {message.encoding}, {w}x{h}, step {step}')
    pixels = np.frombuffer(message.data, dtype=np.uint8, count=h*step).reshape(h, step)
    frame = pixels[:, :w*3].reshape(h, w, 3)
    if message.encoding == 'rgb8':
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(frame)


def messages(header, frame, target, predictions):
    output = Detection2DArray(header=header)
    canvas = frame.copy()
    for uid, (x, y, r, b), score in predictions:
        detection = Detection2D(header=header)
        detection.id = str(uid)
        center = detection.bbox.center
        point = getattr(center, 'position', center)
        point.x, point.y = (x+r)/2., (y+b)/2.
        detection.bbox.size_x, detection.bbox.size_y = r-x, b-y
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id = target
        result.hypothesis.score = float(score)
        detection.results.append(result)
        output.detections.append(detection)
        color = ((71*uid) % 192+63, (143*uid) % 192+63, (31*uid) % 192+63)
        cv2.rectangle(canvas, (round(x), round(y)), (round(r), round(b)), color, 2)
        cv2.circle(canvas, (round(point.x), round(point.y)), 4, color, -1)
        title = f'{target} #{uid} {score:.2f}'
        width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0]
        left, top = max(0, min(round(x), frame.shape[1]-width-6)), max(18, round(y))
        cv2.rectangle(canvas, (left, top-18), (left+width+6, top), color, -1)
        cv2.putText(canvas, title, (left+3, top-4), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (0, 0, 0), 1, cv2.LINE_AA)
    h, w = canvas.shape[:2]
    annotated = Image(header=header, height=h, width=w, step=w*3, encoding='bgr8',
                      data=array('B', canvas.tobytes()))
    return output, annotated


class Detector(Node):
    def __init__(self):
        super().__init__('searchdiffusion_universal')
        def param(name, value):
            return self.declare_parameter(name, value).value

        confidence = param('confidence', -1.)
        self.pipeline = Pipeline(
            param('weights', os.environ.get('SD_WEIGHTS', '/opt/searchdiffusion/weights')),
            param('device', 'cuda'), input_mode=param('input_mode', 'video'),
            drone_guard=param('drone_guard', True),
            margin=param('margin', .05), similarity=param('similarity', .35),
            confidence=None if confidence == -1. else confidence)
        self.last_header = None
        self.detections = self.create_publisher(Detection2DArray, 'detections', 1)
        self.annotated = self.create_publisher(Image, 'image_annotated', 1)
        self.create_subscription(String, 'target', self.on_target, 1)
        self.create_subscription(Image, 'image_raw', self.on_image, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.get_logger().info(f'Ready. SearchDiffusion {__version__} waiting for a target.')

    def on_target(self, msg):
        previous = self.pipeline.target
        try:
            self.pipeline.select(msg.data)
        except ValueError as exc:
            self.get_logger().warning(str(exc))
        if previous != self.pipeline.target and self.last_header is not None:
            self.detections.publish(Detection2DArray(header=self.last_header))
        p = self.pipeline.profile
        if p is None:
            self.get_logger().info('Target stopped')
        else:
            self.get_logger().info(
                f'Target {self.pipeline.target}, {self.pipeline.input_mode}, {p.bank}/{p.method}, '
                f'confidence {self.pipeline.threshold()}, size guard {p.drone_guard}')

    def on_image(self, image):
        if not self.pipeline.target:
            return
        self.last_header = image.header
        t = image.header.stamp
        stamp = t.sec + t.nanosec*1e-9 or self.get_clock().now().nanoseconds*1e-9
        try:
            frame = bgr(image)
            results = self.pipeline.predict(frame, stamp)
            output, annotated = messages(image.header, frame, self.pipeline.target, results)
        except (ValueError, RuntimeError, cv2.error) as exc:
            self.pipeline.tracker.reset()
            self.detections.publish(Detection2DArray(header=image.header))
            self.get_logger().error(str(exc), throttle_duration_sec=5.)
            return
        self.detections.publish(output)
        self.annotated.publish(annotated)


def main():
    rclpy.init()
    node = None
    try:
        node = Detector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
