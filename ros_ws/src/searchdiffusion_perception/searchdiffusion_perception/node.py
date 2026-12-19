"""ROS 2 interface for the SearchDiffusion detector."""
import cv2
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

class Detector(Node):
    def __init__(self, detector_factory=None):
        super().__init__('searchdiffusion_detector')
        self.declare_parameter('models', '/app/cpu-models')
        self.declare_parameter('backend', 'cascade')
        self.declare_parameter('prompt', 'laptop')
        self.declare_parameter('second_prompt', '')
        self.declare_parameter('b2_engine', '')
        self.declare_parameter('e1_engine', '')
        self.backend = self.get_parameter('backend').value
        if self.backend not in ('cascade', 'b2', 'e1'):
            raise ValueError('backend must be cascade, b2 or e1')
        if detector_factory is None:
            from .cascade import Cascade

            detector_factory = Cascade
        self.cascade = detector_factory(
            self.get_parameter('models').value, self.backend,
            self.get_parameter('prompt').value, self.get_parameter('b2_engine').value,
            self.get_parameter('e1_engine').value, self.get_parameter('second_prompt').value,
        )
        self.declare_parameter("depth_topic", "")
        self.depth_topic = self.get_parameter("depth_topic").value
        self.depth = None
        self.depth_stamp = None
        self.colors = dict(zip(self.cascade.labels, [(0, 200, 255), (255, 170, 35)]))
        self.bridge = CvBridge()
        self.detections = self.create_publisher(Detection2DArray, 'detections', 5)
        self.annotated = self.create_publisher(Image, 'image_annotated', 5)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        if self.depth_topic:
            self.create_subscription(Image, self.depth_topic, self.on_depth, qos)
        self.sub = self.create_subscription(Image, 'image_raw', self.on_image, qos)

    @staticmethod
    def stamp(message):
        return message.header.stamp.sec * 10**9 + message.header.stamp.nanosec

    def on_depth(self, image):
        if image.encoding == '16UC1':
            self.depth = self.bridge.imgmsg_to_cv2(image, desired_encoding='passthrough')
            self.depth_stamp = self.stamp(image)
        else:
            self.depth = None
            self.depth_stamp = None

    def predictions(self, frame, image, annotated):
        if not self.depth_topic:
            yield from self.cascade.predict(frame, self.backend)
            return
        if (self.depth is None or self.depth.shape != frame.shape[:2]
                or abs(self.stamp(image) - self.depth_stamp) > 65_000_000):
            return
        from .depth_roi import tote_candidates

        for polygon, recess, opened in tote_candidates(frame, self.depth):
            color = (0, 220, 0) if opened else (0, 0, 230)
            cv2.polylines(annotated, [polygon], True, color, 2)
            x, y, w, h = cv2.boundingRect(polygon)
            state = 'OPEN' if opened else 'REJECT'
            cv2.putText(annotated, f'{state} {recess:.0f} mm', (x, max(y-4, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
            if not opened:
                continue
            region = frame[y:y+h, x:x+w].copy()
            mask = cv2.fillConvexPoly(region[:, :, 0].copy()*0, polygon - (x,y), 255)
            region[mask == 0] = 114
            for (a,b,c,d), score, label in self.cascade.predict(region, self.backend):
                center = (x+(a+c)/2, y+(b+d)/2)
                if cv2.pointPolygonTest(polygon, center, False) >= 0:
                    yield (x+a,y+b,x+c,y+d), score, label

    def on_image(self, image):
        try:
            frame = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().warning(str(error))
            return
        message = Detection2DArray(header=image.header)
        annotated = frame.copy()
        for (x1, y1, x2, y2), score, label in self.predictions(frame, image, annotated):
            detection = Detection2D(header=image.header)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            center = detection.bbox.center
            position = center.position if hasattr(center, 'position') else center
            position.x, position.y = cx, cy
            detection.bbox.size_x, detection.bbox.size_y = x2 - x1, y2 - y1
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = label
            hypothesis.hypothesis.score = score
            detection.results.append(hypothesis)
            message.detections.append(detection)
            color = self.colors[label]
            left, top = round(x1), round(y1)
            cv2.rectangle(annotated, (left, top), (round(x2), round(y2)), color, 2)
            cv2.circle(annotated, (round(cx), round(cy)), 3, color, -1)
            caption = f'{label} {score:.2f}'
            font = cv2.FONT_HERSHEY_SIMPLEX
            (width, height), baseline = cv2.getTextSize(caption, font, 0.5, 1)
            text_x = max(0, min(left, annotated.shape[1] - width - 6))
            text_y = max(height + 3, top - 4)
            cv2.rectangle(annotated, (text_x, text_y - height - 3),
                          (text_x + width + 6, text_y + baseline), color, -1)
            cv2.putText(annotated, caption, (text_x + 3, text_y),
                        font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        self.detections.publish(message)
        self.annotated.publish(self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8', header=image.header))


def main(detector_factory=None):
    rclpy.init()
    node = None
    try:
        node = Detector(detector_factory)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.cascade.close()
            node.destroy_node()
        rclpy.try_shutdown()
