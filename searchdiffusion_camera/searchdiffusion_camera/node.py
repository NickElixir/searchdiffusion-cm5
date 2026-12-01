import time
from array import array
from dataclasses import asdict

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
import yaml

from .capture import Capture, Rpicam
from .config import Config, load_calibration


def image_qos(depth):
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=depth,
                      reliability=ReliabilityPolicy.BEST_EFFORT,
                      durability=DurabilityPolicy.VOLATILE)


class CameraNode(Node):
    def __init__(self, backend=Rpicam):
        super().__init__("camera_node")
        try:
            self.configure(backend)
        except Exception:
            self.destroy_node()
            raise

    def configure(self, backend):
        readonly = ParameterDescriptor(read_only=True)
        self.cfg = Config(**{
            key: self.declare_parameter(key, value, readonly).value
            for key, value in asdict(Config()).items()
        })
        cfg = self.cfg
        fields = load_calibration(cfg.camera_info_url, cfg.width, cfg.height)
        self.info = CameraInfo(width=cfg.width, height=cfg.height, **fields)
        if not fields:
            self.get_logger().info("CameraInfo is uncalibrated (K[0] == 0)")
        self.image_pub = self.create_publisher(Image, cfg.image_topic, image_qos(cfg.queue_size))
        self.info_pub = self.create_publisher(CameraInfo, cfg.camera_info_topic, image_qos(cfg.queue_size))
        self.diag_pub = (
            self.create_publisher(DiagnosticArray, "diagnostics", 1) if cfg.publish_diagnostics else None
        )
        self.published = self.previous_count = 0
        self.previous_time = time.monotonic()
        self.failure_at = None
        self.finish = False
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.capture = Capture(cfg, lambda: self.get_clock().now().nanoseconds, backend)
        self.create_timer(0.5 / cfg.fps, self.publish_frame, clock=self.steady)
        if self.diag_pub is not None:
            self.create_timer(1 / cfg.diagnostics_rate, self.diagnose, clock=self.steady)
        self.capture.start()

    def publish_frame(self):
        frame = self.capture.take()
        if frame is not None:
            cfg = self.cfg
            # Jazzy's uint8[] setter accepts array('B') without per-pixel Python validation.
            msg = Image(width=cfg.width, height=cfg.height, encoding=cfg.encoding,
                        is_bigendian=0, step=cfg.width * 3, data=array("B", frame.data))
            msg.header.stamp = Time(nanoseconds=frame.stamp_ns).to_msg()
            msg.header.frame_id = cfg.frame_id
            self.info.header = msg.header
            self.image_pub.publish(msg)
            self.info_pub.publish(self.info)
            self.published += 1
        if self.capture.status()[0] == "failed":
            if self.failure_at is None:
                self.failure_at = time.monotonic()
                self.get_logger().error(self.capture.status()[1])
                self.diagnose()
            # Give an already matched DDS reader a brief chance to receive the error.
            self.finish = time.monotonic() - self.failure_at >= 0.3

    def diagnose(self):
        if self.diag_pub is None:
            return
        cfg = self.cfg
        state, error, dropped, errors, attempts, last = self.capture.status()
        level = {"streaming": DiagnosticStatus.OK, "failed": DiagnosticStatus.ERROR}.get(
            state, DiagnosticStatus.WARN)
        now = time.monotonic()
        fps = (self.published - self.previous_count) / (now - self.previous_time)
        self.previous_time, self.previous_count = now, self.published
        values = {
            "connected": str(state == "streaming").lower(),
            "capture_status": state,
            "published_frames": self.published,
            "dropped_frames": dropped,
            "capture_errors": errors,
            "last_successful_frame_ros_ns": last,
            "reconnect_attempts": attempts,
            "requested_fps": cfg.fps,
            "observed_publish_fps": f"{fps:.2f}",
            "calibration": "calibrated" if self.info.k[0] else "uncalibrated",
        }
        status = DiagnosticStatus(level=level, name=f"{self.get_namespace().rstrip('/')}/camera",
                                  message=error or state, hardware_id=f"OV5647:{cfg.camera_id}",
                                  values=[KeyValue(key=k, value=str(v)) for k, v in values.items()])
        msg = DiagnosticArray(status=[status])
        msg.header.stamp = self.get_clock().now().to_msg()
        self.diag_pub.publish(msg)


def main(args=None, backend=Rpicam):
    rclpy.init(args=args)
    node = None
    try:
        node = CameraNode(backend=backend)
        while rclpy.ok() and not node.finish:
            rclpy.spin_once(node)
        return int(node.finish)
    except (KeyboardInterrupt, ExternalShutdownException):
        return 0
    except (ValueError, OSError, yaml.YAMLError) as exc:
        rclpy.logging.get_logger("camera_node").error(f"Camera startup failed: {exc}")
        return 1
    finally:
        if node is not None:
            node.capture.close()
            node.destroy_node()
        rclpy.try_shutdown()
