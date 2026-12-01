import os
import sys
import time
import unittest
from pathlib import Path

import launch_testing
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable
from launch_testing.actions import ReadyToTest
from launch_testing.asserts import assertExitCodes
from rclpy.qos import ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from searchdiffusion_camera.node import image_qos
from searchdiffusion_camera.probe import stamp_ns


def generate_test_description():
    cfg = Path(__file__).parents[1] / "config/camera.yaml"
    actions = [SetEnvironmentVariable("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")]
    for i, frame in enumerate(("front", "rear"), start=1):
        actions.append(ExecuteProcess(
            cmd=[sys.executable, str(Path(__file__).with_name("fake_camera.py")),
                 "--ros-args", "-r", f"__ns:=/camera_test{i}", "--params-file", str(cfg),
                 "-p", f"frame_id:={frame}"],
            output="screen",
        ))
    return LaunchDescription([*actions, ReadyToTest()])


class TestStream(unittest.TestCase):
    def test_isolated_streams_and_message_contract(self):
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        rclpy.init()
        node = rclpy.create_node("camera_integration_subscriber")
        ids = ("camera_test1", "camera_test2")
        streams, infos, diag = [{name: [] for name in ids} for _ in range(3)]
        for name in ids:
            node.create_subscription(Image, f"/{name}/camera/image_raw", streams[name].append, image_qos(1))
            node.create_subscription(CameraInfo, f"/{name}/camera/camera_info", infos[name].append, image_qos(1))
            node.create_subscription(DiagnosticArray, f"/{name}/diagnostics", diag[name].append, 1)
        try:
            end = time.monotonic() + 10
            while time.monotonic() < end and not all(
                len(streams[name]) >= 5 and len(infos[name]) >= 5 and diag[name] for name in ids
            ):
                rclpy.spin_once(node, timeout_sec=0.1)
            for name, frame_id in zip(ids, ("front", "rear")):
                self.assertGreaterEqual(len(streams[name]), 5)
                self.assertGreaterEqual(len(infos[name]), 5)
                stamps = []
                for msg in streams[name]:
                    self.assertEqual((msg.width, msg.height, msg.encoding, msg.step, len(msg.data)),
                                     (640, 480, "bgr8", 1920, 921600))
                    self.assertEqual(msg.header.frame_id, frame_id)
                    self.assertEqual(msg.is_bigendian, 0)
                    self.assertGreaterEqual(msg.data[2], 253)
                    self.assertLessEqual(msg.data[0], 2)
                    stamp = stamp_ns(msg.header)
                    self.assertLess(abs(node.get_clock().now().nanoseconds - stamp), 5_000_000_000)
                    stamps.append(stamp)
                self.assertTrue(all(a < b for a, b in zip(stamps, stamps[1:])))
                self.assertGreaterEqual(len(set(stamps) & {stamp_ns(x.header) for x in infos[name]}), 2)
                for msg in infos[name]:
                    self.assertEqual((msg.width, msg.height, msg.header.frame_id, msg.k[0]),
                                     (640, 480, frame_id, 0.0))
                qos, = node.get_publishers_info_by_topic(f"/{name}/camera/image_raw")
                self.assertEqual(qos.qos_profile.reliability, ReliabilityPolicy.BEST_EFFORT)
                self.assertEqual(qos.qos_profile.durability, DurabilityPolicy.VOLATILE)
                values = {entry.key: entry.value for entry in diag[name][-1].status[0].values}
                self.assertEqual(values["capture_status"], "streaming")
                self.assertEqual(values["calibration"], "uncalibrated")
                self.assertEqual(values["capture_errors"], "0")
            self.assertFalse(any(topic.endswith("/compressed") for topic, _ in node.get_topic_names_and_types()))
            self.assertEqual(node.count_publishers("/camera/image_raw"), 0)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_clean_exit(self, proc_info):
        assertExitCodes(proc_info)
