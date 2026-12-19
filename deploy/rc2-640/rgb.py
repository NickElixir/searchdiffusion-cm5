"""Standalone D455 color source for a bench without a running RealSense node."""
from array import array
import time
import cv2
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def main():
    rclpy.init(args=[])
    node = rclpy.create_node('sd640_rgb')
    topic = '/d455/color/image_raw'
    cam = None
    try:
        # Allow discovery a second chance before opening the camera.
        until = time.monotonic() + 1.5
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=.1)
            if node.count_publishers(topic):
                raise SystemExit('External RGB publisher found. Retry ./sd start.')
        cam = cv2.VideoCapture('/dev/video0', cv2.CAP_V4L2)
        if not cam.isOpened():
            raise SystemExit('D455 color interface unavailable')
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cam.set(cv2.CAP_PROP_FPS, 15)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        pub = node.create_publisher(Image, topic, qos_profile_sensor_data)
        while rclpy.ok():
            ok, frame = cam.read()
            if not ok or frame.shape != (360, 640, 3):
                raise SystemExit('D455 read failed or unexpected resolution')
            if not rclpy.ok():
                break
            if node.count_publishers(topic) > 1:
                raise SystemExit('External RGB publisher appeared. Releasing D455.')
            msg = Image(width=640, height=360, step=1920, encoding='bgr8',
                        data=array('B', frame.tobytes()))
            msg.header.frame_id = 'd455_color_optical_frame'
            msg.header.stamp = node.get_clock().now().to_msg()
            pub.publish(msg)
    finally:
        if cam is not None:
            cam.release()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
