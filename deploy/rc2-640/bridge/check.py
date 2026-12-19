"""Integration probe. Only runs on the reserved sdcheck3 test namespace."""
import argparse
from array import array
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from bridge import config


def test(args, drone, station, executors):
    prefix = '/sdcheck3/searchdiffusion/'
    det, target, image = [prefix + name for name in ('detections', 'target', 'image_annotated')]
    unrelated = '/sdcheck_other/searchdiffusion/detections'
    unexpected = []
    results = []
    commands = []
    samples = []
    p_cmd = station.create_publisher(String, target, 1)
    p_det = drone.create_publisher(Detection2DArray, det, 1)
    p_img = drone.create_publisher(Image, image, 1)
    p_other = drone.create_publisher(Detection2DArray, unrelated, 1)
    drone.create_subscription(String, target, lambda m: commands.append(m.data), 1)
    station.create_subscription(Detection2DArray, det, results.append, 1)
    station.create_subscription(Detection2DArray, unrelated, unexpected.append, 1)
    image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

    def receive(msg):
        assert msg.width == 640 and msg.height == 360 and msg.step == 1920
        assert msg.encoding == 'bgr8' and msg.header.frame_id == 'sd_test'
        assert msg.data == payload and msg.header.stamp.sec == 123
        samples.append((time.monotonic(), msg.header.stamp.nanosec))

    payload = array('B', [12, 57, 245]) * (640*360)
    station.create_subscription(Image, image, receive, image_qos)

    def spin(duration, until=lambda: False):
        end = time.monotonic() + duration
        while not until() and time.monotonic() < end:
            for executor in executors:
                executor.spin_once(timeout_sec=.002)

    def ready():
        return (p_cmd.get_subscription_count() and p_det.get_subscription_count()
                and drone.count_publishers(target) and station.count_publishers(det)
                and (not args.debug_image or
                     (p_img.get_subscription_count() and station.count_publishers(image))))

    spin(10, ready)
    spin(1.)
    assert ready(), 'No matching bridge endpoints'
    assert drone.count_subscribers(det) == station.count_subscribers(target) == 1
    assert station.count_publishers(image) == int(args.debug_image)
    assert drone.count_subscribers(image) == int(args.debug_image)
    assert drone.count_publishers(det) == station.count_publishers(target) == 1
    assert drone.count_subscribers(target) == station.count_subscribers(det) == 1
    assert p_other.get_subscription_count() == 0
    p_cmd.publish(String(data='laptop'))
    spin(3., lambda: commands == ['laptop'])
    assert commands == ['laptop'], commands

    data = Detection2DArray()
    data.header.frame_id = 'sd_test'
    data.header.stamp.sec = 123
    for uid, x in [('1', 105.), ('2', 325.)]:
        box = Detection2D(header=data.header, id=uid)
        box.bbox.center.position.x = x
        box.bbox.center.position.y = 121.
        box.bbox.size_x = 70.
        box.bbox.size_y = 40.
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id = 'laptop'
        result.hypothesis.score = .63
        box.results.append(result)
        data.detections.append(box)
    p_other.publish(data)
    p_det.publish(data)
    spin(3., lambda: len(results) >= 1)
    assert results == [data], results
    empty = Detection2DArray()
    empty.header.stamp.sec = 124
    p_det.publish(empty)
    spin(3., lambda: len(results) >= 2)
    assert results == [data, empty]
    print('PASS target, two boxes, exact headers, centers, scores and empty array', flush=True)

    msg = Image(height=360, width=640, step=1920, encoding='bgr8', data=payload)
    msg.header.frame_id = 'sd_test'
    msg.header.stamp.sec = 123
    start = time.monotonic()
    for i in range(90):
        msg.header.stamp.nanosec = i
        p_img.publish(msg)
        spin(max(0., start+(i+1)/15.-time.monotonic()))
    elapsed = time.monotonic()-start
    spin(1.25)
    count = len(samples)
    spin(1.1)
    assert len(samples) == count, 'Stale frame after camera stopped'
    indices = [v for _, v in samples]
    assert indices == sorted(set(indices))
    rate = (count-1)/(samples[-1][0]-samples[0][0]) if count > 1 else 0
    print(f'Images: {90/elapsed:.2f} Hz input (90 frames), {rate:.2f} Hz output '
          f'({count} frames, includes final flush)', flush=True)
    if args.debug_image:
        if args.image_hz is None:
            assert indices == list(range(90)), 'Source-rate relay dropped frames'
        else:
            assert .9*elapsed*args.image_hz <= count <= elapsed*args.image_hz+1
        assert 89 in indices
    else:
        assert not samples
    p_cmd.publish(String(data='stop'))
    spin(3., lambda: len(commands) >= 2)
    spin(.4)
    assert commands == ['laptop', 'stop'] and not unexpected and results == [data, empty]
    print('PASS stop, no loop, no other-vehicle messages and no stale frames', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('onboard', type=int)
    parser.add_argument('station', type=int)
    parser.add_argument('--debug-image', action='store_true')
    parser.add_argument('--image-hz', type=int, choices=range(1, 16))
    args = parser.parse_args()
    config('sdcheck3', args.onboard, args.station)
    nodes, executors = [], []
    try:
        for i in (args.onboard, args.station):
            context = rclpy.Context()
            context.init(args=[], domain_id=i, initialize_logging=not nodes)
            node = rclpy.create_node(f'sd_test_{i}', context=context, enable_rosout=False)
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)
            nodes.append(node)
            executors.append(executor)
        test(args, *nodes, executors)
    finally:
        for node, executor in zip(nodes, executors):
            executor.shutdown()
            node.destroy_node()
            node.context.try_shutdown()


if __name__ == '__main__':
    main()
