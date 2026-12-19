"""Private, explicitly scoped SearchDiffusion routes for ROS 2 Humble."""
import argparse
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

import yaml


def config(drone, onboard, station):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', drone):
        raise ValueError('Invalid vehicle namespace')
    if not (0 <= onboard <= 232 and 0 <= station <= 232 and onboard != station):
        raise ValueError('Expected two distinct domain IDs in 0..232')
    prefix = f'/{drone}/searchdiffusion/'
    qos = dict(reliability='reliable', durability='volatile', history='keep_last', depth=1)
    return dict(name=f'sd_bridge_{drone}', from_domain=onboard, to_domain=station,
                topics={
                    prefix + 'detections': dict(type='vision_msgs/msg/Detection2DArray', qos=qos.copy()),
                    prefix + 'target': dict(type='std_msgs/msg/String', reversed=True, qos=qos.copy()),
                })


def image_relay(drone, onboard, station, rate, running):
    """Forward each new serialized frame immediately unless a rate cap is requested."""
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    topic = f'/{drone}/searchdiffusion/image_annotated'
    src, dst = Context(), Context()
    src.init(args=[], domain_id=onboard)
    dst.init(args=[], domain_id=station, initialize_logging=False)
    rx = rclpy.create_node(f'sd_image_rx_{drone}', context=src, enable_rosout=False)
    tx = rclpy.create_node(f'sd_image_tx_{drone}', context=dst, enable_rosout=False)
    executor = SingleThreadedExecutor(context=src)
    try:
        # Keep slow viewers off the detector's reliable publishing path.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        pub = tx.create_publisher(Image, topic, qos)
        latest = None
        due = 0.

        def receive(msg):
            nonlocal latest
            if rate is None:
                if pub.get_subscription_count():
                    pub.publish(msg)
            else:
                latest = msg

        # The type stays sensor_msgs/Image across both domains. Avoid decoding the pixels.
        rx.create_subscription(Image, topic, receive, qos, raw=True)
        executor.add_node(rx)
        while running():
            timeout = .1 if latest is None else min(.1, max(0., due - time.monotonic()))
            executor.spin_once(timeout_sec=timeout)
            if latest is None:
                continue
            now = time.monotonic()
            if now >= due:
                if pub.get_subscription_count():
                    pub.publish(latest)
                latest = None
                period = 1. / rate
                # Preserve the cadence through minor scheduler jitter. Drop missed slots.
                due = due + period if due <= now < due + period else now + period
    finally:
        executor.shutdown()
        rx.destroy_node()
        tx.destroy_node()
        dst.try_shutdown()
        src.try_shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('drone')
    parser.add_argument('onboard', type=int)
    parser.add_argument('station', type=int)
    parser.add_argument('--debug-image', action='store_true')
    parser.add_argument('--image-hz', type=int, choices=range(1, 16))
    args = parser.parse_args()
    if args.image_hz is not None and not args.debug_image:
        parser.error('--image-hz requires --debug-image')
    data = config(args.drone, args.onboard, args.station)
    binary = Path('/opt/ros/humble/lib/domain_bridge/domain_bridge')
    debug = 'off'
    if args.debug_image:
        debug = f'up to {args.image_hz} Hz' if args.image_hz else 'source FPS'
    print(f'{args.drone} detections {args.onboard} -> {args.station}, '
          f'target {args.station} -> {args.onboard}, debug {debug}', flush=True)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with tempfile.TemporaryDirectory(prefix='sd-bridge-') as tmp:
        path = Path(tmp) / 'routes.yaml'
        path.write_text(yaml.safe_dump(data))
        # Create both readers before a one-shot command is sent.
        proc = subprocess.Popen([str(binary), '--wait-for-publisher', 'false', str(path)])

        def running():
            if stopping:
                return False
            if proc.poll() is not None:
                raise RuntimeError(f'domain_bridge exited with {proc.returncode}')
            return True

        try:
            if args.debug_image:
                image_relay(args.drone, args.onboard, args.station, args.image_hz, running)
            else:
                while running():
                    time.sleep(.2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    main()
