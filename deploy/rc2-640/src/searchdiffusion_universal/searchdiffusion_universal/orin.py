"""Orin RC2. Full-frame 640 inference, all original RC2 candidates."""
import rclpy
import torch
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String

from .accelerate_sd import enable
from .node import Detector


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check the NVIDIA container runtime.')
    torch.set_num_threads(3)
    rclpy.init()
    node = None
    try:
        node = Detector()
        pipe = node.pipeline
        if pipe.ov.INPUT_SIZES[pipe.ov.size] != 640:
            raise RuntimeError('Expected the 640 px OV-DEIM-M profile')
        enable(pipe)
        target = node.declare_parameter('initial_target', 'laptop').value
        node.on_target(String(data=target))
        if not pipe.target and target != 'stop':
            raise ValueError('Invalid initial target')
        node.get_logger().info('RC2-640 ready. OV-DEIM-M + DINOv2, CUDA graphs, full candidate list')
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
