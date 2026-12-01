from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def on_exit(event, context):
    if context.is_shutdown:
        return []
    if event.returncode != 0:
        raise RuntimeError(f"Camera node exited with status {event.returncode}")
    return [EmitEvent(event=Shutdown(reason="Camera node exited"))]


def generate_launch_description():
    camera = Node(
        package="searchdiffusion_camera", executable="camera_node",
        namespace=LaunchConfiguration("namespace"),
        parameters=[LaunchConfiguration("config")], output="screen",
    )
    return LaunchDescription([
        DeclareLaunchArgument("namespace", default_value=""),
        DeclareLaunchArgument("config", default_value=PathJoinSubstitution([
            FindPackageShare("searchdiffusion_camera"), "config", "camera.yaml",
        ])),
        camera,
        RegisterEventHandler(OnProcessExit(target_action=camera, on_exit=on_exit)),
    ])
