"""Launch LiDAR disparity navigation with dynamic TTC safety."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Start the LiDAR-only navigation and final-command safety nodes."""
    return LaunchDescription([
        Node(
            package='milestone4',
            executable='disparity_navigation_improved',
            name='disparity_navigation_improved',
            output='screen',
        ),
        Node(
            package='milestone4',
            executable='dynamic_safety',
            name='dynamic_safety',
            output='screen',
        ),
    ])
