import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    return LaunchDescription([
        # Only for testing with the wheels off the ground:
        #   ros2 launch milestone4 milestone4_py.py bench_mode:=true
        DeclareLaunchArgument(
            'bench_mode',
            default_value='false'
        ),

        # Which sensor the safety node uses: fused (default), camera, or lidar
        #   ros2 launch milestone4 milestone4_py.py safety_source:=camera
        DeclareLaunchArgument(
            'safety_source',
            default_value='fused'
        ),

        Node(
            package='milestone4',
            executable='vision_node',
            name='vision_node',
            output='screen'
        ),

        Node(
            package='milestone4',
            executable='lap_counter_node',
            name='lap_counter_node',
            output='screen',
            parameters=[{'target_laps': 3}]
        ),

        Node(
            package='milestone4',
            executable='gap_follow_node',
            name='gap_follow_node',
            output='screen'
        ),

        Node(
            package='milestone4',
            executable='safety_node',
            name='safety_node',
            output='screen',
            parameters=[{
                'bench_mode': ParameterValue(LaunchConfiguration('bench_mode'), value_type=bool),
                'safety_source': LaunchConfiguration('safety_source'),
            }]
        ),
    ])