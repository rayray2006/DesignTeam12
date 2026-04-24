from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='lab4',
            executable='ur5_homography',
            name='hand_tracker',
            output='screen',
        ),
        Node(
            package='lab4',
            executable='ik',
            name='ik_controller',
            output='screen',
        ),
    ])
