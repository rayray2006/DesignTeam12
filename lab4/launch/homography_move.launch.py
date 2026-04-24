from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='lab4',
            executable='ik',
            name='ik_controller'
        ),
        Node(
            package='lab4',
            executable='move_with_homography',
            name='homography_moving'
        )
    ])