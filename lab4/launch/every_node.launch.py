from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='lab4',
            executable='reflexxes',
            name='joint_controller'
        ),
        Node(
            package='lab4',
            executable='ur5_homography',
            name='homography_planning',
            parameters=[
                {'contour_detection': True},
                {'laserFollow': True}
            ]
        ),
        Node(
            package='lab4',
            executable='reflexx_traj',
            name='ref_genXYZ',
            parameters=[
                {'external_plan': True}
            ]
        )
    ])
