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
            executable='planning',
            name='plan',
            parameters=[
                {'plan_file_name': 'plan1.txt',
                 'external_plan': True}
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