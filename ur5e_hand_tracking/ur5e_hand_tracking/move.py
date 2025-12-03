#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import math

class SimpleWristMover(Node):
    def __init__(self):
        super().__init__('simple_wrist_mover')

        # Create publisher for joint trajectory
        self.joint_trajectory_pub = self.create_publisher(
            JointTrajectory,
            '/scaled_joint_trajectory_controller/joint_trajectory',
            10
        )

        # Joint names for UR5e
        self.joint_names = [
            'shoulder_pan_joint',
            'shoulder_lift_joint',
            'elbow_joint',
            'wrist_1_joint',
            'wrist_2_joint',
            'wrist_3_joint'
        ]

        # Wait a bit for publisher to establish
        self.create_timer(2.0, self.move_wrist_once)

        self.get_logger().info('='*50)
        self.get_logger().info('Simple Wrist Mover Node Started')
        self.get_logger().info('Will move wrist_3_joint by 90 degrees in 2 seconds')
        self.get_logger().info('='*50)

    def move_wrist_once(self):
        """Move wrist joint by 90 degrees."""
        # Cancel the timer so it only runs once
        self.destroy_timer(self._timers[0])

        # Create trajectory message
        trajectory = JointTrajectory()
        trajectory.header.stamp = self.get_clock().now().to_msg()
        trajectory.joint_names = self.joint_names

        # Create trajectory point
        point = JointTrajectoryPoint()

        # Set positions - all zeros except wrist_3_joint
        # Note: This assumes robot starts at all zeros (home position)
        # In practice, you'd read current joint states first
        point.positions = [
            0.0,  # shoulder_pan_joint
            math.radians(-90),  # shoulder_lift_joint
            0.0,  # elbow_joint
            math.radians(-90),  # wrist_1_joint
            0.0,  # wrist_2_joint
            math.radians(90)  # wrist_3_joint - 90 degrees in radians
        ]

        # Set velocities (optional, can be empty)
        point.velocities = [0.0] * 6

        # Set time to reach this point
        point.time_from_start = Duration(sec=3, nanosec=0)  # 3 seconds

        # Add point to trajectory
        trajectory.points.append(point)

        # Publish trajectory
        self.joint_trajectory_pub.publish(trajectory)

        self.get_logger().info('Sent command to move wrist_3_joint by 90 degrees')
        self.get_logger().info('Movement should complete in 3 seconds')

        # Create another timer to move back to home after 5 seconds
        self.create_timer(5.0, self.move_back_home)

    def move_back_home(self):
        """Move back to home position."""
        # Cancel the timer
        self.destroy_timer(self._timers[0])

        # Create trajectory message
        trajectory = JointTrajectory()
        trajectory.header.stamp = self.get_clock().now().to_msg()
        trajectory.joint_names = self.joint_names

        # Create trajectory point - all zeros (home position)
        point = JointTrajectoryPoint()
        point.positions = [0.0, -1.57, 0, -1.57, 0, 0]
        point.velocities = [0.0] * 6
        point.time_from_start = Duration(sec=3, nanosec=0)

        trajectory.points.append(point)

        # Publish trajectory
        self.joint_trajectory_pub.publish(trajectory)

        self.get_logger().info('Sent command to return to home position')

        # Shutdown after another 5 seconds
        self.create_timer(5.0, lambda: rclpy.shutdown())


def main(args=None):
    rclpy.init(args=args)

    try:
        node = SimpleWristMover()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if 'node' in locals():
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
