#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Twist, TwistStamped, PoseStamped
from std_msgs.msg import Float64MultiArray, Bool
from cv_bridge import CvBridge
import cv2
import mediapipe as mp
import numpy as np
import pyrealsense2 as rs
from std_msgs.msg import Header
import time
from enum import Enum

class RobotControlMode(Enum):
    VELOCITY_TWIST = 1  # Use Twist messages (requires moveit_servo)
    JOINT_VELOCITY = 2  # Direct joint velocity control
    POSITION_TARGET = 3  # Position-based control

class SafeHandTrackingUR5eNative(Node):
    def __init__(self):
        super().__init__('safe_hand_tracking_ur5e_native')

        # SAFETY PARAMETERS - ADJUST THESE CAREFULLY!
        self.MAX_LINEAR_VELOCITY = 0.02  # 2 cm/s - VERY SLOW!
        self.MAX_ANGULAR_VELOCITY = 0.05  # rad/s
        self.MIN_DISTANCE_TO_HAND = 0.3  # 30 cm minimum distance
        self.APPROACH_SLOWDOWN_DISTANCE = 0.6  # Start slowing down at 60 cm
        self.EMERGENCY_STOP_DISTANCE = 0.2  # Emergency stop if closer than 20 cm

        # Control mode
        self.control_mode = RobotControlMode.VELOCITY_TWIST

        # Safety flags
        self.emergency_stop = False
        self.tracking_enabled = False
        self.movement_enabled = False  # Additional safety flag for actual movement

        # Initialize RealSense
        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()

            # Configure streams
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

            # Start streaming
            self.profile = self.pipeline.start(self.config)

            # Get camera intrinsics
            self.depth_profile = self.profile.get_stream(rs.stream.depth)
            self.color_profile = self.profile.get_stream(rs.stream.color)
            self.depth_intrinsics = self.depth_profile.as_video_stream_profile().get_intrinsics()
            self.color_intrinsics = self.color_profile.as_video_stream_profile().get_intrinsics()

            # Create alignment object
            self.align = rs.align(rs.stream.color)

            # Get depth scale
            depth_sensor = self.profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()

            self.get_logger().info(f'RealSense initialized. Depth scale: {self.depth_scale}')

        except Exception as e:
            self.get_logger().error(f'Failed to initialize RealSense: {e}')
            raise

        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

        # CV Bridge
        self.bridge = CvBridge()

        # Publishers for different control modes

        # 1. Twist command for moveit_servo
        self.twist_pub = self.create_publisher(
            TwistStamped,
            '/servo_server/delta_twist_cmds',
            10
        )

        # 2. Joint velocity command
        self.joint_vel_pub = self.create_publisher(
            Float64MultiArray,
            '/forward_velocity_controller/commands',
            10
        )

        # 3. Target pose for MoveIt
        self.target_pose_pub = self.create_publisher(
            PoseStamped,
            '/target_pose',
            10
        )

        # Safety stop publisher
        self.stop_pub = self.create_publisher(
            Bool,
            '/emergency_stop',
            10
        )

        # Visualization publishers
        self.color_pub = self.create_publisher(Image, '/camera/color/image_raw', 10)
        self.depth_pub = self.create_publisher(Image, '/camera/depth/image_raw', 10)
        self.vis_pub = self.create_publisher(Image, '/hand_tracking/visualization', 10)

        # Camera info publisher
        self.color_info_pub = self.create_publisher(CameraInfo, '/camera/color/camera_info', 10)

        # Storage for latest data
        self.latest_color_image = None
        self.latest_depth_image = None
        self.hand_position_3d = None
        self.last_movement_time = time.time()

        # Movement history for smoothing
        self.position_history = []
        self.history_size = 5

        # Create timer for main loop
        self.timer = self.create_timer(0.033, self.process_frames)  # ~30 FPS

        # Create safety check timer
        self.safety_timer = self.create_timer(0.1, self.safety_check)  # 10 Hz

        self.get_logger().info('='*50)
        self.get_logger().info('Hand tracking node initialized with native RealSense.')
        self.get_logger().warn(f'SAFETY: Maximum velocity set to {self.MAX_LINEAR_VELOCITY} m/s')
        self.get_logger().warn('Press SPACE to enable/disable tracking')
        self.get_logger().warn('Press M to enable/disable actual movement')
        self.get_logger().info('='*50)

    def process_frames(self):
        """Main processing loop."""
        try:
            # Wait for frames
            frames = self.pipeline.wait_for_frames()

            # Align depth to color
            aligned_frames = self.align.process(frames)

            # Get aligned frames
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                return

            # Convert to numpy arrays
            self.latest_depth_image = np.asanyarray(depth_frame.get_data())
            self.latest_color_image = np.asanyarray(color_frame.get_data())

            # Publish images
            self.publish_images()

            # Process hand detection
            if self.tracking_enabled and not self.emergency_stop:
                self.process_hand_tracking()
            elif self.emergency_stop:
                self.send_stop_command()

            # Visualize
            self.visualize_tracking()

        except Exception as e:
            self.get_logger().error(f'Error processing frames: {e}')

    def safety_check(self):
        """Periodic safety check."""
        # Check if we haven't seen a hand in a while
        if self.movement_enabled and self.hand_position_3d is not None:
            if time.time() - self.last_movement_time > 2.0:  # 2 seconds timeout
                self.get_logger().warn('No hand detected for 2 seconds - stopping')
                self.send_stop_command()

    def detect_hand(self):
        """Detect hand in the latest color image."""
        if self.latest_color_image is None:
            return None, None

        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(self.latest_color_image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)

        if results.multi_hand_landmarks:
            # Get the first detected hand
            hand_landmarks = results.multi_hand_landmarks[0]

            # Calculate hand center (average of all landmarks)
            x_coords = [lm.x for lm in hand_landmarks.landmark]
            y_coords = [lm.y for lm in hand_landmarks.landmark]

            hand_x = sum(x_coords) / len(x_coords)
            hand_y = sum(y_coords) / len(y_coords)

            # Convert to pixel coordinates
            pixel_x = int(hand_x * self.color_intrinsics.width)
            pixel_y = int(hand_y * self.color_intrinsics.height)

            # Ensure within image bounds
            pixel_x = max(0, min(pixel_x, self.color_intrinsics.width - 1))
            pixel_y = max(0, min(pixel_y, self.color_intrinsics.height - 1))

            return (pixel_x, pixel_y), hand_landmarks

        return None, None

    def get_3d_position(self, pixel_x, pixel_y):
        """Get 3D position from 2D pixel using RealSense depth."""
        if self.latest_depth_image is None:
            return None

        # Get depth value in millimeters
        depth_value = self.latest_depth_image[pixel_y, pixel_x]

        if depth_value == 0:
            # Try to get average depth around the pixel
            window = 5
            y_start = max(0, pixel_y - window)
            y_end = min(self.latest_depth_image.shape[0], pixel_y + window)
            x_start = max(0, pixel_x - window)
            x_end = min(self.latest_depth_image.shape[1], pixel_x + window)

            depth_region = self.latest_depth_image[y_start:y_end, x_start:x_end]
            valid_depths = depth_region[depth_region > 0]

            if len(valid_depths) > 0:
                depth_value = np.median(valid_depths)
            else:
                return None

        # Convert to meters
        depth_m = depth_value * self.depth_scale

        # Safety check
        if depth_m < self.EMERGENCY_STOP_DISTANCE:
            self.emergency_stop = True
            self.get_logger().error(f'EMERGENCY STOP! Hand too close: {depth_m:.2f}m')
            return None

        # Deproject to 3D point
        point = rs.rs2_deproject_pixel_to_point(
            self.color_intrinsics,
            [pixel_x, pixel_y],
            depth_value * self.depth_scale * 1000  # Convert back to mm for the function
        )

        # Return in meters
        return np.array(point)

    def smooth_position(self, position):
        """Smooth position using moving average."""
        self.position_history.append(position)
        if len(self.position_history) > self.history_size:
            self.position_history.pop(0)

        if len(self.position_history) > 0:
            return np.mean(self.position_history, axis=0)
        return position

    def calculate_safe_velocity(self, target_position):
        """Calculate safe velocity towards target."""
        # For now, use simple proportional control
        # In reality, you'd transform this to robot base frame

        # Normalize by distance
        distance = np.linalg.norm(target_position)

        if distance < self.MIN_DISTANCE_TO_HAND:
            return np.zeros(3)

        # Calculate speed based on distance
        if distance < self.APPROACH_SLOWDOWN_DISTANCE:
            speed_factor = (distance - self.MIN_DISTANCE_TO_HAND) / \
                          (self.APPROACH_SLOWDOWN_DISTANCE - self.MIN_DISTANCE_TO_HAND)
            speed = self.MAX_LINEAR_VELOCITY * speed_factor * 0.5
        else:
            speed = self.MAX_LINEAR_VELOCITY

        # Direction vector (normalized)
        direction = target_position / distance

        return direction * speed

    def send_movement_command(self, velocity_camera_frame):
        """Send movement command based on selected control mode."""
        if not self.movement_enabled:
            self.get_logger().info('Movement disabled - would move with velocity: '
                                 f'[{velocity_camera_frame[0]:.3f}, '
                                 f'{velocity_camera_frame[1]:.3f}, '
                                 f'{velocity_camera_frame[2]:.3f}] m/s')
            return

        # Transform from camera frame to robot base frame
        # This is simplified - you should use proper TF transforms
        # Camera Z forward -> Robot X forward
        # Camera X right -> Robot -Y left
        # Camera Y down -> Robot -Z up

        velocity_robot = np.array([
            velocity_camera_frame[2],   # Z -> X
            -velocity_camera_frame[0],  # X -> -Y
            -velocity_camera_frame[1]   # Y -> -Z
        ])

        if self.control_mode == RobotControlMode.VELOCITY_TWIST:
            # Send Twist command
            twist_stamped = TwistStamped()
            twist_stamped.header.stamp = self.get_clock().now().to_msg()
            twist_stamped.header.frame_id = "tool0"  # End effector frame

            twist_stamped.twist.linear.x = velocity_robot[0]
            twist_stamped.twist.linear.y = velocity_robot[1]
            twist_stamped.twist.linear.z = velocity_robot[2]

            # No angular velocity for now
            twist_stamped.twist.angular.x = 0.0
            twist_stamped.twist.angular.y = 0.0
            twist_stamped.twist.angular.z = 0.0

            self.twist_pub.publish(twist_stamped)

            self.get_logger().info(f'Sent velocity command: '
                                 f'[{velocity_robot[0]:.3f}, '
                                 f'{velocity_robot[1]:.3f}, '
                                 f'{velocity_robot[2]:.3f}] m/s')

    def send_stop_command(self):
        """Send stop command to robot."""
        # Send zero velocity
        twist_stamped = TwistStamped()
        twist_stamped.header.stamp = self.get_clock().now().to_msg()
        twist_stamped.header.frame_id = "tool0"

        # All zeros - stop
        self.twist_pub.publish(twist_stamped)

        # Also publish emergency stop
        stop_msg = Bool()
        stop_msg.data = True
        self.stop_pub.publish(stop_msg)

    def process_hand_tracking(self):
        """Process hand tracking and send robot commands."""
        hand_2d, landmarks = self.detect_hand()

        if hand_2d is not None:
            # Get 3D position
            hand_3d = self.get_3d_position(hand_2d[0], hand_2d[1])

            if hand_3d is not None:
                # Smooth the position
                hand_3d_smooth = self.smooth_position(hand_3d)
                self.hand_position_3d = hand_3d_smooth
                self.last_movement_time = time.time()

                # Log position
                self.get_logger().info(f'Hand position: X={hand_3d_smooth[0]:.3f}, '
                                     f'Y={hand_3d_smooth[1]:.3f}, '
                                     f'Z={hand_3d_smooth[2]:.3f} meters')

                # Calculate safe velocity
                velocity = self.calculate_safe_velocity(hand_3d_smooth)

                # Send movement command
                self.send_movement_command(velocity)
        else:
            # No hand detected - stop
            if self.movement_enabled:
                self.send_stop_command()

    def publish_images(self):
        """Publish camera images."""
        # Publish color image
        color_msg = self.bridge.cv2_to_imgmsg(self.latest_color_image, 'bgr8')
        color_msg.header.stamp = self.get_clock().now().to_msg()
        color_msg.header.frame_id = 'camera_color_optical_frame'
        self.color_pub.publish(color_msg)

        # Publish depth image
        depth_msg = self.bridge.cv2_to_imgmsg(self.latest_depth_image, '16UC1')
        depth_msg.header.stamp = self.get_clock().now().to_msg()
        depth_msg.header.frame_id = 'camera_depth_optical_frame'
        self.depth_pub.publish(depth_msg)

        # Publish camera info
        camera_info = CameraInfo()
        camera_info.header = color_msg.header
        camera_info.height = self.color_intrinsics.height
        camera_info.width = self.color_intrinsics.width
        camera_info.distortion_model = 'plumb_bob'

        # Set intrinsics - convert to float explicitly
        camera_info.k = [
            float(self.color_intrinsics.fx), 0.0, float(self.color_intrinsics.ppx),
            0.0, float(self.color_intrinsics.fy), float(self.color_intrinsics.ppy),
            0.0, 0.0, 1.0
        ]
        camera_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]  # Assuming no distortion
        camera_info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        camera_info.p = [
            float(self.color_intrinsics.fx), 0.0, float(self.color_intrinsics.ppx), 0.0,
            0.0, float(self.color_intrinsics.fy), float(self.color_intrinsics.ppy), 0.0,
            0.0, 0.0, 1.0, 0.0
        ]

        self.color_info_pub.publish(camera_info)

    def visualize_tracking(self):
        """Visualize hand tracking results."""
        if self.latest_color_image is None:
            return

        vis_image = self.latest_color_image.copy()

        # Draw hand landmarks if detected
        hand_2d, landmarks = self.detect_hand()
        if landmarks is not None:
            self.mp_drawing.draw_landmarks(
                vis_image,
                landmarks,
                self.mp_hands.HAND_CONNECTIONS
            )

            # Draw hand center
            if hand_2d is not None:
                cv2.circle(vis_image, hand_2d, 10, (0, 255, 0), -1)

                # Add depth information if available
                if self.hand_position_3d is not None:
                    depth_text = f'Depth: {self.hand_position_3d[2]:.2f}m'
                    cv2.putText(vis_image, depth_text,
                              (hand_2d[0] - 50, hand_2d[1] - 20),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Add status information
        status_y = 30

        # Tracking status
        tracking_text = f'Tracking: {"ENABLED" if self.tracking_enabled else "DISABLED"}'
        color = (0, 255, 0) if self.tracking_enabled else (0, 0, 255)
        cv2.putText(vis_image, tracking_text, (10, status_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        status_y += 30

        # Movement status
        movement_text = f'Movement: {"ENABLED" if self.movement_enabled else "DISABLED"}'
        color = (0, 255, 0) if self.movement_enabled else (0, 0, 255)
        cv2.putText(vis_image, movement_text, (10, status_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        status_y += 30

        # Emergency stop status
        if self.emergency_stop:
            cv2.putText(vis_image, 'EMERGENCY STOP!', (10, status_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            status_y += 40

        # Safety distance indicator
        if self.hand_position_3d is not None:
            distance = np.linalg.norm(self.hand_position_3d)
            if distance < self.MIN_DISTANCE_TO_HAND:
                cv2.putText(vis_image, f'TOO CLOSE: {distance:.2f}m', (10, status_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif distance < self.APPROACH_SLOWDOWN_DISTANCE:
                cv2.putText(vis_image, f'SLOW ZONE: {distance:.2f}m', (10, status_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            else:
                cv2.putText(vis_image, f'Distance: {distance:.2f}m', (10, status_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Instructions
        cv2.putText(vis_image, 'Press SPACE to toggle tracking',
                   (10, vis_image.shape[0] - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(vis_image, 'Press M to toggle movement',
                   (10, vis_image.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Show visualization window
        cv2.imshow('Hand Tracking UR5e Control', vis_image)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # Spacebar
            self.tracking_enabled = not self.tracking_enabled
            self.get_logger().info(f'Tracking {"enabled" if self.tracking_enabled else "disabled"}')
            if not self.tracking_enabled:
                self.send_stop_command()
        elif key == ord('m') or key == ord('M'):
            self.movement_enabled = not self.movement_enabled
            self.get_logger().warn(f'Movement {"ENABLED" if self.movement_enabled else "DISABLED"}')
            if not self.movement_enabled:
                self.send_stop_command()
        elif key == ord('r') or key == ord('R'):
            # Reset emergency stop
            self.emergency_stop = False
            self.get_logger().info('Emergency stop reset')
        elif key == 27:  # ESC
            self.get_logger().info('Shutting down...')
            rclpy.shutdown()

        # Publish visualization image
        vis_msg = self.bridge.cv2_to_imgmsg(vis_image, 'bgr8')
        vis_msg.header.stamp = self.get_clock().now().to_msg()
        self.vis_pub.publish(vis_msg)

    def __del__(self):
        """Cleanup."""
        try:
            # Stop the robot
            self.send_stop_command()

            # Stop RealSense pipeline
            if hasattr(self, 'pipeline'):
                self.pipeline.stop()

            # Close OpenCV windows
            cv2.destroyAllWindows()

            self.get_logger().info('Cleanup completed')
        except:
            pass


def main(args=None):
    rclpy.init(args=args)

    try:
        node = SafeHandTrackingUR5eNative()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error: {e}')
    finally:
        # Cleanup
        if 'node' in locals():
            node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
