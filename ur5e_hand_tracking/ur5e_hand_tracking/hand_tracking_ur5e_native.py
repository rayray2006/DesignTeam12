#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState
from builtin_interfaces.msg import Duration
import math
import numpy as np
import cv2
import mediapipe as mp
import pyrealsense2 as rs
import threading
import time

class HandTrackingController(Node):
    def __init__(self):
        super().__init__('hand_tracking_controller')

        # SAFETY PARAMETERS - ADJUST CAREFULLY!
        self.MAX_JOINT_VELOCITY = 0.1  # rad/s - very slow!
        self.MIN_DISTANCE_TO_HAND = 0.2  # 20 cm minimum distance
        self.MAX_DISTANCE_TO_TRACK = 1.0  # 1 meter max tracking distance
        self.TRAJECTORY_DURATION = 0.5  # seconds for each movement

        # Control flags
        self.tracking_enabled = False
        self.hand_detected = False

        # Debug counters
        self.control_loop_count = 0
        self.trajectory_sent_count = 0
        self.hand_detection_count = 0

        # Create publisher for joint trajectory
        self.joint_trajectory_pub = self.create_publisher(
            JointTrajectory,
            '/scaled_joint_trajectory_controller/joint_trajectory',
            10
        )

        # Subscribe to joint states
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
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

        # Current joint positions
        self.current_joint_positions = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]  # Home position
        self.joint_state_received = False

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

        # Hand position
        self.hand_position_3d = None
        self.hand_position_lock = threading.Lock()

        # Latest images for visualization
        self.latest_color_image = None
        self.latest_depth_image = None

        # Start camera processing thread
        self.camera_thread = threading.Thread(target=self.camera_processing_loop)
        self.camera_thread.daemon = True
        self.camera_thread.start()

        # Create control timer
        self.control_timer = self.create_timer(0.5, self.control_loop)  # 2 Hz control rate

        # Create debug timer
        self.debug_timer = self.create_timer(1.0, self.debug_status)  # 1 Hz debug output

        self.get_logger().info('='*50)
        self.get_logger().info('Hand Tracking Controller Started')
        self.get_logger().info('Press SPACE in the visualization window to enable/disable tracking')
        self.get_logger().info(f'Safety: Min distance = {self.MIN_DISTANCE_TO_HAND}m')
        self.get_logger().info(f'Max joint velocity = {self.MAX_JOINT_VELOCITY} rad/s')
        self.get_logger().info('='*50)

    def debug_status(self):
        """Print debug status every second."""
        self.get_logger().info(f"\n--- DEBUG STATUS ---")
        self.get_logger().info(f"Tracking enabled: {self.tracking_enabled}")
        self.get_logger().info(f"Joint states received: {self.joint_state_received}")
        self.get_logger().info(f"Hand detected: {self.hand_detected}")
        self.get_logger().info(f"Control loops: {self.control_loop_count}")
        self.get_logger().info(f"Trajectories sent: {self.trajectory_sent_count}")
        self.get_logger().info(f"Hand detections: {self.hand_detection_count}")

        if self.joint_state_received:
            self.get_logger().info(f"Current joints: [{', '.join([f'{math.degrees(j):.1f}°' for j in self.current_joint_positions])}]")

        with self.hand_position_lock:
            if self.hand_position_3d is not None:
                self.get_logger().info(f"Hand position: X={self.hand_position_3d[0]:.3f}m, "
                                     f"Y={self.hand_position_3d[1]:.3f}m, "
                                     f"Z={self.hand_position_3d[2]:.3f}m")
        self.get_logger().info("-------------------\n")

    def joint_state_callback(self, msg):
        """Update current joint positions."""
        try:
            # Extract positions for our joints
            positions = []
            for joint_name in self.joint_names:
                if joint_name in msg.name:
                    idx = msg.name.index(joint_name)
                    positions.append(msg.position[idx])

            if len(positions) == 6:
                self.current_joint_positions = positions
                if not self.joint_state_received:
                    self.joint_state_received = True
                    self.get_logger().info(f"✓ Joint states received! Current positions: "
                                         f"[{', '.join([f'{math.degrees(p):.1f}°' for p in positions])}]")
        except Exception as e:
            self.get_logger().error(f'Error processing joint states: {e}')

    def camera_processing_loop(self):
        """Process camera frames in separate thread."""
        frame_count = 0
        while rclpy.ok():
            try:
                # Wait for frames
                frames = self.pipeline.wait_for_frames()

                # Align depth to color
                aligned_frames = self.align.process(frames)

                # Get aligned frames
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()

                if not depth_frame or not color_frame:
                    continue

                # Convert to numpy arrays
                self.latest_depth_image = np.asanyarray(depth_frame.get_data())
                self.latest_color_image = np.asanyarray(color_frame.get_data())

                # Detect hand
                hand_2d, landmarks = self.detect_hand()

                if hand_2d is not None:
                    # Get 3D position
                    hand_3d = self.get_3d_position(hand_2d[0], hand_2d[1])

                    if hand_3d is not None:
                        # Update hand position with lock
                        with self.hand_position_lock:
                            old_detected = self.hand_detected
                            self.hand_position_3d = hand_3d
                            self.hand_detected = True
                            self.hand_detection_count += 1

                            # Log when hand detection changes
                            if not old_detected:
                                self.get_logger().info(f"✋ Hand DETECTED at: X={hand_3d[0]:.3f}m, "
                                                     f"Y={hand_3d[1]:.3f}m, Z={hand_3d[2]:.3f}m")
                    else:
                        with self.hand_position_lock:
                            self.hand_detected = False
                            self.hand_position_3d = None
                else:
                    with self.hand_position_lock:
                        if self.hand_detected:
                            self.get_logger().info("❌ Hand LOST")
                        self.hand_detected = False
                        self.hand_position_3d = None

                # Visualize
                self.visualize()

                frame_count += 1
                if frame_count % 30 == 0:  # Every second at 30fps
                    self.get_logger().debug(f"Camera processing: {frame_count} frames")

            except Exception as e:
                self.get_logger().error(f'Camera processing error: {e}')
                time.sleep(0.1)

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

        # Convert depth from mm to meters for distance check
        depth_m = depth_value * self.depth_scale

        # Deproject to 3D point
        # rs2_deproject_pixel_to_point expects depth in millimeters
        point = rs.rs2_deproject_pixel_to_point(
            self.color_intrinsics,
            [pixel_x, pixel_y],
            depth_value  # Keep in millimeters for this function
        )

        # The returned point is in millimeters, convert to meters
        point_m = np.array(point) / 1000.0

        # Check if within tracking range
        distance = np.linalg.norm(point_m)

        # Log distance check
        if distance < self.MIN_DISTANCE_TO_HAND:
            self.get_logger().debug(f"Hand too close: {distance:.3f}m < {self.MIN_DISTANCE_TO_HAND}m")
            return None
        elif distance > self.MAX_DISTANCE_TO_TRACK:
            self.get_logger().debug(f"Hand too far: {distance:.3f}m > {self.MAX_DISTANCE_TO_TRACK}m")
            return None

        return point_m

    def control_loop(self):
        """Main control loop - runs at fixed rate."""
        self.control_loop_count += 1

        # Check if we should run
        if not self.tracking_enabled:
            if self.control_loop_count % 10 == 0:  # Log every 5 seconds
                self.get_logger().debug("Control loop: Tracking disabled")
            return

        if not self.joint_state_received:
            if self.control_loop_count % 10 == 0:
                self.get_logger().warn("Control loop: Waiting for joint states...")
            return

        # Get hand position
        with self.hand_position_lock:
            if self.hand_position_3d is None or not self.hand_detected:
                if self.control_loop_count % 10 == 0:
                    self.get_logger().debug("Control loop: No hand detected")
                return

            target_pos = self.hand_position_3d.copy()

        # Calculate desired joint movement
        # Pan angle (rotation around Z axis)
        pan_angle = math.atan2(target_pos[0], target_pos[2])  # X/Z in camera frame

        # Tilt angle (up/down)
        distance_horizontal = math.sqrt(target_pos[0]**2 + target_pos[2]**2)
        tilt_angle = math.atan2(-target_pos[1], distance_horizontal)  # -Y/horizontal

        # Create new joint positions
        new_positions = self.current_joint_positions.copy()

        # Adjust shoulder pan (base rotation)
        pan_error = pan_angle - self.current_joint_positions[0]
        pan_movement = np.clip(pan_error, -self.MAX_JOINT_VELOCITY * self.TRAJECTORY_DURATION,
                              self.MAX_JOINT_VELOCITY * self.TRAJECTORY_DURATION)
        new_positions[0] = self.current_joint_positions[0] + pan_movement

        # Adjust shoulder lift
        desired_lift = -1.57 + tilt_angle * 0.5  # Base position + adjustment
        lift_error = desired_lift - self.current_joint_positions[1]
        lift_movement = np.clip(lift_error, -self.MAX_JOINT_VELOCITY * self.TRAJECTORY_DURATION,
                               self.MAX_JOINT_VELOCITY * self.TRAJECTORY_DURATION)
        new_positions[1] = self.current_joint_positions[1] + lift_movement

        # Log the movement calculation
        self.get_logger().info(f"\n🎯 CONTROL COMMAND:")
        self.get_logger().info(f"  Hand position: X={target_pos[0]:.3f}, Y={target_pos[1]:.3f}, Z={target_pos[2]:.3f} m")
        self.get_logger().info(f"  Distance: {np.linalg.norm(target_pos):.3f} m")
        self.get_logger().info(f"  Pan angle: {math.degrees(pan_angle):.1f}° (error: {math.degrees(pan_error):.1f}°)")
        self.get_logger().info(f"  Tilt angle: {math.degrees(tilt_angle):.1f}° (error: {math.degrees(lift_error):.1f}°)")
        self.get_logger().info(f"  Pan movement: {math.degrees(pan_movement):.1f}°")
        self.get_logger().info(f"  Lift movement: {math.degrees(lift_movement):.1f}°")
        self.get_logger().info(f"  New joint targets: [{', '.join([f'{math.degrees(p):.1f}°' for p in new_positions])}]")

        # Check if movement is significant enough
        if abs(pan_movement) < 0.001 and abs(lift_movement) < 0.001:
            self.get_logger().debug("Movement too small, skipping trajectory")
            return

        # Send trajectory
        self.send_joint_trajectory(new_positions)
        self.trajectory_sent_count += 1

    def send_joint_trajectory(self, target_positions):
        """Send joint trajectory command."""
        trajectory = JointTrajectory()
        trajectory.header.stamp = self.get_clock().now().to_msg()
        trajectory.joint_names = self.joint_names

        # Create trajectory point
        point = JointTrajectoryPoint()
        point.positions = list(target_positions)  # Ensure it's a list
        point.velocities = [0.0] * 6
        point.time_from_start = Duration(sec=int(self.TRAJECTORY_DURATION),
                                       nanosec=int((self.TRAJECTORY_DURATION % 1) * 1e9))

        trajectory.points.append(point)

        # Publish trajectory
        self.joint_trajectory_pub.publish(trajectory)

        self.get_logger().info(f"📤 TRAJECTORY SENT #{self.trajectory_sent_count}:")
        self.get_logger().info(f"   Target: [{', '.join([f'{math.degrees(p):.1f}°' for p in target_positions])}]")
        self.get_logger().info(f"   Duration: {self.TRAJECTORY_DURATION}s")

    def visualize(self):
        """Visualize tracking results."""
        if self.latest_color_image is None:
            return

        vis_image = self.latest_color_image.copy()

        # Draw hand detection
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

        # Add status text
        status_color = (0, 255, 0) if self.tracking_enabled else (0, 0, 255)
        status_text = "Tracking: ENABLED" if self.tracking_enabled else "Tracking: DISABLED"
        cv2.putText(vis_image, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # Add joint state status
        joint_color = (0, 255, 0) if self.joint_state_received else (0, 0, 255)
        cv2.putText(vis_image, f"Joint states: {'OK' if self.joint_state_received else 'WAITING'}",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, joint_color, 2)

        if self.hand_detected and self.hand_position_3d is not None:
            with self.hand_position_lock:
                pos = self.hand_position_3d
                distance = np.linalg.norm(pos)

            cv2.putText(vis_image, f"Hand: X={pos[0]:.2f} Y={pos[1]:.2f} Z={pos[2]:.2f}m",
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(vis_image, f"Distance: {distance:.2f}m", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if distance < self.MIN_DISTANCE_TO_HAND:
                cv2.putText(vis_image, "TOO CLOSE!", (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(vis_image, f"Trajectories sent: {self.trajectory_sent_count}",
                   (10, vis_image.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(vis_image, "Press SPACE to toggle tracking",
                   (10, vis_image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Show image
        cv2.imshow('Hand Tracking Control', vis_image)

        # Handle keyboard
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            self.tracking_enabled = not self.tracking_enabled
            self.get_logger().warn(f'🔄 Tracking {"ENABLED" if self.tracking_enabled else "DISABLED"}')
        elif key == 27:  # ESC
            rclpy.shutdown()

    def __del__(self):
        """Cleanup."""
        try:
            self.pipeline.stop()
            cv2.destroyAllWindows()
        except:
            pass


def main(args=None):
    rclpy.init(args=args)

    try:
        node = HandTrackingController()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error: {e}')
    finally:
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
