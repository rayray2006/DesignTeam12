#!/usr/bin/env python3
"""
print_hand_coords.py

Looks up hand TF frames (published by hand_pose_target.py or 2_hands.py)
and prints their positions in the robot base_link frame.

Works with both single-hand mode (frame: "hand") and
dual-hand mode (frames: "left_hand", "right_hand").
"""

import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener, LookupException, ConnectivityException, ExtrapolationException


BASE_FRAME = "base_link"

# Frames published by hand_pose_target.py (single hand)
SINGLE_HAND_FRAMES = ["hand", "hand_palm"]

# Frames published by 2_hands.py (dual hand)
DUAL_HAND_FRAMES = ["left_hand", "left_hand_palm", "right_hand", "right_hand_palm"]

ALL_FRAMES = SINGLE_HAND_FRAMES + DUAL_HAND_FRAMES

PRINT_HZ = 10.0


class PrintHandCoords(Node):
    def __init__(self):
        super().__init__("print_hand_coords")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_timer(1.0 / PRINT_HZ, self.on_timer)

        self.get_logger().info(
            f"Printing hand coordinates in '{BASE_FRAME}' frame at {PRINT_HZ:.0f} Hz.\n"
            f"Watching frames: {ALL_FRAMES}"
        )

    def on_timer(self):
        found_any = False

        for frame in ALL_FRAMES:
            try:
                t = self.tf_buffer.lookup_transform(
                    BASE_FRAME,
                    frame,
                    rclpy.time.Time(),          # latest available
                    timeout=rclpy.duration.Duration(seconds=0.0),
                )
            except (LookupException, ConnectivityException, ExtrapolationException):
                continue

            tr = t.transform.translation
            ro = t.transform.rotation
            age = (self.get_clock().now() - rclpy.time.Time.from_msg(t.header.stamp)).nanoseconds * 1e-9

            print(
                f"[{frame:20s}]  "
                f"x={tr.x:+.4f}  y={tr.y:+.4f}  z={tr.z:+.4f} m  "
                f"qx={ro.x:+.3f}  qy={ro.y:+.3f}  qz={ro.z:+.3f}  qw={ro.w:+.3f}  "
                f"(age {age:.3f}s)"
            )
            found_any = True

        if found_any:
            print()   # blank line between snapshots


def main():
    rclpy.init()
    node = PrintHandCoords()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
