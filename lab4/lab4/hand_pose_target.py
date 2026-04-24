#!/usr/bin/env python3
import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped, Point
from tf2_ros import TransformBroadcaster

from cv_bridge import CvBridge
import cv2
import mediapipe as mp

from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Bool


# ---- TOPICS (your setup) ----
COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC  = "/camera/camera/color/camera_info"

# ---- TF FRAMES ----
PARENT_FRAME = "camera_link"
CHILD_FRAME  = "hand"          # wrist point TF
PALM_FRAME   = "hand_palm"     # oriented palm TF

# ---- RViz + status topics ----
MARKERS_TOPIC = "/hand/markers"
PRESENT_TOPIC = "/hand/present"

# MediaPipe hand bones (pairs of landmark indices)
HAND_BONES = [
    # Thumb
    (0,1),(1,2),(2,3),(3,4),
    # Index
    (0,5),(5,6),(6,7),(7,8),
    # Middle
    (0,9),(9,10),(10,11),(11,12),
    # Ring
    (0,13),(13,14),(14,15),(15,16),
    # Pinky
    (0,17),(17,18),(18,19),(19,20),
    # Palm cross-links
    (5,9),(9,13),(13,17),
]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def rotmat_to_quat(R: np.ndarray):
    """Convert 3x3 rotation matrix to quaternion (x,y,z,w)."""
    t = np.trace(R)
    if t > 0.0:
        S = math.sqrt(t + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    else:
        if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S

    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    q /= n
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


class HandTFPublisher(Node):
    def __init__(self):
        super().__init__("hand_tf_publisher")

        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)

        self.marker_pub = self.create_publisher(MarkerArray, MARKERS_TOPIC, 10)
        self.present_pub = self.create_publisher(Bool, PRESENT_TOPIC, 10)

        # Latest depth + intrinsics
        self.depth_msg = None
        self.have_info = False
        self.fx = self.fy = self.cx = self.cy = None

        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.create_subscription(CameraInfo, INFO_TOPIC, self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, DEPTH_TOPIC, self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Image, COLOR_TOPIC, self.on_color, qos_profile_sensor_data)

        self.frame_count = 0
        self.get_logger().info(
            "HandTFPublisher started.\n"
            f"  RGB:   {COLOR_TOPIC}\n"
            f"  Depth: {DEPTH_TOPIC}\n"
            f"  Info:  {INFO_TOPIC}\n"
            f"TF (only when hand present): {PARENT_FRAME}->{CHILD_FRAME}, {PARENT_FRAME}->{PALM_FRAME}\n"
            f"Markers: {MARKERS_TOPIC}\n"
            f"Present: {PRESENT_TOPIC}"
        )

    def publish_present(self, present: bool):
        msg = Bool()
        msg.data = bool(present)
        self.present_pub.publish(msg)

    def delete_markers(self):
        ma = MarkerArray()
        m = Marker()
        m.header.frame_id = PARENT_FRAME
        m.header.stamp = self.get_clock().now().to_msg()
        m.action = Marker.DELETEALL
        ma.markers.append(m)
        self.marker_pub.publish(ma)

    def on_info(self, msg: CameraInfo):
        self.fx = float(msg.k[0])
        self.fy = float(msg.k[4])
        self.cx = float(msg.k[2])
        self.cy = float(msg.k[5])
        self.have_info = True
        self.get_logger().info(f"Got CameraInfo: fx={self.fx:.1f}, fy={self.fy:.1f}, cx={self.cx:.1f}, cy={self.cy:.1f}")
        self.on_info = lambda _: None

    def on_depth(self, msg: Image):
        self.depth_msg = msg

    def depth_at_pixel_m(self, u: int, v: int) -> float | None:
        if self.depth_msg is None:
            return None

        enc = (self.depth_msg.encoding or "").lower()
        try:
            depth_img = self.bridge.imgmsg_to_cv2(self.depth_msg, desired_encoding="passthrough")
        except Exception as e:
            self.get_logger().warn(f"cv_bridge depth conversion failed: {e}")
            return None

        if depth_img is None:
            return None

        h, w = depth_img.shape[:2]
        u = clamp(u, 0, w - 1)
        v = clamp(v, 0, h - 1)

        r = 2
        u0 = clamp(u - r, 0, w - 1)
        u1 = clamp(u + r, 0, w - 1)
        v0 = clamp(v - r, 0, h - 1)
        v1 = clamp(v + r, 0, h - 1)

        patch = depth_img[v0:v1 + 1, u0:u1 + 1].astype(np.float32).reshape(-1)
        patch = patch[~np.isnan(patch)]
        patch = patch[patch > 0]

        if patch.size == 0:
            return None

        d = float(np.median(patch))
        if "16uc1" in enc or depth_img.dtype == np.uint16:
            d_m = d / 1000.0
        else:
            d_m = d

        if not (0.05 <= d_m <= 5.0):
            return None
        return d_m

    def pixel_to_xyz(self, u: int, v: int, z_m: float) -> np.ndarray:
        x_m = (u - self.cx) * z_m / self.fx
        y_m = (v - self.cy) * z_m / self.fy
        return np.array([x_m, y_m, z_m], dtype=np.float64)

    def publish_tf(self, child: str, p: np.ndarray, q_xyzw=(0.0, 0.0, 0.0, 1.0)):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = PARENT_FRAME
        t.child_frame_id = child
        t.transform.translation.x = float(p[0])
        t.transform.translation.y = float(p[1])
        t.transform.translation.z = float(p[2])
        t.transform.rotation.x = float(q_xyzw[0])
        t.transform.rotation.y = float(q_xyzw[1])
        t.transform.rotation.z = float(q_xyzw[2])
        t.transform.rotation.w = float(q_xyzw[3])
        self.tf_broadcaster.sendTransform(t)

    def publish_markers(self, pts3d: dict[int, np.ndarray]):
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        # Joint spheres
        for i, p in pts3d.items():
            m = Marker()
            m.header.frame_id = PARENT_FRAME
            m.header.stamp = stamp
            m.ns = "hand_joints"
            m.id = int(i)
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(p[0])
            m.pose.position.y = float(p[1])
            m.pose.position.z = float(p[2])
            m.pose.orientation.w = 1.0
            m.scale.x = 0.02  # slightly larger for visibility
            m.scale.y = 0.02
            m.scale.z = 0.02
            m.color = ColorRGBA(r=0.1, g=0.9, b=0.2, a=1.0)
            ma.markers.append(m)

        # Bone lines
        line = Marker()
        line.header.frame_id = PARENT_FRAME
        line.header.stamp = stamp
        line.ns = "hand_bones"
        line.id = 1000
        line.type = Marker.LINE_LIST
        line.action = Marker.ADD
        line.pose.orientation.w = 1.0
        line.scale.x = 0.01
        line.color = ColorRGBA(r=0.9, g=0.9, b=0.9, a=1.0)

        for a, b in HAND_BONES:
            if a in pts3d and b in pts3d:
                pa = pts3d[a]
                pb = pts3d[b]
                line.points.append(Point(x=float(pa[0]), y=float(pa[1]), z=float(pa[2])))
                line.points.append(Point(x=float(pb[0]), y=float(pb[1]), z=float(pb[2])))

        ma.markers.append(line)
        self.marker_pub.publish(ma)

    def publish_palm_tf(self, pts3d: dict[int, np.ndarray]):
        WRIST = int(self.mp_hands.HandLandmark.WRIST)
        INDEX_MCP = int(self.mp_hands.HandLandmark.INDEX_FINGER_MCP)
        PINKY_MCP = int(self.mp_hands.HandLandmark.PINKY_MCP)

        if WRIST not in pts3d or INDEX_MCP not in pts3d or PINKY_MCP not in pts3d:
            return

        pw = pts3d[WRIST]
        pi = pts3d[INDEX_MCP]
        pk = pts3d[PINKY_MCP]

        x = pi - pw
        y = pk - pw
        nx = np.linalg.norm(x)
        ny = np.linalg.norm(y)
        if nx < 1e-6 or ny < 1e-6:
            return

        x = x / nx
        y = y - x * np.dot(x, y)
        ny2 = np.linalg.norm(y)
        if ny2 < 1e-6:
            return
        y = y / ny2

        z = np.cross(x, y)
        nz = np.linalg.norm(z)
        if nz < 1e-6:
            return
        z = z / nz
        y = np.cross(z, x)

        R = np.column_stack((x, y, z))
        q = rotmat_to_quat(R)
        self.publish_tf(PALM_FRAME, pw, q_xyzw=q)

    def on_color(self, msg: Image):
        self.frame_count += 1

        # Need intrinsics + depth
        if not self.have_info or self.depth_msg is None:
            self.publish_present(False)
            self.delete_markers()
            return

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"cv_bridge color conversion failed: {e}")
            self.publish_present(False)
            self.delete_markers()
            return

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            self.publish_present(False)
            self.delete_markers()
            return

        hand = res.multi_hand_landmarks[0]
        H, W = bgr.shape[:2]

        # Compute 3D for all 21 landmarks (skip those with invalid depth)
        pts3d: dict[int, np.ndarray] = {}
        for i in range(21):
            lm = hand.landmark[i]
            u = clamp(int(lm.x * W), 0, W - 1)
            v = clamp(int(lm.y * H), 0, H - 1)
            z = self.depth_at_pixel_m(u, v)
            if z is None:
                continue
            pts3d[i] = self.pixel_to_xyz(u, v, z)

        WRIST = int(self.mp_hands.HandLandmark.WRIST)
        if WRIST not in pts3d:
            # Hand detected but wrist depth invalid -> treat as absent for TF
            self.publish_present(False)
            self.delete_markers()
            return

        # Publish: present + wrist TF + markers + palm TF
        self.publish_present(True)

        wrist_p = pts3d[WRIST]
        self.publish_tf(CHILD_FRAME, wrist_p, q_xyzw=(0.0, 0.0, 0.0, 1.0))
        self.publish_markers(pts3d)
        self.publish_palm_tf(pts3d)


def main():
    rclpy.init()
    node = HandTFPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
