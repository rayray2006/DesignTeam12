#!/usr/bin/env python3
import math
from typing import Dict, Optional, Tuple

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
COLOR_TOPIC = "/camera/color/image_raw"
DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC  = "/camera/color/camera_info"

# ---- TF FRAMES ----
PARENT_FRAME = "camera_link"
LEFT_CHILD_FRAME  = "left_hand"
LEFT_PALM_FRAME   = "left_hand_palm"
RIGHT_CHILD_FRAME = "right_hand"
RIGHT_PALM_FRAME  = "right_hand_palm"

# ---- RViz + status topics ----
MARKERS_TOPIC = "/hand/markers"
LEFT_PRESENT_TOPIC = "/hand/left_present"
RIGHT_PRESENT_TOPIC = "/hand/right_present"

# MediaPipe hand bones (pairs of landmark indices)
HAND_BONES = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm cross-links
    (5, 9), (9, 13), (13, 17),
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
        super().__init__("hand_tf_publisher_both_hands")

        self.bridge = CvBridge()
        self.tf_broadcaster = TransformBroadcaster(self)

        self.marker_pub = self.create_publisher(MarkerArray, MARKERS_TOPIC, 10)
        self.left_present_pub = self.create_publisher(Bool, LEFT_PRESENT_TOPIC, 10)
        self.right_present_pub = self.create_publisher(Bool, RIGHT_PRESENT_TOPIC, 10)

        # Camera intrinsics
        self.have_info = False
        self.fx = self.fy = self.cx = self.cy = None

        # Depth cache (convert once per depth msg)
        self.depth_img: Optional[np.ndarray] = None
        self.depth_enc: str = ""

        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # ---- Tuning knobs ----
        self.alpha = 0.20          # smoothing (lower = smoother)
        self.patch_radius = 6      # depth median patch radius (r=6 => 13x13)
        self.min_valid = 10        # require at least this many 3D points to publish a hand

        # Handedness confidence gating (avoid swaps)
        self.min_handedness_score = 0.60

        # Per-hand state
        self.state = {
            "Left":  {"prev_pts3d": {}, "present": False, "hit": 0, "miss": 0},
            "Right": {"prev_pts3d": {}, "present": False, "hit": 0, "miss": 0},
        }
        self.hit_to_present = 2
        self.miss_to_absent = 5

        # Marker id offsets (avoid collisions)
        self.id_offset = {"Left": 0, "Right": 10000}

        # Subscriptions
        self.create_subscription(CameraInfo, INFO_TOPIC, self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, DEPTH_TOPIC, self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Image, COLOR_TOPIC, self.on_color, qos_profile_sensor_data)

        self.get_logger().info(
            "HandTFPublisher (both hands) started.\n"
            f"  RGB:   {COLOR_TOPIC}\n"
            f"  Depth: {DEPTH_TOPIC}\n"
            f"  Info:  {INFO_TOPIC}\n"
            f"  TF parent: {PARENT_FRAME}\n"
            f"  TF left:  {PARENT_FRAME}->{LEFT_CHILD_FRAME}, {PARENT_FRAME}->{LEFT_PALM_FRAME}\n"
            f"  TF right: {PARENT_FRAME}->{RIGHT_CHILD_FRAME}, {PARENT_FRAME}->{RIGHT_PALM_FRAME}\n"
            f"  Markers: {MARKERS_TOPIC}\n"
            f"  Present: {LEFT_PRESENT_TOPIC}, {RIGHT_PRESENT_TOPIC}\n"
        )

    # ---------------- ROS callbacks ----------------
    def on_info(self, msg: CameraInfo):
        self.fx = float(msg.k[0])
        self.fy = float(msg.k[4])
        self.cx = float(msg.k[2])
        self.cy = float(msg.k[5])
        self.have_info = True
        self.get_logger().info(
            f"Got CameraInfo: fx={self.fx:.1f}, fy={self.fy:.1f}, cx={self.cx:.1f}, cy={self.cy:.1f}"
        )
        self.on_info = lambda _: None  # only once

    def on_depth(self, msg: Image):
        self.depth_enc = (msg.encoding or "").lower()
        try:
            self.depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as e:
            self.get_logger().warn(f"cv_bridge depth conversion failed: {e}")
            self.depth_img = None

    # ---------------- Core math ----------------
    def depth_at_pixel_m(self, u: int, v: int) -> Optional[float]:
        if self.depth_img is None:
            return None

        depth_img = self.depth_img
        enc = self.depth_enc

        h, w = depth_img.shape[:2]
        u = clamp(u, 0, w - 1)
        v = clamp(v, 0, h - 1)

        r = int(self.patch_radius)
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

    def smooth_point(self, which: str, i: int, p: np.ndarray) -> np.ndarray:
        prev_pts = self.state[which]["prev_pts3d"]
        if i not in prev_pts:
            prev_pts[i] = p
            return p
        prev = prev_pts[i]
        s = (1.0 - self.alpha) * prev + self.alpha * p
        prev_pts[i] = s
        return s

    # ---------------- TF + Markers ----------------
    def publish_tf(self, child_frame: str, p: np.ndarray, stamp, q_xyzw=(0.0, 0.0, 0.0, 1.0)):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = PARENT_FRAME
        t.child_frame_id = child_frame
        t.transform.translation.x = float(p[0])
        t.transform.translation.y = float(p[1])
        t.transform.translation.z = float(p[2])
        t.transform.rotation.x = float(q_xyzw[0])
        t.transform.rotation.y = float(q_xyzw[1])
        t.transform.rotation.z = float(q_xyzw[2])
        t.transform.rotation.w = float(q_xyzw[3])
        self.tf_broadcaster.sendTransform(t)

    def publish_palm_tf(self, which: str, palm_frame: str, pts3d: Dict[int, np.ndarray], stamp):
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
        self.publish_tf(palm_frame, pw, stamp, q_xyzw=q)

    def make_delete_markers_for_hand(self, which: str, stamp) -> MarkerArray:
        """Delete the fixed marker IDs used by a hand (so we don't use DELETEALL)."""
        base = self.id_offset[which]
        ma = MarkerArray()

        # delete joints 0..20
        for i in range(21):
            m = Marker()
            m.header.frame_id = PARENT_FRAME
            m.header.stamp = stamp
            m.ns = f"{which.lower()}_hand_joints"
            m.id = base + i
            m.action = Marker.DELETE
            ma.markers.append(m)

        # delete bones
        m = Marker()
        m.header.frame_id = PARENT_FRAME
        m.header.stamp = stamp
        m.ns = f"{which.lower()}_hand_bones"
        m.id = base + 1000
        m.action = Marker.DELETE
        ma.markers.append(m)

        return ma

    def make_markers_for_hand(self, which: str, pts3d: Dict[int, np.ndarray], stamp) -> MarkerArray:
        base = self.id_offset[which]
        ma = MarkerArray()

        # joints
        for i, p in pts3d.items():
            m = Marker()
            m.header.frame_id = PARENT_FRAME
            m.header.stamp = stamp
            m.ns = f"{which.lower()}_hand_joints"
            m.id = base + int(i)
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(p[0])
            m.pose.position.y = float(p[1])
            m.pose.position.z = float(p[2])
            m.pose.orientation.w = 1.0
            m.scale.x = 0.02
            m.scale.y = 0.02
            m.scale.z = 0.02
            # Different colors for left vs right
            if which == "Left":
                m.color = ColorRGBA(r=0.2, g=0.8, b=1.0, a=1.0)
            else:
                m.color = ColorRGBA(r=1.0, g=0.6, b=0.2, a=1.0)
            ma.markers.append(m)

        # bones
        line = Marker()
        line.header.frame_id = PARENT_FRAME
        line.header.stamp = stamp
        line.ns = f"{which.lower()}_hand_bones"
        line.id = base + 1000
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
        return ma

    # ---------------- Presence + publish helpers ----------------
    def set_present(self, which: str, present: bool):
        msg = Bool()
        msg.data = bool(present)
        if which == "Left":
            self.left_present_pub.publish(msg)
        else:
            self.right_present_pub.publish(msg)

    def register_hit(self, which: str):
        s = self.state[which]
        s["hit"] += 1
        s["miss"] = 0
        if (not s["present"]) and s["hit"] >= self.hit_to_present:
            s["present"] = True

    def register_miss(self, which: str):
        s = self.state[which]
        s["miss"] += 1
        s["hit"] = 0
        if s["present"] and s["miss"] >= self.miss_to_absent:
            s["present"] = False
            s["prev_pts3d"].clear()

    def compute_pts3d(self, which: str, hand_landmarks, W: int, H: int) -> Dict[int, np.ndarray]:
        """
        Compute 3D points for 21 landmarks.
        We allow mild out-of-range coords and clamp them (to avoid 'stuck' points),
        but if a landmark is wildly out of range, we skip it.
        """
        pts3d: Dict[int, np.ndarray] = {}

        for i in range(21):
            lm = hand_landmarks.landmark[i]

            # allow a little out-of-frame (avoid freezing), but ignore absurd values
            if lm.x < -0.25 or lm.x > 1.25 or lm.y < -0.25 or lm.y > 1.25:
                continue

            u = int(lm.x * W)
            v = int(lm.y * H)
            u = clamp(u, 0, W - 1)
            v = clamp(v, 0, H - 1)

            z = self.depth_at_pixel_m(u, v)
            if z is None:
                continue

            raw = self.pixel_to_xyz(u, v, z)
            pts3d[i] = self.smooth_point(which, i, raw)

        return pts3d

    def handed_label_for_index(self, res, idx: int) -> Tuple[str, float]:
        """
        Return ("Left"/"Right"/"Unknown", score).
        If handedness missing, returns Unknown.
        """
        if not res.multi_handedness:
            return ("Unknown", 0.0)
        if idx >= len(res.multi_handedness):
            return ("Unknown", 0.0)
        cl = res.multi_handedness[idx].classification
        if not cl:
            return ("Unknown", 0.0)
        return (cl[0].label, float(cl[0].score))

    def on_color(self, msg: Image):
        stamp = msg.header.stamp

        # publish present flags every frame
        self.set_present("Left", self.state["Left"]["present"])
        self.set_present("Right", self.state["Right"]["present"])

        if (not self.have_info) or (self.depth_img is None):
            # no depth/intrinsics -> mark both missed
            self.register_miss("Left")
            self.register_miss("Right")
            self.set_present("Left", self.state["Left"]["present"])
            self.set_present("Right", self.state["Right"]["present"])

            # delete markers if they just transitioned to absent
            ma = MarkerArray()
            if not self.state["Left"]["present"] and self.state["Left"]["miss"] == self.miss_to_absent:
                ma.markers.extend(self.make_delete_markers_for_hand("Left", stamp).markers)
            if not self.state["Right"]["present"] and self.state["Right"]["miss"] == self.miss_to_absent:
                ma.markers.extend(self.make_delete_markers_for_hand("Right", stamp).markers)
            if ma.markers:
                self.marker_pub.publish(ma)
            return

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"cv_bridge color conversion failed: {e}")
            self.register_miss("Left")
            self.register_miss("Right")
            return

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        # Prepare outputs
        to_publish = MarkerArray()
        detected_for = {"Left": False, "Right": False}

        if res.multi_hand_landmarks:
            hands = res.multi_hand_landmarks
            H, W = bgr.shape[:2]

            # First pass: gather candidates with handedness
            candidates = []
            for idx, hlm in enumerate(hands):
                label, score = self.handed_label_for_index(res, idx)
                candidates.append((idx, hlm, label, score))

            # If handedness is uncertain, we can fall back to image x position (wrist u)
            # This helps prevent Left/Right swapping.
            def wrist_u(hlm):
                w = hlm.landmark[int(self.mp_hands.HandLandmark.WRIST)]
                return float(w.x)

            # Separate confident and uncertain
            confident = [c for c in candidates if c[2] in ("Left", "Right") and c[3] >= self.min_handedness_score]
            uncertain = [c for c in candidates if c not in confident]

            assigned = {}

            # Use confident ones directly, but avoid duplicates (two "Left")
            for idx, hlm, label, score in confident:
                if label not in assigned:
                    assigned[label] = (idx, hlm, score)

            # If still missing a side, assign from uncertain using wrist x ordering
            if ("Left" not in assigned) or ("Right" not in assigned):
                # sort remaining by wrist x (left side of image is smaller x)
                rem = [(idx, hlm, label, score) for (idx, hlm, label, score) in candidates
                       if (("Left" not in assigned) or assigned.get("Left", (None, None, None))[0] != idx)
                       and (("Right" not in assigned) or assigned.get("Right", (None, None, None))[0] != idx)]
                rem.sort(key=lambda x: wrist_u(x[1]))
                if rem:
                    if "Left" not in assigned:
                        assigned["Left"] = (rem[0][0], rem[0][1], rem[0][3])
                    if "Right" not in assigned and len(rem) > 1:
                        assigned["Right"] = (rem[-1][0], rem[-1][1], rem[-1][3])
                    elif "Right" not in assigned and "Left" in assigned and len(rem) == 1:
                        # Only one hand detected; decide by wrist position
                        if wrist_u(rem[0][1]) >= 0.5:
                            assigned["Right"] = (rem[0][0], rem[0][1], rem[0][3])

            # For each assigned hand, compute 3D + publish
            for which in ("Left", "Right"):
                if which not in assigned:
                    continue

                _, hlm, _score = assigned[which]
                pts3d = self.compute_pts3d(which, hlm, W, H)

                WRIST = int(self.mp_hands.HandLandmark.WRIST)
                if (WRIST not in pts3d) or (len(pts3d) < self.min_valid):
                    continue

                detected_for[which] = True

                # Publish TF for wrist + palm
                wrist_p = pts3d[WRIST]
                if which == "Left":
                    self.publish_tf(LEFT_CHILD_FRAME, wrist_p, stamp)
                    self.publish_palm_tf(which, LEFT_PALM_FRAME, pts3d, stamp)
                else:
                    self.publish_tf(RIGHT_CHILD_FRAME, wrist_p, stamp)
                    self.publish_palm_tf(which, RIGHT_PALM_FRAME, pts3d, stamp)

                # Publish markers (namespaced + offset IDs)
                ma = self.make_markers_for_hand(which, pts3d, stamp)
                to_publish.markers.extend(ma.markers)

        # Update presence + delete markers on transitions
        for which in ("Left", "Right"):
            if detected_for[which]:
                self.register_hit(which)
            else:
                prev_present = self.state[which]["present"]
                self.register_miss(which)
                # If it just transitioned to absent, delete its markers
                if prev_present and (not self.state[which]["present"]):
                    del_ma = self.make_delete_markers_for_hand(which, stamp)
                    to_publish.markers.extend(del_ma.markers)

            self.set_present(which, self.state[which]["present"])

        # Publish combined markers for both hands in one message
        if to_publish.markers:
            self.marker_pub.publish(to_publish)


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
