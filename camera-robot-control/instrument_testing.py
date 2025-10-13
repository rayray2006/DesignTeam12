import os
import cv2
import numpy as np
import pyrealsense2 as rs
import time


# Make sure the output directory exists
out_dir = "../train-images"
os.makedirs(out_dir, exist_ok=True)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipeline.start(config)

# warm up the camera a bit so auto-exposure settles and frames are available
for _ in range(30):
    pipeline.wait_for_frames()

start = 478
per_permutation = 6

try:
    while True:
        if start % per_permutation == 1:
            print("NEXT PERMUTATION")
        input("Press Enter to get image...")

        # BLOCKING call so we actually get a frameset
        frames = pipeline.wait_for_frames()  # <-- key change
        color_frame = frames.get_color_frame()
        if not color_frame:
            print("No color frame yet; retrying...")
            continue

        color_image = np.asanyarray(color_frame.get_data())

        img_path = os.path.join(out_dir, f"{start}.png")
        ok = cv2.imwrite(img_path, color_image)
        if not ok:
            print(f"cv2.imwrite failed for {img_path}")
        else:
            print(f"Saved: {os.path.abspath(img_path)}")
            print(f"Saved # {start}")

        start += 1

finally:
    pipeline.stop()

