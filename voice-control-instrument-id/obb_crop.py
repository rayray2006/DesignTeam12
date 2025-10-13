#!/usr/bin/env python3
"""
Crop oriented detections and deskew them.

Input directory structure (default: ./obb-inference):
  obb-inference/
    train/
      images/*.jpg|png|...
      labels/*.txt     # lines: class conf cx cy w h angle
    valid/
      images/...
      labels/...
    test/
      images/...
      labels/...

Output:
  ./obb-crop/<Class Name>/*.png

Angle is assumed to be in radians. If your labels are in degrees, set --angles degrees.
If cx,cy,w,h look normalized (<=1.5), they will be auto-converted to pixels.

Usage:
  python obb_cropper.py --indir ./obb-inference --outdir ./obb-crop --angles radians
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
import math

# ---- Class names mapping ----
CLASS_NAMES = {
    0: "Adson Dressing Forceps",
    1: "Babcock Tissue Forceps",
    2: "Halsted Mosquito Forceps",
    3: "Mayo Hegar Needle Holder",
    4: "Operating Scissors",
    5: "Scalpel Handle 3",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--indir", type=str, default="./obb-model-inference",
                   help="Root folder with <split>/{images,labels}")
    p.add_argument("--outdir", type=str, default="./obb-crop",
                   help="Output root for class subfolders")
    p.add_argument("--angles", type=str, choices=["radians", "degrees"], default="radians",
                   help="Units of angle column in labels")
    p.add_argument("--margin", type=float, default=0.10,
                   help="Margin per side as fraction of w/h (0.10 = 10%% each side)")
    p.add_argument("--save_ext", type=str, default=".png",
                   help="Extension for saved crops (.png, .jpg, ...)")
    return p.parse_args()

def find_image_for_label(images_dir: Path, stem: str):
    """Find first image in images_dir with matching stem."""
    for ext in IMG_EXTS:
        cand = images_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None

def maybe_denormalize(cx, cy, w, h, W, H):
    """If values look normalized (<= 1.5), scale by image size."""
    if max(cx, cy, w, h) <= 1.5:
        return cx * W, cy * H, w * W, h * H
    return cx, cy, w, h

def ensure_class_folder(out_root: Path, class_id: int) -> Path:
    name = CLASS_NAMES.get(class_id, f"class_{class_id}")
    safe = name.replace("/", "-")  # avoid nested dirs from slashes
    d = out_root / safe
    d.mkdir(parents=True, exist_ok=True)
    return d

def rotate_about_point(image, center, angle_deg):
    """Rotate the whole image around center (cx,cy) by angle_deg (OpenCV)."""
    (cx, cy) = center
    H, W = image.shape[:2]
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        image, M, (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated

def crop_with_margin(rotated, cx, cy, w, h, margin_frac):
    """Crop axis-aligned rectangle after rotation, adding margin each side."""
    H, W = rotated.shape[:2]
    w_out = w * (1.0 + 2.0 * margin_frac)
    h_out = h * (1.0 + 2.0 * margin_frac)

    x0 = int(round(cx - w_out / 2.0))
    y0 = int(round(cy - h_out / 2.0))
    x1 = int(round(cx + w_out / 2.0))
    y1 = int(round(cy + h_out / 2.0))

    # clip to image bounds
    x0 = max(0, x0); y0 = max(0, y0)
    x1 = min(W, x1); y1 = min(H, y1)

    if x1 <= x0 or y1 <= y0:
        return None  # empty crop
    return rotated[y0:y1, x0:x1]

def process_label_file(img_path: Path, lab_path: Path, out_root: Path, angle_units: str, margin: float, save_ext: str):
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[SKIP] Unreadable image: {img_path}")
        return 0
    H, W = img.shape[:2]

    transformations = [] # list of transformations for each annotation in an image/label file.
    crops = []

    lines = Path(lab_path).read_text().strip().splitlines() # individual lines i.e. predictions/boxes for an image
    count = 0
    for det_idx, line in enumerate(lines):
        if not line.strip():
            continue
        parts = line.strip().split()
        if len(parts) < 7:
            # Expected: class conf cx cy w h angle
            continue
        try:
            class_id = int(float(parts[0]))
            conf = float(parts[1])  # not used, but parsed for completeness
            cx, cy, w, h, ang = map(float, parts[2:7])

            w_out = w * (1.0 + 2.0 * margin)
            h_out = h * (1.0 + 2.0 * margin)

            normalized_crop = [cx, cy, w_out, h_out]
        except Exception:
            continue

        # Normalize -> pixels if needed
        cx, cy, w, h = maybe_denormalize(cx, cy, w, h, W, H)

        # Angle to degrees and rotate negative(angle) to deskew
        angle_rad = ang if angle_units == "radians" else math.radians(ang)

        # if (angle_rad > math.pi / 2 - angle_rad):
        #     angle_deg = -math.degrees(math.pi / 2 - angle_rad)
        # else:
        #     angle_deg = math.degrees(angle_rad)

        angle_deg = math.degrees(angle_rad)

        # Rotate whole image around the bbox center
        rotated = rotate_about_point(img, (cx, cy), angle_deg)

        # Crop axis-aligned rect with margin
        crop = crop_with_margin(rotated, cx, cy, w, h, margin)
        if crop is None:
            continue

        widthGreaterThanHeight = crop.shape[1] > crop.shape[0]
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE) if widthGreaterThanHeight else crop

        # Prepare output path
        class_dir = ensure_class_folder(out_root, class_id)
        out_name = f"{img_path.stem}_d{det_idx}_c{class_id}{save_ext}"
        out_path = class_dir / out_name

        cv2.imwrite(str(out_path), crop)
        count += 1

        transformations.append({'angle_deg': angle_deg, 'crop': normalized_crop, 'margin': margin,
                                'rotate90': widthGreaterThanHeight})

        crops.append(crop)

    return count, transformations, crops

def invert_keypoints(keypoints, crop_shape, crop_center, center, angle_deg, rotated90=False):
    """
    Map Nx2 keypoints (normalized to crop dimensions) back to original image coordinates.

    Args:
        keypoints (ndarray): Nx2 array in [0,1] relative to crop (x=cols, y=rows).
        crop_shape (tuple): (h_crop, w_crop) of final crop array (after crop_with_margin).
        crop_center (tuple): (crop_cx, crop_cy) center of crop in rotated image coords. Denormalized
        center (tuple): (cx, cy) rotation center used in rotate_about_point(). Denormalized # TODO THIS IS SAME AS CROP_CENTER
        angle_deg (float): rotation angle used in rotate_about_point().
        rotated90 (bool): True if crop was rotated 90° clockwise afterwards.

    Returns:
        ndarray: Nx2 array of keypoints in original img coordinates.
    """
    keypoints = np.asarray(keypoints, dtype=np.float32)

    h_crop, w_crop = crop_shape
    # Step 1: scale normalized coords into crop pixel coords
    abs_xy = np.empty_like(keypoints)
    abs_xy[:, 0] = keypoints[:, 0] * w_crop
    abs_xy[:, 1] = keypoints[:, 1] * h_crop

    # Step 2: undo optional 90° clockwise rotation
    if rotated90:
        x, y = abs_xy[:, 0].copy(), abs_xy[:, 1].copy()
        new_x = y
        new_y = w_crop - 1 - x
        abs_xy = np.stack([new_x, new_y], axis=1)
        # swap width/height for consistency
        w_crop, h_crop = h_crop, w_crop

    # Step 3: move crop coords into rotated-image system
    # crop pixel coords (0..w-1, 0..h-1) are relative to top-left,
    # so offset them by half-width/half-height to recenter
    crop_cx, crop_cy = crop_center
    abs_xy[:, 0] += crop_cx - w_crop / 2.0
    abs_xy[:, 1] += crop_cy - h_crop / 2.0

    # Step 4: undo the rotation (inverse affine)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    M_inv = cv2.invertAffineTransform(M)
    pts_h = np.hstack([abs_xy, np.ones((abs_xy.shape[0], 1), dtype=np.float32)])
    orig_xy = pts_h @ M_inv.T

    print(orig_xy)

    return orig_xy

import cv2
import numpy as np
import matplotlib.pyplot as plt

import cv2
import numpy as np
from pathlib import Path

def validate_inverted_keypoints(keypoints, crop, orig_xy, img, i, stem="sample",
                                outdir="./keypoint_validation", radius=4,
                                color_crop=(0,255,0), color_img=(0,0,255)):
    """
    Save visualizations of keypoints on crop and original image.

    Args:
        keypoints (ndarray): Nx2 normalized keypoints (x,y in [0,1]) relative to crop.
        crop (ndarray): Cropped image array (Hc,Wc,3).
        orig_xy (ndarray): Nx2 keypoints mapped back to original img coordinates (pixels).
        img (ndarray): Original image array (H,W,3).
        stem (str): Base filename stem for saved images.
        outdir (str|Path): Root output directory.
        radius (int): Circle radius for plotting.
        color_crop (tuple): BGR color for crop keypoints.
        color_img (tuple): BGR color for original image keypoints.
    """
    outdir = Path(outdir)
    crop_dir = outdir / "cropped"
    orig_dir = outdir / "original"
    crop_dir.mkdir(parents=True, exist_ok=True)
    orig_dir.mkdir(parents=True, exist_ok=True)

    crop_vis = crop.copy()
    img_vis = img.copy()

    Hc, Wc = crop.shape[:2]

    # Draw keypoints on crop
    for (nx, ny) in keypoints:
        x = int(round(nx * Wc))
        y = int(round(ny * Hc))
        cv2.circle(crop_vis, (x, y), radius, color_crop, -1)

    # Draw keypoints on original
    for (x, y) in orig_xy:
        cv2.circle(img_vis, (int(round(x)), int(round(y))), radius, color_img, -1)

    # Save images
    cv2.imwrite(str(crop_dir / f"{stem}{i}.png"), crop_vis)
    cv2.imwrite(str(orig_dir / f"{stem}{i}.png"), img_vis)

    print(f"[OK] Saved validation images: {crop_dir/stem}{i}.png and {orig_dir/stem}{i}.png")

def main():
    args = parse_args()
    in_root = Path(args.indir)
    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)

    total_imgs = 0
    total_crops = 0

    img_dir = in_root /  "images"
    lab_dir = in_root / "labels"

    if not img_dir.exists() or not lab_dir.exists():
        print(f"[WARN] Missing split dirs: {img_dir} or {lab_dir}")

    # Iterate labels (authoritative list of detections)
    for lab_path in sorted(lab_dir.glob("*.txt")):
        stem = lab_path.stem
        img_path = find_image_for_label(img_dir, stem)
        if img_path is None:
            print(f"[SKIP] No image found for label: {lab_path}")
            continue

        crops, transformations, crop_list = process_label_file(
            img_path, lab_path, out_root,
            angle_units=args.angles, margin=args.margin, save_ext=args.save_ext
        )
        print(f"FINAL TRANSFORMATIONS: {transformations}")
        total_imgs += 1
        total_crops += crops
        print(f"[OK] {img_path.name}: saved {crops} crop(s)")

        keypoints_test = np.asarray([[0.5, 0.5],
                                     [0.5, 0.25],
                                     [0.75, 0.75]])
        for i, label in enumerate(transformations):

            crop_shape = (label['crop'][-1], label['crop'][-2])
            crop_center = (label['crop'][0], label['crop'][1])
            center = crop_center
            angle_deg = label['angle_deg']
            rotate90 = label['rotate90']
            img = cv2.imread(str(img_path))

            orig_xy = invert_keypoints(keypoints_test, crop_shape, crop_center, center, angle_deg, rotate90)
            validate_inverted_keypoints(keypoints_test, crop_list[i], orig_xy, img, total_crops)

    print(f"\nDone. Processed {total_imgs} images. Saved {total_crops} crops to {out_root.resolve()}")

if __name__ == "__main__":
    main()
