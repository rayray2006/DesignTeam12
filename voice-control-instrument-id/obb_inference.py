import os
import cv2
from pathlib import Path
from ultralytics import YOLO

# === CONFIG ===
input_dirs = [
    "./ASTRA-raw-dataset-v4-092725/test/images",
    "./ASTRA-raw-dataset-v4-092725/train/images",
    "./ASTRA-raw-dataset-v4-092725/valid/images",
]
output_root = Path("./obb-model-inference")
output_root.mkdir(exist_ok=True)

model = YOLO('./train7/weights/best.pt')

# === PLACEHOLDER: your model inference function ===
# Must return list of detections: [ (class_id, confidence, (x, y, w, h, angle)) ]
def run_model_on_image(image):
    """
    image: numpy array (H, W, 3)
    returns: list of detections
             each detection = (class_id, conf, (cx, cy, w, h, angle))
             coords can be your oriented bbox format
    """
    results = model(image)

    return results[0].obb

# === MAIN LOOP ===
for input_dir in input_dirs:
    split_name = Path(input_dir).parts[-2]  # e.g. "test", "train", "valid"
    out_split_dir = output_root
    img_out_dir = out_split_dir / "images"
    label_out_dir = out_split_dir / "labels"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    label_out_dir.mkdir(parents=True, exist_ok=True)

    for img_file in Path(input_dir).glob("*.*"):
        # Load image
        image = cv2.imread(str(img_file))
        if image is None:
            print(f"Skipping unreadable file: {img_file}")
            continue

        # Run inference
        obb = run_model_on_image(image)

        # Save image copy
        out_img_path = img_out_dir / img_file.name
        cv2.imwrite(str(out_img_path), image)

        # Save annotations
        # Example: YOLO OBB format: class conf cx cy w h angle
        out_label_path = label_out_dir / f"{img_file.stem}.txt"

        cls = obb.cls.cpu().numpy().astype(int)  # class ids
        conf = obb.conf.cpu().numpy()  # confidences
        xywhr = obb.xywhr.cpu().numpy()  # [cx, cy, w, h, angle(rad)]

        with open(out_label_path, "w") as f:
            for i in range(len(xywhr)):
                class_id = cls[i]
                cf = conf[i]
                cx, cy, w, h, ang = xywhr[i]  # absolute pixels, angle radians
                f.write(f"{class_id} {cf:.4f} {cx:.2f} {cy:.2f} {w:.2f} {h:.2f} {ang:.6f}\n")

        print(f"Processed {img_file} -> {out_img_path}, {out_label_path}")

print("Inference complete! Results saved in ./obb-model-inference")