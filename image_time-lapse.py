import os
import glob
import random
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

import cv2
import numpy as np

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def find_images(input_dir, recursive=False):
    patterns = [f"*{ext}" for ext in SUPPORTED_EXTS]
    imgs = []
    for p in patterns:
        if recursive:
            imgs.extend(glob.glob(os.path.join(input_dir, "**", p), recursive=True))
        else:
            imgs.extend(glob.glob(os.path.join(input_dir, p)))
    imgs = [f for f in imgs if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS]
    return list(dict.fromkeys(imgs))  # deduplicate while preserving order


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def letterbox(img, target_size):
    th, tw = target_size
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    top = (th - nh) // 2
    left = (tw - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas


def stretch(img, target_size):
    th, tw = target_size
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Shuffled Timelapse Builder (0.1 s/image)")
        self.geometry("560x360")
        self.resizable(False, False)

        self.input_dir = tk.StringVar()
        self.output_path = tk.StringVar()
        self.fps = tk.StringVar(value="10.0")  # 0.1 sec per image
        self.size = tk.StringVar(value="")
        self.fit_mode = tk.StringVar(value="letterbox")
        self.recursive = tk.BooleanVar(value=False)
        self.seed = tk.StringVar(value="")

        self._build_ui()

    def _build_ui(self):
        pad = {'padx': 8, 'pady': 6}

        ttk.Label(self, text="Images folder:").grid(row=0, column=0, sticky="e", **pad)
        ttk.Entry(self, textvariable=self.input_dir, width=48).grid(row=0, column=1, **pad)
        ttk.Button(self, text="Browse...", command=self.browse_dir).grid(row=0, column=2, **pad)

        ttk.Label(self, text="Output video:").grid(row=1, column=0, sticky="e", **pad)
        ttk.Entry(self, textvariable=self.output_path, width=48).grid(row=1, column=1, **pad)
        ttk.Button(self, text="Save as...", command=self.save_as).grid(row=1, column=2, **pad)

        ttk.Label(self, text="FPS (10 = 0.1s/img):").grid(row=2, column=0, sticky="e", **pad)
        ttk.Entry(self, textvariable=self.fps, width=12).grid(row=2, column=1, sticky="w", **pad)

        ttk.Label(self, text="Size (WxH, blank = first image):").grid(row=3, column=0, sticky="e", **pad)
        ttk.Entry(self, textvariable=self.size, width=20).grid(row=3, column=1, sticky="w", **pad)

        ttk.Label(self, text="Fit mode:").grid(row=4, column=0, sticky="e", **pad)
        ttk.Combobox(self, textvariable=self.fit_mode, values=["letterbox", "stretch"], width=17, state="readonly") \
            .grid(row=4, column=1, sticky="w", **pad)

        ttk.Checkbutton(self, text="Recurse into subfolders", variable=self.recursive).grid(row=5, column=1, sticky="w", **pad)

        ttk.Label(self, text="Random seed (optional):").grid(row=6, column=0, sticky="e", **pad)
        ttk.Entry(self, textvariable=self.seed, width=12).grid(row=6, column=1, sticky="w", **pad)

        ttk.Button(self, text="Build Video", command=self.build_video_threaded).grid(row=7, column=1, sticky="w", **pad)
        ttk.Button(self, text="Quit", command=self.destroy).grid(row=7, column=2, sticky="e", **pad)

        self.status = tk.StringVar(value="Select an images folder and output filename, then click Build Video.")
        ttk.Label(self, textvariable=self.status, wraplength=520).grid(row=8, column=0, columnspan=3, sticky="w", padx=8, pady=(12,6))

        self.progress = ttk.Progressbar(self, orient="horizontal", mode="determinate", length=520)
        self.progress.grid(row=9, column=0, columnspan=3, padx=8, pady=(0,8))

    def browse_dir(self):
        d = filedialog.askdirectory(title="Select folder with images")
        if d:
            self.input_dir.set(d)

    def save_as(self):
        f = filedialog.asksaveasfilename(
            title="Save output video",
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4"), ("AVI Video", "*.avi"), ("All files", "*.*")],
            initialfile="timelapse.mp4"
        )
        if f:
            self.output_path.set(f)

    def build_video_threaded(self):
        threading.Thread(target=self.build_video, daemon=True).start()

    def build_video(self):
        try:
            in_dir = self.input_dir.get().strip()
            out_path = self.output_path.get().strip()
            fps_val = float(self.fps.get().strip())
            size_str = self.size.get().strip().lower()
            fit = self.fit_mode.get()
            recursive = self.recursive.get()
            seed_str = self.seed.get().strip()

            if not in_dir or not out_path:
                messagebox.showerror("Error", "Please select both input folder and output file.")
                return

            paths = find_images(in_dir, recursive=recursive)
            if not paths:
                messagebox.showerror("Error", "No supported images found.")
                return

            if seed_str:
                try:
                    random.seed(int(seed_str))
                except ValueError:
                    random.seed(seed_str)
            random.shuffle(paths)

            if size_str:
                try:
                    w_str, h_str = size_str.split("x")
                    frame_w, frame_h = int(w_str), int(h_str)
                except Exception:
                    messagebox.showerror("Invalid size", "Use WIDTHxHEIGHT format (e.g., 1920x1080).")
                    return
            else:
                first_img = load_image(paths[0])
                frame_h, frame_w = first_img.shape[:2]

            fourcc = cv2.VideoWriter_fourcc(*("mp4v" if out_path.lower().endswith(".mp4") else "XVID"))
            writer = cv2.VideoWriter(out_path, fourcc, fps_val, (frame_w, frame_h))
            if not writer.isOpened():
                messagebox.showerror("Error", "Could not open video writer.")
                return

            fit_fn = letterbox if fit == "letterbox" else stretch

            self.progress["value"] = 0
            self.progress["maximum"] = len(paths)

            for i, p in enumerate(paths, 1):
                try:
                    img = load_image(p)
                    frame = fit_fn(img, (frame_h, frame_w))
                    writer.write(frame)
                except Exception as e:
                    print(f"Skipping {p}: {e}")
                self.progress["value"] = i
                self.status.set(f"Processing {i}/{len(paths)}")

            writer.release()
            messagebox.showinfo("Done", f"Video saved to {out_path}")

        except Exception as e:
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    app = App()
    app.mainloop()
