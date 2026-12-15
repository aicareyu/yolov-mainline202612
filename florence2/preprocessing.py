"""Image load/validate/resize for Florence-2 (independent of YOLO preprocessing)."""

import os
import time

import cv2
import numpy as np
from PIL import Image

from florence2.exceptions import FlorenceImageError

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_bgr_image(source):
    """Load BGR ndarray from path or ndarray. Raises FlorenceImageError."""
    if isinstance(source, np.ndarray):
        if source.size == 0 or source.ndim not in (2, 3):
            raise FlorenceImageError("Invalid image array")
        img = source if source.ndim == 3 else cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        return img
    if not isinstance(source, str) or not source:
        raise FlorenceImageError("No image path provided")
    if not os.path.isfile(source):
        raise FlorenceImageError(f"Image not found: {source}")
    ext = os.path.splitext(source)[1].lower()
    if ext and ext not in SUPPORTED_EXTS:
        raise FlorenceImageError(f"Unsupported image format: {ext}")
    data = np.fromfile(source, dtype=np.uint8)
    if data.size == 0:
        raise FlorenceImageError("Empty or corrupt image file")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FlorenceImageError("Corrupt or unreadable image")
    return img


def bgr_to_pil(image_bgr):
    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        raise FlorenceImageError("Invalid image")
    if image_bgr.ndim == 2:
        return Image.fromarray(image_bgr)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def resize_for_florence(image_bgr, max_dim=1024):
    """Downscale long edge for Florence-2; returns (resized_bgr, scale, preprocess_ms)."""
    t0 = time.perf_counter()
    h, w = image_bgr.shape[:2]
    scale = 1.0
    out = image_bgr
    long_edge = max(h, w)
    if long_edge > max_dim:
        scale = max_dim / float(long_edge)
        out = cv2.resize(
            image_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ms = (time.perf_counter() - t0) * 1000.0
    return out, scale, ms


def crop_roi_box(image_bgr, cx, cy, frac=0.12):
    """Crop a square-ish region around a normalized ROI center for checkpoint tests."""
    h, w = image_bgr.shape[:2]
    rw = max(int(w * frac), 32)
    rh = max(int(h * frac), 32)
    cx_px, cy_px = int(cx * w), int(cy * h)
    x1 = max(0, cx_px - rw)
    y1 = max(0, cy_px - rh)
    x2 = min(w, cx_px + rw)
    y2 = min(h, cy_px + rh)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        raise FlorenceImageError("Empty ROI crop")
    return crop, [x1, y1, x2, y2]
