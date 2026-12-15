"""Crop and tensor prep for DINOv2."""

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_xyxy(image_bgr, box, pad=0.04):
    """Crop [x1,y1,x2,y2] pixel box with a small pad. Returns BGR crop or None."""
    if image_bgr is None or box is None or len(box) < 4:
        return None
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    if x2 <= x1 or y2 <= y1:
        return None
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - bw * pad))
    y1 = max(0, int(y1 - bh * pad))
    x2 = min(w, int(x2 + bw * pad))
    y2 = min(h, int(y2 + bh * pad))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image_bgr[y1:y2, x1:x2].copy()


def xyxy_from_xywhn(xywhn, img_w, img_h):
    cx, cy, bw, bh = [float(v) for v in xywhn[:4]]
    x1 = (cx - bw / 2.0) * img_w
    y1 = (cy - bh / 2.0) * img_h
    x2 = (cx + bw / 2.0) * img_w
    y2 = (cy + bh / 2.0) * img_h
    return [x1, y1, x2, y2]


def to_tensor(crop_bgr, size=224):
    """BGR crop -> CHW float32 ImageNet-normalized tensor (no batch)."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))
