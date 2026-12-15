"""Overlay Florence-2 boxes (cyan) vs existing YOLO boxes (green/red)."""

import cv2

FLORENCE_COLOR = (255, 180, 0)  # cyan-ish BGR for Florence
FLORENCE_TEXT_BG = (180, 90, 0)
YOLO_PRESENT = (0, 220, 0)
YOLO_MISSING = (0, 0, 255)


def _draw_xyxy(image_bgr, bbox, color, label, thickness=2):
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (255, 255, 255), 1)
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, thickness)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
    ty = max(y1 - 4, th + 4)
    cv2.rectangle(image_bgr, (x1, ty - th - 4), (min(x1 + tw + 6, w - 1), ty + 2), color, -1)
    cv2.putText(image_bgr, label, (x1 + 2, ty), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_florence_detections(image_bgr, detections, show_boxes=True):
    vis = image_bgr.copy()
    if not show_boxes:
        return vis
    for i, det in enumerate(detections or []):
        bbox = det.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        det.get("confidence")
        lab = det.get("label") or "region"
        suffix = ""
        _draw_xyxy(vis, bbox, FLORENCE_COLOR, f"F2:{lab}{suffix}")
    h, _w = vis.shape[:2]
    cv2.putText(
        vis, "Florence-2 (experimental)", (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, FLORENCE_COLOR, 2, cv2.LINE_AA
    )
    return vis


def draw_comparison_overlay(image_bgr, florence_detections, yolo_detections=None):
    """YOLO native boxes (green/red, xywhn) + Florence pixel xyxy (cyan)."""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    for det in yolo_detections or []:
        bbox = det.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        cx, cy, wn, hn = bbox[:4]
        if max(cx, cy, wn, hn) <= 1.5:
            x1 = int((cx - wn / 2) * w)
            y1 = int((cy - hn / 2) * h)
            x2 = int((cx + wn / 2) * w)
            y2 = int((cy + hn / 2) * h)
        else:
            x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        color = YOLO_MISSING if det.get("class") == "Missing" else YOLO_PRESENT
        cp = det.get("checkpoint_id")
        label = f"YOLO#{cp}" if cp is not None else "YOLO"
        _draw_xyxy(vis, [x1, y1, x2, y2], color, label, thickness=2)
    vis = draw_florence_detections(vis, florence_detections, show_boxes=True)
    cv2.putText(
        vis,
        "YOLO=green/red  Florence-2=cyan",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis
