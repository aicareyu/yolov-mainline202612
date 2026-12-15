"""Parse Florence-2 task outputs into structured detections the app can consume."""

from florence2.exceptions import FlorenceInferenceError


def _as_xyxy_pixel(box, width, height):
    if not box or len(box) < 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
    except (TypeError, ValueError):
        return None
    # Florence-2 typically returns pixel coords of the processed image.
    # Guard against normalized 0-1 boxes if they appear.
    if max(x1, y1, x2, y2) <= 1.5:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    x1 = max(0.0, min(x1, width))
    x2 = max(0.0, min(x2, width))
    y1 = max(0.0, min(y1, height))
    y2 = max(0.0, min(y2, height))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def xyxy_to_xywhn(bbox, width, height):
    x1, y1, x2, y2 = bbox
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    cx = (x1 + x2) / 2.0 / max(width, 1)
    cy = (y1 + y2) / 2.0 / max(height, 1)
    return [round(cx, 6), round(cy, 6), round(w / max(width, 1), 6), round(h / max(height, 1), 6)]


def _pairs_from_od_dict(payload, width, height, task="od"):
    detections = []
    if not isinstance(payload, dict):
        return detections
    bboxes = payload.get("bboxes") or payload.get("boxes") or []
    labels = payload.get("labels") or payload.get("phrases") or []
    scores = payload.get("scores") or payload.get("confidences") or []
    for i, box in enumerate(bboxes):
        xyxy = _as_xyxy_pixel(box, width, height)
        if not xyxy:
            continue
        label = labels[i] if i < len(labels) else "region"
        conf = None
        if i < len(scores):
            try:
                conf = float(scores[i])
            except (TypeError, ValueError):
                conf = None
        detections.append(
            {
                "label": str(label),
                "bbox": xyxy,
                "bbox_xywhn": xyxy_to_xywhn(xyxy, width, height),
                "confidence": conf,
                "source_task": task,
            }
        )
    return detections


def parse_florence_output(parsed, image_width, image_height):
    """Normalize processor.post_process_generation dict into structured fields.

    Returns dict with caption, detections, raw_keys.
    """
    if parsed is None:
        raise FlorenceInferenceError("Unexpected Florence-2 output: empty")
    if isinstance(parsed, str):
        return {"caption": parsed.strip(), "detections": [], "raw_keys": []}
    if not isinstance(parsed, dict):
        raise FlorenceInferenceError(f"Unexpected Florence-2 output type: {type(parsed)}")

    detections = []
    caption = ""
    raw_keys = list(parsed.keys())

    for key, value in parsed.items():
        k = str(key)
        if k in ("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"):
            if isinstance(value, str):
                caption = value.strip()
            elif isinstance(value, dict) and "caption" in value:
                caption = str(value["caption"])
        elif k in (
            "<OD>",
            "<DENSE_REGION_CAPTION>",
            "<REGION_PROPOSAL>",
            "<OPEN_VOCABULARY_DETECTION>",
            "<CAPTION_TO_PHRASE_GROUNDING>",
        ):
            task = k.strip("<>").lower()
            if isinstance(value, dict):
                detections.extend(_pairs_from_od_dict(value, image_width, image_height, task))
            elif isinstance(value, str) and not caption:
                caption = value.strip()
        elif isinstance(value, dict) and ("bboxes" in value or "boxes" in value):
            detections.extend(_pairs_from_od_dict(value, image_width, image_height, k))
        elif isinstance(value, str) and not caption:
            caption = value.strip()

    return {
        "caption": caption,
        "detections": detections,
        "raw_keys": raw_keys,
    }


def detections_to_components(detections, caption=""):
    """Structured component list from labels + caption tokens (not free-form only)."""
    labels = []
    seen = set()
    for det in detections:
        lab = (det.get("label") or "").strip()
        if lab and lab.lower() not in seen:
            seen.add(lab.lower())
            labels.append(lab)
    return {
        "visible_components": labels,
        "region_count": len(detections),
        "caption": caption,
    }
