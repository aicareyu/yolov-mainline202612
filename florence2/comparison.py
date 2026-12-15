"""Measurable comparison between production YOLO+ROI and experimental Florence-2."""


def _has_boxes(items, key="bbox"):
    return any(isinstance(x, dict) and x.get(key) for x in (items or []))


def build_comparison(yolo_payload, florence_payload):
    """Collect side-by-side facts. Does not rank models."""
    yolo = yolo_payload or {}
    f2 = florence_payload or {}
    yolo_dets = yolo.get("detections") or []
    f2_dets = f2.get("detections") or []
    yolo_cps = yolo.get("checkpoint_results") or []
    caption = (f2.get("understanding") or {}).get("caption") or f2.get("caption") or ""

    rows = [
        {
            "metric": "Region detection",
            "existing_model": "Yes" if yolo_dets else "No detections",
            "florence2": "Yes" if f2_dets else "No detections",
        },
        {
            "metric": "Component understanding",
            "existing_model": "Yes (RFQ checkpoints)" if yolo_cps else "N/A",
            "florence2": "Yes" if (caption or f2_dets) else "No",
        },
        {
            "metric": "Bounding box",
            "existing_model": "Yes" if _has_boxes(yolo_dets) else "No",
            "florence2": "Yes" if _has_boxes(f2_dets) else "No",
        },
        {
            "metric": "Inference time (ms)",
            "existing_model": yolo.get("inference_time_ms"),
            "florence2": f2.get("inference_time_ms"),
        },
        {
            "metric": "Detection / region count",
            "existing_model": len(yolo_dets),
            "florence2": len(f2_dets),
        },
        {
            "metric": "Verdict / caption",
            "existing_model": yolo.get("verdict"),
            "florence2": (caption[:180] + "…") if len(caption) > 180 else caption,
        },
    ]
    return {
        "note": "Experimental comparison only — Florence-2 is not a production replacement.",
        "existing_model": {
            "name": "YOLO + ROI",
            "device": yolo.get("device"),
            "inference_time_ms": yolo.get("inference_time_ms"),
            "verdict": yolo.get("verdict"),
            "rfq_matched": (yolo.get("counts") or {}).get("RFQ Matched"),
        },
        "florence2": {
            "name": "Florence-2",
            "device": f2.get("device"),
            "inference_time_ms": f2.get("inference_time_ms"),
            "detection_count": len(f2_dets),
        },
        "rows": rows,
    }


def format_comparison_table(comparison):
    lines = [
        f"{'Metric':<28}{'Existing Model':<28}{'Florence-2'}",
        "-" * 90,
    ]
    for row in comparison.get("rows") or []:
        a = str(row.get("existing_model", ""))[:26]
        b = str(row.get("florence2", ""))[:40]
        lines.append(f"{row.get('metric', ''):<28}{a:<28}{b}")
    return "\n".join(lines)
