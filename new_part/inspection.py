"""Inspect extra checkpoints (30+) with DINO similarity. YOLO 1–29 is unchanged."""

import os
from datetime import datetime

import cv2
import numpy as np

from dino.feature_extractor import get_extractor
from dino.preprocessing import crop_xyxy
from new_part.embedding_manager import list_parts, load_embeddings, part_dir
from new_part.similarity import aggregate, cosine

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIST = os.path.join(WORKSPACE, "logs", "dino_inspections.jsonl")


def _mean_box(references, img_w, img_h):
    boxes = []
    for ref in references or []:
        b = ref.get("bbox") or []
        wh = ref.get("image_wh") or [img_w, img_h]
        if len(b) < 4:
            continue
        sx = img_w / max(float(wh[0]), 1.0)
        sy = img_h / max(float(wh[1]), 1.0)
        boxes.append([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy])
    if not boxes:
        return None
    arr = np.mean(np.asarray(boxes, dtype=np.float32), axis=0)
    return arr.tolist()


def _aspect_ok(query_box, ref_box, tol=0.55):
    def ar(b):
        w = max(float(b[2] - b[0]), 1.0)
        h = max(float(b[3] - b[1]), 1.0)
        return w / h

    if not query_box or not ref_box:
        return True
    a, b = ar(query_box), ar(ref_box)
    ratio = min(a, b) / max(a, b)
    return ratio >= (1.0 - tol)


def inspect_registered_parts(frame_bgr, camera_view, model_name=None, vin=None):
    """Return extra checkpoint rows for active registered parts on this view."""
    if frame_bgr is None:
        return []
    h, w = frame_bgr.shape[:2]
    parts = list_parts(active_only=True, camera_view=camera_view, model=model_name)
    if not parts:
        return []
    extractor = get_extractor()
    results = []
    for meta in parts:
        refs = meta.get("references") or []
        box = _mean_box(refs, w, h)
        if not box:
            continue
        crop = crop_xyxy(frame_bgr, box)
        if crop is None:
            results.append(_row(meta, "Not Detected", 0.0, box, vin, reason="ROI crop failed"))
            continue
        try:
            query = extractor.embed_crop(crop)
        except Exception as e:
            results.append(_row(meta, "Not Detected", 0.0, box, vin, reason=str(e)))
            continue
        vecs = load_embeddings(meta["part_id"])
        if vecs is None or vecs.size == 0:
            results.append(_row(meta, "Not Detected", 0.0, box, vin, reason="No embeddings"))
            continue
        scores = [cosine(query, v) for v in vecs]
        score = aggregate(scores, meta.get("aggregation") or "max")
        thr = float(meta.get("threshold") or 0.8)
        best_i = int(np.argmax(scores)) if scores else 0
        if refs and not _aspect_ok(box, refs[min(best_i, len(refs) - 1)].get("bbox")):
            results.append(
                _row(
                    meta,
                    "Missing",
                    score,
                    box,
                    vin,
                    reason="Size/aspect ratio outside expected range",
                    best_ref=best_i,
                    scores=scores,
                    crop=crop,
                )
            )
            continue
        if score >= thr:
            status = "Present"
            reason = f"DINO match {score:.2f} ≥ {thr:.2f}"
        else:
            status = "Missing"
            reason = f"Similarity {score:.2f} below threshold {thr:.2f} (UNKNOWN / NOT MATCHED)"
        results.append(_row(meta, status, score, box, vin, reason=reason, best_ref=best_i, scores=scores, crop=crop))
    _log_history(results, camera_view, vin)
    return results


def _row(meta, status, score, box, vin, reason="", best_ref=0, scores=None, crop=None):
    pdir = part_dir(meta["part_id"])
    refs = meta.get("references") or []
    best = refs[best_ref] if refs and 0 <= best_ref < len(refs) else None
    return {
        "id": int(meta.get("checkpoint") or 0),
        "acpd": int(meta.get("checkpoint") or 0),
        "name": meta.get("part_label") or meta.get("part_name") or meta["part_id"],
        "part_id": meta["part_id"],
        "status": "Common",
        "source": "dino",
        "current_status": status,
        "confidence": float(score),
        "similarity": float(score),
        "threshold": float(meta.get("threshold") or 0.8),
        "bbox_xyxy": [float(v) for v in (box or [])],
        "reason": reason,
        "vin": vin,
        "model_name": meta.get("model_name"),
        "best_reference": best.get("crop") if best else None,
        "best_reference_path": os.path.join(pdir, best["crop"]) if best else None,
        "scores": [float(s) for s in (scores or [])],
    }


def _log_history(results, camera_view, vin):
    if not results:
        return
    os.makedirs(os.path.dirname(HIST), exist_ok=True)
    import json

    rec = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "vin": vin,
        "camera_view": camera_view,
        "parts": [
            {
                "part_id": r.get("part_id"),
                "checkpoint": r.get("id"),
                "similarity": r.get("similarity"),
                "threshold": r.get("threshold"),
                "status": "PASS" if r.get("current_status") == "Present" else "FAIL",
                "detection": r.get("current_status"),
            }
            for r in results
        ],
    }
    with open(HIST, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def debug_match(frame_bgr, part_id):
    from new_part.embedding_manager import load_metadata

    meta = load_metadata(part_id)
    if not meta:
        return {"success": False, "error": "Part not found."}
    rows = inspect_registered_parts(frame_bgr, meta.get("camera_view"), meta.get("model_name"))
    hit = next((r for r in rows if r.get("part_id") == part_id), None)
    if not hit:
        return {"success": False, "error": "No DINO result for this part on this image."}
    crop_b64 = None
    query_b64 = None
    ref_b64 = None
    import base64

    if frame_bgr is not None:
        ok, buf = cv2.imencode(".jpg", frame_bgr)
        if ok:
            query_b64 = base64.b64encode(buf).decode("utf-8")
        box = hit.get("bbox_xyxy")
        crop = crop_xyxy(frame_bgr, box) if box else None
        if crop is not None:
            ok, buf = cv2.imencode(".jpg", crop)
            if ok:
                crop_b64 = base64.b64encode(buf).decode("utf-8")
    ref_path = hit.get("best_reference_path")
    if ref_path and os.path.isfile(ref_path):
        img = cv2.imread(ref_path)
        if img is not None:
            ok, buf = cv2.imencode(".jpg", img)
            if ok:
                ref_b64 = base64.b64encode(buf).decode("utf-8")
    decision = "MATCH" if hit["current_status"] == "Present" else "NOT MATCH"
    return {
        "success": True,
        "part_id": part_id,
        "part_name": hit.get("name"),
        "similarity": hit.get("similarity"),
        "threshold": hit.get("threshold"),
        "decision": decision,
        "status": hit.get("current_status"),
        "reason": hit.get("reason"),
        "query_image": query_b64,
        "crop_image": crop_b64,
        "best_reference": ref_b64,
        "scores": hit.get("scores"),
    }


def merge_into_yolo_results(checkpoint_results, dino_rows, counts, annotated_bgr):
    """Append DINO checkpoints. Does not rewrite YOLO ids 1–29."""
    if not dino_rows:
        return checkpoint_results, counts, annotated_bgr, None, None
    merged = list(checkpoint_results) + dino_rows
    extra_missing = sum(1 for r in dino_rows if r.get("current_status") == "Missing")
    extra_present = sum(1 for r in dino_rows if r.get("current_status") == "Present")
    counts = dict(counts or {})
    counts["Missing"] = int(counts.get("Missing") or 0) + extra_missing
    counts["RFQ Matched"] = int(counts.get("RFQ Matched") or 0) + extra_present
    counts["DINO Parts"] = len(dino_rows)
    if annotated_bgr is not None:
        _h, w = annotated_bgr.shape[:2]
        for row in dino_rows:
            box = row.get("bbox_xyxy") or []
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            color = (0, 200, 0) if row.get("current_status") == "Present" else (0, 0, 220)
            cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, max(2, w // 500))
            label = f"DINO #{row.get('id')} {row.get('similarity', 0):.2f}"
            cv2.putText(
                annotated_bgr, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
            )
    present = [
        {"id": r["id"], "acpd": r["acpd"], "name": r["name"]} for r in dino_rows if r.get("current_status") == "Present"
    ]
    missing = [
        {"id": r["id"], "acpd": r["acpd"], "name": r["name"]} for r in dino_rows if r.get("current_status") == "Missing"
    ]
    return merged, counts, annotated_bgr, present, missing
