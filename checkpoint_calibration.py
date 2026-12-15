"""Calibrate checkpoint ROIs and per-view detection settings from YOLO training labels."""

import glob
import json
import os

import numpy as np

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(WORKSPACE, "datasets")
CALIBRATION_FILE = os.path.join(WORKSPACE, "config", "checkpoint_calibration.json")
FACTORY_ROIS_FILE = os.path.join(WORKSPACE, "config", "factory_rois.json")

COMMON_COUNTS = {"LHS": 11, "TOP": 3, "RHS": 8}
DEFAULT_BOLT_WH = [0.036, 0.054]

VIEW_DETECTION_CONFIG = {
    "LHS": {
        "match_threshold": 0.18,
        "match_loose": 0.28,
        "dedup_dist": 0.015,
        "conf_default": 0.012,
        "iou_nms": 0.30,
        "display_matched_only": True,
    },
    "TOP": {
        "match_threshold": 0.16,
        "match_loose": 0.26,
        "dedup_dist": 0.012,
        "conf_default": 0.008,
        "iou_nms": 0.26,
        "display_matched_only": True,
        "imgsz_default": 1536,
    },
    "RHS": {
        "match_threshold": 0.13,
        "match_loose": 0.24,
        "dedup_dist": 0.015,
        "conf_default": 0.018,
        "iou_nms": 0.30,
        "display_matched_only": True,
    },
}


def _load_label_centroids(view):
    label_dir = os.path.join(DATASETS_DIR, view.lower(), "train", "labels")
    centroids = []
    if not os.path.isdir(label_dir):
        return centroids
    for lf in glob.glob(os.path.join(label_dir, "*.txt")):
        with open(lf) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    centroids.append([float(parts[1]), float(parts[2])])
    return centroids


def _parse_factory_entry(entry):
    """Return (cx, cy, w, h) from factory config entry."""
    if isinstance(entry, dict):
        return (
            float(entry["cx"]),
            float(entry["cy"]),
            float(entry.get("w", DEFAULT_BOLT_WH[0])),
            float(entry.get("h", DEFAULT_BOLT_WH[1])),
        )
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return (
            float(entry[0]),
            float(entry[1]),
            DEFAULT_BOLT_WH[0],
            DEFAULT_BOLT_WH[1],
        )
    return None


def build_rois_from_training(view, checkpoints):
    """Median label position per checkpoint; used only when no factory config."""
    common = [cp for cp in checkpoints if cp["status"] == "Common"]
    defaults = {cp["id"]: list(cp["roi"]) for cp in common}
    accum = {cp["id"]: [] for cp in common}
    wh_accum = {cp["id"]: [] for cp in common}
    label_dir = os.path.join(DATASETS_DIR, view.lower(), "train", "labels")

    for lf in glob.glob(os.path.join(label_dir, "*.txt")):
        pts = []
        with open(lf) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    pts.append([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
        if not pts:
            continue

        pairs = []
        for pi, pt in enumerate(pts):
            for cp in common:
                rx, ry = defaults[cp["id"]]
                dist = ((pt[0] - rx) ** 2 + (pt[1] - ry) ** 2) ** 0.5
                pairs.append((dist, pi, cp["id"]))
        pairs.sort()

        used_pts, used_ids = set(), set()
        for dist, pi, cid in pairs:
            if pi in used_pts or cid in used_ids or dist > 0.30:
                continue
            used_pts.add(pi)
            used_ids.add(cid)
            accum[cid].append(pts[pi][:2])
            wh_accum[cid].append(pts[pi][2:])

    out = {}
    for cp in common:
        cid = cp["id"]
        if accum[cid]:
            med = np.median(accum[cid], axis=0)
            wh = np.median(wh_accum[cid], axis=0)
            out[cid] = {
                "roi": [round(float(med[0]), 4), round(float(med[1]), 4)],
                "bolt_wh": [round(float(wh[0]), 4), round(float(wh[1]), 4)],
            }
        else:
            out[cid] = {
                "roi": [round(defaults[cid][0], 4), round(defaults[cid][1], 4)],
                "bolt_wh": list(DEFAULT_BOLT_WH),
            }
    return out


def calibrate_all_views():
    calibration = {"views": {}, "generated_from": "training_labels"}
    for view in COMMON_COUNTS:
        centroids = _load_label_centroids(view)
        calibration["views"][view] = {
            "label_count": len(centroids),
            "detection": VIEW_DETECTION_CONFIG.get(view, {}),
        }
    os.makedirs(os.path.dirname(CALIBRATION_FILE), exist_ok=True)
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(calibration, f, indent=2)
    return calibration


def load_calibration():
    if os.path.exists(CALIBRATION_FILE):
        with open(CALIBRATION_FILE) as f:
            return json.load(f)
    return calibrate_all_views()


def load_factory_rois():
    if os.path.exists(FACTORY_ROIS_FILE):
        with open(FACTORY_ROIS_FILE) as f:
            data = json.load(f)
        return data.get("views", {})
    return {}


def apply_calibration_to_checkpoints(chassis_checkpoints):
    """Factory bolt map (cx,cy,w,h) > training medians > RFQ default."""
    factory = load_factory_rois()
    updated = {}
    for view, checkpoints in chassis_checkpoints.items():
        trained = build_rois_from_training(view, checkpoints)
        view_factory = factory.get(view, {})
        new_list = []
        for cp in checkpoints:
            cp_copy = dict(cp)
            if cp["status"] == "Common":
                fid = str(cp["id"])
                if fid in view_factory:
                    parsed = _parse_factory_entry(view_factory[fid])
                    if parsed:
                        cx, cy, bw, bh = parsed
                        cp_copy["roi"] = [round(cx, 4), round(cy, 4)]
                        cp_copy["bolt_wh"] = [round(bw, 4), round(bh, 4)]
                elif cp["id"] in trained:
                    cp_copy["roi"] = trained[cp["id"]]["roi"]
                    cp_copy["bolt_wh"] = trained[cp["id"]]["bolt_wh"]
                else:
                    cp_copy["bolt_wh"] = list(DEFAULT_BOLT_WH)
            new_list.append(cp_copy)
        updated[view] = new_list
    return updated


def get_view_detection_config(camera_view):
    cal = load_calibration()
    cfg = cal.get("views", {}).get(camera_view, {}).get("detection", {})
    return {**VIEW_DETECTION_CONFIG.get(camera_view, {}), **cfg}
