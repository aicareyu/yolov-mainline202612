"""Save user mistake reports and export them for YOLO retraining."""

import csv
import json
import os
import shutil
from datetime import datetime

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
FEEDBACK_DIR = os.path.join(WORKSPACE, "feedback")
FEEDBACK_IMAGES = os.path.join(FEEDBACK_DIR, "images")
FEEDBACK_LABELS = os.path.join(FEEDBACK_DIR, "labels")
FEEDBACK_REPORTS = os.path.join(FEEDBACK_DIR, "reports")
FEEDBACK_QUEUE = os.path.join(FEEDBACK_DIR, "retrain_queue.csv")


def ensure_dirs():
    for d in (FEEDBACK_DIR, FEEDBACK_IMAGES, FEEDBACK_LABELS, FEEDBACK_REPORTS):
        os.makedirs(d, exist_ok=True)
    if not os.path.exists(FEEDBACK_QUEUE):
        with open(FEEDBACK_QUEUE, "w", newline="") as f:
            csv.writer(f).writerow(
                [
                    "timestamp",
                    "view",
                    "image_file",
                    "label_file",
                    "report_file",
                    "present_count",
                    "missing_count",
                    "notes",
                    "exported",
                ]
            )


def save_mistake_report(image_path, camera_view, checkpoint_corrections, model_output, notes=""):
    """Save a mistake report with user-corrected checkpoint statuses. checkpoint_corrections: list of {id, name,
    model_status, correct_status, bbox?}.
    """
    ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{ts}_{camera_view.lower()}"
    ext = os.path.splitext(image_path)[1] or ".jpg"

    dest_image = os.path.join(FEEDBACK_IMAGES, f"{base}{ext}")
    shutil.copy2(image_path, dest_image)

    # YOLO label: class 0 = present, one line per corrected Present part with bbox
    label_lines = []
    present_count = 0
    missing_count = 0
    for cp in checkpoint_corrections:
        if cp.get("correct_status") == "Present":
            present_count += 1
            bbox = cp.get("bbox")
            if not bbox and cp.get("roi"):
                rx, ry = cp["roi"]
                bbox = [rx, ry, 0.04, 0.05]
            if bbox and len(bbox) >= 4:
                cx, cy, w, h = bbox[:4]
                label_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        elif cp.get("correct_status") == "Missing":
            missing_count += 1

    label_file = os.path.join(FEEDBACK_LABELS, f"{base}.txt")
    with open(label_file, "w") as f:
        f.write("\n".join(label_lines) + ("\n" if label_lines else ""))

    report = {
        "timestamp": ts,
        "camera_view": camera_view,
        "image_file": dest_image,
        "label_file": label_file,
        "notes": notes,
        "model_output": model_output,
        "corrections": checkpoint_corrections,
        "present_count": present_count,
        "missing_count": missing_count,
    }
    report_file = os.path.join(FEEDBACK_REPORTS, f"{base}.json")
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)

    with open(FEEDBACK_QUEUE, "a", newline="") as f:
        csv.writer(f).writerow(
            [ts, camera_view, dest_image, label_file, report_file, present_count, missing_count, notes, "no"]
        )

    return {
        "success": True,
        "report_file": report_file,
        "image_file": dest_image,
        "label_file": label_file,
        "present_count": present_count,
        "missing_count": missing_count,
    }


def get_feedback_stats():
    ensure_dirs()
    reports = len([f for f in os.listdir(FEEDBACK_REPORTS) if f.endswith(".json")])
    pending = 0
    if os.path.exists(FEEDBACK_QUEUE):
        with open(FEEDBACK_QUEUE) as f:
            rows = list(csv.DictReader(f))
            pending = sum(1 for r in rows if r.get("exported", "no") == "no")
    return {"total_reports": reports, "pending_retrain": pending}


def export_feedback_to_dataset(view):
    """Copy pending feedback images+labels into datasets/{view}/train/ for retraining."""
    ensure_dirs()
    view = view.lower()
    train_img = os.path.join(WORKSPACE, "datasets", view, "train", "images")
    train_lbl = os.path.join(WORKSPACE, "datasets", view, "train", "labels")
    os.makedirs(train_img, exist_ok=True)
    os.makedirs(train_lbl, exist_ok=True)

    if not os.path.exists(FEEDBACK_QUEUE):
        return {"success": False, "error": "No feedback queue"}

    exported = 0
    rows = []
    with open(FEEDBACK_QUEUE) as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            if row.get("view", "").lower() != view or row.get("exported") == "yes":
                rows.append(row)
                continue
            img_src = row.get("image_file", "")
            lbl_src = row.get("label_file", "")
            if os.path.exists(img_src):
                base = os.path.basename(img_src)
                shutil.copy2(img_src, os.path.join(train_img, base))
                if os.path.exists(lbl_src):
                    shutil.copy2(lbl_src, os.path.join(train_lbl, base.rsplit(".", 1)[0] + ".txt"))
                row["exported"] = "yes"
                exported += 1
            rows.append(row)

    with open(FEEDBACK_QUEUE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {"success": True, "exported": exported, "view": view.upper()}
