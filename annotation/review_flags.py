"""Read-only review flags for the annotation screen.

The flags follow the Stage 13 RHS pilot audit rules. They do not change
annotation status, images, labels, or the source dataset.
"""

import sqlite3
from pathlib import Path

from annotation.store import AnnotationError

SMALL_SIDE_PX = 8.0
SMALL_AREA = 0.001
PARTIAL_OVERLAP_IOU = 0.0


def preview_review_flags(folder, project_id, dataset_id):
    """Return draft, size, and overlap flags for one project dataset."""
    path = Path(folder) / "tools" / "tool_001" / "annotations.db"
    if not path.is_file():
        raise AnnotationError("Annotation database was not found.", 404)
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        dataset = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ? AND project_id = ?",
            (dataset_id, project_id),
        ).fetchone()
        if not dataset:
            raise AnnotationError("Dataset was not found.", 404)
        images = connection.execute(
            "SELECT * FROM images WHERE dataset_id = ? ORDER BY created_at, image_id",
            (dataset_id,),
        ).fetchall()
        annotations = connection.execute(
            """
            SELECT annotations.*, images.width AS image_width, images.height AS image_height,
                   images.filename, images.split
            FROM annotations
            JOIN images ON images.image_id = annotations.image_id
            WHERE images.dataset_id = ?
            ORDER BY images.created_at, annotations.created_at, annotations.annotation_id
            """,
            (dataset_id,),
        ).fetchall()
    finally:
        connection.close()

    flags = {}
    for row in annotations:
        flags[row["annotation_id"]] = {
            "annotation_id": row["annotation_id"],
            "image_id": row["image_id"],
            "filename": row["filename"],
            "status": row["status"],
            "class_name": row["class_name"],
            "small": _is_small(row),
            "overlap": False,
            "overlap_with": [],
            "pixel_width": round(float(row["bbox_width"]) * int(row["image_width"]), 4),
            "pixel_height": round(float(row["bbox_height"]) * int(row["image_height"]), 4),
        }
    pairs = _overlap_pairs(annotations)
    for left_id, right_id, score in pairs:
        flags[left_id]["overlap"] = True
        flags[right_id]["overlap"] = True
        flags[left_id]["overlap_with"].append({"annotation_id": right_id, "iou": score})
        flags[right_id]["overlap_with"].append({"annotation_id": left_id, "iou": score})

    counts = {
        "images": len(images),
        "annotations": len(annotations),
        "draft": sum(1 for row in annotations if row["status"] == "draft"),
        "accepted": sum(1 for row in annotations if row["status"] == "accepted"),
        "rejected": sum(1 for row in annotations if row["status"] == "rejected"),
        "small": sum(1 for item in flags.values() if item["small"]),
        "overlap": sum(1 for item in flags.values() if item["overlap"]),
        "overlap_pairs": len(pairs),
    }
    return {
        "dataset_id": dataset["dataset_id"],
        "project_id": dataset["project_id"],
        "dataset_name": dataset["name"],
        "thresholds": {
            "small_side_px": SMALL_SIDE_PX,
            "small_area": SMALL_AREA,
            "partial_overlap_iou": PARTIAL_OVERLAP_IOU,
            "notes": (
                "A box is flagged small when either pixel side is under 8 px, "
                "or its normalized area is under 0.001. "
                "A partial overlap is any pair on the same image with IoU greater than 0. "
                "These flags do not accept, reject, or edit annotations."
            ),
        },
        "counts": counts,
        "annotations": [flags[row["annotation_id"]] for row in annotations],
        "images": [
            {
                "image_id": image["image_id"],
                "filename": image["filename"],
                "width": image["width"],
                "height": image["height"],
                "split": image["split"],
            }
            for image in images
        ],
    }


def _is_small(row):
    width = float(row["bbox_width"])
    height = float(row["bbox_height"])
    pixel_width = width * int(row["image_width"])
    pixel_height = height * int(row["image_height"])
    return pixel_width < SMALL_SIDE_PX or pixel_height < SMALL_SIDE_PX or (width * height) < SMALL_AREA


def _overlap_pairs(rows):
    by_image = {}
    for row in rows:
        by_image.setdefault(row["image_id"], []).append(row)
    pairs = []
    for group in by_image.values():
        ordered = sorted(group, key=lambda item: item["annotation_id"])
        for index, left in enumerate(ordered):
            for right in ordered[index + 1:]:
                score = _iou(left, right)
                if score > PARTIAL_OVERLAP_IOU:
                    pairs.append((left["annotation_id"], right["annotation_id"], round(score, 4)))
    return pairs


def _iou(left, right):
    left_box = _edges(left)
    right_box = _edges(right)
    ix1 = max(left_box[0], right_box[0])
    iy1 = max(left_box[1], right_box[1])
    ix2 = min(left_box[2], right_box[2])
    iy2 = min(left_box[3], right_box[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, left_box[2] - left_box[0]) * max(0.0, left_box[3] - left_box[1])
    right_area = max(0.0, right_box[2] - right_box[0]) * max(0.0, right_box[3] - right_box[1])
    union = left_area + right_area - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def _edges(row):
    cx = float(row["bbox_cx"])
    cy = float(row["bbox_cy"])
    width = float(row["bbox_width"])
    height = float(row["bbox_height"])
    return cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0
