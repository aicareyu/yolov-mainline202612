"""Read-only quality review for one project dataset.

The review reads annotation rows and revision history. It does not update
annotations, revisions, labels, images, or COCO exports.
"""

import html
import json
import sqlite3
import uuid

from PIL import Image

from annotation.store import AnnotationError, contained_path, database_path
from project_mgmt.service import now

SPLITS = ("train", "valid", "test", "capture")
STATUSES = ("accepted", "draft", "rejected")
KNOWN_SOURCES = ("manual", "sam2")
SMALL_SIDE = 0.01
LARGE_AREA = 0.90
DUPLICATE_TOLERANCE = 1e-4
OVERLAP_IOU = 0.85
BOUNDS_TOLERANCE = 1e-6
REPORT_FILES = ("quality_report.json", "quality_report.html")

THRESHOLDS = {
    "small_side": SMALL_SIDE,
    "large_area": LARGE_AREA,
    "duplicate_tolerance": DUPLICATE_TOLERANCE,
    "overlap_iou": OVERLAP_IOU,
    "bounds_tolerance": BOUNDS_TOLERANCE,
    "notes": (
        "A box is extremely small when its normalized width or height is below "
        f"{SMALL_SIDE:.2f} (1 percent of that image side). "
        "A box is extremely large when its normalized area is at least "
        f"{LARGE_AREA:.2f}. "
        "Duplicate geometry means two boxes on the same image match within "
        f"{DUPLICATE_TOLERANCE:.0e} on every center-format value. "
        f"Unusually high overlap means an intersection-over-union of at least {OVERLAP_IOU:.2f}. "
        "Size, duplicate, and overlap findings are review warnings. They do not change annotation status."
    ),
}


def preview_quality(folder, project_id, dataset_id):
    report = _review(folder, project_id, dataset_id)
    report["written"] = False
    report["review_id"] = None
    report["relative_dir"] = "tools/tool_001/reports/quality_review/<review_id>"
    report["files"] = list(REPORT_FILES)
    return report


def write_quality_report(folder, project_id, dataset_id):
    report = _review(folder, project_id, dataset_id)
    review_id = uuid.uuid4().hex
    relative_dir = f"tools/tool_001/reports/quality_review/{review_id}"
    destination = contained_path(folder, relative_dir)
    if destination.exists():
        raise AnnotationError("Quality report folder already exists.", 409)
    report["written"] = True
    report["review_id"] = review_id
    report["relative_dir"] = relative_dir
    report["files"] = list(REPORT_FILES)
    destination.mkdir(parents=True)
    _write_json(destination / "quality_report.json", report)
    (destination / "quality_report.html").write_text(_html_report(report), encoding="utf-8")
    return report


def _review(folder, project_id, dataset_id):
    dataset, classes, images, annotations, deleted_ids = _load(folder, project_id, dataset_id)
    class_ids = {int(row["class_id"]): row["class_name"] for row in classes}
    image_by_id = {row["image_id"]: row for row in images}
    counts = _empty_status_counts()
    counts["images"] = len(images)
    counts["annotation_rows"] = len(annotations)
    counts["deleted"] = len(deleted_ids)
    split_counts = {split: _empty_split_counts() for split in SPLITS}
    for image in images:
        bucket = split_counts.setdefault(image["split"], _empty_split_counts())
        bucket["images"] += 1
    annotated_images = set()
    accepted_images = set()
    class_counts = {
        class_id: _empty_class(class_id, name)
        for class_id, name in class_ids.items()
    }
    source_counts = {source: _empty_source() for source in KNOWN_SOURCES}
    sam2 = _empty_sam2()
    issues = []
    warnings = []
    annotation_rows = []
    geometry = []

    for row in annotations:
        status = row["status"]
        source = row["source"]
        split = row["split"]
        if status in STATUSES:
            counts[status] += 1
        split_bucket = split_counts.setdefault(split, _empty_split_counts())
        if status in STATUSES:
            split_bucket[status] += 1
        annotated_images.add(row["image_id"])
        if status == "accepted":
            accepted_images.add(row["image_id"])
        class_id = int(row["class_id"])
        if class_id not in class_counts:
            class_counts[class_id] = _empty_class(class_id, row["class_name"])
            class_counts[class_id]["missing_from_dataset"] = True
        class_bucket = class_counts[class_id]
        if status in STATUSES:
            class_bucket[status] += 1
            class_bucket["splits"].setdefault(split, _empty_status_counts())
            class_bucket["splits"][split][status] += 1
        source_bucket = source_counts.setdefault(source, _empty_source())
        source_bucket["total"] += 1
        if status in STATUSES:
            source_bucket["status"][status] += 1
            source_bucket["splits"].setdefault(split, _empty_status_counts())
            source_bucket["splits"][split][status] += 1
        polygon_valid = _polygon_valid(row["polygon_json"])
        mask_valid = _mask_valid(folder, row["mask_relative_path"], int(row["image_width"]), int(row["image_height"]))
        if source == "sam2":
            if status in STATUSES:
                sam2[status] += 1
            if polygon_valid:
                sam2["valid_polygons"] += 1
            if mask_valid:
                sam2["valid_masks"] += 1
            if not polygon_valid and not mask_valid:
                sam2["without_usable_segmentation"] += 1
                sam2["needs_review"].append({
                    "annotation_id": row["annotation_id"],
                    "filename": row["filename"],
                    "status": status,
                    "reason": "SAM2 annotation has no valid stored polygon or mask.",
                })
                warnings.append({
                    "code": "sam2_without_segmentation",
                    "annotation_id": row["annotation_id"],
                    "filename": row["filename"],
                    "status": status,
                    "message": f"{row['filename']}: SAM2 annotation {row['annotation_id']} has no usable segmentation and may need manual review.",
                })
        box = _box_issue(row, image_by_id)
        if box:
            issues.append(box)
        else:
            geometry.append(row)
        annotation_rows.append({
            "annotation_id": row["annotation_id"],
            "image_id": row["image_id"],
            "filename": row["filename"],
            "split": split,
            "class_id": class_id,
            "class_name": row["class_name"],
            "source": source,
            "status": status,
            "bbox_cx": row["bbox_cx"],
            "bbox_cy": row["bbox_cy"],
            "bbox_width": row["bbox_width"],
            "bbox_height": row["bbox_height"],
            "polygon_valid": polygon_valid,
            "mask_valid": mask_valid,
        })

    for image in images:
        if image["image_id"] not in annotated_images:
            split_counts.setdefault(image["split"], _empty_split_counts())["images_without_annotations"] += 1
        if image["image_id"] in accepted_images:
            split_counts.setdefault(image["split"], _empty_split_counts())["images_with_accepted"] += 1
        file_issue = _image_file_issue(folder, image)
        if file_issue:
            issues.append(file_issue)
    counts["images_without_annotations"] = counts["images"] - len(annotated_images)
    counts["images_with_accepted"] = len(accepted_images)
    warnings.extend(_size_warnings(geometry))
    warnings.extend(_duplicate_warnings(geometry))
    warnings.extend(_overlap_warnings(geometry))
    for item in class_counts.values():
        item["zero_accepted"] = item["accepted"] == 0
        for split in SPLITS:
            item["splits"].setdefault(split, _empty_status_counts())
    missing_classes = [
        {"class_id": item["class_id"], "class_name": item["class_name"], "accepted": item["accepted"], "draft": item["draft"], "rejected": item["rejected"]}
        for item in class_counts.values()
        if item.get("missing_from_dataset")
    ]
    zero_accepted = [
        {"class_id": item["class_id"], "class_name": item["class_name"]}
        for item in class_counts.values()
        if item["zero_accepted"] and not item.get("missing_from_dataset")
    ]
    readiness = _readiness(counts, split_counts, issues, warnings, missing_classes, zero_accepted, accepted_images)
    return {
        "dataset_id": dataset["dataset_id"],
        "dataset_name": dataset["name"],
        "view": dataset["view"],
        "project_id": project_id,
        "reviewed_at": now(),
        "thresholds": THRESHOLDS,
        "counts": counts,
        "splits": split_counts,
        "classes": sorted(class_counts.values(), key=lambda item: item["class_id"]),
        "missing_classes": missing_classes,
        "zero_accepted_classes": zero_accepted,
        "sources": source_counts,
        "sam2": sam2,
        "issues": issues,
        "warnings": warnings,
        "annotations": annotation_rows,
        "images": [
            {
                "image_id": image["image_id"],
                "filename": image["filename"],
                "split": image["split"],
                "width": image["width"],
                "height": image["height"],
            }
            for image in images
        ],
        "readiness": readiness,
        "deleted_note": "Deleted annotations are removed from the annotation table. The deleted count is the number of distinct annotation ids in revision history with action deleted.",
    }


def _load(folder, project_id, dataset_id):
    path = database_path(folder)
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
        classes = connection.execute(
            "SELECT class_id, class_name FROM classes WHERE dataset_id = ? ORDER BY class_id",
            (dataset_id,),
        ).fetchall()
        images = connection.execute(
            "SELECT * FROM images WHERE dataset_id = ? ORDER BY split, filename, image_id",
            (dataset_id,),
        ).fetchall()
        annotations = connection.execute(
            """
            SELECT annotations.*, images.split, images.filename, images.width AS image_width,
                   images.height AS image_height, images.relative_image_path
            FROM annotations
            JOIN images ON images.image_id = annotations.image_id
            WHERE images.dataset_id = ?
            ORDER BY images.filename, annotations.annotation_id
            """,
            (dataset_id,),
        ).fetchall()
        image_ids = [row["image_id"] for row in images]
        deleted_ids = []
        if image_ids:
            marks = ",".join("?" for _item in image_ids)
            deleted_ids = [
                row["annotation_id"]
                for row in connection.execute(
                    f"""
                    SELECT DISTINCT annotation_id
                    FROM annotation_revisions
                    WHERE action = 'deleted' AND image_id IN ({marks})
                    ORDER BY annotation_id
                    """,
                    image_ids,
                ).fetchall()
            ]
        return dataset, classes, images, annotations, deleted_ids
    finally:
        connection.close()


def _empty_status_counts():
    return {"accepted": 0, "draft": 0, "rejected": 0}


def _empty_split_counts():
    return {
        "images": 0,
        "accepted": 0,
        "draft": 0,
        "rejected": 0,
        "images_without_annotations": 0,
        "images_with_accepted": 0,
    }


def _empty_class(class_id, class_name):
    return {
        "class_id": class_id,
        "class_name": class_name,
        "accepted": 0,
        "draft": 0,
        "rejected": 0,
        "zero_accepted": True,
        "missing_from_dataset": False,
        "splits": {split: _empty_status_counts() for split in SPLITS},
    }


def _empty_source():
    return {
        "total": 0,
        "status": _empty_status_counts(),
        "splits": {split: _empty_status_counts() for split in SPLITS},
    }


def _empty_sam2():
    return {
        "accepted": 0,
        "draft": 0,
        "rejected": 0,
        "valid_polygons": 0,
        "valid_masks": 0,
        "without_usable_segmentation": 0,
        "needs_review": [],
    }


def _box_issue(row, image_by_id):
    filename = row["filename"]
    identity = {
        "annotation_id": row["annotation_id"],
        "image_id": row["image_id"],
        "filename": filename,
        "status": row["status"],
    }
    if row["image_id"] not in image_by_id:
        return {**identity, "code": "invalid_reference", "message": f"{filename}: annotation references a missing image."}
    try:
        cx = float(row["bbox_cx"])
        cy = float(row["bbox_cy"])
        width = float(row["bbox_width"])
        height = float(row["bbox_height"])
    except (TypeError, ValueError):
        return {**identity, "code": "outside_bounds", "message": f"{filename}: bounding box is not numeric."}
    values = (cx, cy, width, height)
    if any(value != value or value in (float("inf"), float("-inf")) for value in values):
        return {**identity, "code": "outside_bounds", "message": f"{filename}: bounding box is not numeric."}
    if width <= 0 or height <= 0:
        return {**identity, "code": "non_positive", "message": f"{filename}: bounding box width or height is not positive."}
    if not all(0.0 <= value <= 1.0 for value in values):
        return {**identity, "code": "outside_bounds", "message": f"{filename}: bounding box is outside normalized 0–1 bounds."}
    if cx - width / 2 < -BOUNDS_TOLERANCE or cx + width / 2 > 1 + BOUNDS_TOLERANCE:
        return {**identity, "code": "outside_image", "message": f"{filename}: bounding box extends outside the image."}
    if cy - height / 2 < -BOUNDS_TOLERANCE or cy + height / 2 > 1 + BOUNDS_TOLERANCE:
        return {**identity, "code": "outside_image", "message": f"{filename}: bounding box extends outside the image."}
    try:
        image_width = int(row["image_width"])
        image_height = int(row["image_height"])
    except (TypeError, ValueError):
        image_width = 0
        image_height = 0
    if image_width < 1 or image_height < 1:
        return {**identity, "code": "invalid_dimensions", "message": f"{filename}: image dimensions are not valid."}
    return None


def _image_file_issue(folder, image):
    identity = {"annotation_id": None, "image_id": image["image_id"], "filename": image["filename"], "status": None}
    try:
        width = int(image["width"])
        height = int(image["height"])
    except (TypeError, ValueError):
        return {**identity, "code": "invalid_dimensions", "message": f"{image['filename']}: image dimensions are not valid."}
    if width < 1 or height < 1:
        return {**identity, "code": "invalid_dimensions", "message": f"{image['filename']}: image dimensions are not valid."}
    try:
        path = contained_path(folder, image["relative_image_path"])
    except AnnotationError:
        return {**identity, "code": "invalid_reference", "message": f"{image['filename']}: image path is not valid."}
    if not path.is_file():
        return {**identity, "code": "missing_image", "message": f"{image['filename']}: image file is missing."}
    return None


def _size_warnings(rows):
    findings = []
    for row in rows:
        width = float(row["bbox_width"])
        height = float(row["bbox_height"])
        if width < SMALL_SIDE or height < SMALL_SIDE:
            findings.append({
                "code": "extremely_small",
                "annotation_id": row["annotation_id"],
                "filename": row["filename"],
                "status": row["status"],
                "message": (
                    f"{row['filename']}: annotation {row['annotation_id']} is extremely small "
                    f"(width {width:.4f}, height {height:.4f}; threshold {SMALL_SIDE:.2f})."
                ),
            })
        if width * height >= LARGE_AREA:
            findings.append({
                "code": "extremely_large",
                "annotation_id": row["annotation_id"],
                "filename": row["filename"],
                "status": row["status"],
                "message": (
                    f"{row['filename']}: annotation {row['annotation_id']} is extremely large "
                    f"(area {width * height:.4f}; threshold {LARGE_AREA:.2f})."
                ),
            })
    return findings


def _duplicate_warnings(rows):
    findings = []
    by_image = {}
    for row in rows:
        by_image.setdefault(row["image_id"], []).append(row)
    for group in by_image.values():
        ordered = sorted(group, key=lambda item: item["annotation_id"])
        for index, left in enumerate(ordered):
            for right in ordered[index + 1:]:
                if _same_box(left, right):
                    findings.append({
                        "code": "duplicate_geometry",
                        "annotation_id": left["annotation_id"],
                        "other_annotation_id": right["annotation_id"],
                        "filename": left["filename"],
                        "status": left["status"],
                        "message": (
                            f"{left['filename']}: annotations {left['annotation_id']} and {right['annotation_id']} "
                            "have the same box geometry."
                        ),
                    })
    return findings


def _overlap_warnings(rows):
    findings = []
    by_image = {}
    for row in rows:
        by_image.setdefault(row["image_id"], []).append(row)
    for group in by_image.values():
        ordered = sorted(group, key=lambda item: item["annotation_id"])
        for index, left in enumerate(ordered):
            for right in ordered[index + 1:]:
                if _same_box(left, right):
                    continue
                score = _iou(left, right)
                if score >= OVERLAP_IOU:
                    findings.append({
                        "code": "high_overlap",
                        "annotation_id": left["annotation_id"],
                        "other_annotation_id": right["annotation_id"],
                        "filename": left["filename"],
                        "status": left["status"],
                        "iou": round(score, 4),
                        "message": (
                            f"{left['filename']}: annotations {left['annotation_id']} and {right['annotation_id']} "
                            f"overlap with IoU {score:.2f} (threshold {OVERLAP_IOU:.2f})."
                        ),
                    })
    return findings


def _same_box(left, right):
    return all(
        abs(float(left[name]) - float(right[name])) <= DUPLICATE_TOLERANCE
        for name in ("bbox_cx", "bbox_cy", "bbox_width", "bbox_height")
    )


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


def _polygon_valid(value):
    if not value:
        return False
    try:
        points = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(points, list) or len(points) < 3:
        return False
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return False
        try:
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError):
            return False
        if x != x or y != y or x < -BOUNDS_TOLERANCE or y < -BOUNDS_TOLERANCE or x > 1 + BOUNDS_TOLERANCE or y > 1 + BOUNDS_TOLERANCE:
            return False
    return True


def _mask_valid(folder, relative, width, height):
    if not relative or width < 1 or height < 1:
        return False
    try:
        path = contained_path(folder, relative)
    except AnnotationError:
        return False
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            size = image.size
    except Exception:
        return False
    return size == (width, height)


def _readiness(counts, split_counts, issues, warnings, missing_classes, zero_accepted, accepted_image_ids):
    note = "This review checks stored annotations only. It does not measure whether the set is sufficient to train a detector."
    blockers = []
    if counts["images"] == 0:
        blockers.append("The dataset has no images.")
    if counts["accepted"] == 0:
        blockers.append("No annotations are accepted. Annotation counts alone do not make a dataset ready.")
    structural = [item for item in issues if item.get("status") == "accepted"]
    image_blocks = [
        item for item in issues
        if item.get("status") is None and item.get("image_id") in accepted_image_ids
    ]
    if structural:
        blockers.append(f"{len(structural)} accepted annotations have a structural box or image problem.")
    if image_blocks:
        blockers.append(f"{len(image_blocks)} images with accepted annotations are missing or unreadable.")
    if any(item["accepted"] for item in missing_classes):
        blockers.append("An accepted annotation uses a class that is not in this dataset.")
    if blockers:
        return {"level": "not_ready", "label": "Not ready", "reasons": blockers + [note]}
    caution = []
    if counts["draft"] or counts["rejected"]:
        caution.append(
            f"{counts['draft']} draft and {counts['rejected']} rejected annotations stay out of preparation until an operator changes them."
        )
    if counts["deleted"]:
        caution.append(f"{counts['deleted']} deleted annotations remain in revision history and are not current rows.")
    if zero_accepted:
        names = ", ".join(item["class_name"] for item in zero_accepted)
        caution.append(f"These classes have no accepted annotations: {names}.")
    for split, label in (("train", "train"), ("valid", "validation"), ("test", "test"), ("capture", "capture")):
        bucket = split_counts.get(split) or _empty_split_counts()
        if bucket["images"] and bucket["accepted"] == 0:
            caution.append(f"The {label} split has images and no accepted annotations.")
        elif split in {"train", "valid", "test"} and bucket["images"] == 0:
            caution.append(f"The {label} split has no images.")
    image_issue_other = [
        item for item in issues
        if item.get("status") is None and item.get("image_id") not in accepted_image_ids
    ]
    if image_issue_other:
        caution.append("One or more images without accepted annotations are missing or unreadable.")
    accepted_warnings = [item for item in warnings if item.get("status") == "accepted"]
    if any(item["code"] == "extremely_small" for item in accepted_warnings):
        caution.append("One or more accepted boxes are extremely small.")
    if any(item["code"] == "extremely_large" for item in accepted_warnings):
        caution.append("One or more accepted boxes are extremely large.")
    if any(item["code"] == "duplicate_geometry" for item in accepted_warnings):
        caution.append("Accepted annotations include duplicate box geometry.")
    if any(item["code"] == "high_overlap" for item in accepted_warnings):
        caution.append("Accepted annotations include unusually high overlap.")
    if any(item["code"] == "sam2_without_segmentation" and item.get("status") == "accepted" for item in warnings):
        caution.append("One or more accepted SAM2 annotations have no usable polygon or mask and may need manual review.")
    if caution:
        return {"level": "ready_with_warnings", "label": "Ready with warnings", "reasons": caution + [note]}
    return {
        "level": "ready_for_preparation",
        "label": "Ready for further preparation",
        "reasons": [
            "Accepted annotations have valid boxes and readable images. Draft and rejected rows are not treated as training labels.",
            note,
        ],
    }


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")


def _html_report(report):
    counts = report["counts"]
    readiness = report["readiness"]
    parts = [
        "<!DOCTYPE html>",
        "<html><head><meta charset=\"utf-8\"><title>Dataset quality review</title></head><body>",
        "<h1>Dataset quality review</h1>",
        f"<p>Dataset: {_text(report['dataset_name'])}</p>",
        f"<p>Reviewed: {_text(report['reviewed_at'])}</p>",
        f"<p>Readiness: {_text(readiness['label'])}</p>",
        "<ul>",
    ]
    for reason in readiness["reasons"]:
        parts.append(f"<li>{_text(reason)}</li>")
    parts.append("</ul>")
    parts.append(
        "<p>Images {images}. Annotation rows {rows}. Accepted {accepted}. Draft {draft}. "
        "Rejected {rejected}. Deleted in revision history {deleted}. "
        "Images without annotations {empty}. Images with accepted annotations {with_accepted}.</p>".format(
            images=counts["images"],
            rows=counts["annotation_rows"],
            accepted=counts["accepted"],
            draft=counts["draft"],
            rejected=counts["rejected"],
            deleted=counts["deleted"],
            empty=counts["images_without_annotations"],
            with_accepted=counts["images_with_accepted"],
        )
    )
    parts.append("<h2>Splits</h2><ul>")
    for split, bucket in report["splits"].items():
        parts.append(
            "<li>{split}: images {images}, accepted {accepted}, draft {draft}, rejected {rejected}</li>".format(
                split=_text(split),
                images=bucket["images"],
                accepted=bucket["accepted"],
                draft=bucket["draft"],
                rejected=bucket["rejected"],
            )
        )
    parts.append("</ul><h2>Classes</h2><ul>")
    for item in report["classes"]:
        parts.append(
            "<li>{name} ({class_id}): accepted {accepted}, draft {draft}, rejected {rejected}</li>".format(
                name=_text(item["class_name"]),
                class_id=item["class_id"],
                accepted=item["accepted"],
                draft=item["draft"],
                rejected=item["rejected"],
            )
        )
    parts.append("</ul><h2>Sources</h2><ul>")
    for source, bucket in report["sources"].items():
        parts.append(
            "<li>{source}: total {total}, accepted {accepted}, draft {draft}, rejected {rejected}</li>".format(
                source=_text(source),
                total=bucket["total"],
                accepted=bucket["status"]["accepted"],
                draft=bucket["status"]["draft"],
                rejected=bucket["status"]["rejected"],
            )
        )
    parts.append("</ul><h2>Warnings</h2><ul>")
    if report["warnings"] or report["issues"]:
        for item in report["issues"] + report["warnings"]:
            parts.append(f"<li>{_text(item['message'])}</li>")
    else:
        parts.append("<li>No structural problems or review warnings.</li>")
    parts.append("</ul></body></html>")
    return "\n".join(parts)


def _text(value):
    return html.escape(str(value), quote=True)
