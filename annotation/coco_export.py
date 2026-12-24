"""Write a COCO export for one project dataset.

The export reads accepted annotations and writes a new folder. It does not
update annotation rows, revisions, labels, or source images.
"""

import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from annotation.store import AnnotationError, _connect, contained_path
from project_mgmt.service import now

SPLIT_FILES = (
    ("train", "instances_train.json"),
    ("valid", "instances_val.json"),
    ("test", "instances_test.json"),
)
EXPORT_FILES = tuple(name for _split, name in SPLIT_FILES) + ("export_report.json",)


def preview_coco(folder, project_id, dataset_id):
    built = _build(folder, project_id, dataset_id)
    return _public(built, written=False)


def export_coco(folder, project_id, dataset_id):
    built = _build(folder, project_id, dataset_id)
    if built["critical"]:
        raise AnnotationError(built["critical"], 400)
    export_id = uuid.uuid4().hex
    relative_dir = f"tools/tool_001/exports/coco/{export_id}"
    destination = contained_path(folder, relative_dir)
    if destination.exists():
        raise AnnotationError("Export folder already exists.", 409)
    destination.mkdir(parents=True)
    for split, filename in SPLIT_FILES:
        _write_json(destination / filename, built["documents"][split])
    report = _public(built, written=True)
    report["export_id"] = export_id
    report["relative_dir"] = relative_dir
    report["files"] = list(EXPORT_FILES)
    _write_json(destination / "export_report.json", report)
    return report


def _public(built, written):
    draft = built["excluded_draft"]
    rejected = built["excluded_rejected"]
    exported = built["exported_annotations"]
    if built["critical"]:
        message = built["critical"]
    elif exported == 0:
        message = (
            f"No annotations will be exported. {draft} draft and {rejected} rejected annotations "
            "stay excluded until an operator accepts them."
        )
    elif written:
        message = f"Exported {exported} accepted annotations."
    else:
        message = f"{exported} accepted annotations are ready to export."
    return {
        "dataset_id": built["dataset_id"],
        "dataset_name": built["dataset_name"],
        "ready": not built["critical"],
        "written": written,
        "images": built["images"],
        "accepted": built["accepted"],
        "exported_annotations": exported,
        "excluded_draft": draft,
        "excluded_rejected": rejected,
        "excluded_invalid": built["excluded_invalid"],
        "missing_images": built["missing_images"],
        "capture_images": built["capture_images"],
        "capture_accepted": built["capture_accepted"],
        "segmentation": built["segmentation"],
        "categories": built["categories"],
        "files": list(EXPORT_FILES),
        "split_files": {split: filename for split, filename in SPLIT_FILES},
        "relative_dir": "tools/tool_001/exports/coco/<export_id>",
        "bbox_conversion": (
            "Normalized center boxes convert to COCO pixels as "
            "[(cx - width / 2) * image_width, (cy - height / 2) * image_height, "
            "width * image_width, height * image_height]."
        ),
        "segmentation_policy": (
            "A valid stored polygon is exported as COCO polygon segmentation. "
            "A matching stored mask is exported as uncompressed COCO RLE when the polygon is not valid. "
            "Otherwise the annotation is bounding-box only and segmentation is omitted. "
            "No polygon points are invented."
        ),
        "message": message,
    }


def _build(folder, project_id, dataset_id):
    connection = _connect(folder)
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
            ORDER BY images.filename, annotations.created_at, annotations.annotation_id
            """,
            (dataset_id,),
        ).fetchall()
    finally:
        connection.close()

    categories = {int(row["class_id"]): row["class_name"] for row in classes}
    by_image = {}
    excluded_draft = 0
    excluded_rejected = 0
    for row in annotations:
        by_image.setdefault(row["image_id"], []).append(row)
        if row["status"] == "draft":
            excluded_draft += 1
        elif row["status"] == "rejected":
            excluded_rejected += 1

    documents = {
        split: _empty_document(dataset["name"], dataset["view"], categories)
        for split, _filename in SPLIT_FILES
    }
    image_counts = {"train": 0, "valid": 0, "test": 0, "capture": 0}
    accepted_counts = {"train": 0, "valid": 0, "test": 0, "capture": 0}
    excluded_invalid = []
    missing_images = []
    capture_images = []
    segmentation = {"polygon": 0, "rle": 0, "bbox_only": 0, "notes": []}
    critical = []
    next_image_id = 1
    next_annotation_id = 1
    included_splits = {split for split, _filename in SPLIT_FILES}

    for image in images:
        split = image["split"]
        image_counts[split] = image_counts.get(split, 0) + 1
        rows = by_image.get(image["image_id"], [])
        if split == "capture":
            capture_images.append(image["filename"])
            accepted_counts["capture"] += sum(row["status"] == "accepted" for row in rows)
            continue
        if split not in included_splits:
            excluded_invalid.append(f"{image['filename']}: split {split} is not exported")
            continue
        try:
            path = contained_path(folder, image["relative_image_path"])
        except AnnotationError:
            missing_images.append(image["filename"])
            continue
        if not path.is_file():
            missing_images.append(image["filename"])
            continue
        width = int(image["width"])
        height = int(image["height"])
        if width < 1 or height < 1:
            critical.append(f"{image['filename']}: image dimensions are not valid.")
            continue
        coco_image_id = next_image_id
        next_image_id += 1
        documents[split]["images"].append({
            "id": coco_image_id,
            "file_name": image["filename"],
            "width": width,
            "height": height,
        })
        for row in rows:
            if row["status"] != "accepted":
                continue
            class_id = int(row["class_id"])
            if class_id not in categories:
                critical.append(
                    f"{image['filename']}: accepted annotation uses category {class_id}, which is not in this dataset."
                )
                continue
            converted = _coco_annotation(
                row, folder, coco_image_id, next_annotation_id, width, height, class_id
            )
            if converted["error"]:
                excluded_invalid.append(f"{image['filename']}: {converted['error']}")
                continue
            documents[split]["annotations"].append(converted["annotation"])
            next_annotation_id += 1
            accepted_counts[split] += 1
            kind = converted["segmentation_kind"]
            segmentation[kind] += 1
            if converted["note"]:
                segmentation["notes"].append(f"{image['filename']}: {converted['note']}")

    if critical:
        critical_message = " ".join(critical)
    else:
        critical_message = ""
        problems = _validate_documents(documents, categories)
        if problems:
            critical_message = " ".join(problems)

    return {
        "dataset_id": dataset["dataset_id"],
        "dataset_name": dataset["name"],
        "documents": documents,
        "categories": [{"id": class_id, "name": name} for class_id, name in sorted(categories.items())],
        "images": {split: image_counts.get(split, 0) for split, _filename in SPLIT_FILES},
        "accepted": {split: accepted_counts.get(split, 0) for split, _filename in SPLIT_FILES},
        "exported_annotations": sum(accepted_counts[split] for split, _filename in SPLIT_FILES),
        "excluded_draft": excluded_draft,
        "excluded_rejected": excluded_rejected,
        "excluded_invalid": excluded_invalid,
        "missing_images": missing_images,
        "capture_images": capture_images,
        "capture_accepted": accepted_counts.get("capture", 0),
        "segmentation": segmentation,
        "critical": critical_message,
    }


def _empty_document(dataset_name, view, categories):
    return {
        "info": {
            "description": dataset_name,
            "version": "1.0",
            "year": int(now()[:4]),
            "contributor": "Care Yu annotation export",
            "date_created": now(),
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": class_id, "name": name, "supercategory": view}
            for class_id, name in sorted(categories.items())
        ],
    }


def _coco_annotation(row, folder, coco_image_id, coco_annotation_id, width, height, class_id):
    try:
        cx = float(row["bbox_cx"])
        cy = float(row["bbox_cy"])
        box_width = float(row["bbox_width"])
        box_height = float(row["bbox_height"])
    except (TypeError, ValueError):
        return {"error": "bounding box is not numeric", "annotation": None, "segmentation_kind": None, "note": None}
    pixel_width = box_width * width
    pixel_height = box_height * height
    left = (cx - box_width / 2.0) * width
    top = (cy - box_height / 2.0) * height
    if pixel_width <= 0 or pixel_height <= 0:
        return {"error": "bounding box dimensions are not positive", "annotation": None, "segmentation_kind": None, "note": None}
    if left < -0.01 or top < -0.01 or left + pixel_width > width + 0.01 or top + pixel_height > height + 0.01:
        return {"error": "bounding box is outside the image", "annotation": None, "segmentation_kind": None, "note": None}
    segmentation, kind, note = _segmentation(row, folder, width, height)
    annotation = {
        "id": coco_annotation_id,
        "image_id": coco_image_id,
        "category_id": class_id,
        "bbox": [round(left, 4), round(top, 4), round(pixel_width, 4), round(pixel_height, 4)],
        "area": round(_area(segmentation, pixel_width, pixel_height), 4),
        "iscrowd": 0,
    }
    if segmentation is not None:
        annotation["segmentation"] = segmentation
    return {"error": None, "annotation": annotation, "segmentation_kind": kind, "note": note}


def _segmentation(row, folder, width, height):
    polygon = _polygon(row["polygon_json"], width, height)
    if polygon is not None:
        return polygon, "polygon", None
    note = "stored polygon is missing or not valid; exported as a bounding box" if row["polygon_json"] else None
    mask_path = row["mask_relative_path"]
    if mask_path:
        rle = _rle(folder, mask_path, width, height)
        if rle is not None:
            # A mask without a polygon is complete, so there is nothing to report.
            mask_note = "stored polygon is not valid; exported the mask as uncompressed COCO RLE" if row["polygon_json"] else None
            return rle, "rle", mask_note
        note = "stored mask could not be exported; exported as a bounding box"
    return None, "bbox_only", note


def _polygon(value, width, height):
    if not value:
        return None
    try:
        points = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(points, list) or len(points) < 3:
        return None
    flat = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        try:
            x = float(point[0]) * width
            y = float(point[1]) * height
        except (TypeError, ValueError):
            return None
        if x != x or y != y or x < -0.01 or y < -0.01 or x > width + 0.01 or y > height + 0.01:
            return None
        flat.extend([round(x, 4), round(y, 4)])
    if len(flat) < 6:
        return None
    return [flat]


def _rle(folder, relative, width, height):
    try:
        path = contained_path(folder, relative)
    except AnnotationError:
        return None
    if not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("L")) > 0
    except Exception:
        return None
    if pixels.shape != (height, width):
        return None
    # COCO counts run down the columns and start with the background.
    flat = pixels.ravel(order="F")
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], edges, [flat.size]))).tolist()
    return {"counts": [0, *counts] if flat[0] else counts, "size": [height, width]}


def _area(segmentation, pixel_width, pixel_height):
    if isinstance(segmentation, list) and segmentation and isinstance(segmentation[0], list):
        flat = segmentation[0]
        total = 0.0
        count = len(flat) // 2
        for index in range(count):
            x1 = flat[index * 2]
            y1 = flat[index * 2 + 1]
            next_index = (index + 1) % count
            x2 = flat[next_index * 2]
            y2 = flat[next_index * 2 + 1]
            total += x1 * y2 - x2 * y1
        area = abs(total) / 2.0
        if area > 0:
            return area
    if isinstance(segmentation, dict):
        counts = segmentation.get("counts") or []
        return float(sum(counts[1::2]))
    return pixel_width * pixel_height


def _validate_documents(documents, categories):
    problems = []
    image_ids = set()
    annotation_ids = set()
    for document in documents.values():
        local_images = {}
        for image in document["images"]:
            if image["id"] in image_ids or image["width"] < 1 or image["height"] < 1:
                problems.append("COCO image ids or dimensions are not valid.")
            image_ids.add(image["id"])
            local_images[image["id"]] = image
        category_ids = {item["id"] for item in document["categories"]}
        if category_ids != set(categories):
            problems.append("COCO categories do not match the dataset.")
        for annotation in document["annotations"]:
            if annotation["id"] in annotation_ids:
                problems.append("COCO annotation ids are not unique.")
            annotation_ids.add(annotation["id"])
            image = local_images.get(annotation["image_id"])
            if image is None:
                problems.append("A COCO annotation references a missing image.")
                continue
            if annotation["category_id"] not in category_ids:
                problems.append("A COCO annotation references a missing category.")
            bbox = annotation["bbox"]
            if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                problems.append("A COCO bounding box is not positive.")
            elif bbox[0] < -0.01 or bbox[1] < -0.01 or bbox[0] + bbox[2] > image["width"] + 0.01 or bbox[1] + bbox[3] > image["height"] + 0.01:
                problems.append("A COCO bounding box is outside its image.")
            if annotation.get("iscrowd") != 0:
                problems.append("COCO iscrowd must be 0.")
            segmentation = annotation.get("segmentation")
            if isinstance(segmentation, list):
                for polygon in segmentation:
                    if len(polygon) < 6 or len(polygon) % 2:
                        problems.append("A COCO polygon is not valid.")
            elif isinstance(segmentation, dict):
                if segmentation.get("size") != [image["height"], image["width"]]:
                    problems.append("A COCO mask size does not match its image.")
    return problems


def _write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
