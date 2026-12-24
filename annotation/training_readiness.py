"""Read-only training-readiness assessment for the open project.

The assessment reads annotation rows, revision history, and existing COCO
exports. It does not update annotations, revisions, labels, images, exports,
or build a training dataset.
"""

import html
import json
import sqlite3
import uuid
from collections import Counter

from annotation.store import AnnotationError, contained_path, database_path, is_hidden
from project_mgmt.service import now

SPLITS = ("train", "valid", "test", "capture")
TRAINING_SPLITS = ("train", "valid", "test")
STATUSES = ("accepted", "draft", "rejected")
KNOWN_SOURCES = ("manual", "sam2")
COCO_FILES = {
    "train": "instances_train.json",
    "valid": "instances_val.json",
    "test": "instances_test.json",
}
BOUNDS_TOLERANCE = 1e-6
COCO_EDGE_TOLERANCE = 0.01
DUPLICATE_TOLERANCE = 1e-4
IMBALANCE_RATIO = 3.0
REPORT_FILES = ("training_readiness.json", "training_readiness.html")
DISCLAIMER = (
    "This assessment inspects stored annotations and existing COCO files. "
    "It does not measure whether the set is sufficient to train a detector, "
    "and it does not build a training dataset."
)
THRESHOLDS = {
    "bounds_tolerance": BOUNDS_TOLERANCE,
    "coco_edge_tolerance": COCO_EDGE_TOLERANCE,
    "duplicate_tolerance": DUPLICATE_TOLERANCE,
    "class_imbalance_ratio": IMBALANCE_RATIO,
    "notes": (
        "A bounding box is invalid when its width or height is not positive, "
        "a value is outside normalized 0–1 bounds, or the box extends outside "
        f"the image by more than {BOUNDS_TOLERANCE:.0e}. "
        "Duplicate geometry means two boxes on the same image match within "
        f"{DUPLICATE_TOLERANCE:.0e} on every center-format value. "
        f"Class imbalance means the largest accepted class count is at least {IMBALANCE_RATIO:.0f} "
        "times the smallest accepted class count among classes that have accepted annotations. "
        "A single class is not treated as imbalanced. "
        "Empty train and validation splits are structural errors. An empty test split is a warning. "
        "Duplicate geometry, class imbalance, draft and rejected rows, images without accepted "
        "annotations, a SAM2 box whose stored segmentation was not updated, and an outdated COCO "
        "export are warnings. They do not change annotation status."
    ),
}


def preview_training_readiness(folder, project_id):
    report = _assess(folder, project_id)
    report["written"] = False
    report["report_id"] = None
    report["relative_dir"] = "tools/tool_001/reports/training_readiness/<report_id>"
    report["files"] = list(REPORT_FILES)
    return report


def write_training_readiness(folder, project_id):
    report = _assess(folder, project_id)
    report_id = uuid.uuid4().hex
    relative_dir = f"tools/tool_001/reports/training_readiness/{report_id}"
    destination = contained_path(folder, relative_dir)
    if destination.exists():
        raise AnnotationError("Training readiness report folder already exists.", 409)
    report["written"] = True
    report["report_id"] = report_id
    report["relative_dir"] = relative_dir
    report["files"] = list(REPORT_FILES)
    destination.mkdir(parents=True)
    _write_json(destination / "training_readiness.json", report)
    (destination / "training_readiness.html").write_text(_html_report(report), encoding="utf-8")
    return report


def _assess(folder, project_id):
    loaded = _load(folder, project_id)
    datasets = [_dataset_report(folder, item) for item in loaded]
    summary = {"not_suitable": 0, "suitable_after_corrections": 0, "suitable_for_preparation": 0}
    for item in datasets:
        summary[item["recommendation"]["level"]] += 1
    project_recommendation = None
    if not datasets:
        project_recommendation = {
            "level": "not_suitable",
            "label": "Not suitable",
            "reasons": ["This project has no annotation datasets.", DISCLAIMER],
        }
    return {
        "project_id": project_id,
        "assessed_at": now(),
        "dataset_count": len(datasets),
        "datasets_with_no_images": [item["dataset_id"] for item in datasets if item["counts"]["images"] == 0],
        "datasets_with_no_accepted": [item["dataset_id"] for item in datasets if item["counts"]["accepted"] == 0],
        "recommendations": summary,
        "selection": "No dataset is selected automatically.",
        "note": DISCLAIMER,
        "thresholds": THRESHOLDS,
        "project_recommendation": project_recommendation,
        "datasets": datasets,
    }


def _dataset_report(folder, item):
    dataset = item["dataset"]
    classes = item["classes"]
    images = item["images"]
    annotations = item["annotations"]
    deleted_ids = item["deleted_ids"]
    revisions = item["revisions"]
    class_ids = {int(row["class_id"]): row["class_name"] for row in classes}
    counts = _empty_counts()
    counts["images"] = len(images)
    counts["annotation_rows"] = len(annotations)
    counts["deleted"] = len(deleted_ids)
    splits = {split: _empty_split() for split in SPLITS}
    class_counts = {class_id: _empty_class(class_id, name) for class_id, name in class_ids.items()}
    sources = {source: _empty_source() for source in KNOWN_SOURCES}
    accepted_images = set()
    errors = []
    warnings = []

    for image in images:
        bucket = splits.setdefault(image["split"], _empty_split())
        bucket["images"] += 1
    for row in annotations:
        status = row["status"]
        split = row["split"]
        source = row["source"]
        if status in STATUSES:
            counts[status] += 1
        split_bucket = splits.setdefault(split, _empty_split())
        if status in STATUSES:
            split_bucket[status] += 1
        if status == "accepted":
            accepted_images.add(row["image_id"])
        class_id = int(row["class_id"])
        if class_id not in class_counts:
            class_counts[class_id] = _empty_class(class_id, row["class_name"])
            class_counts[class_id]["missing_from_dataset"] = True
        class_bucket = class_counts[class_id]
        if status in STATUSES:
            class_bucket[status] += 1
            class_bucket["splits"].setdefault(split, _empty_status())
            class_bucket["splits"][split][status] += 1
        source_bucket = sources.setdefault(source, _empty_source())
        source_bucket["total"] += 1
        if status in STATUSES:
            source_bucket["status"][status] += 1
            source_bucket["splits"].setdefault(split, _empty_status())
            source_bucket["splits"][split][status] += 1
        box_code = _box_code(row)
        if box_code:
            finding = _finding(box_code, row["filename"], _box_message(box_code, row), row["annotation_id"], status)
            if status == "accepted":
                errors.append(finding)
            else:
                warnings.append(finding)

    for image in images:
        if image["image_id"] in accepted_images:
            splits.setdefault(image["split"], _empty_split())["images_with_accepted"] += 1
        file_code = _image_file_code(folder, image)
        if not file_code:
            continue
        finding = _finding(file_code, image["filename"], _image_message(file_code, image), None, None)
        if image["image_id"] in accepted_images:
            errors.append(finding)
        else:
            warnings.append(finding)

    counts["train_images"] = splits["train"]["images"]
    counts["validation_images"] = splits["valid"]["images"]
    counts["test_images"] = splits["test"]["images"]
    counts["capture_images"] = splits["capture"]["images"]
    counts["images_with_accepted"] = len(accepted_images)
    counts["images_with_no_accepted"] = counts["images"] - len(accepted_images)
    for image in images:
        if image["image_id"] not in accepted_images:
            splits.setdefault(image["split"], _empty_split())["images_with_no_accepted"] += 1
    for class_bucket in class_counts.values():
        class_bucket["zero_accepted"] = class_bucket["accepted"] == 0
        for split in SPLITS:
            class_bucket["splits"].setdefault(split, _empty_status())
    for source_bucket in sources.values():
        for split in SPLITS:
            source_bucket["splits"].setdefault(split, _empty_status())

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
    for missing in missing_classes:
        message = f"Class {missing['class_id']} {missing['class_name']} is not in this dataset."
        if missing["accepted"]:
            errors.append(_finding("missing_class", None, message, None, "accepted"))
        else:
            warnings.append(_finding("missing_class", None, message, None, None))
    for item in zero_accepted:
        warnings.append(_finding(
            "zero_accepted_class",
            None,
            f"Class {item['class_id']} {item['class_name']} has no accepted annotations.",
            None,
            None,
        ))
    imbalance = _imbalance(class_counts)
    if imbalance["imbalanced"]:
        warnings.append(_finding("class_imbalance", None, imbalance["message"], None, None))
    warnings.extend(_duplicate_geometry(annotations))
    errors.extend(_duplicate_checksums(images))
    warnings.extend(_duplicate_filenames(images))
    if counts["images"] and counts["images_with_no_accepted"]:
        warnings.append(_finding(
            "images_without_accepted",
            None,
            f"{counts['images_with_no_accepted']} images have no accepted annotations.",
            None,
            None,
        ))
    if counts["draft"]:
        warnings.append(_finding("draft_annotations", None, f"{counts['draft']} draft annotations are not training labels.", None, "draft"))
    if counts["rejected"]:
        warnings.append(_finding("rejected_annotations", None, f"{counts['rejected']} rejected annotations are not training labels.", None, "rejected"))
    if counts["images"]:
        if splits["train"]["images"] == 0:
            errors.append(_finding("empty_train", None, "The train split has no images.", None, None))
        elif splits["train"]["accepted"] == 0:
            errors.append(_finding("empty_train", None, "The train split has no accepted annotations.", None, None))
        if splits["valid"]["images"] == 0:
            errors.append(_finding("empty_validation", None, "The validation split has no images.", None, None))
        elif splits["valid"]["accepted"] == 0:
            errors.append(_finding("empty_validation", None, "The validation split has no accepted annotations.", None, None))
        if splits["test"]["images"] == 0:
            warnings.append(_finding("empty_test", None, "The test split has no images.", None, None))
    sam2_edits = _sam2_box_edits(annotations, revisions)
    for edit in sam2_edits:
        warnings.append(_finding("sam2_segmentation_unchanged", edit["filename"], edit["message"], edit["annotation_id"], edit["status"]))
    coco = _coco_consistency(folder, dataset["dataset_id"], images, annotations, class_ids)
    for export in coco["exports"]:
        if export["outdated"]:
            warnings.append(_finding(
                "coco_outdated",
                None,
                f"COCO export {export['relative_dir']} does not match the current accepted records.",
                None,
                None,
            ))
    recommendation = _recommendation(counts, errors, warnings)
    images_without = [
        {"image_id": image["image_id"], "filename": image["filename"], "split": image["split"]}
        for image in images
        if image["image_id"] not in accepted_images
    ]
    return {
        "dataset_id": dataset["dataset_id"],
        "dataset_name": dataset["name"],
        "view": dataset["view"],
        "counts": counts,
        "splits": splits,
        "classes": sorted(class_counts.values(), key=lambda entry: (entry["class_id"], entry["class_name"])),
        "zero_accepted_classes": zero_accepted,
        "missing_classes": missing_classes,
        "class_imbalance": imbalance,
        "sources": sources,
        "sam2_box_edits": sam2_edits,
        "images_with_no_accepted": images_without,
        "errors": errors,
        "warnings": warnings,
        "coco": coco,
        "recommendation": recommendation,
    }


def _load(folder, project_id):
    path = database_path(folder)
    if not path.is_file():
        return []
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        datasets = connection.execute(
            "SELECT * FROM datasets WHERE project_id = ? ORDER BY name, dataset_id",
            (project_id,),
        ).fetchall()
        loaded = []
        for dataset in datasets:
            if is_hidden(dataset):
                continue
            dataset_id = dataset["dataset_id"]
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
                       images.height AS image_height, images.relative_image_path, images.checksum
                FROM annotations
                JOIN images ON images.image_id = annotations.image_id
                WHERE images.dataset_id = ?
                ORDER BY images.filename, annotations.annotation_id
                """,
                (dataset_id,),
            ).fetchall()
            image_ids = [row["image_id"] for row in images]
            annotation_ids = [row["annotation_id"] for row in annotations]
            deleted_ids = _deleted_ids(connection, image_ids)
            revisions = _revisions(connection, annotation_ids)
            loaded.append({
                "dataset": dataset,
                "classes": classes,
                "images": images,
                "annotations": annotations,
                "deleted_ids": deleted_ids,
                "revisions": revisions,
            })
        return loaded
    finally:
        connection.close()


def _deleted_ids(connection, image_ids):
    if not image_ids:
        return []
    marks = ",".join("?" for _item in image_ids)
    return [
        row["annotation_id"]
        for row in connection.execute(
            f"""
            SELECT DISTINCT annotation_id FROM annotation_revisions
            WHERE action = 'deleted' AND image_id IN ({marks})
            ORDER BY annotation_id
            """,
            image_ids,
        ).fetchall()
    ]


def _revisions(connection, annotation_ids):
    if not annotation_ids:
        return []
    marks = ",".join("?" for _item in annotation_ids)
    return connection.execute(
        f"""
        SELECT annotation_id, action, payload_json, revision_id
        FROM annotation_revisions
        WHERE annotation_id IN ({marks})
        ORDER BY revision_id
        """,
        annotation_ids,
    ).fetchall()


def _box_code(row):
    try:
        cx = float(row["bbox_cx"])
        cy = float(row["bbox_cy"])
        width = float(row["bbox_width"])
        height = float(row["bbox_height"])
    except (TypeError, ValueError, KeyError):
        return "outside_bounds"
    values = (cx, cy, width, height)
    if any(value != value or value in (float("inf"), float("-inf")) for value in values):
        return "outside_bounds"
    if width <= 0 or height <= 0:
        return "non_positive"
    if not all(0.0 <= value <= 1.0 for value in values):
        return "outside_bounds"
    if cx - width / 2 < -BOUNDS_TOLERANCE or cx + width / 2 > 1 + BOUNDS_TOLERANCE:
        return "outside_image"
    if cy - height / 2 < -BOUNDS_TOLERANCE or cy + height / 2 > 1 + BOUNDS_TOLERANCE:
        return "outside_image"
    try:
        image_width = int(row["image_width"])
        image_height = int(row["image_height"])
    except (TypeError, ValueError):
        return "invalid_dimensions"
    if image_width < 1 or image_height < 1:
        return "invalid_dimensions"
    return None


def _box_message(code, row):
    filename = row["filename"]
    if code == "non_positive":
        return f"{filename}: bounding box width or height is not positive."
    if code == "outside_image":
        return f"{filename}: bounding box extends outside the image."
    if code == "invalid_dimensions":
        return f"{filename}: image dimensions are not valid."
    return f"{filename}: bounding box is outside normalized 0–1 bounds."


def _image_file_code(folder, image):
    try:
        width = int(image["width"])
        height = int(image["height"])
    except (TypeError, ValueError):
        return "invalid_dimensions"
    if width < 1 or height < 1:
        return "invalid_dimensions"
    try:
        path = contained_path(folder, image["relative_image_path"])
    except AnnotationError:
        return "invalid_reference"
    if not path.is_file():
        return "missing_image"
    return None


def _image_message(code, image):
    filename = image["filename"]
    if code == "invalid_dimensions":
        return f"{filename}: image dimensions are not valid."
    if code == "invalid_reference":
        return f"{filename}: image path is not valid."
    return f"{filename}: image file is missing."


def _imbalance(class_counts):
    accepted = [
        item for item in class_counts.values()
        if item["accepted"] > 0 and not item.get("missing_from_dataset")
    ]
    result = {
        "imbalanced": False,
        "ratio_threshold": IMBALANCE_RATIO,
        "largest_class_id": None,
        "largest_accepted": 0,
        "smallest_class_id": None,
        "smallest_accepted": 0,
        "message": "One class is not treated as imbalanced." if len(accepted) < 2 else "Accepted class counts are within the imbalance threshold.",
    }
    if len(accepted) < 2:
        return result
    largest = max(accepted, key=lambda item: item["accepted"])
    smallest = min(accepted, key=lambda item: item["accepted"])
    result["largest_class_id"] = largest["class_id"]
    result["largest_accepted"] = largest["accepted"]
    result["smallest_class_id"] = smallest["class_id"]
    result["smallest_accepted"] = smallest["accepted"]
    if largest["accepted"] >= IMBALANCE_RATIO * smallest["accepted"]:
        result["imbalanced"] = True
        result["message"] = (
            f"Class {largest['class_id']} {largest['class_name']} has {largest['accepted']} accepted annotations "
            f"and class {smallest['class_id']} {smallest['class_name']} has {smallest['accepted']}."
        )
    return result


def _duplicate_geometry(annotations):
    grouped = {}
    findings = []
    for row in annotations:
        if _box_code(row):
            continue
        grouped.setdefault(row["image_id"], []).append(row)
    for group in grouped.values():
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                if _same_bbox(left, right):
                    findings.append(_finding(
                        "duplicate_geometry",
                        left["filename"],
                        (
                            f"{left['filename']}: annotations {left['annotation_id']} and {right['annotation_id']} "
                            "have the same box geometry."
                        ),
                        left["annotation_id"],
                        left["status"],
                    ))
    return findings


def _duplicate_checksums(images):
    grouped = {}
    for image in images:
        grouped.setdefault(image["checksum"], []).append(image)
    findings = []
    for group in grouped.values():
        if len(group) > 1:
            names = ", ".join(image["filename"] for image in group)
            findings.append(_finding("duplicate_image", group[0]["filename"], f"Images share one checksum: {names}.", None, None))
    return findings


def _duplicate_filenames(images):
    grouped = {}
    for image in images:
        grouped.setdefault(image["filename"], []).append(image)
    findings = []
    for name, group in grouped.items():
        if len(group) > 1:
            findings.append(_finding("duplicate_filename", name, f"{name} is stored more than once in this dataset.", None, None))
    return findings


def _sam2_box_edits(annotations, revisions):
    by_annotation = {}
    for revision in revisions:
        by_annotation.setdefault(revision["annotation_id"], []).append(revision)
    findings = []
    for row in annotations:
        if row["source"] != "sam2":
            continue
        history = by_annotation.get(row["annotation_id"]) or []
        if not history:
            continue
        try:
            original = json.loads(history[0]["payload_json"])
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(original, dict):
            continue
        required = ("bbox_cx", "bbox_cy", "bbox_width", "bbox_height", "polygon_json", "mask_relative_path", "model_version", "prompt_json")
        if any(key not in original for key in required):
            continue
        segmentation_same = all(
            _same_text(original.get(key), row[key])
            for key in ("polygon_json", "mask_relative_path", "model_version", "prompt_json")
        )
        if not segmentation_same or _same_bbox(original, row):
            continue
        findings.append({
            "annotation_id": row["annotation_id"],
            "filename": row["filename"],
            "split": row["split"],
            "status": row["status"],
            "original_bbox": [original["bbox_cx"], original["bbox_cy"], original["bbox_width"], original["bbox_height"]],
            "current_bbox": [row["bbox_cx"], row["bbox_cy"], row["bbox_width"], row["bbox_height"]],
            "message": (
                f"{row['filename']}: SAM2 annotation {row['annotation_id']} has an edited box. "
                "The stored polygon, mask, model version, and prompt are unchanged."
            ),
        })
    return findings


def _coco_consistency(folder, dataset_id, images, annotations, class_ids):
    expected = _expected_coco(folder, images, annotations, class_ids)
    exports = []
    try:
        root = contained_path(folder, "tools/tool_001/exports/coco")
    except AnnotationError:
        root = None
    if root is not None and root.is_dir():
        for child in sorted(path for path in root.iterdir() if path.is_dir()):
            relative_dir = f"tools/tool_001/exports/coco/{child.name}"
            try:
                contained = contained_path(folder, relative_dir)
            except AnnotationError:
                continue
            report_path = contained / "export_report.json"
            if not report_path.is_file():
                continue
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                exports.append({
                    "relative_dir": relative_dir,
                    "matches_current": False,
                    "outdated": True,
                    "differences": ["The export report could not be read."],
                })
                continue
            if report.get("dataset_id") != dataset_id:
                continue
            exports.append(_compare_export(folder, relative_dir, expected, class_ids))
    if not exports:
        note = "No COCO export is stored for this dataset. Nothing was generated."
    elif all(item["matches_current"] for item in exports):
        note = "Every stored COCO export matches the current accepted records."
    else:
        note = "At least one stored COCO export does not match the current accepted records."
    return {"exports": exports, "note": note}


def _expected_coco(folder, images, annotations, class_ids):
    expected = {split: {"images": [], "annotations": []} for split in COCO_FILES}
    exportable = set()
    for image in images:
        split = image["split"]
        if split not in COCO_FILES or not _image_exportable(folder, image):
            continue
        exportable.add(image["image_id"])
        expected[split]["images"].append({
            "file_name": image["filename"],
            "width": int(image["width"]),
            "height": int(image["height"]),
        })
    for row in annotations:
        if row["status"] != "accepted" or row["split"] not in COCO_FILES or row["image_id"] not in exportable:
            continue
        class_id = int(row["class_id"])
        if class_id not in class_ids:
            continue
        bbox = _coco_bbox(row, int(row["image_width"]), int(row["image_height"]))
        if bbox is None:
            continue
        expected[row["split"]]["annotations"].append({
            "file_name": row["filename"],
            "category_id": class_id,
            "bbox": bbox,
        })
    return expected


def _image_exportable(folder, image):
    return _image_file_code(folder, image) is None


def _coco_bbox(row, width, height):
    try:
        cx = float(row["bbox_cx"])
        cy = float(row["bbox_cy"])
        box_width = float(row["bbox_width"])
        box_height = float(row["bbox_height"])
    except (TypeError, ValueError):
        return None
    pixel_width = box_width * width
    pixel_height = box_height * height
    left = (cx - box_width / 2.0) * width
    top = (cy - box_height / 2.0) * height
    if pixel_width <= 0 or pixel_height <= 0:
        return None
    if left < -COCO_EDGE_TOLERANCE or top < -COCO_EDGE_TOLERANCE or left + pixel_width > width + COCO_EDGE_TOLERANCE or top + pixel_height > height + COCO_EDGE_TOLERANCE:
        return None
    return [round(left, 4), round(top, 4), round(pixel_width, 4), round(pixel_height, 4)]


def _compare_export(folder, relative_dir, expected, class_ids):
    differences = []
    current_names = {}
    for split, rows in expected.items():
        for image in rows["images"]:
            current_names.setdefault(image["file_name"], set()).add(split)
    for split, filename in COCO_FILES.items():
        relative_file = f"{relative_dir}/{filename}"
        try:
            path = contained_path(folder, relative_file)
        except AnnotationError:
            differences.append(f"{_split_label(split)} file is not a valid project path.")
            continue
        if not path.is_file():
            differences.append(f"{filename} is missing from the export.")
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            differences.append(f"{filename} could not be read.")
            continue
        export_categories = {int(item["id"]) for item in document.get("categories") or [] if isinstance(item, dict) and "id" in item}
        if export_categories != set(class_ids):
            differences.append(
                f"{_split_label(split)} category ids are {sorted(export_categories)} in the export and {sorted(class_ids)} in the current dataset."
            )
        export_images = []
        image_splits = {}
        for image in document.get("images") or []:
            if not isinstance(image, dict):
                continue
            export_images.append({
                "file_name": image.get("file_name"),
                "width": image.get("width"),
                "height": image.get("height"),
            })
            image_splits[image.get("id")] = image.get("file_name")
        export_annotations = []
        for annotation in document.get("annotations") or []:
            if not isinstance(annotation, dict):
                continue
            file_name = image_splits.get(annotation.get("image_id"))
            bbox = annotation.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                bbox = [round(float(value), 4) for value in bbox]
            export_annotations.append({
                "file_name": file_name,
                "category_id": annotation.get("category_id"),
                "bbox": bbox,
            })
            stored_splits = current_names.get(file_name) or set()
            if file_name and stored_splits and split not in stored_splits:
                differences.append(
                    f"{file_name} is in the export {_split_label(split)} split and the current {', '.join(_split_label(item) for item in sorted(stored_splits))} split."
                )
        if len(export_images) != len(expected[split]["images"]):
            differences.append(
                f"{_split_label(split)} image count is {len(export_images)} in the export and {len(expected[split]['images'])} in the current records."
            )
        if len(export_annotations) != len(expected[split]["annotations"]):
            differences.append(
                f"{_split_label(split)} annotation count is {len(export_annotations)} in the export and {len(expected[split]['annotations'])} in the current accepted records."
            )
        export_boxes = Counter(_annotation_key(item) for item in export_annotations)
        current_boxes = Counter(_annotation_key(item) for item in expected[split]["annotations"])
        for key, count in (export_boxes - current_boxes).items():
            differences.append(f"{key[0]} category {key[1]} box {list(key[2])} appears {count} extra time(s) in the export.")
        for key, count in (current_boxes - export_boxes).items():
            differences.append(f"{key[0]} category {key[1]} box {list(key[2])} is accepted now and appears {count} fewer time(s) in the export.")
    unique = []
    for item in differences:
        if item not in unique:
            unique.append(item)
    shown = unique[:20]
    if len(unique) > len(shown):
        shown.append(f"{len(unique) - len(shown)} more differences are not listed.")
    return {
        "relative_dir": relative_dir,
        "matches_current": not unique,
        "outdated": bool(unique),
        "differences": shown,
    }


def _annotation_key(item):
    bbox = item["bbox"] if isinstance(item["bbox"], list) else []
    return (item["file_name"], item["category_id"], tuple(bbox))


def _recommendation(counts, errors, warnings):
    reasons = []
    if counts["images"] == 0:
        reasons.append("The dataset has no images.")
    if counts["accepted"] == 0:
        reasons.append(
            f"No annotations are accepted. {counts['draft']} draft and {counts['rejected']} rejected annotations are not training labels."
        )
    structural = [item["message"] for item in errors]
    if structural and counts["images"] and counts["accepted"]:
        reasons.append(f"{len(errors)} structural error(s) affect the accepted records.")
        reasons.extend(structural[:8])
    elif structural:
        reasons.extend(structural[:8])
    if errors or counts["images"] == 0 or counts["accepted"] == 0:
        reasons.append(DISCLAIMER)
        return {"level": "not_suitable", "label": "Not suitable", "reasons": reasons}
    if warnings:
        reasons.append("Accepted train and validation records have no structural errors.")
        reasons.extend(item["message"] for item in warnings[:8])
        reasons.append(DISCLAIMER)
        return {"level": "suitable_after_corrections", "label": "Suitable after corrections", "reasons": reasons}
    reasons.append("Accepted train and validation records have no structural errors or review warnings.")
    reasons.append(DISCLAIMER)
    return {"level": "suitable_for_preparation", "label": "Suitable for training preparation", "reasons": reasons}


def _same_bbox(left, right):
    keys = ("bbox_cx", "bbox_cy", "bbox_width", "bbox_height")
    try:
        return all(abs(float(left[key]) - float(right[key])) <= DUPLICATE_TOLERANCE for key in keys)
    except (TypeError, ValueError, KeyError):
        return False


def _same_text(left, right):
    if left in ("", None) and right in ("", None):
        return True
    return left == right


def _split_label(split):
    return "validation" if split == "valid" else split


def _finding(code, filename, message, annotation_id, status):
    return {
        "code": code,
        "filename": filename,
        "annotation_id": annotation_id,
        "status": status,
        "message": message,
    }


def _empty_counts():
    return {
        "images": 0,
        "train_images": 0,
        "validation_images": 0,
        "test_images": 0,
        "capture_images": 0,
        "annotation_rows": 0,
        "accepted": 0,
        "draft": 0,
        "rejected": 0,
        "deleted": 0,
        "images_with_accepted": 0,
        "images_with_no_accepted": 0,
    }


def _empty_split():
    return {"images": 0, "accepted": 0, "draft": 0, "rejected": 0, "images_with_accepted": 0, "images_with_no_accepted": 0}


def _empty_status():
    return {"accepted": 0, "draft": 0, "rejected": 0}


def _empty_class(class_id, class_name):
    return {
        "class_id": class_id,
        "class_name": class_name,
        "accepted": 0,
        "draft": 0,
        "rejected": 0,
        "zero_accepted": True,
        "missing_from_dataset": False,
        "splits": {split: _empty_status() for split in SPLITS},
    }


def _empty_source():
    return {"total": 0, "status": _empty_status(), "splits": {split: _empty_status() for split in SPLITS}}


def _html_report(report):
    parts = [
        "<!DOCTYPE html>",
        "<html><head><meta charset=\"utf-8\"><title>Training readiness</title></head><body>",
        "<h1>Training readiness</h1>",
        f"<p>Assessed { _text(report['assessed_at']) }. Datasets {report['dataset_count']}. {_text(report['selection'])}</p>",
        f"<p>{_text(report['note'])}</p>",
    ]
    if report.get("project_recommendation"):
        parts.append(f"<p><b>{_text(report['project_recommendation']['label'])}</b></p><ul>")
        for reason in report["project_recommendation"]["reasons"]:
            parts.append(f"<li>{_text(reason)}</li>")
        parts.append("</ul>")
    for dataset in report["datasets"]:
        counts = dataset["counts"]
        parts.append(f"<h2>{_text(dataset['dataset_name'])}</h2>")
        parts.append(f"<p><b>{_text(dataset['recommendation']['label'])}</b></p><ul>")
        for reason in dataset["recommendation"]["reasons"]:
            parts.append(f"<li>{_text(reason)}</li>")
        parts.append("</ul>")
        parts.append(
            "<p>Images {images}. Train {train}. Validation {validation}. Test {test}. Capture {capture}. "
            "Rows {rows}. Accepted {accepted}. Draft {draft}. Rejected {rejected}. "
            "Deleted in revision history {deleted}. Images with no accepted annotations {empty}.</p>".format(
                images=counts["images"],
                train=counts["train_images"],
                validation=counts["validation_images"],
                test=counts["test_images"],
                capture=counts["capture_images"],
                rows=counts["annotation_rows"],
                accepted=counts["accepted"],
                draft=counts["draft"],
                rejected=counts["rejected"],
                deleted=counts["deleted"],
                empty=counts["images_with_no_accepted"],
            )
        )
        parts.append("<h3>Classes</h3><ul>")
        for item in dataset["classes"]:
            parts.append(
                "<li>{name} ({class_id}): accepted {accepted}, draft {draft}, rejected {rejected}</li>".format(
                    name=_text(item["class_name"]),
                    class_id=item["class_id"],
                    accepted=item["accepted"],
                    draft=item["draft"],
                    rejected=item["rejected"],
                )
            )
        parts.append("</ul><h3>Sources</h3><ul>")
        for source, bucket in dataset["sources"].items():
            parts.append(
                "<li>{source}: accepted {accepted}, draft {draft}, rejected {rejected}</li>".format(
                    source=_text(source),
                    accepted=bucket["status"]["accepted"],
                    draft=bucket["status"]["draft"],
                    rejected=bucket["status"]["rejected"],
                )
            )
        parts.append("</ul><h3>COCO</h3>")
        parts.append(f"<p>{_text(dataset['coco']['note'])}</p><ul>")
        for export in dataset["coco"]["exports"]:
            state = "outdated" if export["outdated"] else "matches current records"
            parts.append(f"<li>{_text(export['relative_dir'])}: {_text(state)}</li>")
        parts.append("</ul><h3>Findings</h3><ul>")
        findings = dataset["errors"] + dataset["warnings"]
        if findings:
            for item in findings:
                parts.append(f"<li>{_text(item['message'])}</li>")
        else:
            parts.append("<li>No structural errors or warnings.</li>")
        parts.append("</ul>")
    parts.append("</body></html>")
    return "\n".join(parts)


def _text(value):
    return html.escape(str(value), quote=True)


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
