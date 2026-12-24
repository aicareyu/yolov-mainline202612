"""Copy the read-only RHS Roboflow dataset into a project as draft boxes.

The import runs only when an editor confirms it. Flask startup does not call it.
"""

import hashlib
import uuid
from pathlib import Path

import yaml
from PIL import Image

from annotation.store import (
    AnnotationError,
    _connect,
    create_annotation,
    create_dataset,
    register_image,
    validate_box,
)
from app_config import APP_ROOT
from project_mgmt.service import now

SOURCE_KEY = "rhs_roboflow"
SOURCE_NAME = "RHS Roboflow"
DATASET_NAME = "RHS_Roboflow_Import"
VIEW = "RHS"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_KEYS = (("train", "train"), ("valid", "val"), ("test", "test"))


def rhs_root():
    return Path(APP_ROOT) / "datasets" / "rhs"


def source_tree_sha256(root):
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def preview_source(root=None):
    scan = _scan(Path(root) if root is not None else rhs_root())
    return _public_preview(scan)


def existing_import(folder, project_id):
    connection = _connect(folder)
    try:
        row = connection.execute(
            "SELECT dataset_id FROM dataset_imports WHERE project_id = ? AND source_key = ?",
            (project_id, SOURCE_KEY),
        ).fetchone()
    finally:
        connection.close()
    if not row:
        return None
    return row["dataset_id"]


def import_source(folder, project_id, mode="create", root=None):
    source = Path(root) if root is not None else rhs_root()
    before = source_tree_sha256(source) if source.is_dir() else None
    scan = _scan(source)
    if scan["blocking"]:
        raise AnnotationError(scan["blocking"], 400)
    mode = (mode or "create").strip().lower()
    if mode not in {"create", "add_missing"}:
        raise AnnotationError("Import mode is not valid.", 400)
    connection = _connect(folder)
    try:
        existing = connection.execute(
            "SELECT * FROM dataset_imports WHERE project_id = ? AND source_key = ?",
            (project_id, SOURCE_KEY),
        ).fetchone()
        named = connection.execute(
            "SELECT dataset_id FROM datasets WHERE project_id = ? AND name = ?",
            (project_id, DATASET_NAME),
        ).fetchone()
    finally:
        connection.close()
    if existing and mode == "create":
        report = _public_preview(scan)
        report.update(_empty_result())
        report["train_count"] = 0
        report["valid_count"] = 0
        report["test_count"] = 0
        report["dataset_id"] = existing["dataset_id"]
        report["already_imported"] = True
        report["status"] = "already_imported"
        report["message"] = (
            f"{SOURCE_NAME} is already imported into {DATASET_NAME}. "
            "Existing annotations were left unchanged."
        )
        report["source_unchanged"] = source_tree_sha256(source) == before
        report["checksums_match"] = report["source_unchanged"]
        return report
    if named and not existing:
        raise AnnotationError(
            f"{DATASET_NAME} already exists in this project and was not created by this import. "
            "Existing annotations were left unchanged.",
            409,
        )
    if existing:
        dataset_id = existing["dataset_id"]
        connection = _connect(folder)
        try:
            row = connection.execute(
                "SELECT dataset_id FROM datasets WHERE dataset_id = ? AND project_id = ?",
                (dataset_id, project_id),
            ).fetchone()
        finally:
            connection.close()
        if not row:
            raise AnnotationError(
                "The previous import no longer matches a dataset. Existing annotations were left unchanged.",
                409,
            )
    else:
        dataset_id = create_dataset(folder, project_id, DATASET_NAME, VIEW)["dataset_id"]

    imported_images = {"train": 0, "valid": 0, "test": 0}
    imported_annotations = 0
    skipped_images = list(scan["skipped_images"])
    duplicate_records = len(scan["duplicate_images"]) + len(scan["duplicate_labels"])
    checksums = []
    for record in scan["images"]:
        image = register_image(
            folder, project_id, dataset_id, record["filename"], record["bytes"], record["split"]
        )
        copied = hashlib.sha256(Path(folder, image["relative_image_path"]).read_bytes()).hexdigest()
        checksums.append({
            "split": record["split"],
            "filename": record["filename"],
            "sha256": record["sha256"],
            "copied_sha256": copied,
            "match": copied == record["sha256"] and image["width"] == record["width"] and image["height"] == record["height"],
        })
        if image.get("duplicate"):
            duplicate_records += 1
            continue
        imported_images[record["split"]] += 1
        for box in record["boxes"]:
            created = create_annotation(folder, project_id, image["image_id"], {
                "class_name": "present",
                "bbox_cx": box["bbox_cx"],
                "bbox_cy": box["bbox_cy"],
                "bbox_width": box["bbox_width"],
                "bbox_height": box["bbox_height"],
            })
            if created["status"] != "draft" or created["source"] != "manual" or created["polygon_json"] or created["mask_relative_path"]:
                raise AnnotationError("Imported boxes must stay draft manual boxes.", 500)
            imported_annotations += 1
    after = source_tree_sha256(source)
    unchanged = before == after
    matched = all(item["match"] for item in checksums) and unchanged
    report = _public_preview(scan)
    report.update({
        "dataset_id": dataset_id,
        "imported": True,
        "already_imported": existing is not None,
        "status": "imported" if existing is None else "missing_images_imported",
        "imported_images": sum(imported_images.values()),
        "skipped_images": len(skipped_images),
        "skipped_image_names": skipped_images,
        "train_count": imported_images["train"],
        "valid_count": imported_images["valid"],
        "test_count": imported_images["test"],
        "imported_annotations": imported_annotations,
        "duplicate_records": duplicate_records,
        "source_unchanged": unchanged,
        "checksums_match": matched,
        "image_checksums": checksums,
    })
    if existing is None:
        report["message"] = (
            f"Imported {report['imported_images']} images and {imported_annotations} draft annotations "
            f"into {DATASET_NAME}."
        )
    elif report["imported_images"] == 0:
        report["status"] = "unchanged"
        report["message"] = "No missing images were found. Existing annotations were left unchanged."
    else:
        report["message"] = (
            f"Copied {report['imported_images']} missing images and {imported_annotations} draft boxes. "
            "Existing annotations were left unchanged."
        )
    _save_import(folder, project_id, dataset_id, scan["manifest_sha256"], existing)
    if not matched:
        report["message"] += " Checksum verification failed."
    return report


def _save_import(folder, project_id, dataset_id, manifest, existing):
    connection = _connect(folder)
    try:
        if existing:
            connection.execute(
                "UPDATE dataset_imports SET manifest_sha256 = ? WHERE import_id = ?",
                (manifest, existing["import_id"]),
            )
        else:
            connection.execute(
                """
                INSERT INTO dataset_imports (
                    import_id, project_id, dataset_id, source_key, source_name, manifest_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), project_id, dataset_id, SOURCE_KEY, SOURCE_NAME, manifest, now()),
            )
        connection.commit()
    finally:
        connection.close()


def _empty_result():
    return {
        "imported": False,
        "imported_images": 0,
        "skipped_images": 0,
        "imported_annotations": 0,
        "duplicate_records": 0,
        "checksums_match": True,
        "image_checksums": [],
    }


def _public_preview(scan):
    return {
        "source_key": SOURCE_KEY,
        "source_dataset_name": SOURCE_NAME,
        "roboflow_project": scan["roboflow_project"],
        "roboflow_version": scan["roboflow_version"],
        "destination_dataset": DATASET_NAME,
        "view": VIEW,
        "class_id": 0,
        "class_name": scan["class_name"],
        "source_images": scan["source_images"],
        "source_train_count": scan["counts"]["train"],
        "source_valid_count": scan["counts"]["valid"],
        "source_test_count": scan["counts"]["test"],
        "train_count": scan["counts"]["train"],
        "valid_count": scan["counts"]["valid"],
        "test_count": scan["counts"]["test"],
        "source_boxes": scan["source_boxes"],
        "invalid_labels": scan["invalid_labels"],
        "missing_labels": scan["missing_labels"],
        "missing_images": scan["missing_images"],
        "duplicate_images": scan["duplicate_images"],
        "duplicate_labels": scan["duplicate_labels"],
        "duplicate_records": len(scan["duplicate_images"]) + len(scan["duplicate_labels"]),
        "skipped_images": len(scan["skipped_images"]),
        "manifest_sha256": scan["manifest_sha256"],
        "ready": not scan["blocking"],
        "message": scan["blocking"] or (
            f"{scan['source_images']} images and {scan['source_boxes']} boxes are ready to import as drafts."
        ),
        "imported": False,
        "already_imported": False,
    }


def _scan(root):
    empty = {
        "blocking": None,
        "roboflow_project": None,
        "roboflow_version": None,
        "class_name": None,
        "source_images": 0,
        "counts": {"train": 0, "valid": 0, "test": 0},
        "source_boxes": 0,
        "invalid_labels": [],
        "missing_labels": [],
        "missing_images": [],
        "duplicate_images": [],
        "duplicate_labels": [],
        "skipped_images": [],
        "images": [],
        "manifest_sha256": None,
    }
    root = Path(root)
    if not root.is_dir() or not (root / "data.yaml").is_file():
        empty["blocking"] = "The RHS Roboflow dataset was not found."
        return empty
    empty["manifest_sha256"] = source_tree_sha256(root)
    try:
        document = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    except Exception:
        empty["blocking"] = "The RHS Roboflow data.yaml could not be read."
        return empty
    if not isinstance(document, dict):
        empty["blocking"] = "The RHS Roboflow data.yaml could not be read."
        return empty
    names = document.get("names")
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names)]
    if not isinstance(names, list) or not names or names[0] != "present" or document.get("nc") not in (1, None):
        empty["blocking"] = "The RHS Roboflow dataset must use class 0, present."
        empty["class_name"] = names[0] if isinstance(names, list) and names else None
        return empty
    if document.get("nc") not in (1, None):
        empty["blocking"] = "The RHS Roboflow dataset must use class 0, present."
        return empty
    empty["class_name"] = "present"
    roboflow = document.get("roboflow") if isinstance(document.get("roboflow"), dict) else {}
    empty["roboflow_project"] = roboflow.get("project")
    empty["roboflow_version"] = roboflow.get("version")
    seen_checksums = {}
    image_stems = set()
    for split, yaml_key in SPLIT_KEYS:
        relative = document.get(yaml_key) or document.get(split)
        if not isinstance(relative, str) or not relative.strip():
            empty["blocking"] = "The RHS Roboflow data.yaml is missing a split path."
            return empty
        try:
            image_dir = _inside(root, relative)
        except AnnotationError:
            empty["blocking"] = "The RHS Roboflow split path is outside the dataset."
            return empty
        if not image_dir.is_dir():
            empty["blocking"] = f"The RHS Roboflow {split} images were not found."
            return empty
        label_dir = image_dir.parent / "labels"
        for path in sorted(image_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if path.name != Path(path.name).name or ".." in Path(path.name).parts:
                empty["skipped_images"].append(path.name)
                continue
            empty["counts"][split] += 1
            image_stems.add((split, path.stem))
            try:
                data = path.read_bytes()
                with Image.open(path) as probe:
                    probe.verify()
                with Image.open(path) as opened:
                    width, height = opened.size
            except Exception:
                empty["skipped_images"].append(f"{split}/{path.name}")
                continue
            if width < 1 or height < 1:
                empty["skipped_images"].append(f"{split}/{path.name}")
                continue
            checksum = hashlib.sha256(data).hexdigest()
            if checksum in seen_checksums:
                empty["duplicate_images"].append({
                    "filename": path.name,
                    "split": split,
                    "matches": seen_checksums[checksum],
                })
                continue
            seen_checksums[checksum] = f"{split}/{path.name}"
            label_path = label_dir / f"{path.stem}.txt"
            boxes, invalid, duplicates, missing = _read_labels(label_path, f"{split}/labels/{path.stem}.txt")
            empty["invalid_labels"].extend(invalid)
            empty["duplicate_labels"].extend(duplicates)
            if missing:
                empty["missing_labels"].append(f"{split}/{path.name}")
            empty["images"].append({
                "split": split,
                "filename": path.name,
                "bytes": data,
                "sha256": checksum,
                "width": width,
                "height": height,
                "boxes": boxes,
            })
        if label_dir.is_dir():
            for label in sorted(label_dir.glob("*.txt")):
                if (split, label.stem) not in image_stems:
                    empty["missing_images"].append(f"{split}/labels/{label.name}")
    empty["source_images"] = sum(empty["counts"].values())
    empty["source_boxes"] = sum(len(item["boxes"]) for item in empty["images"]) + len(empty["invalid_labels"]) + len(empty["duplicate_labels"])
    return empty


def _read_labels(path, display):
    if not path.is_file():
        return [], [], [], True
    boxes = []
    invalid = []
    duplicates = []
    seen = set()
    text = path.read_text(encoding="utf-8")
    found = False
    for line_no, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        found = True
        parts = raw.split()
        if len(parts) != 5:
            invalid.append(f"{display}:{line_no}: not a YOLO box")
            continue
        try:
            class_id = int(parts[0])
            cx, cy, width, height = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            invalid.append(f"{display}:{line_no}: not a YOLO box")
            continue
        if class_id != 0:
            invalid.append(f"{display}:{line_no}: class {class_id} is not present")
            continue
        try:
            cx, cy, width, height = validate_box(cx, cy, width, height)
        except AnnotationError as exc:
            invalid.append(f"{display}:{line_no}: {exc.message}")
            continue
        key = (class_id, round(cx, 6), round(cy, 6), round(width, 6), round(height, 6))
        if key in seen:
            duplicates.append(f"{display}:{line_no}: duplicate box")
            continue
        seen.add(key)
        boxes.append({
            "bbox_cx": cx,
            "bbox_cy": cy,
            "bbox_width": width,
            "bbox_height": height,
        })
    if not found:
        return boxes, invalid, duplicates, True
    return boxes, invalid, duplicates, False


def _inside(root, relative):
    text = str(relative).replace("\\", "/").strip()
    if text.startswith("/") or ".." in Path(text).parts:
        raise AnnotationError("Dataset path is outside the source.", 400)
    root = root.resolve()
    path = (root / text).resolve()
    if root != path and root not in path.parents:
        raise AnnotationError("Dataset path is outside the source.", 400)
    return path
