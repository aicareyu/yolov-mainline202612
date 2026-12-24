"""Build a YOLO dataset from accepted annotations in the open project.

Preview only reads the annotation database. A confirmed build copies images
into a new version folder and writes labels from accepted boxes. It does not
change annotations, revisions, source images, or an existing version.
"""

import hashlib
import json
import shutil
import sqlite3
import uuid
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from annotation.store import AnnotationError, contained_path, is_hidden, validate_box
from project_mgmt.service import now

OUTPUT_SPLITS = {"train": "train", "valid": "val", "test": "test"}
EXCLUDED_SPLITS = {"capture"}
VERSION_FILES = ("dataset.yaml", "dataset_manifest.json", "preparation_report.json")


def preview_dataset(folder, project_id, project_name, dataset_id=None):
    preview, _plan = _prepare(folder, project_id, project_name, dataset_id, None)
    return preview


def build_dataset(folder, project_id, project_name, dataset_id, created_by):
    if not dataset_id:
        raise AnnotationError("Select a source dataset.", 400)
    preview, plan = _prepare(folder, project_id, project_name, dataset_id, created_by)
    if not preview["eligible"]:
        error = AnnotationError("Dataset validation failed.", 400)
        error.preview = preview
        raise error
    version_id = uuid.uuid4().hex
    relative_dir = f"tools/tool_001/training_datasets/{version_id}"
    destination = contained_path(folder, relative_dir)
    if destination.exists():
        raise AnnotationError("Training dataset version already exists.", 409)
    try:
        destination.mkdir(parents=True)
    except FileExistsError:
        raise AnnotationError("Training dataset version already exists.", 409)
    try:
        _write_version(folder, destination, relative_dir, version_id, preview, plan, created_by)
    except AnnotationError:
        _remove_incomplete(destination, True)
        raise
    except Exception as exc:
        _remove_incomplete(destination, True)
        raise AnnotationError("Dataset build failed and the incomplete version was removed.", 500) from exc
    try:
        from annotation.training_dataset_versions import register_generated_version

        register_generated_version(folder, project_id, version_id, created_by or "")
    except Exception:
        # The generated files are already complete. A missing management row is read as Draft.
        pass
    report = json.loads((destination / "preparation_report.json").read_text(encoding="utf-8"))
    report["built"] = True
    return report


def list_versions(folder, project_id, dataset_id=None):
    root = _versions_root(folder)
    if root is None or not root.is_dir():
        return []
    versions = []
    for child in sorted(path for path in root.iterdir() if path.is_dir()):
        manifest = _read_manifest(folder, child.name)
        if manifest is None or manifest.get("project_id") != project_id:
            continue
        if dataset_id and manifest.get("dataset_id") != dataset_id:
            continue
        versions.append(_version_summary(manifest))
    return versions


def get_version(folder, project_id, version_id):
    manifest = _require_manifest(folder, project_id, version_id)
    report = _read_json(_version_file(folder, version_id, "preparation_report.json"))
    return {"manifest": manifest, "report": report}


def verify_version(folder, project_id, version_id):
    manifest = _require_manifest(folder, project_id, version_id)
    problems = []
    manifest_ok = True
    yaml_ok = True
    image_ok = True
    label_ok = True
    expected = _checksum(manifest)
    if manifest.get("manifest_sha256") != expected:
        manifest_ok = False
        problems.append("The manifest checksum does not match its contents.")
    relative_dir = manifest.get("relative_dir") or ""
    yaml_relative = f"{relative_dir}/dataset.yaml"
    try:
        yaml_path = contained_path(folder, yaml_relative)
    except AnnotationError:
        yaml_ok = False
        problems.append("dataset.yaml is not a valid project path.")
        yaml_path = None
    if yaml_path is not None:
        if not yaml_path.is_file():
            yaml_ok = False
            problems.append("dataset.yaml is missing.")
        else:
            yaml_text = yaml_path.read_text(encoding="utf-8")
            if str(Path(folder).resolve()) in yaml_text:
                yaml_ok = False
                problems.append("dataset.yaml contains an absolute path.")
            for required in ("train: images/train", "val: images/val", "test: images/test"):
                if required not in yaml_text:
                    yaml_ok = False
                    problems.append(f"dataset.yaml does not list {required}.")
            declared = set()
            for item in manifest.get("classes") or []:
                class_id = int(item.get("class_id"))
                name = str(item.get("class_name")).replace("'", "''")
                declared.add(class_id)
                if f"  {class_id}: '{name}'" not in yaml_text:
                    yaml_ok = False
                    problems.append(f"dataset.yaml does not map class {class_id} to {item.get('class_name')}.")
            for image in manifest.get("images") or []:
                for item in image.get("annotations") or []:
                    if int(item.get("class_id")) not in declared:
                        yaml_ok = False
                        problems.append(
                            f"{image.get('filename')}: label class {item.get('class_id')} is not in dataset.yaml."
                        )
    for image in manifest.get("images") or []:
        output = image.get("output_image")
        label = image.get("output_label")
        try:
            image_path = contained_path(folder, output)
            label_path = contained_path(folder, label)
        except AnnotationError:
            image_ok = False
            label_ok = False
            problems.append(f"{image.get('filename')}: output path is not valid.")
            continue
        if not image_path.is_file():
            image_ok = False
            problems.append(f"{image.get('filename')}: copied image is missing.")
        elif _file_sha256(image_path) != image.get("sha256"):
            image_ok = False
            problems.append(f"{image.get('filename')}: copied image checksum does not match the manifest.")
        expected_label = _label_text(image.get("annotations") or [])
        if not label_path.is_file():
            label_ok = False
            problems.append(f"{image.get('filename')}: label file is missing.")
        elif label_path.read_text(encoding="utf-8") != expected_label:
            label_ok = False
            problems.append(f"{image.get('filename')}: label file does not match the manifest.")
    return {
        "version_id": version_id,
        "verified": not problems,
        "problems": problems,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "checks": {
            "manifest": manifest_ok,
            "images": image_ok,
            "labels": label_ok,
            "yaml": yaml_ok,
        },
    }


def _prepare(folder, project_id, project_name, dataset_id, created_by):
    database = _annotation_db(folder)
    if not database.is_file():
        preview = _empty_preview(project_id, project_name, dataset_id)
        preview["message"] = "No datasets available." if not dataset_id else "Dataset was not found."
        if dataset_id:
            raise AnnotationError("Dataset was not found.", 404)
        return preview, []
    connection = sqlite3.connect(f"file:{database.resolve().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        datasets = connection.execute(
            "SELECT * FROM datasets WHERE project_id = ? ORDER BY name, dataset_id",
            (project_id,),
        ).fetchall()
        datasets = [row for row in datasets if not is_hidden(row)]
        if not dataset_id:
            preview = _empty_preview(project_id, project_name, None)
            preview["datasets"] = [_dataset_ref(row) for row in datasets]
            preview["message"] = "Select a source dataset." if datasets else "No datasets available."
            return preview, []
        dataset = next((row for row in datasets if row["dataset_id"] == dataset_id), None)
        if dataset is None:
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
        deleted = _deleted_count(connection, image_ids)
    finally:
        connection.close()
    return _assess(folder, project_id, project_name, dataset, classes, images, annotations, deleted, datasets, created_by)


def _assess(folder, project_id, project_name, dataset, classes, images, annotations, deleted, datasets, created_by):
    class_ids = {int(row["class_id"]): row["class_name"] for row in classes}
    class_counts = {
        class_id: {"class_id": class_id, "class_name": name, "accepted": 0, "draft": 0, "rejected": 0}
        for class_id, name in class_ids.items()
    }
    counts = {name: 0 for name in ("images", "train_images", "validation_images", "test_images", "capture_images", "excluded_images", "accepted", "draft", "rejected", "deleted", "images_without_accepted")}
    counts["images"] = len(images)
    counts["deleted"] = deleted
    errors = []
    warnings = []
    invalid_annotations = []
    missing_images = []
    layout = _class_layout_problem(class_ids)
    if layout:
        errors.append(layout)
    by_image = {}
    accepted_images = set()
    for row in annotations:
        status = row["status"]
        if status in counts:
            counts[status] += 1
        if status == "accepted":
            accepted_images.add(row["image_id"])
        class_id = int(row["class_id"])
        if class_id not in class_counts:
            class_counts[class_id] = {"class_id": class_id, "class_name": row["class_name"], "accepted": 0, "draft": 0, "rejected": 0, "missing_from_dataset": True}
        if status in {"accepted", "draft", "rejected"}:
            class_counts[class_id][status] += 1
        by_image.setdefault(row["image_id"], []).append(row)
    split_names = {"train": "train_images", "valid": "validation_images", "test": "test_images", "capture": "capture_images"}
    output_names = {}
    plan = []
    included_accepted = {"train": 0, "valid": 0, "test": 0}
    for image in images:
        split = image["split"]
        counts[split_names.get(split, "excluded_images")] = counts.get(split_names.get(split, "excluded_images"), 0) + 1
        if image["image_id"] not in accepted_images:
            counts["images_without_accepted"] += 1
        rows = by_image.get(image["image_id"], [])
        included = split in OUTPUT_SPLITS
        file_problem = _image_problem(folder, image)
        if file_problem and included:
            errors.append(file_problem)
            if file_problem["code"] == "missing_image":
                missing_images.append(image["filename"])
            continue
        if file_problem and not included:
            warnings.append(file_problem)
            if file_problem["code"] == "missing_image":
                missing_images.append(image["filename"])
            continue
        if not included:
            if split == "capture":
                accepted_here = sum(row["status"] == "accepted" for row in rows)
                if accepted_here:
                    warnings.append(_finding("capture_excluded", image["filename"], f"{image['filename']}: capture image is excluded from the training dataset.", image["image_id"], None))
            else:
                warnings.append(_finding("split_excluded", image["filename"], f"{image['filename']}: split {split} is excluded from the training dataset.", image["image_id"], None))
            for row in rows:
                if row["status"] == "accepted":
                    box_problem = _annotation_problem(row, class_ids)
                    if box_problem:
                        invalid_annotations.append(box_problem)
                        warnings.append(box_problem)
            continue
        image_errors = []
        kept = []
        for row in rows:
            if row["status"] != "accepted":
                continue
            box_problem = _annotation_problem(row, class_ids)
            if box_problem:
                invalid_annotations.append(box_problem)
                image_errors.append(box_problem)
            else:
                kept.append(row)
        if image_errors:
            errors.extend(image_errors)
            continue
        output_split = OUTPUT_SPLITS[split]
        filename = image["filename"]
        key = (output_split, filename)
        if key in output_names:
            errors.append(_finding("duplicate_filename", filename, f"{filename}: another {output_split} image already uses this filename.", image["image_id"], None))
            continue
        output_names[key] = image["image_id"]
        included_accepted[split] += len(kept)
        plan.append({
            "image": image,
            "annotations": kept,
            "output_split": output_split,
            "output_image": f"images/{output_split}/{filename}",
            "output_label": f"labels/{output_split}/{Path(filename).stem}.txt",
        })
    if any(image["split"] == "capture" for image in images):
        warnings.append(_finding("capture_excluded", None, f"{counts['capture_images']} capture images are excluded from the training dataset.", None, None))
    if counts["draft"]:
        warnings.append(_finding("draft_excluded", None, f"{counts['draft']} draft annotations are excluded.", None, "draft"))
    if counts["rejected"]:
        warnings.append(_finding("rejected_excluded", None, f"{counts['rejected']} rejected annotations are excluded.", None, "rejected"))
    if counts["deleted"]:
        warnings.append(_finding("deleted_excluded", None, f"{counts['deleted']} deleted annotations are excluded.", None, None))
    if counts["images_without_accepted"]:
        warnings.append(_finding("images_without_accepted", None, f"{counts['images_without_accepted']} images have no accepted annotations.", None, None))
    if counts["test_images"] == 0:
        warnings.append(_finding("empty_test", None, "The test split has no images.", None, None))
    if included_accepted["train"] == 0:
        errors.append(_finding("empty_train", None, "The train split has no usable accepted annotations.", None, None))
    if included_accepted["valid"] == 0:
        errors.append(_finding("empty_validation", None, "The validation split has no usable accepted annotations.", None, None))
    eligible = not errors
    if not counts["images"]:
        message = "This dataset has no images."
    elif counts["accepted"] == 0:
        message = "No annotations are accepted. Draft and rejected annotations are not training labels."
    elif not eligible:
        message = "Dataset validation failed."
    else:
        message = "The dataset can be built from accepted train and validation annotations."
    preview = {
        "project_id": project_id,
        "project_name": project_name,
        "dataset_id": dataset["dataset_id"],
        "dataset_name": dataset["name"],
        "view": dataset["view"],
        "datasets": [_dataset_ref(row) for row in datasets],
        "images": counts["images"],
        "train_images": counts["train_images"],
        "validation_images": counts["validation_images"],
        "test_images": counts["test_images"],
        "capture_images": counts["capture_images"],
        "excluded_images": counts["excluded_images"],
        "accepted": counts["accepted"],
        "draft": counts["draft"],
        "rejected": counts["rejected"],
        "deleted": counts["deleted"],
        "images_without_accepted": counts["images_without_accepted"],
        "classes": sorted(class_counts.values(), key=lambda item: item["class_id"]),
        "invalid_annotations": len(invalid_annotations),
        "missing_images": len(missing_images),
        "warnings": warnings,
        "errors": errors,
        "eligible": eligible,
        "message": message,
        "written": False,
        "created_by": created_by,
    }
    return preview, plan


def _write_version(folder, destination, relative_dir, version_id, preview, plan, created_by):
    for output in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
        (destination / output).mkdir(parents=True, exist_ok=True)
    manifest_images = []
    for item in plan:
        image = item["image"]
        source = contained_path(folder, image["relative_image_path"])
        target = destination / item["output_image"]
        shutil.copy2(source, target)
        if _file_sha256(source) != _file_sha256(target):
            raise AnnotationError(f"{image['filename']}: copied image does not match the source.", 500)
        annotations = []
        for row in item["annotations"]:
            annotations.append({
                "annotation_id": row["annotation_id"],
                "image_id": row["image_id"],
                "class_id": int(row["class_id"]),
                "class_name": row["class_name"],
                "bbox_cx": float(row["bbox_cx"]),
                "bbox_cy": float(row["bbox_cy"]),
                "bbox_width": float(row["bbox_width"]),
                "bbox_height": float(row["bbox_height"]),
                "status": "accepted",
            })
        label_path = destination / item["output_label"]
        label_path.write_text(_label_text(annotations), encoding="utf-8")
        manifest_images.append({
            "image_id": image["image_id"],
            "filename": image["filename"],
            "split": image["split"],
            "output_split": item["output_split"],
            "source_image": image["relative_image_path"],
            "output_image": f"{relative_dir}/{item['output_image']}",
            "output_label": f"{relative_dir}/{item['output_label']}",
            "width": int(image["width"]),
            "height": int(image["height"]),
            "sha256": _file_sha256(target),
            "annotations": annotations,
        })
    classes = [
        {"class_id": item["class_id"], "class_name": item["class_name"]}
        for item in preview["classes"]
        if not item.get("missing_from_dataset")
    ]
    manifest = {
        "version_id": version_id,
        "project_id": preview["project_id"],
        "project_name": preview["project_name"],
        "dataset_id": preview["dataset_id"],
        "dataset_name": preview["dataset_name"],
        "created_at": now(),
        "created_by": created_by,
        "status": "completed",
        "relative_dir": relative_dir,
        "image_count": len(manifest_images),
        "annotation_count": sum(len(item["annotations"]) for item in manifest_images),
        "split_counts": {
            "train": sum(item["output_split"] == "train" for item in manifest_images),
            "val": sum(item["output_split"] == "val" for item in manifest_images),
            "test": sum(item["output_split"] == "test" for item in manifest_images),
        },
        "classes": classes,
        "images": manifest_images,
        "manifest_sha256": "",
    }
    manifest["manifest_sha256"] = _checksum(manifest)
    report = {
        "version_id": version_id,
        "project_id": preview["project_id"],
        "project_name": preview["project_name"],
        "dataset_id": preview["dataset_id"],
        "dataset_name": preview["dataset_name"],
        "created_at": manifest["created_at"],
        "created_by": created_by,
        "status": "completed",
        "relative_dir": relative_dir,
        "files": list(VERSION_FILES),
        "image_count": manifest["image_count"],
        "annotation_count": manifest["annotation_count"],
        "split_counts": manifest["split_counts"],
        "classes": classes,
        "accepted": preview["accepted"],
        "draft": preview["draft"],
        "rejected": preview["rejected"],
        "deleted": preview["deleted"],
        "warnings": preview["warnings"],
        "errors": [],
        "manifest_sha256": manifest["manifest_sha256"],
        "message": "Dataset version created. No model training was started.",
        "built": True,
    }
    _write_json(destination / "dataset_manifest.json", manifest)
    _write_json(destination / "preparation_report.json", report)
    (destination / "dataset.yaml").write_text(_yaml(classes), encoding="utf-8")


def _image_problem(folder, image):
    filename = image["filename"]
    try:
        width = int(image["width"])
        height = int(image["height"])
    except (TypeError, ValueError):
        return _finding("invalid_dimensions", filename, f"{filename}: image dimensions are not valid.", image["image_id"], None)
    if width < 1 or height < 1:
        return _finding("invalid_dimensions", filename, f"{filename}: image dimensions are not valid.", image["image_id"], None)
    try:
        path = contained_path(folder, image["relative_image_path"])
    except AnnotationError:
        return _finding("invalid_reference", filename, f"{filename}: image path is not valid.", image["image_id"], None)
    if not path.is_file():
        return _finding("missing_image", filename, f"{filename}: image file is missing.", image["image_id"], None)
    try:
        with Image.open(path) as opened:
            opened.load()
            size = opened.size
    except (UnidentifiedImageError, OSError, ValueError):
        return _finding("invalid_image", filename, f"{filename}: image file could not be opened.", image["image_id"], None)
    if size != (width, height):
        return _finding("invalid_dimensions", filename, f"{filename}: stored dimensions do not match the image file.", image["image_id"], None)
    return None


def _class_layout_problem(class_ids):
    """YOLO label ids must be 0..nc-1. Source ids are never renumbered."""
    ids = sorted(int(class_id) for class_id in class_ids)
    if ids == list(range(len(ids))):
        return None
    shown = ", ".join(str(class_id) for class_id in ids) or "none"
    return _finding(
        "class_ids_not_contiguous",
        None,
        f"Class ids {shown} are not contiguous starting at 0. Stored class ids were not changed, so the dataset was not generated.",
        None,
        None,
    )


def _annotation_problem(row, class_ids):
    filename = row["filename"]
    class_id = int(row["class_id"])
    if class_id not in class_ids:
        return _finding("unknown_class", filename, f"{filename}: class {class_id} is not in this dataset.", row["image_id"], row["annotation_id"])
    try:
        validate_box(row["bbox_cx"], row["bbox_cy"], row["bbox_width"], row["bbox_height"])
    except AnnotationError as exc:
        return _finding("invalid_box", filename, f"{filename}: {exc.message}", row["image_id"], row["annotation_id"])
    return None


def _deleted_count(connection, image_ids):
    if not image_ids:
        return 0
    marks = ",".join("?" for _item in image_ids)
    row = connection.execute(
        f"SELECT COUNT(DISTINCT annotation_id) FROM annotation_revisions WHERE action = 'deleted' AND image_id IN ({marks})",
        image_ids,
    ).fetchone()
    return int(row[0])


def _remove_incomplete(destination, created):
    if not created:
        return
    parent = destination.parent
    shutil.rmtree(destination, ignore_errors=True)
    if parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()


def _annotation_db(folder):
    root = Path(folder).resolve()
    path = (root / "tools" / "tool_001" / "annotations.db").resolve()
    if root != path and root not in path.parents:
        raise AnnotationError("Annotation path is outside the project.", 400)
    return path


def _versions_root(folder):
    try:
        return contained_path(folder, "tools/tool_001/training_datasets")
    except AnnotationError:
        return None


def _version_file(folder, version_id, name):
    return contained_path(folder, f"tools/tool_001/training_datasets/{version_id}/{name}")


def _read_manifest(folder, version_id):
    try:
        path = _version_file(folder, version_id, "dataset_manifest.json")
    except AnnotationError:
        return None
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def _require_manifest(folder, project_id, version_id):
    manifest = _read_manifest(folder, version_id)
    if manifest is None or manifest.get("project_id") != project_id:
        raise AnnotationError("Training dataset version was not found.", 404)
    return manifest


def _read_json(path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _version_summary(manifest):
    return {
        "version_id": manifest.get("version_id"),
        "dataset_id": manifest.get("dataset_id"),
        "dataset_name": manifest.get("dataset_name"),
        "project_id": manifest.get("project_id"),
        "created_at": manifest.get("created_at"),
        "created_by": manifest.get("created_by"),
        "status": manifest.get("status"),
        "relative_dir": manifest.get("relative_dir"),
        "image_count": manifest.get("image_count"),
        "annotation_count": manifest.get("annotation_count"),
        "split_counts": manifest.get("split_counts"),
        "manifest_sha256": manifest.get("manifest_sha256"),
    }


def _label_text(annotations):
    lines = [
        f"{int(item['class_id'])} {float(item['bbox_cx']):.6f} {float(item['bbox_cy']):.6f} {float(item['bbox_width']):.6f} {float(item['bbox_height']):.6f}"
        for item in annotations
    ]
    return ("\n".join(lines) + ("\n" if lines else ""))


def _yaml(classes):
    lines = [
        "path: .",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(classes)}",
        "names:",
    ]
    for item in classes:
        name = str(item["class_name"]).replace("'", "''")
        lines.append(f"  {int(item['class_id'])}: '{name}'")
    lines.append("")
    return "\n".join(lines)


def _checksum(manifest):
    body = dict(manifest)
    body["manifest_sha256"] = ""
    encoded = json.dumps(body, indent=2, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _finding(code, filename, message, image_id, annotation_id):
    return {"code": code, "filename": filename, "image_id": image_id, "annotation_id": annotation_id, "message": message}


def _dataset_ref(row):
    return {"dataset_id": row["dataset_id"], "name": row["name"], "view": row["view"]}


def _empty_preview(project_id, project_name, dataset_id):
    return {
        "project_id": project_id,
        "project_name": project_name,
        "dataset_id": dataset_id,
        "dataset_name": None,
        "datasets": [],
        "images": 0,
        "train_images": 0,
        "validation_images": 0,
        "test_images": 0,
        "capture_images": 0,
        "excluded_images": 0,
        "accepted": 0,
        "draft": 0,
        "rejected": 0,
        "deleted": 0,
        "images_without_accepted": 0,
        "classes": [],
        "invalid_annotations": 0,
        "missing_images": 0,
        "warnings": [],
        "errors": [],
        "eligible": False,
        "message": "No datasets available.",
        "written": False,
    }


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
