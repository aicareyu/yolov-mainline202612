"""Publish one immutable COCO master and derive trainer files from it.

The working annotation database stays editable. A published version is a new
folder plus one management row. This module does not train, infer, or export ONNX.
"""

import hashlib
import json
import random
import shutil
import uuid
from pathlib import Path

from annotation.coco_export import _coco_annotation
from annotation.store import (
    AnnotationError,
    contained_path,
    get_dataset,
    list_annotations,
    list_images,
    validate_box,
)
from annotation.training_dataset_versions import _read, _write
from project_mgmt.service import now

SPLIT_OUTPUT = {"train": "train", "valid": "val", "test": "test"}
OUTPUT_SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}


def validate_master(folder, project_id, dataset_id, split_mode="preserve", ratios=None, seed=None):
    """Read the working dataset and report whether a version can be published."""
    report = _plan(folder, project_id, dataset_id, split_mode, ratios, seed)
    report["published"] = False
    report.pop("eligible_images", None)
    return report


def publish_master(folder, project_id, dataset_id, created_by, version_name, split_mode="preserve", ratios=None, seed=None):
    """Write a new version. Validation errors leave no version behind."""
    _version_name(version_name)
    report = _plan(folder, project_id, dataset_id, split_mode, ratios, seed)
    if report["errors"]:
        report.pop("eligible_images", None)
        error = AnnotationError(report["errors"][0]["message"], 400)
        error.preview = report
        raise error
    version_id = uuid.uuid4().hex
    relative_dir = f"tools/tool_001/coco_masters/{version_id}"
    destination = contained_path(folder, relative_dir)
    if destination.exists():
        raise AnnotationError("Dataset version already exists.", 409)
    destination.mkdir(parents=True)
    try:
        manifest = _write_version(
            folder, destination, relative_dir, version_id, version_name, created_by, report
        )
        _insert_row(folder, manifest)
    except Exception:
        _remove(destination)
        raise
    stored = get_master(folder, project_id, version_id)
    stored["message"] = "Published an immutable COCO dataset version. No training was started."
    return stored


def list_masters(folder, project_id, dataset_id=None):
    connection = _read(folder)
    if connection is None:
        return {"versions": [], "message": "No dataset versions have been published."}
    try:
        if not _has_table(connection, "coco_master_versions"):
            return {"versions": [], "message": "No dataset versions have been published."}
        query = "SELECT * FROM coco_master_versions WHERE project_id = ?"
        values = [project_id]
        if dataset_id:
            query += " AND dataset_id = ?"
            values.append(dataset_id)
        query += " ORDER BY created_at, version_id"
        rows = connection.execute(query, values).fetchall()
    finally:
        connection.close()
    versions = [_row_summary(row) for row in rows]
    return {
        "versions": versions,
        "message": "" if versions else "No dataset versions have been published.",
    }


def get_master(folder, project_id, version_id):
    manifest = _load_manifest(folder, project_id, version_id)
    return _public(manifest)


def verify_master(folder, project_id, version_id):
    manifest = _load_manifest(folder, project_id, version_id)
    problems = []
    expected = _checksum(manifest)
    if manifest.get("manifest_sha256") != expected:
        problems.append("The manifest checksum does not match its contents.")
    root = contained_path(folder, manifest["relative_dir"])
    for item in manifest.get("files") or []:
        path = root / item["path"]
        if not path.is_file():
            problems.append(f"{item['path']} is missing.")
        elif _file_sha256(path) != item["sha256"]:
            problems.append(f"{item['path']} does not match the manifest checksum.")
    for name in ("yolo/export_manifest.json", "dfine/input_reference.json"):
        path = root / name
        if not path.is_file():
            problems.append(f"{name} is missing.")
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("dataset_version_id") != manifest["version_id"]:
            problems.append(f"{name} does not reference this dataset version.")
        if document.get("manifest_sha256") != manifest.get("manifest_sha256"):
            problems.append(f"{name} does not match the dataset checksum.")
    return {
        "version_id": version_id,
        "verified": not problems,
        "problems": problems,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "status": manifest.get("status"),
    }


def _preparation(manifest, trainer_id):
    """RT-DETR reads the YOLO files, so that versions made before it can be trained too."""
    return (manifest.get("preparations") or {}).get("yolo_compatible" if trainer_id == "rtdetr" else trainer_id)


def prepare_trainer(folder, project_id, version_id, trainer_id):
    """Return the derived files for one trainer. Files are not rewritten."""
    manifest = _load_manifest(folder, project_id, version_id)
    verification = verify_master(folder, project_id, version_id)
    if not verification["verified"]:
        raise AnnotationError(verification["problems"][0], 400)
    prepared = _preparation(manifest, trainer_id)
    if not prepared:
        raise AnnotationError("Trainer preparation is not available for this version.", 400)
    return {
        "dataset_id": manifest["dataset_id"],
        "dataset_version_id": manifest["version_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "trainer_id": trainer_id,
        "prepared": prepared,
        "rewritten": False,
        "execution_available": False,
    }


def reject_edit(folder, project_id, version_id):
    get_master(folder, project_id, version_id)
    raise AnnotationError("A published dataset version cannot be edited. Create a new version.", 409)


def published_details(folder, project_id, version_id):
    """Return a published master, or None when the id belongs to another version store."""
    try:
        manifest = _load_manifest(folder, project_id, version_id)
    except AnnotationError as exc:
        if exc.status == 404:
            return None
        raise
    return _public(manifest)


def published_checksum(folder, project_id, version_id):
    details = published_details(folder, project_id, version_id)
    if details is None:
        return None
    return details.get("manifest_sha256") or ""


def _plan(folder, project_id, dataset_id, split_mode, ratios, seed):
    errors = []
    warnings = []
    excluded = []
    try:
        dataset = get_dataset(folder, project_id, dataset_id)
    except AnnotationError as exc:
        return _empty_report(project_id, dataset_id, [{"code": "dataset", "message": exc.message}])
    classes = dataset.get("classes") or []
    class_ids = [int(item["class_id"]) for item in classes]
    if class_ids != list(range(len(class_ids))):
        shown = ", ".join(str(item) for item in class_ids) or "none"
        errors.append({
            "code": "class_ids",
            "message": f"Class ids {shown} are not contiguous starting at 0. Stored class ids were not changed.",
        })
    class_names = {int(item["class_id"]): item["class_name"] for item in classes}
    images = list_images(folder, project_id, dataset_id)
    if not images:
        errors.append({"code": "empty", "message": "The dataset has no images."})
    seen_ids = set()
    eligible = []
    for image in images:
        image_id = image["image_id"]
        if image_id in seen_ids:
            errors.append({"code": "duplicate_image", "message": f"Image {image_id} is duplicated."})
            continue
        seen_ids.add(image_id)
        reference = _image_reference(folder, image)
        if reference["error"]:
            errors.append({"code": "image", "message": reference["error"], "image_id": image_id})
            continue
        rows = list_annotations(folder, project_id, image_id)
        accepted, image_errors, image_excluded = _accepted_rows(folder, image, rows, class_names)
        errors.extend(image_errors)
        excluded.extend(image_excluded)
        if not accepted:
            excluded.append({
                "code": "no_accepted_box",
                "image_id": image_id,
                "filename": image["filename"],
                "message": f"{image['filename']}: no accepted box is included in the master.",
            })
            continue
        eligible.append({"image": image, "annotations": accepted, "reference": reference})
    if not eligible and not any(item["code"] == "empty" for item in errors):
        errors.append({"code": "insufficient", "message": "The dataset has no accepted boxes to publish."})
    assignment, split_errors = _assign(eligible, split_mode, ratios, seed)
    errors.extend(split_errors)
    counts = {name: 0 for name in OUTPUT_SPLITS}
    for item in eligible:
        output = assignment.get(item["image"]["image_id"])
        if output in counts:
            counts[output] += 1
    if eligible and not errors:
        for name in OUTPUT_SPLITS:
            if counts[name] < 1:
                errors.append({"code": "empty_split", "message": f"The {name} split has no images."})
    return {
        "project_id": project_id,
        "dataset_id": dataset["dataset_id"],
        "dataset_name": dataset["name"],
        "view": dataset["view"],
        "classes": [{"class_id": int(item["class_id"]), "class_name": item["class_name"]} for item in classes],
        "split_mode": "seeded" if split_mode == "seeded" else "preserve",
        "ratios": _clean_ratios(ratios) if split_mode == "seeded" and not _ratio_errors(ratios) else None,
        "seed": int(seed) if split_mode == "seeded" and _seed_value(seed) is not None else None,
        "image_count": sum(counts.values()) if not errors else 0,
        "annotation_count": sum(len(item["annotations"]) for item in eligible) if not errors else 0,
        "split_counts": counts,
        "eligible_images": eligible if not errors else [],
        "assignment": assignment if not errors else {},
        "excluded": excluded,
        "warnings": warnings,
        "errors": errors,
        "eligible": not errors,
    }


def _accepted_rows(folder, image, rows, class_names):
    accepted = []
    errors = []
    excluded = []
    seen = set()
    filename = image["filename"]
    width = int(image["width"])
    height = int(image["height"])
    for row in rows:
        annotation_id = row["annotation_id"]
        if annotation_id in seen:
            errors.append({"code": "duplicate_annotation", "message": f"{filename}: annotation {annotation_id} is duplicated."})
            continue
        seen.add(annotation_id)
        status = row["status"]
        if status == "draft":
            excluded.append({"code": "draft", "message": f"{filename}: draft annotation {annotation_id} is not part of the master."})
            continue
        if status == "rejected":
            excluded.append({"code": "rejected", "message": f"{filename}: rejected annotation {annotation_id} is not part of the master."})
            continue
        if status != "accepted":
            errors.append({"code": "unsupported_status", "message": f"{filename}: annotation status {status} is not supported."})
            continue
        class_id = row["class_id"]
        try:
            class_id = int(class_id)
        except (TypeError, ValueError):
            errors.append({"code": "category", "message": f"{filename}: category id is not valid."})
            continue
        if class_id not in class_names or class_names[class_id] != row["class_name"]:
            errors.append({"code": "category", "message": f"{filename}: category {class_id} does not match the dataset class mapping."})
            continue
        try:
            validate_box(row["bbox_cx"], row["bbox_cy"], row["bbox_width"], row["bbox_height"])
        except AnnotationError as exc:
            errors.append({"code": "bbox", "message": f"{filename}: {exc.message}"})
            continue
        converted = _coco_annotation(row, folder, 1, 1, width, height, class_id)
        if converted["error"] or _segmentation_blocked(converted.get("note")):
            detail = converted["error"] or converted.get("note")
            errors.append({"code": "annotation", "message": f"{filename}: {detail}"})
            continue
        accepted.append(row)
    return accepted, errors, excluded


def _image_reference(folder, image):
    try:
        path = contained_path(folder, image["relative_image_path"])
    except AnnotationError:
        return {"error": f"{image['filename']}: image path is not valid."}
    if not path.is_file():
        return {"error": f"{image['filename']}: image file is missing."}
    digest = _file_sha256(path)
    if digest != image.get("checksum"):
        return {"error": f"{image['filename']}: image checksum does not match the annotation record."}
    return {"path": path, "sha256": digest, "error": None}


def _assign(eligible, split_mode, ratios, seed):
    errors = []
    assignment = {}
    if not eligible:
        return assignment, errors
    if split_mode == "seeded":
        errors.extend(_ratio_errors(ratios))
        parsed_seed = _seed_value(seed)
        if parsed_seed is None:
            errors.append({"code": "seed", "message": "A fixed split seed is required."})
        if errors:
            return assignment, errors
        ordered = sorted(item["image"]["image_id"] for item in eligible)
        rng = random.Random(parsed_seed)
        shuffled = list(ordered)
        rng.shuffle(shuffled)
        counts = _split_counts(len(shuffled), _clean_ratios(ratios))
        groups = {
            "train": shuffled[:counts["train"]],
            "val": shuffled[counts["train"]:counts["train"] + counts["val"]],
            "test": shuffled[counts["train"] + counts["val"]:],
        }
        for name, image_ids in groups.items():
            if not image_ids:
                errors.append({"code": "insufficient", "message": f"The dataset does not have enough images for the {name} split."})
            for image_id in image_ids:
                if image_id in assignment:
                    errors.append({"code": "overlap", "message": f"Image {image_id} was assigned to more than one split."})
                assignment[image_id] = name
        return assignment, errors
    if split_mode != "preserve":
        return assignment, [{"code": "split_mode", "message": "Split mode must be preserve or seeded."}]
    for item in eligible:
        image = item["image"]
        stored = image.get("split")
        output = SPLIT_OUTPUT.get(stored)
        if stored == "capture":
            errors.append({
                "code": "missing_split",
                "message": f"{image['filename']}: capture is not a train, validation, or test split. Choose a seeded split or set the image split before publishing.",
            })
            continue
        if output is None:
            errors.append({"code": "missing_split", "message": f"{image['filename']}: split {stored} is not a train, validation, or test split."})
            continue
        if image["image_id"] in assignment:
            errors.append({"code": "overlap", "message": f"{image['filename']}: the image is assigned to more than one split."})
        assignment[image["image_id"]] = output
    return assignment, errors


def _write_version(folder, destination, relative_dir, version_id, version_name, created_by, report):
    name = _version_name(version_name)
    for output in OUTPUT_SPLITS:
        (destination / "images" / output).mkdir(parents=True)
        (destination / "yolo" / "labels" / output).mkdir(parents=True)
    (destination / "coco").mkdir()
    (destination / "dfine").mkdir()
    documents = {output: _empty_coco(report, output) for output in OUTPUT_SPLITS}
    next_annotation = 1
    files = []
    filenames = {output: set() for output in OUTPUT_SPLITS}
    for item in sorted(report["eligible_images"], key=lambda entry: entry["image"]["image_id"]):
        image = item["image"]
        output = report["assignment"][image["image_id"]]
        filename = image["filename"]
        if filename in filenames[output]:
            raise AnnotationError(f"{filename}: another {output} image already uses this filename.", 400)
        filenames[output].add(filename)
        target = destination / "images" / output / filename
        shutil.copy2(item["reference"]["path"], target)
        if _file_sha256(target) != item["reference"]["sha256"]:
            raise AnnotationError(f"{filename}: copied image does not match the source.", 500)
        files.append({"path": f"images/{output}/{filename}", "sha256": item["reference"]["sha256"]})
        coco_image_id = len(documents[output]["images"]) + 1
        documents[output]["images"].append({
            "id": coco_image_id,
            "file_name": filename,
            "width": int(image["width"]),
            "height": int(image["height"]),
            "source_image_id": image["image_id"],
            "source_relative_path": image["relative_image_path"],
            "sha256": item["reference"]["sha256"],
        })
        label_lines = []
        for row in item["annotations"]:
            converted = _coco_annotation(
                row, folder, coco_image_id, next_annotation, int(image["width"]), int(image["height"]), int(row["class_id"])
            )
            if converted["error"] or _segmentation_blocked(converted.get("note")):
                detail = converted["error"] or converted.get("note")
                raise AnnotationError(f"{filename}: {detail}", 400)
            annotation = converted["annotation"]
            annotation["source_annotation_id"] = row["annotation_id"]
            annotation["source"] = row.get("source") or ""
            documents[output]["annotations"].append(annotation)
            label_lines.append(
                f"{int(row['class_id'])} {float(row['bbox_cx']):.6f} {float(row['bbox_cy']):.6f} "
                f"{float(row['bbox_width']):.6f} {float(row['bbox_height']):.6f}"
            )
            next_annotation += 1
        label_relative = f"yolo/labels/{output}/{Path(filename).stem}.txt"
        label_path = destination / label_relative
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        files.append({"path": label_relative, "sha256": _file_sha256(label_path)})
    for output, filename in (("train", "instances_train.json"), ("val", "instances_val.json"), ("test", "instances_test.json")):
        relative = f"coco/{filename}"
        path = destination / relative
        path.write_text(json.dumps(documents[output], indent=2, sort_keys=True), encoding="utf-8")
        files.append({"path": relative, "sha256": _file_sha256(path)})
    yaml_relative = "yolo/dataset.yaml"
    yaml_path = destination / yaml_relative
    yaml_path.write_text(_yaml(report["classes"]), encoding="utf-8")
    files.append({"path": yaml_relative, "sha256": _file_sha256(yaml_path)})
    manifest = {
        "dataset_id": report["dataset_id"],
        "version_id": version_id,
        "project_id": report["project_id"],
        "version_name": name,
        "status": "published",
        "format": "COCO",
        "coco_reference": "coco",
        "image_count": report["image_count"],
        "annotation_count": report["annotation_count"],
        "classes": report["classes"],
        "split": {
            "mode": report["split_mode"],
            "seed": report["seed"],
            "ratios": report["ratios"],
            "counts": report["split_counts"],
            "assignments": report["assignment"],
        },
        "created_at": now(),
        "created_by": created_by or "",
        "relative_dir": relative_dir,
        "files": sorted(files, key=lambda item: item["path"]),
        "excluded": report["excluded"],
        "provenance": {
            "source": "annotation-database",
            "dataset_name": report["dataset_name"],
            "view": report["view"],
        },
        "preparations": {
            "yolo_compatible": {
                "format": "YOLO detection",
                "reference": f"{relative_dir}/yolo/export_manifest.json",
                "source_version_id": version_id,
            },
            "dfine": {
                "format": "COCO",
                "reference": f"{relative_dir}/dfine/input_reference.json",
                "source_version_id": version_id,
                "separate_ground_truth": False,
            },
        },
        "manifest_sha256": "",
    }
    manifest["manifest_sha256"] = _checksum(manifest)
    (destination / "master_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    for trainer_id, filename in (
        ("yolo_compatible", "yolo/export_manifest.json"),
        ("dfine", "dfine/input_reference.json"),
    ):
        reference = {
            "trainer_id": trainer_id,
            "dataset_id": report["dataset_id"],
            "dataset_version_id": version_id,
            "manifest_sha256": manifest["manifest_sha256"],
            "class_mapping": report["classes"],
            "split": manifest["split"],
            "prepared": manifest["preparations"][trainer_id],
            "separate_ground_truth": False,
        }
        (destination / filename).write_text(json.dumps(reference, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def _insert_row(folder, manifest):
    connection = _write(folder)
    try:
        _ensure_table(connection)
        connection.execute(
            """
            INSERT INTO coco_master_versions (
                version_id, project_id, dataset_id, version_name, status, created_at,
                image_count, annotation_count, class_mapping_json, split_json,
                manifest_sha256, relative_dir
            ) VALUES (?, ?, ?, ?, 'published', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                manifest["version_id"], manifest["project_id"], manifest["dataset_id"], manifest["version_name"],
                manifest["created_at"], manifest["image_count"], manifest["annotation_count"],
                json.dumps(manifest["classes"]), json.dumps(manifest["split"]),
                manifest["manifest_sha256"], manifest["relative_dir"],
            ),
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _load_manifest(folder, project_id, version_id):
    if not isinstance(version_id, str) or not version_id.strip() or ".." in version_id or "/" in version_id:
        raise AnnotationError("Dataset version was not found.", 404)
    connection = _read(folder)
    relative = None
    if connection is not None:
        try:
            if _has_table(connection, "coco_master_versions"):
                row = connection.execute(
                    "SELECT relative_dir FROM coco_master_versions WHERE project_id = ? AND version_id = ?",
                    (project_id, version_id),
                ).fetchone()
                if row is not None:
                    relative = row["relative_dir"]
        finally:
            connection.close()
    if relative is None:
        raise AnnotationError("Dataset version was not found.", 404)
    path = contained_path(folder, f"{relative}/master_manifest.json")
    if not path.is_file():
        raise AnnotationError("Dataset manifest is missing.", 400)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("project_id") != project_id or manifest.get("version_id") != version_id:
        raise AnnotationError("Dataset version identity does not match the request.", 400)
    if manifest.get("status") != "published":
        raise AnnotationError("Dataset version is not published.", 400)
    return manifest


def _public(manifest):
    return {
        "dataset_id": manifest["dataset_id"],
        "version_id": manifest["version_id"],
        "project_id": manifest["project_id"],
        "version_name": manifest["version_name"],
        "status": "published",
        "lifecycle": "published",
        "editable": False,
        "format": "COCO",
        "image_count": manifest["image_count"],
        "annotation_count": manifest["annotation_count"],
        "classes": manifest["classes"],
        "split_counts": manifest["split"]["counts"],
        "split": manifest["split"],
        "created_at": manifest["created_at"],
        "manifest_sha256": manifest["manifest_sha256"],
        "relative_dir": manifest["relative_dir"],
        "preparations": manifest["preparations"],
        "excluded": manifest.get("excluded") or [],
        "execution_available": False,
    }


def _row_summary(row):
    return {
        "version_id": row["version_id"],
        "dataset_id": row["dataset_id"],
        "version_name": row["version_name"],
        "status": row["status"],
        "editable": False,
        "image_count": row["image_count"],
        "annotation_count": row["annotation_count"],
        "manifest_sha256": row["manifest_sha256"],
        "created_at": row["created_at"],
    }


def _empty_coco(report, output):
    return {
        "info": {
            "description": report["dataset_name"],
            "version_name": "unpublished",
            "split": output,
            "contributor": "Care Yu COCO master",
        },
        "images": [],
        "annotations": [],
        "categories": [
            {"id": item["class_id"], "name": item["class_name"], "supercategory": report["view"]}
            for item in report["classes"]
        ],
    }


def _yaml(classes):
    lines = ["train: images/train", "val: images/val", "test: images/test", "names:"]
    for item in classes:
        lines.append(f"  {int(item['class_id'])}: '{str(item['class_name']).replace(chr(39), chr(39) * 2)}'")
    lines.append("")
    return "\n".join(lines)


def _checksum(manifest):
    body = dict(manifest)
    body["manifest_sha256"] = ""
    return hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _version_name(value):
    text = str(value or "").strip()
    if not text or len(text) > 80 or "/" in text or "\\" in text or ".." in text:
        raise AnnotationError("Enter a version name.", 400)
    return text


def _ratio_errors(ratios):
    if not isinstance(ratios, dict):
        return [{"code": "ratios", "message": "Split ratios must include train, val, and test."}]
    errors = []
    values = []
    for name in OUTPUT_SPLITS:
        try:
            number = float(ratios.get(name))
        except (TypeError, ValueError):
            errors.append({"code": "ratios", "message": f"Split ratio {name} is not a number."})
            continue
        if number <= 0 or number >= 1:
            errors.append({"code": "ratios", "message": f"Split ratio {name} must be between 0 and 1."})
        values.append(number)
    if not errors and abs(sum(values) - 1.0) > 1e-6:
        errors.append({"code": "ratios", "message": "Split ratios must add up to 1."})
    return errors


def _split_counts(total, ratios):
    raw = {name: total * ratios[name] for name in OUTPUT_SPLITS}
    counts = {name: int(raw[name]) for name in OUTPUT_SPLITS}
    if total >= len(OUTPUT_SPLITS):
        for name in OUTPUT_SPLITS:
            if counts[name] < 1:
                counts[name] = 1
    remainder = total - sum(counts.values())
    order = sorted(OUTPUT_SPLITS, key=lambda name: (raw[name] - int(raw[name]), name), reverse=True)
    index = 0
    while remainder > 0:
        counts[order[index % len(order)]] += 1
        remainder -= 1
        index += 1
    while remainder < 0:
        donor = max(order, key=lambda name: (counts[name], name))
        if counts[donor] <= 1 and total >= len(OUTPUT_SPLITS):
            order = [name for name in order if name != donor]
            if not order:
                break
            continue
        counts[donor] -= 1
        remainder += 1
    return counts


def _clean_ratios(ratios):
    return {name: float(ratios[name]) for name in OUTPUT_SPLITS}


def _seed_value(seed):
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        return None
    return seed


def _segmentation_blocked(note):
    text = note or ""
    return "not valid" in text or "could not be exported" in text


def _empty_report(project_id, dataset_id, errors):
    return {
        "project_id": project_id,
        "dataset_id": dataset_id,
        "errors": errors,
        "excluded": [],
        "warnings": [],
        "eligible": False,
        "image_count": 0,
        "annotation_count": 0,
        "split_counts": {name: 0 for name in OUTPUT_SPLITS},
    }


def _ensure_table(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS coco_master_versions (
            version_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            version_name TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            image_count INTEGER NOT NULL,
            annotation_count INTEGER NOT NULL,
            class_mapping_json TEXT NOT NULL,
            split_json TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            relative_dir TEXT NOT NULL
        )
        """
    )


def _has_table(connection, name):
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def _remove(path):
    if path.is_dir():
        shutil.rmtree(path)


def job_snapshot(folder, project_id, document, checksum):
    """Fields stored on a new training job. Historical jobs are left unchanged."""
    version_id = document.get("dataset_version_id")
    published = published_details(folder, project_id, version_id)
    if published is not None:
        trainer_id = document.get("trainer_id")
        return {
            "dataset_id": published["dataset_id"],
            "dataset_version_id": published["version_id"],
            "manifest_sha256": checksum,
            "class_mapping": document.get("class_mapping"),
            "split": published["split"],
            "prepared": _preparation(published, trainer_id),
            "source": "coco_master",
        }
    from annotation.training_dataset_versions import version_details

    details = version_details(folder, project_id, version_id)
    return {
        "dataset_id": details.get("dataset_id"),
        "dataset_version_id": version_id,
        "manifest_sha256": checksum,
        "class_mapping": document.get("class_mapping"),
        "split": {
            "mode": "preserved",
            "seed": None,
            "ratios": None,
            "counts": details.get("split_counts") or {},
            "training_splits": document.get("training_splits"),
            "evaluation_split": document.get("evaluation_split") or "test",
        },
        "prepared": {
            "trainer_id": document.get("trainer_id"),
            "format": document.get("dataset_format"),
            "reference": details.get("relative_dir"),
            "source_version_id": version_id,
        },
        "source": "yolo_training_dataset",
    }
