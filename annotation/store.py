"""SQLite annotations for the open project. Paths stay relative to the project root."""

import hashlib
import io
import json
import sqlite3
import uuid
from pathlib import Path

from PIL import Image
from werkzeug.utils import secure_filename

from annotation.migrations import SchemaTooNew, migrate
from project_mgmt.service import now

VIEWS = {"LHS", "TOP", "RHS"}
GENERAL_VIEW = "GENERAL"  # A dataset that does not belong to one station camera.
SPLITS = {"train", "valid", "test", "capture"}
STATUSES = {"draft", "accepted", "rejected"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TOOL = Path("tools") / "tool_001"


class AnnotationError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def tool_root(folder):
    root = (Path(folder) / TOOL).resolve()
    folder_root = Path(folder).resolve()
    if folder_root not in root.parents:
        raise AnnotationError("Annotation path is outside the project.", 400)
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    (root / "labels").mkdir(exist_ok=True)
    (root / "masks").mkdir(exist_ok=True)
    return root


def database_path(folder):
    return tool_root(folder) / "annotations.db"


def contained_path(folder, relative):
    """Resolve a project-relative path and reject anything that escapes the project."""
    if not isinstance(relative, str) or not relative.strip():
        raise AnnotationError("Image path is not valid.", 400)
    text = relative.replace("\\", "/").strip()
    if text.startswith("/") or ".." in Path(text).parts:
        raise AnnotationError("Image path is not valid.", 400)
    folder_root = Path(folder).resolve()
    path = (folder_root / text).resolve()
    if folder_root != path and folder_root not in path.parents:
        raise AnnotationError("Image path is not valid.", 400)
    return path


def _connect(folder):
    path = database_path(folder)
    existing = path.is_file() and path.stat().st_size > 0
    connection = sqlite3.connect(path, timeout=20)  # A large import saves in between.
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        _ensure_schema(connection)
        migrate(connection, path, existing)
    except SchemaTooNew as exc:
        connection.close()
        raise AnnotationError("This project was saved by a newer version of the application.", 409) from exc
    except Exception:
        connection.close()
        raise
    return connection


def _ensure_schema(connection):
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            view TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (project_id, name)
        );
        CREATE INDEX IF NOT EXISTS idx_datasets_project ON datasets(project_id);

        CREATE TABLE IF NOT EXISTS classes (
            dataset_id TEXT NOT NULL,
            class_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (dataset_id, class_id),
            UNIQUE (dataset_id, class_name),
            FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
        );

        CREATE TABLE IF NOT EXISTS images (
            image_id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            relative_image_path TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            split TEXT NOT NULL,
            checksum TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_images_checksum
            ON images(dataset_id, checksum);
        CREATE INDEX IF NOT EXISTS idx_images_dataset ON images(dataset_id);

        CREATE TABLE IF NOT EXISTS annotations (
            annotation_id TEXT PRIMARY KEY,
            image_id TEXT NOT NULL,
            class_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            bbox_cx REAL NOT NULL,
            bbox_cy REAL NOT NULL,
            bbox_width REAL NOT NULL,
            bbox_height REAL NOT NULL,
            polygon_json TEXT,
            mask_relative_path TEXT,
            status TEXT NOT NULL,
            source TEXT NOT NULL,
            model_version TEXT,
            prompt_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (image_id) REFERENCES images(image_id)
        );
        CREATE INDEX IF NOT EXISTS idx_annotations_image ON annotations(image_id);

        CREATE TABLE IF NOT EXISTS annotation_revisions (
            revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
            annotation_id TEXT NOT NULL,
            image_id TEXT NOT NULL,
            action TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_revisions_annotation
            ON annotation_revisions(annotation_id);

        CREATE TABLE IF NOT EXISTS dataset_imports (
            import_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            source_key TEXT NOT NULL,
            source_name TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (project_id, source_key),
            FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
        );
        """
    )


def is_hidden(row):
    """For readers that open the file themselves. An older database has no status column."""
    return "status" in row.keys() and row["status"] in ("archived", "copying")


def _dataset_row(row, classes=None):
    item = {
        "dataset_id": row["dataset_id"],
        "project_id": row["project_id"],
        "name": row["name"],
        "view": row["view"],
        "description": row["description"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if classes is not None:
        item["classes"] = classes
    return item


def _class_row(row):
    return {"class_id": row["class_id"], "class_name": row["class_name"]}


def _image_row(row):
    return {
        "image_id": row["image_id"],
        "dataset_id": row["dataset_id"],
        "filename": row["filename"],
        "relative_image_path": row["relative_image_path"],
        "width": row["width"],
        "height": row["height"],
        "split": row["split"],
        "checksum": row["checksum"],
        "created_at": row["created_at"],
        "draft_count": int(row["draft_count"] or 0) if "draft_count" in row.keys() else 0,
        "accepted_count": int(row["accepted_count"] or 0) if "accepted_count" in row.keys() else 0,
        "rejected_count": int(row["rejected_count"] or 0) if "rejected_count" in row.keys() else 0,
    }


def _annotation_row(row):
    return {
        "annotation_id": row["annotation_id"],
        "image_id": row["image_id"],
        "class_id": row["class_id"],
        "class_name": row["class_name"],
        "bbox_cx": row["bbox_cx"],
        "bbox_cy": row["bbox_cy"],
        "bbox_width": row["bbox_width"],
        "bbox_height": row["bbox_height"],
        "polygon_json": row["polygon_json"],
        "mask_relative_path": row["mask_relative_path"],
        "status": row["status"],
        "source": row["source"],
        "model_version": row["model_version"],
        "prompt_json": row["prompt_json"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _classes(connection, dataset_id):
    rows = connection.execute(
        "SELECT class_id, class_name FROM classes WHERE dataset_id = ? ORDER BY class_id",
        (dataset_id,),
    ).fetchall()
    return [_class_row(row) for row in rows]


def _require_dataset(connection, project_id, dataset_id):
    row = connection.execute(
        "SELECT * FROM datasets WHERE dataset_id = ? AND project_id = ?",
        (dataset_id, project_id),
    ).fetchone()
    if not row:
        raise AnnotationError("Dataset was not found.", 404)
    return row


def _require_image(connection, project_id, image_id):
    row = connection.execute(
        """
        SELECT images.*, datasets.project_id
        FROM images JOIN datasets ON datasets.dataset_id = images.dataset_id
        WHERE images.image_id = ? AND datasets.project_id = ?
        """,
        (image_id, project_id),
    ).fetchone()
    if not row:
        raise AnnotationError("Image was not found.", 404)
    return row


def _require_annotation(connection, project_id, annotation_id):
    row = connection.execute(
        """
        SELECT annotations.*, datasets.project_id, images.dataset_id
        FROM annotations
        JOIN images ON images.image_id = annotations.image_id
        JOIN datasets ON datasets.dataset_id = images.dataset_id
        WHERE annotations.annotation_id = ? AND datasets.project_id = ?
        """,
        (annotation_id, project_id),
    ).fetchone()
    if not row:
        raise AnnotationError("Annotation was not found.", 404)
    return row


def _record_revision(connection, row, action, actor=None):
    payload = _annotation_row(row)
    # A deleted annotation can be brought back only with what its last revision holds.
    for key in ("geometry_type", "source_annotation_id", "import_id", "created_by", "needs_correction"):
        payload[key] = row[key]
    connection.execute(
        """
        INSERT INTO annotation_revisions (annotation_id, image_id, action, payload_json, created_at, actor)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (row["annotation_id"], row["image_id"], action, json.dumps(payload), now(), actor),
    )


def validate_box(cx, cy, width, height):
    try:
        cx = float(cx)
        cy = float(cy)
        width = float(width)
        height = float(height)
    except (TypeError, ValueError) as exc:
        raise AnnotationError("Bounding box coordinates are not valid.", 400) from exc
    values = (cx, cy, width, height)
    if any(value != value or value in (float("inf"), float("-inf")) for value in values):
        raise AnnotationError("Bounding box coordinates are not valid.", 400)
    if not all(0.0 <= value <= 1.0 for value in values):
        raise AnnotationError("Bounding box coordinates must be between 0 and 1.", 400)
    if width <= 0 or height <= 0:
        raise AnnotationError("Bounding box width and height must be greater than 0.", 400)
    if cx - width / 2 < -1e-6 or cx + width / 2 > 1 + 1e-6:
        raise AnnotationError("Bounding box extends outside the image.", 400)
    if cy - height / 2 < -1e-6 or cy + height / 2 > 1 + 1e-6:
        raise AnnotationError("Bounding box extends outside the image.", 400)
    return cx, cy, width, height


def _split(value):
    text = (value or "capture").strip().lower()
    if text not in SPLITS:
        raise AnnotationError("Split must be train, valid, test, or capture.", 400)
    return text


def _view(value):
    text = (value or "").strip().upper()
    if text not in VIEWS and text != GENERAL_VIEW:
        raise AnnotationError("View must be LHS, TOP, RHS, or GENERAL.", 400)
    return text


def list_datasets(folder, project_id):
    """Datasets that can be worked on. Archived ones and unfinished copies are left out."""
    connection = _connect(folder)
    try:
        rows = connection.execute(
            "SELECT * FROM datasets WHERE project_id = ? AND status NOT IN ('archived', 'copying') ORDER BY created_at",
            (project_id,),
        ).fetchall()
        items = []
        for row in rows:
            items.append(_dataset_row(row, _classes(connection, row["dataset_id"])))
        return items
    finally:
        connection.close()


def create_dataset(folder, project_id, name, view):
    clean = (name or "").strip()
    if not clean or len(clean) > 80 or "/" in clean or "\\" in clean or ".." in clean:
        raise AnnotationError("Enter a dataset name.", 400)
    camera = _view(view)
    connection = _connect(folder)
    try:
        connection.execute("BEGIN IMMEDIATE")
        taken = connection.execute(
            "SELECT 1 FROM datasets WHERE project_id = ? AND name = ?",
            (project_id, clean),
        ).fetchone()
        if taken:
            raise AnnotationError("A dataset with that name already exists in this project.", 409)
        dataset_id = str(uuid.uuid4())
        moment = now()
        connection.execute(
            """
            INSERT INTO datasets (dataset_id, project_id, name, view, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (dataset_id, project_id, clean, camera, moment, moment),
        )
        connection.execute(
            """
            INSERT INTO classes (dataset_id, class_id, class_name, created_at)
            VALUES (?, 0, 'present', ?)
            """,
            (dataset_id, moment),
        )
        connection.commit()
        row = connection.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        return _dataset_row(row, _classes(connection, dataset_id))
    except AnnotationError:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_dataset(folder, project_id, dataset_id):
    connection = _connect(folder)
    try:
        row = _require_dataset(connection, project_id, dataset_id)
        return _dataset_row(row, _classes(connection, dataset_id))
    finally:
        connection.close()


def _image_counts_query():
    return """
        SELECT images.*,
            SUM(CASE WHEN annotations.status = 'draft' THEN 1 ELSE 0 END) AS draft_count,
            SUM(CASE WHEN annotations.status = 'accepted' THEN 1 ELSE 0 END) AS accepted_count,
            SUM(CASE WHEN annotations.status = 'rejected' THEN 1 ELSE 0 END) AS rejected_count
        FROM images
        LEFT JOIN annotations ON annotations.image_id = images.image_id
    """


def list_images(folder, project_id, dataset_id):
    connection = _connect(folder)
    try:
        _require_dataset(connection, project_id, dataset_id)
        rows = connection.execute(
            _image_counts_query() + " WHERE images.dataset_id = ? GROUP BY images.image_id ORDER BY images.created_at",
            (dataset_id,),
        ).fetchall()
        return [_image_row(row) for row in rows]
    finally:
        connection.close()


def get_image(folder, project_id, image_id):
    connection = _connect(folder)
    try:
        image = _require_image(connection, project_id, image_id)
        row = connection.execute(
            _image_counts_query() + " WHERE images.image_id = ? GROUP BY images.image_id",
            (image_id,),
        ).fetchone()
        item = _image_row(row)
        item["project_id"] = image["project_id"]
        return item
    finally:
        connection.close()


def image_file(folder, project_id, image_id):
    connection = _connect(folder)
    try:
        image = _require_image(connection, project_id, image_id)
        path = contained_path(folder, image["relative_image_path"])
    finally:
        connection.close()
    if not path.is_file():
        raise AnnotationError("Image file is missing.", 404)
    return path


def register_image(folder, project_id, dataset_id, filename, data, split="capture"):
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise AnnotationError("Image file is not valid.", 400)
    camera_split = _split(split)
    safe_name = secure_filename(filename or "")
    suffix = Path(safe_name).suffix.lower()
    if not safe_name or suffix not in IMAGE_SUFFIXES:
        raise AnnotationError("Image file is not valid.", 400)
    checksum = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(data)) as opened:
            width, height = opened.size
    except Exception as exc:
        raise AnnotationError("Image file is not valid.", 400) from exc
    if width < 1 or height < 1:
        raise AnnotationError("Image file is not valid.", 400)
    connection = _connect(folder)
    try:
        connection.execute("BEGIN IMMEDIATE")
        _require_dataset(connection, project_id, dataset_id)
        existing = connection.execute(
            "SELECT image_id FROM images WHERE dataset_id = ? AND checksum = ?",
            (dataset_id, checksum),
        ).fetchone()
        if existing:
            connection.commit()
            image_id = existing["image_id"]
            duplicate = True
        else:
            image_id = str(uuid.uuid4())
            relative = f"tools/tool_001/images/{dataset_id}/{safe_name}"
            destination = contained_path(folder, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                relative = f"tools/tool_001/images/{dataset_id}/{destination.stem}-{checksum[:8]}{suffix}"
                destination = contained_path(folder, relative)
            destination.write_bytes(data)
            connection.execute(
                """
                INSERT INTO images (
                    image_id, dataset_id, filename, relative_image_path, width, height,
                    split, checksum, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (image_id, dataset_id, destination.name, relative, width, height, camera_split, checksum, now()),
            )
            connection.commit()
            duplicate = False
        if existing:
            duplicate = True
        row = connection.execute(
            _image_counts_query() + " WHERE images.image_id = ? GROUP BY images.image_id",
            (image_id,),
        ).fetchone()
        item = _image_row(row)
        item["duplicate"] = duplicate
        return item
    except AnnotationError:
        connection.rollback()
        raise
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def list_annotations(folder, project_id, image_id):
    connection = _connect(folder)
    try:
        _require_image(connection, project_id, image_id)
        rows = connection.execute(
            "SELECT * FROM annotations WHERE image_id = ? ORDER BY created_at",
            (image_id,),
        ).fetchall()
        return [_annotation_row(row) for row in rows]
    finally:
        connection.close()


def list_revisions(folder, project_id, annotation_id):
    """Return the stored revision history for one annotation. This does not change it."""
    connection = _connect(folder)
    try:
        _require_annotation(connection, project_id, annotation_id)
        rows = connection.execute(
            """
            SELECT revision_id, annotation_id, image_id, action, payload_json, created_at
            FROM annotation_revisions
            WHERE annotation_id = ?
            ORDER BY revision_id
            """,
            (annotation_id,),
        ).fetchall()
        return [
            {
                "revision_id": row["revision_id"],
                "annotation_id": row["annotation_id"],
                "image_id": row["image_id"],
                "action": row["action"],
                "payload_json": row["payload_json"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]
    finally:
        connection.close()


def _lookup_class(connection, dataset_id, class_name):
    name = (class_name or "present").strip()
    row = connection.execute(
        "SELECT class_id, class_name FROM classes WHERE dataset_id = ? AND class_name = ?",
        (dataset_id, name),
    ).fetchone()
    if not row:
        raise AnnotationError("Class is not in this dataset.", 400)
    return row


def _reject_mask_fields(body):
    """Reject segmentation fields on the manual create path. Source is not inferred from them."""
    if body.get("polygon_json") or body.get("polygon"):
        raise AnnotationError("A manual box does not include a polygon.", 400)
    if body.get("mask_relative_path") or body.get("mask"):
        raise AnnotationError("A manual box does not include a mask.", 400)
    source = body.get("source") or "manual"
    if source != "manual":
        raise AnnotationError("This phase stores manual annotations only.", 400)
    if body.get("model_version") or body.get("prompt_json") or body.get("prompt"):
        raise AnnotationError("Manual annotations do not store a segmentation model.", 400)


def _reject_box_edit_extras(body):
    """A box edit cannot replace stored segmentation or model metadata."""
    if body.get("polygon_json") or body.get("polygon"):
        raise AnnotationError("Editing a box does not replace the stored polygon.", 400)
    if body.get("mask_relative_path") or body.get("mask"):
        raise AnnotationError("Editing a box does not replace the stored mask.", 400)
    if body.get("model_version") or body.get("prompt_json") or body.get("prompt"):
        raise AnnotationError("Editing a box does not replace the stored model record.", 400)


def _sync_labels(connection, folder, image_id):
    image = connection.execute("SELECT * FROM images WHERE image_id = ?", (image_id,)).fetchone()
    accepted = connection.execute(
        """
        SELECT * FROM annotations
        WHERE image_id = ? AND status = 'accepted'
        ORDER BY created_at
        """,
        (image_id,),
    ).fetchall()
    relative = f"tools/tool_001/labels/{image['dataset_id']}/{Path(image['filename']).stem}.txt"
    path = contained_path(folder, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{row['class_id']} {row['bbox_cx']:.6f} {row['bbox_cy']:.6f} {row['bbox_width']:.6f} {row['bbox_height']:.6f}"
        for row in accepted
    ]
    path.write_text(("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8")


def create_annotation(folder, project_id, image_id, body, actor=None):
    body = body or {}
    _reject_mask_fields(body)
    cx, cy, width, height = validate_box(
        body.get("bbox_cx"), body.get("bbox_cy"), body.get("bbox_width"), body.get("bbox_height")
    )
    connection = _connect(folder)
    try:
        connection.execute("BEGIN IMMEDIATE")
        image = _require_image(connection, project_id, image_id)
        klass = _lookup_class(connection, image["dataset_id"], body.get("class_name"))
        annotation_id = str(uuid.uuid4())
        moment = now()
        connection.execute(
            """
            INSERT INTO annotations (
                annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy,
                bbox_width, bbox_height, polygon_json, mask_relative_path, status,
                source, model_version, prompt_json, created_at, updated_at, created_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'draft', 'manual', NULL, NULL, ?, ?, ?)
            """,
            (
                annotation_id, image_id, klass["class_id"], klass["class_name"],
                cx, cy, width, height, moment, moment, actor,
            ),
        )
        row = connection.execute(
            "SELECT * FROM annotations WHERE annotation_id = ?",
            (annotation_id,),
        ).fetchone()
        _record_revision(connection, row, "created", actor)
        connection.commit()
        return _annotation_row(row)
    except AnnotationError:
        connection.rollback()
        raise
    finally:
        connection.close()


def update_annotation(folder, project_id, annotation_id, body, actor=None):
    """Update the class and bounding box, then return the row to draft.

    The stored source, polygon, mask path, model version, and prompt stay as
    they were. There is no source-conversion operation. A box edit does not
    infer source from the polygon or mask, and it does not turn a SAM2 row
    into a manual row. Sending a different source fails before any write.
    The changed box is draft until an operator accepts or rejects it again.
    """
    body = body or {}
    _reject_box_edit_extras(body)
    cx, cy, width, height = validate_box(
        body.get("bbox_cx"), body.get("bbox_cy"), body.get("bbox_width"), body.get("bbox_height")
    )
    connection = _connect(folder)
    try:
        connection.execute("BEGIN IMMEDIATE")
        current = _require_annotation(connection, project_id, annotation_id)
        requested_source = body.get("source")
        if requested_source is not None and requested_source != current["source"]:
            raise AnnotationError("Editing a box does not change the annotation source.", 400)
        klass = _lookup_class(connection, current["dataset_id"], body.get("class_name") or current["class_name"])
        moment = now()
        connection.execute(
            """
            UPDATE annotations
            SET class_id = ?, class_name = ?, bbox_cx = ?, bbox_cy = ?, bbox_width = ?,
                bbox_height = ?, status = 'draft', needs_correction = 0, updated_at = ?
            WHERE annotation_id = ?
            """,
            (klass["class_id"], klass["class_name"], cx, cy, width, height, moment, annotation_id),
        )
        row = connection.execute(
            "SELECT * FROM annotations WHERE annotation_id = ?",
            (annotation_id,),
        ).fetchone()
        _record_revision(connection, row, "edited", actor)
        _sync_labels(connection, folder, row["image_id"])
        connection.commit()
        return _annotation_row(row)
    except AnnotationError:
        connection.rollback()
        raise
    finally:
        connection.close()


def _set_status(folder, project_id, annotation_id, status, actor=None):
    connection = _connect(folder)
    try:
        connection.execute("BEGIN IMMEDIATE")
        _require_annotation(connection, project_id, annotation_id)
        connection.execute(
            "UPDATE annotations SET status = ?, needs_correction = 0, updated_at = ? WHERE annotation_id = ?",
            (status, now(), annotation_id),
        )
        row = connection.execute(
            "SELECT * FROM annotations WHERE annotation_id = ?",
            (annotation_id,),
        ).fetchone()
        _record_revision(connection, row, status, actor)
        _sync_labels(connection, folder, row["image_id"])
        connection.commit()
        return _annotation_row(row)
    except AnnotationError:
        connection.rollback()
        raise
    finally:
        connection.close()


def accept_annotation(folder, project_id, annotation_id, actor=None):
    return _set_status(folder, project_id, annotation_id, "accepted", actor)


def reject_annotation(folder, project_id, annotation_id, actor=None):
    return _set_status(folder, project_id, annotation_id, "rejected", actor)


def save_mask_annotation(folder, project_id, image_id, class_name, polygon, bbox, status, prompts, model_version, mask,
                         source="sam2", actor=None):
    """Store a mask from an assistance model without changing any other annotation."""
    if status not in STATUSES:
        raise AnnotationError("Mask status must be draft, accepted, or rejected.", 400)
    points = _normalized_polygon(polygon)
    cx, cy, width, height = validate_box(
        bbox.get("bbox_cx"), bbox.get("bbox_cy"), bbox.get("bbox_width"), bbox.get("bbox_height")
    )
    connection = _connect(folder)
    try:
        connection.execute("BEGIN IMMEDIATE")
        image = _require_image(connection, project_id, image_id)
        klass = _lookup_class(connection, image["dataset_id"], class_name)
        annotation_id = str(uuid.uuid4())
        relative = f"tools/tool_001/masks/{image['dataset_id']}/{annotation_id}.png"
        mask_path = contained_path(folder, relative)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        _write_mask(mask_path, mask, int(image["width"]), int(image["height"]), points)
        moment = now()
        connection.execute(
            """
            INSERT INTO annotations (
                annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy,
                bbox_width, bbox_height, polygon_json, mask_relative_path, status,
                source, model_version, prompt_json, created_at, updated_at, created_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                annotation_id, image_id, klass["class_id"], klass["class_name"],
                cx, cy, width, height, json.dumps(points), relative, status,
                source, model_version, json.dumps(prompts), moment, moment, actor,
            ),
        )
        row = connection.execute(
            "SELECT * FROM annotations WHERE annotation_id = ?",
            (annotation_id,),
        ).fetchone()
        _record_revision(connection, row, "rejected" if status == "rejected" else "created", actor)
        if status == "accepted":
            _sync_labels(connection, folder, image_id)
        connection.commit()
        return _annotation_row(row)
    except AnnotationError:
        connection.rollback()
        raise
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _normalized_polygon(polygon):
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise AnnotationError("Segmentation polygon is not valid.", 400)
    points = []
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            raise AnnotationError("Segmentation polygon is not valid.", 400)
        try:
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError) as exc:
            raise AnnotationError("Segmentation polygon is not valid.", 400) from exc
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise AnnotationError("Segmentation polygon is outside the image.", 400)
        points.append([x, y])
    return points


def _write_mask(path, mask, width, height, polygon):
    from PIL import Image, ImageDraw
    image = Image.new("L", (width, height), 0)
    if mask is not None:
        array = np_mask(mask, width, height)
        image = Image.fromarray(array, mode="L")
    else:
        draw = ImageDraw.Draw(image)
        draw.polygon([(point[0] * width, point[1] * height) for point in polygon], fill=255)
    image.save(path, format="PNG")


def np_mask(mask, width, height):
    import numpy as np
    array = np.asarray(mask)
    if array.shape != (height, width):
        raise AnnotationError("Mask size does not match the image.", 400)
    output = np.zeros((height, width), dtype="uint8")
    output[array > 0] = 255
    return output


def delete_annotation(folder, project_id, annotation_id, actor=None):
    connection = _connect(folder)
    try:
        connection.execute("BEGIN IMMEDIATE")
        current = _require_annotation(connection, project_id, annotation_id)
        _record_revision(connection, current, "deleted", actor)
        connection.execute("DELETE FROM annotations WHERE annotation_id = ?", (annotation_id,))
        _sync_labels(connection, folder, current["image_id"])
        connection.commit()
        return {"annotation_id": annotation_id, "deleted": True}
    except AnnotationError:
        connection.rollback()
        raise
    finally:
        connection.close()
