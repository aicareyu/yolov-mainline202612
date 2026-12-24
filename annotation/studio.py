"""Open one image for editing and save its changes in one transaction.

The browser chooses the ID of a new annotation, so sending the same change
twice has no effect the second time. Each annotation carries its last revision
number. A change made from an older revision is refused, so two people cannot
overwrite each other without noticing.

Any change to a shape or category returns the annotation to draft.
"""

import json
import uuid

from annotation.datasets.manage import filtered_images, reading, require_editable, writing
from annotation.reviews import clean_comment, insert_comment
from annotation.importing.geometry import GeometryError, pixel_polygon, polygons_box
from annotation.store import (
    AnnotationError,
    _annotation_row,
    _classes,
    _lookup_class,
    _record_revision,
    _require_annotation,
    _require_dataset,
    _require_image,
    _sync_labels,
    _write_mask,
    contained_path,
    validate_box,
)
from project_mgmt.service import now

MAX_CHANGES = 1000
MAX_POINTS = 5000
CONFLICT = "Someone else changed this image after you opened it. Reload the image to see the current annotations."
# action: (status, needs correction, name in the history)
STATUS_ACTIONS = {
    "accept": ("accepted", 0, "accepted"),
    "reject": ("rejected", 0, "rejected"),
    "return": ("draft", 1, "needs_correction"),
    "reopen": ("draft", 0, "reopened"),
}
BOX_KEYS = ("bbox_cx", "bbox_cy", "bbox_width", "bbox_height")


# Reading -------------------------------------------------------------------
def open_image(folder, project_id, image_id, **filters):
    """The image, its annotations and categories, and its neighbours in the filtered list."""
    with reading(folder) as connection:
        image = _require_image(connection, project_id, image_id)
        dataset = _require_dataset(connection, project_id, image["dataset_id"])
        source, values = filtered_images(dataset["dataset_id"], **filters)
        here = (image["filename"], image_id)
        # The open image may no longer match the filter, for example after its last draft was accepted.
        before = connection.execute(
            f"SELECT COUNT(*) {source} AND (images.filename, images.image_id) < (?, ?)", (*values, *here)).fetchone()[0]
        total, matches = connection.execute(
            f"SELECT COUNT(*), COALESCE(SUM(images.image_id = ?), 0) {source}", (image_id, *values)).fetchone()
        neighbours = {}
        for name, sign, order in (("previous", "<", "DESC"), ("next", ">", "ASC")):
            row = connection.execute(
                f"""SELECT images.image_id {source} AND (images.filename, images.image_id) {sign} (?, ?)
                ORDER BY images.filename {order}, images.image_id {order} LIMIT 1""", (*values, *here)).fetchone()
            neighbours[name] = row["image_id"] if row else None
        return {
            "image": {key: image[key] for key in ("image_id", "dataset_id", "filename", "width", "height", "split", "needs_correction")},
            "dataset": {key: dataset[key] for key in ("dataset_id", "name", "status")},
            "classes": _classes(connection, dataset["dataset_id"]),
            "annotations": annotations(connection, image_id),
            "position": before + 1 if matches else None,
            "total": total,
            **neighbours,
        }


def annotations(connection, image_id):
    rows = connection.execute(
        """
        SELECT annotations.*, COALESCE((SELECT MAX(revision_id) FROM annotation_revisions r
            WHERE r.annotation_id = annotations.annotation_id), 0) AS revision
        FROM annotations WHERE image_id = ? ORDER BY created_at, rowid
        """, (image_id,)).fetchall()
    return [{**_annotation_row(row), "revision": row["revision"],
             "needs_correction": bool(row["needs_correction"])} for row in rows]


def mask_file(folder, project_id, annotation_id):
    with reading(folder) as connection:
        row = _require_annotation(connection, project_id, annotation_id)
    path = contained_path(folder, row["mask_relative_path"]) if row["mask_relative_path"] else None
    if path is None or not path.is_file():
        raise AnnotationError("This annotation has no mask file.", 404)
    return path


def mask_outline(folder, project_id, annotation_id):
    """The largest outline of a stored mask, so a mask without a polygon can be edited."""
    import numpy as np
    from PIL import Image

    from annotation.sam2_engine.lifecycle import mask_to_polygon

    with Image.open(mask_file(folder, project_id, annotation_id)) as picture:
        mask = np.asarray(picture.convert("L")) > 0
    height, width = mask.shape
    points = mask_to_polygon(mask)
    if len(points) < 3:
        raise AnnotationError("This mask is too small to turn into a polygon.", 422)
    polygon = [[x / width, y / height] for x, y in points]
    covered = np.asarray(_drawn(polygon, width, height)) > 0
    lost = float((mask & ~covered).sum() / max(mask.sum(), 1))
    return {"polygon": polygon, "lost": round(lost, 4)}


def _drawn(polygon, width, height):
    from PIL import Image, ImageDraw

    canvas = Image.new("L", (width, height), 0)
    ImageDraw.Draw(canvas).polygon([(x * width, y * height) for x, y in polygon], fill=255)
    return canvas


# Saving --------------------------------------------------------------------
def apply_changes(folder, project_id, image_id, actor, changes):
    """Apply every change or none. Returns the image's annotations afterwards."""
    if not isinstance(changes, list) or not changes or not all(isinstance(item, dict) for item in changes):
        raise AnnotationError("Send at least one change.", 400)
    if len(changes) > MAX_CHANGES:
        raise AnnotationError(f"Send up to {MAX_CHANGES} changes at a time.", 400)
    written = []
    try:
        with writing(folder) as connection:
            image = _require_image(connection, project_id, image_id)
            require_editable(connection, project_id, image["dataset_id"])
            edit = _Edit(folder, connection, image, actor, written)
            if any([edit.apply(change) for change in changes]):
                _sync_labels(connection, folder, image_id)
            return annotations(connection, image_id)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise


def replace_mask(folder, project_id, image_id, actor, annotation_id, revision, candidate):
    """Give an assisted annotation a new mask from the same model. The old mask stays for undo."""
    written = []
    try:
        with writing(folder) as connection:
            image = _require_image(connection, project_id, image_id)
            require_editable(connection, project_id, image["dataset_id"])
            edit = _Edit(folder, connection, image, actor, written)
            current = edit.current(annotation_id)
            if current is None:
                raise AnnotationError("Annotation was not found.", 404)
            edit.require_fresh(annotation_id, revision)
            if current["source"] != candidate["source"]:
                raise AnnotationError("Only an annotation made by this model can get a new mask from it.", 400)
            mask = edit.new_mask(annotation_id, candidate["polygon"], candidate["mask"])
            connection.execute(
                """
                UPDATE annotations SET bbox_cx = ?, bbox_cy = ?, bbox_width = ?, bbox_height = ?, polygon_json = ?,
                    mask_relative_path = ?, model_version = ?, prompt_json = ?, status = 'draft', needs_correction = 0, updated_at = ?
                WHERE annotation_id = ?
                """,
                (*validate_box(*(candidate["bbox"][key] for key in BOX_KEYS)), json.dumps(candidate["polygon"]), mask,
                 candidate["model_version"], json.dumps(candidate["prompts"]), now(), annotation_id))
            edit.record(annotation_id, "edited")
            _sync_labels(connection, folder, image_id)
            return annotations(connection, image_id)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise


class _Edit:
    """The changes of one request to one image."""

    def __init__(self, folder, connection, image, actor, written):
        self.folder, self.connection, self.image, self.actor, self.written = folder, connection, image, actor, written

    def apply(self, change):
        """Returns False when the stored annotation already looks like this."""
        annotation_id = _annotation_id(change.get("annotation_id"))
        action = change.get("action")
        row = self.current(annotation_id)
        if action == "save":
            return self.save(annotation_id, row, change)
        if action == "delete":
            if row is None:
                if self.deleted(annotation_id):
                    return False
                raise AnnotationError(CONFLICT, 409)
            self.require_fresh(annotation_id, change.get("revision"))
            _record_revision(self.connection, row, "deleted", self.actor)
            self.connection.execute("DELETE FROM annotations WHERE annotation_id = ?", (annotation_id,))
            return True
        if action in STATUS_ACTIONS:
            if row is None:
                raise AnnotationError(CONFLICT, 409)
            status, flag, name = STATUS_ACTIONS[action]
            comment = clean_comment(change.get("comment")) if action == "return" else None
            if (row["status"], row["needs_correction"]) == (status, flag) and not comment:
                return False
            self.require_fresh(annotation_id, change.get("revision"))
            self.connection.execute(
                "UPDATE annotations SET status = ?, needs_correction = ?, updated_at = ? WHERE annotation_id = ?",
                (status, flag, now(), annotation_id))
            self.record(annotation_id, name)
            if comment:
                insert_comment(self.connection, self.image, annotation_id, self.actor, "return", comment)
            return True
        raise AnnotationError("A change must be save, delete, accept, reject, return, or reopen.", 400)

    def save(self, annotation_id, row, change):
        # An annotation that was deleted comes back with its source, model, and mask.
        base = dict(row) if row is not None else self.deleted(annotation_id)
        klass = _lookup_class(self.connection, self.image["dataset_id"], change.get("class_name") or (base or {}).get("class_name"))
        box, points, shape = self.geometry(base, change)
        if row is not None:
            same_shape = shape == _shape(base) and (points == _points(base) if points else tuple(box) == tuple(base[key] for key in BOX_KEYS))
            if same_shape and klass["class_id"] == row["class_id"]:
                return False
            self.require_fresh(annotation_id, change.get("revision"))
        mask = None
        if shape == "mask":
            mask = base["mask_relative_path"] if _shape(base) == "mask" and self.exists(base["mask_relative_path"]) else self.earlier_mask(annotation_id, None)
            if mask is None:
                raise AnnotationError("The original mask file is no longer available.", 409)
        elif points and base and (base["mask_relative_path"] or base["source"] not in ("manual", "import")):
            unchanged = points == _points(base) and base["mask_relative_path"] and self.exists(base["mask_relative_path"])
            mask = base["mask_relative_path"] if unchanged else self.earlier_mask(annotation_id, points) or self.new_mask(annotation_id, points)
        moment, polygon = now(), json.dumps(points) if points else None
        values = (klass["class_id"], klass["class_name"], *box, polygon, mask, shape, moment)
        if row is not None:
            self.connection.execute(
                """
                UPDATE annotations SET class_id = ?, class_name = ?, bbox_cx = ?, bbox_cy = ?, bbox_width = ?, bbox_height = ?,
                    polygon_json = ?, mask_relative_path = ?, geometry_type = ?, updated_at = ?, status = 'draft', needs_correction = 0
                WHERE annotation_id = ?
                """, (*values, annotation_id))
        else:
            old = base or {}
            self.connection.execute(
                """
                INSERT INTO annotations (class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height, polygon_json,
                    mask_relative_path, geometry_type, updated_at, status, annotation_id, image_id, source, model_version,
                    prompt_json, created_at, source_annotation_id, import_id, created_by, needs_correction)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (*values, annotation_id, self.image["image_id"], old.get("source") or "manual", old.get("model_version"),
                 old.get("prompt_json"), old.get("created_at") or moment, old.get("source_annotation_id"),
                 old.get("import_id"), old.get("created_by") or self.actor,
                 # Deleting and undoing must not lose what a reviewer asked for.
                 int(bool(old.get("needs_correction")) and old.get("status") == "draft")))
        self.record(annotation_id, "created" if row is None else "edited")
        return True

    def geometry(self, base, change):
        """Returns (box, polygon points or None, 'box' | 'polygon' | 'mask')."""
        given = [key for key in ("box", "polygon", "mask") if change.get(key)]
        if len(given) > 1 or (not given and base is None):
            raise AnnotationError("Send either a box or a polygon.", 400)
        if given == ["polygon"]:
            return self.polygon(change["polygon"])
        if given == ["box"]:
            if base and _shape(base) != "box":
                raise AnnotationError("This annotation has a segmentation. Change its polygon instead of its box.", 400)
            box = change["box"]
            if not isinstance(box, dict):
                raise AnnotationError("Bounding box coordinates are not valid.", 400)
            return validate_box(*(box.get(key) for key in BOX_KEYS)), None, "box"
        if given == ["mask"]:
            source = base
            if base and _shape(base) != "mask":
                source = self.earlier(base["annotation_id"], lambda item: item["mask_relative_path"] and not item["polygon_json"])
            if source is None:
                raise AnnotationError("This annotation has no earlier mask.", 400)
            return tuple(source[key] for key in BOX_KEYS), None, "mask"
        return tuple(base[key] for key in BOX_KEYS), _points(base), _shape(base)

    def polygon(self, value):
        width, height = int(self.image["width"]), int(self.image["height"])
        if not isinstance(value, list) or len(value) > MAX_POINTS:
            raise AnnotationError(f"A polygon needs 3 to {MAX_POINTS} points.", 400)
        flat = []
        for point in value:
            if not isinstance(point, list) or len(point) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, float)) for n in point):
                raise AnnotationError("Polygon points are not valid.", 400)
            flat += [point[0] * width, point[1] * height]
        try:
            box = polygons_box([pixel_polygon(flat, width, height)], width, height)
        except GeometryError as exc:
            raise AnnotationError(f"This {exc}.", 400) from exc
        return validate_box(*box), [[min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0)] for x, y in value], "polygon"

    # Stored state ----------------------------------------------------------
    def current(self, annotation_id):
        row = self.connection.execute("SELECT * FROM annotations WHERE annotation_id = ?", (annotation_id,)).fetchone()
        if row is not None and row["image_id"] != self.image["image_id"]:
            raise AnnotationError("Annotation was not found.", 404)
        return row

    def history(self, annotation_id):
        return self.connection.execute(
            "SELECT revision_id, image_id, action, payload_json FROM annotation_revisions WHERE annotation_id = ? ORDER BY revision_id DESC",
            (annotation_id,))

    def deleted(self, annotation_id):
        last = self.history(annotation_id).fetchone()
        if last is None:
            return None
        if last["action"] != "deleted" or last["image_id"] != self.image["image_id"]:
            raise AnnotationError("Annotation was not found.", 404)
        return json.loads(last["payload_json"])

    def earlier(self, annotation_id, wanted):
        for row in self.history(annotation_id):
            item = json.loads(row["payload_json"])
            if wanted(item) and self.exists(item["mask_relative_path"]):
                return item
        return None

    def earlier_mask(self, annotation_id, points):
        """The mask file this annotation had with exactly these points. None as points means a mask without a polygon."""
        item = self.earlier(annotation_id, lambda item: item["mask_relative_path"] and _points(item) == points)
        return item["mask_relative_path"] if item else None

    def exists(self, relative):
        return bool(relative) and contained_path(self.folder, relative).is_file()

    def new_mask(self, annotation_id, points, mask=None):
        # A new file each time. Earlier revisions keep pointing at theirs.
        relative = f"tools/tool_001/masks/{self.image['dataset_id']}/{annotation_id}-{uuid.uuid4().hex[:8]}.png"
        path = contained_path(self.folder, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.written.append(path)
        _write_mask(path, mask, int(self.image["width"]), int(self.image["height"]), points)
        return relative

    def require_fresh(self, annotation_id, revision):
        last = self.history(annotation_id).fetchone()
        if (last["revision_id"] if last else 0) != (revision or 0):
            raise AnnotationError(CONFLICT, 409)

    def record(self, annotation_id, action):
        _record_revision(self.connection, self.current(annotation_id), action, self.actor)


def _annotation_id(value):
    try:
        if str(uuid.UUID(value)) == value:
            return value
    except (TypeError, ValueError, AttributeError):
        pass
    raise AnnotationError("Annotation ID is not valid.", 400)


def _points(item):
    if not item["polygon_json"]:
        return None
    try:
        return [[float(point[0]), float(point[1])] for point in json.loads(item["polygon_json"])]
    except (TypeError, ValueError, IndexError):
        return None


def _shape(item):
    if _points(item):
        return "polygon"
    return "mask" if item["mask_relative_path"] else "box"
