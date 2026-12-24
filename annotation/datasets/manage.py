"""Change datasets without deleting work.

Archiving hides a dataset. Removing an image moves its row and its annotations
to removed_images and leaves the file on disk, so both can be restored.
"""

import json
from contextlib import contextmanager

from annotation.importing.jobs import _session as writing  # One write transaction. An error undoes all of it.
from annotation.store import (
    SPLITS,
    AnnotationError,
    _classes,
    _connect,
    _dataset_row,
    _require_dataset,
    _sync_labels,
    _view,
    contained_path,
)
from project_mgmt.service import now

MAX_IMAGES = 500
MAX_PAGE = 200

# One state per image. A draft anywhere means the image still needs review.
IMAGE_STATE = """
    CASE WHEN COALESCE(a.drafts, 0) > 0 THEN 'pending'
         WHEN COALESCE(a.accepted, 0) > 0 THEN 'reviewed'
         WHEN COALESCE(a.rejected, 0) > 0 THEN 'rejected'
         ELSE 'unannotated' END
"""
IMAGE_STATES = ("unannotated", "pending", "reviewed", "rejected")
# Filters for reviewing. They cut across the states: an image can wait for review and for a correction.
REVIEW_FILTERS = {
    "review": """EXISTS (SELECT 1 FROM annotations b WHERE b.image_id = images.image_id AND b.status = 'draft'
        AND NOT b.needs_correction)""",
    "correction": """(images.needs_correction OR EXISTS (SELECT 1 FROM annotations b WHERE b.image_id = images.image_id
        AND b.status = 'draft' AND b.needs_correction))""",
}
IMAGE_TOTALS = """
    SELECT annotations.image_id, SUM(status = 'draft') AS drafts, SUM(status = 'accepted') AS accepted,
           SUM(status = 'rejected') AS rejected
    FROM annotations JOIN images USING (image_id) {where} GROUP BY annotations.image_id
"""


@contextmanager
def reading(folder):
    connection = _connect(folder)
    try:
        yield connection
    finally:
        connection.close()


def record_event(connection, project_id, dataset_id, actor, action, detail=""):
    connection.execute(
        "INSERT INTO dataset_events (project_id, dataset_id, actor, action, detail, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (project_id, dataset_id, actor, action, detail, now()),
    )


def require_editable(connection, project_id, dataset_id):
    row = _require_dataset(connection, project_id, dataset_id)
    if row["status"] == "archived":
        raise AnnotationError("This dataset is archived. Restore it before changing it.", 409)
    if row["status"] == "copying":
        raise AnnotationError("This dataset is still being copied.", 409)
    return row


def require_idle(connection, dataset_id, unfinished=False):
    """Refuse a change that a running import or copy would not notice.

    `unfinished` also counts an import that stopped part way, because it keeps category IDs for resuming.
    """
    states = ("importing", "interrupted") if unfinished else ("importing",)
    marks = ",".join("?" for _state in states)
    if connection.execute(
        f"SELECT 1 FROM import_jobs WHERE dataset_id = ? AND stage = 'commit' AND status IN ({marks})", (dataset_id, *states)
    ).fetchone():
        raise AnnotationError("An import into this dataset has not finished. Finish or resume it first.", 409)
    if connection.execute(
        "SELECT 1 FROM datasets WHERE copied_from = ? AND status = 'copying'", (dataset_id,)
    ).fetchone():
        raise AnnotationError("This dataset is being copied. Wait for the copy to finish.", 409)


def clean_name(value, label="dataset"):
    text = value.strip() if isinstance(value, str) else ""
    if not text or len(text) > 80 or "/" in text or "\\" in text or ".." in text or not text.isprintable():
        raise AnnotationError(f"Enter a {label} name of up to 80 characters without slashes.", 400)
    return text


def require_free_name(connection, project_id, name, dataset_id=None):
    row = connection.execute(
        "SELECT status FROM datasets WHERE project_id = ? AND name = ? AND dataset_id != ?",
        (project_id, name, dataset_id or ""),
    ).fetchone()
    if row:
        where = "An archived dataset" if row["status"] == "archived" else "A dataset"
        raise AnnotationError(f"{where} with that name already exists in this project.", 409)


def touch(connection, dataset_id):
    connection.execute("UPDATE datasets SET updated_at = ? WHERE dataset_id = ?", (now(), dataset_id))


# Details -------------------------------------------------------------------

def public(connection, project_id, dataset_id):
    row = _require_dataset(connection, project_id, dataset_id)
    item = _dataset_row(row, _classes(connection, dataset_id))
    item.update(format=row["format"], created_by=row["created_by"], archived_at=row["archived_at"],
                copied_from=row["copied_from"])
    return item


def update_dataset(folder, project_id, dataset_id, actor, body):
    with writing(folder) as connection:
        row = require_editable(connection, project_id, dataset_id)
        values = {}
        if "name" in body:
            values["name"] = clean_name(body["name"])
            require_free_name(connection, project_id, values["name"], dataset_id)
        if "description" in body:
            if not isinstance(body["description"], str) or len(body["description"]) > 2000:
                raise AnnotationError("The description must be text of up to 2000 characters.", 400)
            values["description"] = body["description"].strip()
        if "view" in body:
            values["view"] = _view(body["view"] if isinstance(body["view"], str) else "")
        changed = {key: value for key, value in values.items() if row[key] != value}
        if changed:
            sets = ", ".join(f"{key} = ?" for key in changed)
            connection.execute(f"UPDATE datasets SET {sets} WHERE dataset_id = ?", (*changed.values(), dataset_id))
            touch(connection, dataset_id)
            detail = "; ".join(
                "description" if key == "description" else f"{key}: {row[key]} to {value}" for key, value in changed.items())
            record_event(connection, project_id, dataset_id, actor, "updated", detail)
        return public(connection, project_id, dataset_id)


def archive_dataset(folder, project_id, dataset_id, actor):
    from annotation.datasets.copying import is_copying

    with writing(folder) as connection:
        row = _require_dataset(connection, project_id, dataset_id)
        if row["status"] == "archived":
            raise AnnotationError("This dataset is already archived.", 409)
        if is_copying(dataset_id):
            raise AnnotationError("This dataset is still being copied.", 409)
        require_idle(connection, dataset_id)
        moment = now()
        connection.execute(
            "UPDATE datasets SET status = 'archived', archived_at = ?, updated_at = ? WHERE dataset_id = ?",
            (moment, moment, dataset_id),
        )
        record_event(connection, project_id, dataset_id, actor, "archived")
        return public(connection, project_id, dataset_id)


def restore_dataset(folder, project_id, dataset_id, actor):
    with writing(folder) as connection:
        row = _require_dataset(connection, project_id, dataset_id)
        if row["status"] != "archived":
            raise AnnotationError("Only an archived dataset can be restored.", 409)
        # A copy or import that never finished must not come back looking complete.
        status = "active"
        if row["copied_from"] and not row["copied_at"]:
            status = "copying"
        elif connection.execute(
            "SELECT 1 FROM import_jobs WHERE dataset_id = ? AND stage = 'commit' AND status = 'interrupted'", (dataset_id,)
        ).fetchone():
            status = "importing"
        connection.execute(
            "UPDATE datasets SET status = ?, archived_at = NULL, updated_at = ? WHERE dataset_id = ?",
            (status, now(), dataset_id),
        )
        record_event(connection, project_id, dataset_id, actor, "restored")
        return public(connection, project_id, dataset_id)


# Images --------------------------------------------------------------------

def filtered_images(dataset_id, search="", split="", state="", category=None):
    """The FROM and WHERE part that selects a dataset's images, with its values."""
    where, values = ["images.dataset_id = ?"], [dataset_id]
    if search:
        escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        where.append("images.filename LIKE ? ESCAPE '\\'")
        values.append(f"%{escaped}%")
    if split:
        if split not in SPLITS:
            raise AnnotationError("Split must be train, valid, test, or capture.", 400)
        where.append("images.split = ?")
        values.append(split)
    if state in REVIEW_FILTERS:
        where.append(REVIEW_FILTERS[state])
    elif state:
        if state not in IMAGE_STATES:
            raise AnnotationError("Image status is not valid.", 400)
        where.append(f"({IMAGE_STATE}) = ?")
        values.append(state)
    if category is not None:
        where.append("EXISTS (SELECT 1 FROM annotations b WHERE b.image_id = images.image_id AND b.class_id = ? AND b.status != 'rejected')")
        values.append(category)
    totals = IMAGE_TOTALS.format(where="WHERE images.dataset_id = ?")
    source = f"FROM images LEFT JOIN ({totals}) a ON a.image_id = images.image_id WHERE {' AND '.join(where)}"
    return source, (dataset_id, *values)


def browse_images(folder, project_id, dataset_id, offset=0, limit=60, **filters):
    """One page of images with their state. Nothing reads the image files."""
    source, values = filtered_images(dataset_id, **filters)
    with reading(folder) as connection:
        _require_dataset(connection, project_id, dataset_id)
        total = connection.execute(f"SELECT COUNT(*) {source}", values).fetchone()[0]
        rows = connection.execute(
            f"""
            SELECT images.image_id, images.filename, images.width, images.height, images.split, images.created_at,
                COALESCE(a.drafts, 0) AS draft_count, COALESCE(a.accepted, 0) AS accepted_count,
                COALESCE(a.rejected, 0) AS rejected_count, {IMAGE_STATE} AS state,
                {REVIEW_FILTERS["correction"]} AS needs_correction,
                images.needs_correction AS sent_back
            {source} ORDER BY images.filename, images.image_id LIMIT ? OFFSET ?
            """,
            (*values, min(max(limit, 1), MAX_PAGE), max(offset, 0)),
        ).fetchall()
        return {"total": total, "images": [dict(row) for row in rows]}


def _image_ids(value):
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise AnnotationError("Choose at least one image.", 400)
    unique = list(dict.fromkeys(value))
    if len(unique) > MAX_IMAGES:
        raise AnnotationError(f"Choose up to {MAX_IMAGES} images at a time.", 400)
    return unique


def set_split(folder, project_id, dataset_id, actor, image_ids, split):
    chosen = _image_ids(image_ids)
    if split not in SPLITS:
        raise AnnotationError("Split must be train, valid, test, or capture.", 400)
    marks = ",".join("?" for _item in chosen)
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        changed = connection.execute(
            f"UPDATE images SET split = ? WHERE dataset_id = ? AND split != ? AND image_id IN ({marks})",
            (split, dataset_id, split, *chosen),
        ).rowcount
        if changed:
            touch(connection, dataset_id)
            record_event(connection, project_id, dataset_id, actor, "split_changed", f"{changed} images moved to {split}")
        return {"changed": changed}


def remove_images(folder, project_id, dataset_id, actor, image_ids):
    chosen = _image_ids(image_ids)
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        require_idle(connection, dataset_id)
        moment, annotations = now(), 0
        for image_id in chosen:
            image = connection.execute(
                "SELECT * FROM images WHERE image_id = ? AND dataset_id = ?", (image_id, dataset_id)).fetchone()
            if not image:
                raise AnnotationError("An image was not found in this dataset. Nothing was removed.", 404)
            rows = connection.execute("SELECT * FROM annotations WHERE image_id = ? ORDER BY rowid", (image_id,)).fetchall()
            annotations += len(rows)
            connection.execute(
                """
                INSERT INTO removed_images (image_id, dataset_id, filename, checksum, image_json, annotations_json,
                    annotation_count, removed_by, removed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (image_id, dataset_id, image["filename"], image["checksum"], json.dumps(dict(image)),
                 json.dumps([dict(row) for row in rows]), len(rows), actor, moment),
            )
            # The label file is rebuilt from the accepted rows, so it is emptied through the same code.
            connection.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
            if any(row["status"] == "accepted" for row in rows):
                _sync_labels(connection, folder, image_id)
            connection.execute("DELETE FROM images WHERE image_id = ?", (image_id,))
        touch(connection, dataset_id)
        record_event(connection, project_id, dataset_id, actor, "images_removed",
                     f"{len(chosen)} images with {annotations} annotations")
        return {"removed": len(chosen), "annotations": annotations}


def list_removed(folder, project_id, dataset_id, offset=0, limit=60):
    with reading(folder) as connection:
        _require_dataset(connection, project_id, dataset_id)
        total = connection.execute("SELECT COUNT(*) FROM removed_images WHERE dataset_id = ?", (dataset_id,)).fetchone()[0]
        rows = connection.execute(
            """
            SELECT image_id, filename, annotation_count, removed_by, removed_at FROM removed_images
            WHERE dataset_id = ? ORDER BY removed_at DESC, filename LIMIT ? OFFSET ?
            """,
            (dataset_id, min(max(limit, 1), MAX_PAGE), max(offset, 0)),
        ).fetchall()
        return {"total": total, "images": [dict(row) for row in rows]}


def restore_images(folder, project_id, dataset_id, actor, image_ids):
    """Put removed images back. One that is in the dataset again under a new record is left out and reported."""
    chosen = _image_ids(image_ids)
    restored, skipped = 0, []
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        require_idle(connection, dataset_id)
        for image_id in chosen:
            row = connection.execute(
                "SELECT * FROM removed_images WHERE image_id = ? AND dataset_id = ?", (image_id, dataset_id)).fetchone()
            if not row:
                raise AnnotationError("An image was not found in the removed images. Nothing was restored.", 404)
            image = json.loads(row["image_json"])
            if connection.execute(
                "SELECT 1 FROM images WHERE dataset_id = ? AND checksum = ?", (dataset_id, row["checksum"])
            ).fetchone():
                skipped.append({"image_id": image_id, "filename": row["filename"], "reason": "The same image was added again."})
                continue
            if not contained_path(folder, image["relative_image_path"]).is_file():
                skipped.append({"image_id": image_id, "filename": row["filename"], "reason": "The image file is missing."})
                continue
            _insert(connection, "images", image)
            accepted = False
            for item in json.loads(row["annotations_json"]):
                _insert(connection, "annotations", item)
                accepted = accepted or item["status"] == "accepted"
            connection.execute("DELETE FROM removed_images WHERE image_id = ?", (image_id,))
            if accepted:
                _sync_labels(connection, folder, image_id)
            restored += 1
        if restored:
            touch(connection, dataset_id)
            record_event(connection, project_id, dataset_id, actor, "images_restored", f"{restored} images")
    return {"restored": restored, "skipped": skipped}


def _insert(connection, table, item):
    """Column names come from this database's own rows."""
    names = list(item)
    connection.execute(
        f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join('?' for _name in names)})", [item[name] for name in names])


# Categories ----------------------------------------------------------------

def list_categories(folder, project_id, dataset_id):
    with reading(folder) as connection:
        _require_dataset(connection, project_id, dataset_id)
        return _categories(connection, dataset_id)


def _categories(connection, dataset_id):
    removed = {}
    for row in connection.execute("SELECT annotations_json FROM removed_images WHERE dataset_id = ? AND annotation_count > 0", (dataset_id,)):
        for item in json.loads(row["annotations_json"]):
            removed[item["class_id"]] = removed.get(item["class_id"], 0) + 1
    rows = connection.execute(
        """
        SELECT classes.class_id, class_name, source_category_id, supercategory, COALESCE(total, 0) AS annotations
        FROM classes LEFT JOIN (
            SELECT annotations.class_id, COUNT(*) AS total FROM annotations JOIN images USING (image_id)
            WHERE images.dataset_id = ? GROUP BY annotations.class_id
        ) used ON used.class_id = classes.class_id
        WHERE classes.dataset_id = ? ORDER BY classes.class_id
        """,
        (dataset_id, dataset_id),
    ).fetchall()
    return [{**dict(row), "removed_annotations": removed.get(row["class_id"], 0)} for row in rows]


def _require_free_category(connection, dataset_id, name, class_id=None):
    for row in connection.execute("SELECT class_id, class_name FROM classes WHERE dataset_id = ?", (dataset_id,)):
        if row["class_id"] != class_id and row["class_name"].casefold() == name.casefold():
            raise AnnotationError(f"The category {row['class_name']} already exists.", 409)


def _require_category(connection, dataset_id, class_id):
    row = connection.execute("SELECT * FROM classes WHERE dataset_id = ? AND class_id = ?", (dataset_id, class_id)).fetchone()
    if not row:
        raise AnnotationError("Category was not found.", 404)
    return row


def add_category(folder, project_id, dataset_id, actor, name):
    clean = clean_name(name, "category")
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        require_idle(connection, dataset_id)
        _require_free_category(connection, dataset_id, clean)
        connection.execute(
            """
            INSERT INTO classes (dataset_id, class_id, class_name, created_at)
            SELECT ?, COALESCE(MAX(class_id), -1) + 1, ?, ? FROM classes WHERE dataset_id = ?
            """,
            (dataset_id, clean, now(), dataset_id),
        )
        touch(connection, dataset_id)
        record_event(connection, project_id, dataset_id, actor, "category_added", clean)
        return _categories(connection, dataset_id)


def rename_category(folder, project_id, dataset_id, actor, class_id, name):
    clean = clean_name(name, "category")
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        require_idle(connection, dataset_id)
        current = _require_category(connection, dataset_id, class_id)
        if current["class_name"] != clean:
            _require_free_category(connection, dataset_id, clean, class_id)
            connection.execute(
                "UPDATE classes SET class_name = ? WHERE dataset_id = ? AND class_id = ?", (clean, dataset_id, class_id))
            connection.execute(
                "UPDATE annotations SET class_name = ? WHERE class_id = ? AND image_id IN (SELECT image_id FROM images WHERE dataset_id = ?)",
                (clean, class_id, dataset_id),
            )
            _change_removed(connection, dataset_id, lambda item: item["class_id"] == class_id and item.update(class_name=clean))
            touch(connection, dataset_id)
            record_event(connection, project_id, dataset_id, actor, "category_renamed", f"{current['class_name']} to {clean}")
        return _categories(connection, dataset_id)


def delete_category(folder, project_id, dataset_id, actor, class_id):
    """Delete an unused category and close the gap, because published versions need IDs 0, 1, 2, and so on."""
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        require_idle(connection, dataset_id, unfinished=True)
        current = _require_category(connection, dataset_id, class_id)
        categories = _categories(connection, dataset_id)
        usage = next(item for item in categories if item["class_id"] == class_id)
        if usage["annotations"] or usage["removed_annotations"]:
            raise AnnotationError(
                f"{current['class_name']} is used by {usage['annotations']} annotations"
                f" and {usage['removed_annotations']} on removed images. Only an unused category can be deleted.", 409)
        if len(categories) == 1:
            raise AnnotationError("A dataset needs at least one category.", 409)
        images = [row["image_id"] for row in connection.execute(
            """
            SELECT DISTINCT image_id FROM annotations JOIN images USING (image_id)
            WHERE dataset_id = ? AND class_id > ? AND status = 'accepted'
            """, (dataset_id, class_id))]
        connection.execute("DELETE FROM classes WHERE dataset_id = ? AND class_id = ?", (dataset_id, class_id))
        for item in categories:
            if item["class_id"] > class_id:
                connection.execute("UPDATE classes SET class_id = class_id - 1 WHERE dataset_id = ? AND class_id = ?",
                                   (dataset_id, item["class_id"]))
        connection.execute(
            "UPDATE annotations SET class_id = class_id - 1 WHERE class_id > ? AND image_id IN (SELECT image_id FROM images WHERE dataset_id = ?)",
            (class_id, dataset_id),
        )
        _change_removed(connection, dataset_id,
                        lambda item: item["class_id"] > class_id and item.update(class_id=item["class_id"] - 1))
        touch(connection, dataset_id)
        record_event(connection, project_id, dataset_id, actor, "category_deleted", current["class_name"])
        for image_id in images:
            _sync_labels(connection, folder, image_id)
        return _categories(connection, dataset_id)


def _change_removed(connection, dataset_id, change):
    rows = connection.execute(
        "SELECT image_id, annotations_json FROM removed_images WHERE dataset_id = ? AND annotation_count > 0", (dataset_id,)).fetchall()
    for row in rows:
        items = json.loads(row["annotations_json"])
        for item in items:
            change(item)
        connection.execute("UPDATE removed_images SET annotations_json = ? WHERE image_id = ?", (json.dumps(items), row["image_id"]))
