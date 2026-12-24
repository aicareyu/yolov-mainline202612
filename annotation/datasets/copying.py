"""Copy a dataset in the background. The copy has its own rows and its own files.

Row IDs are derived from the new dataset's ID, so a copy that was cut off can
be continued without repeating finished images.
"""

import os
import shutil
import uuid
from pathlib import Path

from annotation.datasets.manage import (
    _insert,
    clean_name,
    public,
    reading,
    record_event,
    require_editable,
    require_free_name,
    require_idle,
    writing,
)
from annotation.store import AnnotationError, _record_revision, _require_dataset, _sync_labels, contained_path
from app_config import logger
from platform_jobs.runner import import_runner
from project_mgmt.schema import PROJECT_FILE
from project_mgmt.service import now
from project_mgmt.storage import read_json

BATCH = 20
FREE_BYTES = 1024 * 1024 * 1024


class _Gone(Exception):
    """The project folder moved or the copy was archived."""


def _key(dataset_id):
    return f"copy:{dataset_id}"


def is_copying(dataset_id):
    return import_runner.is_active(_key(dataset_id))


def copy_state(connection, row, images):
    if row["status"] != "copying":
        return None
    total = connection.execute("SELECT COUNT(*) FROM images WHERE dataset_id = ?", (row["copied_from"],)).fetchone()[0]
    return {"done": images, "total": total, "running": is_copying(row["dataset_id"])}


def duplicate_dataset(folder, project_id, dataset_id, actor, name):
    clean = clean_name(name)
    with writing(folder) as connection:
        source = require_editable(connection, project_id, dataset_id)
        require_idle(connection, dataset_id, unfinished=True)
        require_free_name(connection, project_id, clean)
        _require_space(connection, folder, dataset_id)
        copy_id, moment = str(uuid.uuid4()), now()
        connection.execute(
            """
            INSERT INTO datasets (dataset_id, project_id, name, view, created_at, updated_at, description, status, format,
                created_by, copied_from) VALUES (?, ?, ?, ?, ?, ?, ?, 'copying', ?, ?, ?)
            """,
            (copy_id, project_id, clean, source["view"], moment, moment, source["description"], source["format"], actor, dataset_id),
        )
        connection.execute(
            """
            INSERT INTO classes (dataset_id, class_id, class_name, created_at, source_category_id, supercategory)
            SELECT ?, class_id, class_name, ?, source_category_id, supercategory FROM classes WHERE dataset_id = ?
            """,
            (copy_id, moment, dataset_id),
        )
        record_event(connection, project_id, copy_id, actor, "copy_started", f"from {source['name']}")
        item = public(connection, project_id, copy_id)
    _submit(folder, project_id, copy_id, dataset_id, actor)
    return item


def resume_copy(folder, project_id, dataset_id, actor):
    with reading(folder) as connection:
        row = _require_dataset(connection, project_id, dataset_id)
        if row["status"] != "copying" or is_copying(dataset_id):
            raise AnnotationError("Only a copy that stopped can be continued.", 409)
        _require_space(connection, folder, row["copied_from"])
        item = public(connection, project_id, dataset_id)
    _submit(folder, project_id, dataset_id, row["copied_from"], actor)
    return item


def _require_space(connection, folder, dataset_id):
    needed = 0
    for row in connection.execute("SELECT relative_image_path FROM images WHERE dataset_id = ?", (dataset_id,)):
        try:
            needed += contained_path(folder, row["relative_image_path"]).stat().st_size
        except OSError:
            continue
    if shutil.disk_usage(folder).free < needed + FREE_BYTES:
        raise AnnotationError(f"There is not enough free disk space for a copy ({needed // 1048576} MB plus 1 GB spare).", 507)


def _submit(folder, project_id, copy_id, source_id, actor):
    def run():
        try:
            _copy(Path(folder), project_id, copy_id, source_id, actor)
        except _Gone:
            logger.info("Dataset copy %s stopped before it finished", copy_id)
        except Exception as exc:
            logger.exception("Dataset copy %s failed", copy_id)
            reason = exc.message if isinstance(exc, AnnotationError) else "See the application log."
            _check_project(Path(folder), project_id)
            with writing(folder) as connection:
                record_event(connection, project_id, copy_id, actor, "copy_stopped", reason)

    import_runner.submit(_key(copy_id), run)


def _check_project(folder, project_id):
    # Opening the store would recreate a folder that was renamed or recycled, so look first.
    try:
        if read_json(folder / PROJECT_FILE).get("projectId") == project_id:
            return
    except (OSError, ValueError, AttributeError):
        pass
    raise _Gone


def _copy(folder, project_id, copy_id, source_id, actor):
    last, missing = 0, 0
    while True:
        _check_project(folder, project_id)
        with reading(folder) as connection:
            images = [dict(row) for row in connection.execute(
                "SELECT rowid AS position, * FROM images WHERE dataset_id = ? AND rowid > ? ORDER BY rowid LIMIT ?",
                (source_id, last, BATCH))]
            present = {row[0] for row in connection.execute("SELECT image_id FROM images WHERE dataset_id = ?", (copy_id,))}
            names = {Path(row[0]).name.lower() for row in connection.execute(
                "SELECT relative_image_path FROM images WHERE dataset_id = ?", (copy_id,))}
            annotations = {image["image_id"]: [dict(row) for row in connection.execute(
                "SELECT * FROM annotations WHERE image_id = ? ORDER BY rowid", (image["image_id"],))] for image in images}
            comments = {image["image_id"]: [dict(row) for row in connection.execute(
                """SELECT dataset_id, image_id, annotation_id, kind, body, author, created_at FROM review_comments
                WHERE image_id = ? ORDER BY comment_id""", (image["image_id"],))] for image in images}
        if not images:
            break
        ready = []
        for image in images:
            last = image.pop("position")
            rows, notes = annotations[image["image_id"]], comments[image["image_id"]]
            image_id = _derived(copy_id, image["image_id"])
            if image_id in present:
                continue
            source = contained_path(folder, image["relative_image_path"])
            if not source.is_file():
                missing += 1
                continue
            name = source.name
            if name.lower() in names:
                name = f"{source.stem}-{image['checksum'][:16]}{source.suffix}"
            names.add(name.lower())
            relative = f"tools/tool_001/images/{copy_id}/{name}"
            _copy_file(source, contained_path(folder, relative))
            image.update(image_id=image_id, dataset_id=copy_id, relative_image_path=relative, filename=name, created_at=now())
            for row in rows:
                row.update(annotation_id=_derived(copy_id, row["annotation_id"]), image_id=image_id)
                if row["mask_relative_path"]:
                    mask = f"tools/tool_001/masks/{copy_id}/{row['annotation_id']}.png"
                    original = contained_path(folder, row["mask_relative_path"])
                    if original.is_file():
                        _copy_file(original, contained_path(folder, mask))
                    row["mask_relative_path"] = mask
            for note in notes:
                note.update(dataset_id=copy_id, image_id=image_id,
                            annotation_id=note["annotation_id"] and _derived(copy_id, note["annotation_id"]))
            ready.append((image, rows, notes))
        with writing(folder) as connection:
            if _require_dataset(connection, project_id, copy_id)["status"] != "copying":
                raise _Gone
            for image, rows, notes in ready:
                _insert(connection, "images", image)
                for note in notes:
                    _insert(connection, "review_comments", note)
                for row in rows:
                    _insert(connection, "annotations", row)
                    _record_revision(connection, row, "copied", actor)
                if any(row["status"] == "accepted" for row in rows):
                    _sync_labels(connection, folder, image["image_id"])
    with writing(folder) as connection:
        moment = now()
        total = connection.execute("SELECT COUNT(*) FROM images WHERE dataset_id = ?", (copy_id,)).fetchone()[0]
        connection.execute(
            "UPDATE datasets SET status = 'active', copied_at = ?, updated_at = ? WHERE dataset_id = ? AND status = 'copying'",
            (moment, moment, copy_id),
        )
        detail = f"{total} images" + (f". {missing} images had no file and were left out" if missing else "")
        record_event(connection, project_id, copy_id, actor, "copied", detail)


def _derived(copy_id, original):
    return str(uuid.uuid5(uuid.UUID(copy_id), original))


def _copy_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
