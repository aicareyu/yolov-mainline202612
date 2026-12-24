"""Import job lifecycle.

uploading -> scanning -> ready -> importing -> completed
A job can also become failed, cancelled, or interrupted. An interrupted job
continues with resume_import(). Nothing reaches a dataset before confirm_import().
"""

import hashlib
import json
import os
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

from annotation.importing import geometry
from annotation.importing.archive import extract_zip, is_ignored, safe_relative, staged_path
from annotation.importing.limits import load_limits
from annotation.importing.scan import Scan
from annotation.store import (
    AnnotationError,
    _connect,
    _record_revision,
    _require_dataset,
    _view,
    contained_path,
    is_hidden,
    validate_box,
)
from app_config import logger
from platform_jobs.runner import PROCESS_TOKEN, import_runner
from project_mgmt.schema import PROJECT_FILE
from project_mgmt.service import now
from project_mgmt.storage import projects_root, read_json

BATCH_IMAGES = 250
BATCH_SECONDS = 1.0  # Others can read while a batch is prepared, but not write.
GAP_SECONDS = 0.12  # Saves in close succession would leave no turn for others. SQLite looks again every 0.1 s.
STALE_SECONDS = 120
SOURCE_TYPES = {"zip", "files"}
RUNNING = {"scanning", "importing"}
# Nobody can annotate without a category. Datasets created by hand start with this one too.
DEFAULT_CLASS = "present"


class _Stopped(Exception):
    """The job no longer belongs to this worker, or its project moved."""


# Requests ------------------------------------------------------------------

def create_import(folder, project_id, username, name, source_type):
    clean = (name if isinstance(name, str) else "").strip()[:120] or "Dataset import"
    if source_type not in SOURCE_TYPES:
        raise AnnotationError("Import source must be zip or files.", 400)
    import_id = uuid.uuid4().hex
    moment = now()
    with _session(folder) as connection:
        connection.execute(
            """
            INSERT INTO import_jobs (import_id, project_id, name, source_type, status, stage, created_by, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'uploading', 'upload', ?, ?, ?)
            """,
            (import_id, project_id, clean, source_type, username, moment, moment),
        )
    (staging(import_id) / "files").mkdir(parents=True, exist_ok=True)
    return get_import(folder, project_id, import_id)


def list_imports(folder, project_id):
    connection = _connect(folder)
    try:
        rows = connection.execute(
            "SELECT * FROM import_jobs WHERE project_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 100", (project_id,)
        ).fetchall()
        return [_public(connection, _current(connection, row)) for row in rows]
    finally:
        connection.close()


def get_import(folder, project_id, import_id):
    connection = _connect(folder)
    try:
        return _public(connection, _current(connection, _require(connection, project_id, import_id)))
    finally:
        connection.close()


def list_issues(folder, project_id, import_id, severity=None, offset=0, limit=100):
    connection = _connect(folder)
    try:
        _require(connection, project_id, import_id)
        where, values = "import_id = ?", [import_id]
        if severity in ("error", "warning", "info"):
            where += " AND severity = ?"
            values.append(severity)
        total = connection.execute(f"SELECT COUNT(*) FROM import_issues WHERE {where}", values).fetchone()[0]
        rows = connection.execute(
            f"SELECT * FROM import_issues WHERE {where} ORDER BY issue_id LIMIT ? OFFSET ?", (*values, limit, offset)
        ).fetchall()
        return {"total": total, "issues": [_issue(row) for row in rows]}
    finally:
        connection.close()


def store_archive(folder, project_id, import_id, stream):
    """Stream a ZIP body to disk. The archive is not opened here."""
    _uploading(folder, project_id, import_id, "zip")
    limits = load_limits()
    target = staging(import_id) / "archive.zip"
    size = _write_stream(stream, target, limits.upload_bytes)
    if not size:
        target.unlink(missing_ok=True)
        raise AnnotationError("The archive is empty.", 400)
    with _session(folder) as connection:
        _touch_upload(connection, import_id, 1, size)
    return get_import(folder, project_id, import_id)


def store_files(folder, project_id, import_id, uploads):
    """Save one batch of (relative path, file object). Sending a batch again replaces it."""
    job = _uploading(folder, project_id, import_id, "files")
    limits = load_limits()
    root = staging(import_id) / "files"
    files, size = job["uploaded_files"], job["uploaded_bytes"]
    # Check every name first so one bad path does not leave half a batch behind.
    planned = [(safe_relative(name), upload) for name, upload in uploads]
    for relative, upload in planned:
        if is_ignored(relative):
            continue
        target = staged_path(root, relative)
        previous = target.stat().st_size if target.is_file() else None
        if previous is None and files >= limits.files:
            raise AnnotationError("The upload has more files than the import limit.", 413)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            written = _write_stream(upload, target, limits.upload_bytes - size + (previous or 0))
        except (FileExistsError, NotADirectoryError, IsADirectoryError) as exc:
            raise AnnotationError(f"{relative} conflicts with another uploaded file.", 400) from exc
        files += previous is None
        size += written - (previous or 0)
    with _session(folder) as connection:
        _touch_upload(connection, import_id, files, size)
    return get_import(folder, project_id, import_id)


def start_scan(folder, project_id, import_id):
    job = _uploading(folder, project_id, import_id)
    if not job["uploaded_files"]:
        raise AnnotationError("Upload files before starting the check.", 409)
    _claim(folder, project_id, import_id, "uploading", "scanning", "scan")
    _submit(folder, project_id, import_id, _scan_job)
    return get_import(folder, project_id, import_id)


def confirm_import(folder, project_id, import_id, username, body):
    """Create or extend a dataset, then copy the checked data in the background."""
    if body.get("confirm") is not True:
        raise AnnotationError("Confirm the import before saving the dataset.", 400)
    job = get_import(folder, project_id, import_id)
    if job["status"] != "ready":
        raise AnnotationError("Only a checked import can be confirmed.", 409)
    if not job["summary"]["can_import"]:
        raise AnnotationError("This import has no usable images.", 409)
    chosen = _chosen_categories(job["summary"]["categories"], body)
    moment = now()
    with _session(folder) as connection:
        dataset_id = body.get("dataset_id")
        if dataset_id:
            if not isinstance(dataset_id, str):
                raise AnnotationError("Dataset was not found.", 404)
            if is_hidden(_require_dataset(connection, project_id, dataset_id)):
                raise AnnotationError("This dataset is archived or still being copied.", 409)
        else:
            dataset_id = _new_dataset(connection, project_id, username, body, job["summary"]["format"], moment)
        mapping = _dataset_classes(connection, dataset_id, chosen, moment)
        if not connection.execute("SELECT 1 FROM classes WHERE dataset_id = ?", (dataset_id,)).fetchone():
            raise AnnotationError("Keep or enter at least one category.", 400)
        changed = connection.execute(
            """
            UPDATE import_jobs SET status = 'importing', stage = 'commit', dataset_id = ?, options_json = ?,
                confirmed_by = ?, confirmed_at = ?, updated_at = ?, owner = ?, heartbeat_at = ?,
                progress_done = 0, progress_total = ?, error = NULL
            WHERE import_id = ? AND status = 'ready'
            """,
            (dataset_id, json.dumps({"mapping": mapping}), username, moment, moment, PROCESS_TOKEN, time.time(),
             job["summary"]["images"]["importable"], import_id),
        ).rowcount
        if not changed:
            raise AnnotationError("Only a checked import can be confirmed.", 409)
    _submit(folder, project_id, import_id, _commit_job)
    return get_import(folder, project_id, import_id)


def cancel_import(folder, project_id, import_id):
    """Discard an import that has not saved anything. Dataset rows are never removed here."""
    with _session(folder) as connection:
        job = _current(connection, _require(connection, project_id, import_id))
        if job["stage"] == "commit" or job["status"] in ("completed", "cancelled"):
            raise AnnotationError("This import has already been saved or closed.", 409)
        connection.execute(
            "UPDATE import_jobs SET status = 'cancelled', owner = NULL, updated_at = ? WHERE import_id = ?",
            (now(), import_id),
        )
    # A running check notices the change at its next step and removes the files itself.
    if not import_runner.is_active(import_id):
        _remove_staging(import_id)
    return get_import(folder, project_id, import_id)


def resume_import(folder, project_id, import_id):
    job = get_import(folder, project_id, import_id)
    if job["status"] != "interrupted":
        raise AnnotationError("Only an interrupted import can be resumed.", 409)
    if not staging(import_id).is_dir():
        raise AnnotationError("The uploaded files are no longer available. Start a new import.", 409)
    if job["stage"] == "commit":
        with _session(folder) as connection:
            if is_hidden(_require_dataset(connection, project_id, job["dataset_id"])):
                raise AnnotationError("This dataset is archived. Restore it before resuming the import.", 409)
    if job["stage"] == "scan":
        _claim(folder, project_id, import_id, "interrupted", "scanning", "scan")
        _submit(folder, project_id, import_id, _scan_job)
    else:
        _claim(folder, project_id, import_id, "interrupted", "importing", "commit")
        _submit(folder, project_id, import_id, _commit_job)
    return get_import(folder, project_id, import_id)


# Background work -----------------------------------------------------------

class _Worker:
    """Writes progress and issues for one running job and stops when it lost the job."""

    def __init__(self, folder, project_id, import_id, status, phase):
        self.folder = Path(folder)
        self.project_id = project_id
        self.import_id = import_id
        self.status = status
        self.phase = phase
        self._issues = []
        self._last = 0.0

    def issue(self, severity, code, file, detail, affected=0):
        self._issues.append((self.import_id, self.phase, severity, code, str(file), str(detail), int(affected)))
        if len(self._issues) >= 500:
            self.flush()

    def progress(self, done, total):
        if time.monotonic() - self._last < 0.5 and done < total:
            return
        self._last = time.monotonic()
        self.flush(done, total)

    def flush(self, done=None, total=None):
        self.check_project()
        with _session(self.folder) as connection:
            self.beat(connection, done, total)
            self.write_issues(connection)

    def write_issues(self, connection):
        connection.executemany(
            """
            INSERT INTO import_issues (import_id, phase, severity, code, file, detail, affected_annotations)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            self._issues,
        )
        self._issues = []

    def beat(self, connection, done=None, total=None):
        changed = connection.execute(
            """
            UPDATE import_jobs SET heartbeat_at = ?, progress_done = COALESCE(?, progress_done),
                progress_total = COALESCE(?, progress_total)
            WHERE import_id = ? AND owner = ? AND status = ?
            """,
            (time.time(), done, total, self.import_id, PROCESS_TOKEN, self.status),
        ).rowcount
        if not changed:
            raise _Stopped

    def check_project(self):
        """Opening the store would recreate a folder that was renamed or recycled, so look first."""
        try:
            if read_json(self.folder / PROJECT_FILE).get("projectId") == self.project_id:
                return
        except (OSError, ValueError, AttributeError):
            pass
        raise _Stopped

    def finish(self, status, **fields):
        self.check_project()
        names = "".join(f", {name} = ?" for name in fields)
        with _session(self.folder) as connection:
            self.beat(connection)
            self.write_issues(connection)
            connection.execute(
                f"UPDATE import_jobs SET status = ?, owner = NULL, updated_at = ?{names} WHERE import_id = ?",
                (status, now(), *fields.values(), self.import_id),
            )


def _submit(folder, project_id, import_id, function):
    status, phase = ("scanning", "scan") if function is _scan_job else ("importing", "commit")
    worker = _Worker(folder, project_id, import_id, status, phase)

    def run():
        try:
            function(worker)
        except _Stopped:
            logger.info("Import %s stopped before it finished", import_id)
            _remove_if_cancelled(worker)
        except Exception as exc:
            known = isinstance(exc, AnnotationError)
            if not known:
                logger.exception("Import %s failed", import_id)
            message = exc.message if known else "The import stopped because of an unexpected error. See the application log."
            try:
                # Saved batches are complete, so a failed save can continue where it stopped.
                worker.finish("failed" if phase == "scan" else "interrupted", error=message)
            except _Stopped:
                _remove_if_cancelled(worker)

    import_runner.submit(import_id, run)


def _scan_job(worker):
    area = staging(worker.import_id)
    limits = load_limits()
    worker.check_project()
    with _session(worker.folder) as connection:
        worker.beat(connection, 0, 0)
        connection.execute("DELETE FROM import_issues WHERE import_id = ?", (worker.import_id,))
    files = area / "files"
    archive = area / "archive.zip"
    if archive.is_file():
        shutil.rmtree(files, ignore_errors=True)
        extract_zip(archive, files, limits, worker.progress)
    database = area / "scan.db"
    database.unlink(missing_ok=True)
    summary = Scan(files, database, limits, worker.issue, worker.progress).run()
    worker.finish("ready", summary_json=json.dumps(summary), stage="confirm")
    archive.unlink(missing_ok=True)


def _commit_job(worker):
    area = staging(worker.import_id)
    worker.check_project()
    with _session(worker.folder) as connection:
        worker.beat(connection)
        connection.execute("DELETE FROM import_issues WHERE import_id = ? AND phase = 'commit'", (worker.import_id,))
        job = _require(connection, worker.project_id, worker.import_id)
        dataset_id = job["dataset_id"]
        mapping = {int(key): value for key, value in json.loads(job["options_json"])["mapping"].items()}
        classes = {row["class_id"]: row["class_name"] for row in connection.execute(
            "SELECT class_id, class_name FROM classes WHERE dataset_id = ?", (dataset_id,))}
        stems = {Path(row["filename"]).stem.lower() for row in connection.execute(
            # A removed image can be restored later, so its name stays reserved.
            "SELECT filename FROM images WHERE dataset_id = ? UNION SELECT filename FROM removed_images WHERE dataset_id = ?",
            (dataset_id, dataset_id))}
    plan = sqlite3.connect(f"{(area / 'scan.db').resolve().as_uri()}?mode=ro", uri=True)
    plan.row_factory = sqlite3.Row
    try:
        for row in plan.execute(
            "SELECT categories.category, name, COUNT(*) AS boxes FROM annotations JOIN categories USING (category) GROUP BY 1"
        ).fetchall():
            if row["category"] not in mapping:
                worker.issue("warning", "category_excluded", row["name"], "This category was left out on confirmation.", row["boxes"])
        # A batch holds the write lock, so nothing may be left that would need its own transaction.
        worker.flush()
        total = plan.execute("SELECT COUNT(*) FROM images WHERE usable = 1").fetchone()[0]
        done = last = 0
        while True:
            images = plan.execute(
                "SELECT * FROM images WHERE usable = 1 AND seq > ? ORDER BY seq LIMIT ?", (last, BATCH_IMAGES)
            ).fetchall()
            if not images:
                break
            worker.check_project()
            saved = _commit_batch(worker, job, plan, images, area / "files", dataset_id, mapping, classes, stems, done, total)
            last = images[saved - 1]["seq"]
            done += saved
            time.sleep(GAP_SECONDS)
    finally:
        plan.close()
    with _session(worker.folder) as connection:
        worker.beat(connection)
        connection.execute(
            "UPDATE datasets SET status = 'active', updated_at = ? WHERE dataset_id = ? AND status = 'importing'",
            (now(), dataset_id),
        )
    worker.finish("completed", completed_at=now(), error=None)
    _remove_staging(worker.import_id)


def _commit_batch(worker, job, plan, images, files, dataset_id, mapping, classes, stems, done, total):
    """Save images in one transaction until the time is up, and return how many. Fixed IDs make a repeat harmless."""
    connection = _connect(worker.folder)
    connection.execute("PRAGMA cache_spill = OFF")  # Otherwise a large batch locks readers out before it is saved.
    written, end = [], time.monotonic() + BATCH_SECONDS
    try:
        connection.execute("BEGIN IMMEDIATE")
        worker.beat(connection)
        for number, image in enumerate(images):
            if number and time.monotonic() > end:
                images = images[:number]
                break
            image_id = str(uuid.uuid5(uuid.UUID(worker.import_id), f"image:{image['seq']}"))
            existing = connection.execute(
                "SELECT image_id, import_id, filename FROM images WHERE dataset_id = ? AND checksum = ?",
                (dataset_id, image["checksum"]),
            ).fetchone()
            rows = plan.execute("SELECT * FROM annotations WHERE image_seq = ? ORDER BY seq", (image["seq"],)).fetchall()
            if existing:
                if existing["import_id"] != worker.import_id:
                    worker.issue(
                        "warning", "already_in_dataset", image["path"],
                        f"Already in this dataset as {existing['filename']}. The existing image and annotations were left unchanged.",
                        len(rows),
                    )
                continue
            relative = _place_image(worker, image, files, dataset_id, stems, written)
            moment = now()
            connection.execute(
                """
                INSERT INTO images (image_id, dataset_id, filename, relative_image_path, width, height, split, checksum,
                    created_at, source_name, source_image_id, import_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (image_id, dataset_id, Path(relative).name, relative, image["width"], image["height"], image["split"],
                 image["checksum"], moment, image["path"], image["source_image_id"], worker.import_id),
            )
            for row in rows:
                if row["category"] in mapping:
                    _insert_annotation(connection, worker, job, image, image_id, row, dataset_id,
                                       mapping[row["category"]], classes, moment, written)
        worker.write_issues(connection)
        worker.beat(connection, done + len(images), total)
        connection.commit()
        return len(images)
    except BaseException:
        connection.rollback()
        # Only files this batch created. Their rows were rolled back.
        for path in written:
            path.unlink(missing_ok=True)
        raise
    finally:
        connection.close()


def _place_image(worker, image, files, dataset_id, stems, written):
    from werkzeug.utils import secure_filename

    source = staged_path(files, image["path"])
    suffix = source.suffix.lower()
    stem = Path(secure_filename(source.name)).stem[:150] or "image"
    # Label files are named after the stem, so a.jpg and a.png must not share one.
    relative = f"tools/tool_001/images/{dataset_id}/{stem}{suffix}"
    present = contained_path(worker.folder, relative)
    # A crash can leave this image's own file behind without a row. That file is reused.
    if stem.lower() in stems or (present.exists() and _digest(present) != image["checksum"]):
        stem = f"{stem}-{image['checksum'][:16]}"
        relative = f"tools/tool_001/images/{dataset_id}/{stem}{suffix}"
    stems.add(stem.lower())
    target = contained_path(worker.folder, relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        try:
            os.link(source, temporary)  # Same disk: no second copy of a large dataset.
        except OSError:
            shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    written.append(target)
    return relative


def _insert_annotation(connection, worker, job, image, image_id, row, dataset_id, class_id, classes, moment, written):
    annotation_id = str(uuid.uuid5(uuid.UUID(worker.import_id), f"annotation:{row['seq']}"))
    box = validate_box(row["cx"], row["cy"], row["width"], row["height"])
    polygon = mask_relative = None
    if row["geometry"] == "polygon":
        polygon = row["shape"]
    elif row["geometry"] == "mask":
        mask_relative = f"tools/tool_001/masks/{dataset_id}/{annotation_id}.png"
        path = contained_path(worker.folder, mask_relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_mask(path, json.loads(row["shape"]), image["width"], image["height"])
        written.append(path)
    # Always a draft. Imported work is reviewed like any other annotation.
    connection.execute(
        """
        INSERT INTO annotations (annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height,
            polygon_json, mask_relative_path, status, source, created_at, updated_at,
            geometry_type, source_annotation_id, import_id, created_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', 'import', ?, ?, ?, ?, ?, ?)
        """,
        (annotation_id, image_id, class_id, classes[class_id], *box, polygon, mask_relative, moment, moment,
         row["geometry"], row["source_id"], worker.import_id, job["confirmed_by"]),
    )
    stored = connection.execute("SELECT * FROM annotations WHERE annotation_id = ?", (annotation_id,)).fetchone()
    _record_revision(connection, stored, "imported", job["confirmed_by"])


def _digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_mask(path, shape, width, height):
    from PIL import Image

    if "rle" in shape:
        mask = geometry.rle_mask(shape["rle"], width, height)
    else:
        mask = geometry.polygons_mask(shape["polygons"], width, height)
    Image.fromarray((mask * 255).astype("uint8")).save(path, format="PNG")


# Confirmation details ------------------------------------------------------

def _chosen_categories(found, body):
    """Return [(category key or None, name, source_id, supercategory)] in dataset order."""
    choices = body.get("categories")
    if not found:
        names = choices if choices is not None else [DEFAULT_CLASS]
        if not isinstance(names, list):
            raise AnnotationError("Categories must be a list of names.", 400)
        return [(None, name, None, None) for name in dict.fromkeys(_class_name(item) for item in names)]
    if choices is None:
        choices = [{"category": item["category"], "include": not item["suggest_skip"]} for item in found]
    by_key = {item["category"]: item for item in found}
    chosen = []
    if not isinstance(choices, list) or any(
        not isinstance(item, dict) or type(item.get("category")) is not int for item in choices
    ):
        raise AnnotationError("Category choices are not valid.", 400)
    if sorted(item["category"] for item in choices) != sorted(by_key):
        raise AnnotationError("Choose what to do with every category exactly once.", 400)
    for choice in choices:
        item = by_key[choice["category"]]
        if type(choice.get("include")) is not bool:
            raise AnnotationError("Category choices are not valid.", 400)
        if choice["include"]:
            chosen.append((item["category"], _class_name(choice.get("name") or item["name"]), item["source_id"], item["supercategory"]))
    return chosen


def _class_name(value):
    text = value.strip() if isinstance(value, str) else ""
    if not text or len(text) > 80 or any(ord(character) < 32 for character in text):
        raise AnnotationError("A category name must have 1 to 80 characters.", 400)
    return text


def _new_dataset(connection, project_id, username, body, kind, moment):
    name = body.get("name")
    name = name.strip() if isinstance(name, str) else ""
    if not name or len(name) > 80 or "/" in name or "\\" in name or ".." in name:
        raise AnnotationError("Enter a dataset name.", 400)
    description = body.get("description")
    description = description.strip()[:2000] if isinstance(description, str) else ""
    view = _view(body.get("view") or "GENERAL")
    if connection.execute("SELECT 1 FROM datasets WHERE project_id = ? AND name = ?", (project_id, name)).fetchone():
        raise AnnotationError("A dataset with that name already exists in this project.", 409)
    dataset_id = str(uuid.uuid4())
    connection.execute(
        """
        INSERT INTO datasets (dataset_id, project_id, name, view, created_at, updated_at, description, status, format, created_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'importing', ?, ?)
        """,
        (dataset_id, project_id, name, view, moment, moment, description, kind, username),
    )
    return dataset_id


def _dataset_classes(connection, dataset_id, chosen, moment):
    """Match categories by name and append new ones. Existing class IDs never change."""
    existing = {row["class_name"]: row["class_id"] for row in connection.execute(
        "SELECT class_id, class_name FROM classes WHERE dataset_id = ?", (dataset_id,))}
    following = max(existing.values(), default=-1) + 1
    mapping = {}
    for key, name, source_id, parent in chosen:
        if name not in existing:
            connection.execute(
                "INSERT INTO classes (dataset_id, class_id, class_name, created_at, source_category_id, supercategory) VALUES (?, ?, ?, ?, ?, ?)",
                (dataset_id, following, name, moment, source_id, parent),
            )
            existing[name] = following
            following += 1
        if key is not None:
            mapping[key] = existing[name]
    return mapping


# Records and staging -------------------------------------------------------

def staging(import_id):
    """Outside the project folder, so half-finished uploads stay out of project backups."""
    return projects_root() / "_imports" / uuid.UUID(import_id).hex


def _remove_staging(import_id):
    shutil.rmtree(staging(import_id), ignore_errors=True)


def _remove_if_cancelled(worker):
    try:
        worker.check_project()
        with _session(worker.folder) as connection:
            status = _require(connection, worker.project_id, worker.import_id)["status"]
    except (_Stopped, AnnotationError):
        return
    if status == "cancelled":
        _remove_staging(worker.import_id)


class _session:
    """One write transaction on the project's annotation database."""

    def __init__(self, folder):
        self.folder = folder

    def __enter__(self):
        self.connection = _connect(self.folder)
        try:
            self.connection.execute("BEGIN IMMEDIATE")
        except BaseException:
            self.connection.close()
            raise
        return self.connection

    def __exit__(self, kind, _value, _trace):
        try:
            if kind is None:
                self.connection.commit()
            else:
                self.connection.rollback()
        finally:
            self.connection.close()


def _require(connection, project_id, import_id):
    row = connection.execute(
        "SELECT * FROM import_jobs WHERE import_id = ? AND project_id = ?", (import_id, project_id)
    ).fetchone()
    if not row:
        raise AnnotationError("Import was not found.", 404)
    return row


def _uploading(folder, project_id, import_id, source_type=None):
    connection = _connect(folder)
    try:
        row = _require(connection, project_id, import_id)
    finally:
        connection.close()
    if row["status"] != "uploading":
        raise AnnotationError("This import no longer accepts files.", 409)
    if source_type and row["source_type"] != source_type:
        raise AnnotationError("This import expects a different kind of upload.", 409)
    return row


def _touch_upload(connection, import_id, files, size):
    if not connection.execute(
        "UPDATE import_jobs SET uploaded_files = ?, uploaded_bytes = ?, updated_at = ? WHERE import_id = ? AND status = 'uploading'",
        (files, size, now(), import_id),
    ).rowcount:
        raise AnnotationError("This import no longer accepts files.", 409)


def _claim(folder, project_id, import_id, expected, status, stage):
    with _session(folder) as connection:
        _require(connection, project_id, import_id)
        if not connection.execute(
            """
            UPDATE import_jobs SET status = ?, stage = ?, owner = ?, heartbeat_at = ?, error = NULL,
                progress_done = 0, progress_total = 0, updated_at = ?
            WHERE import_id = ? AND status = ?
            """,
            (status, stage, PROCESS_TOKEN, time.time(), now(), import_id, expected),
        ).rowcount:
            raise AnnotationError("This import has already moved on.", 409)


def _current(connection, row):
    """Show a job whose worker is gone as interrupted. The update repeats the check, so a job that just finished is safe."""
    if row["status"] not in RUNNING:
        return row
    mine = row["owner"] == PROCESS_TOKEN
    if (mine and import_runner.is_active(row["import_id"])) or (
        not mine and time.time() - (row["heartbeat_at"] or 0) < STALE_SECONDS
    ):
        return row
    inside = connection.in_transaction
    connection.execute(
        """
        UPDATE import_jobs SET status = 'interrupted', owner = NULL, updated_at = ?,
            error = 'The application stopped before this finished.'
        WHERE import_id = ? AND status = ? AND owner IS ? AND heartbeat_at IS ?
        """,
        (now(), row["import_id"], row["status"], row["owner"], row["heartbeat_at"]),
    )
    if not inside:
        connection.commit()
    return _require(connection, row["project_id"], row["import_id"])


def _write_stream(stream, target, limit):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{uuid.uuid4().hex[:12]}.tmp")
    size = 0
    try:
        with open(temporary, "xb") as output:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise AnnotationError("The upload is larger than the import limit.", 413)
                output.write(chunk)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return size


def _issue(row):
    return {
        "severity": row["severity"], "code": row["code"], "file": row["file"], "detail": row["detail"],
        "affected_annotations": row["affected_annotations"],
    }


def _public(connection, row):
    counts = {"error": 0, "warning": 0, "info": 0}
    codes = []
    for item in connection.execute(
        """
        SELECT severity, code, COUNT(*) AS files, SUM(affected_annotations) AS affected
        FROM import_issues WHERE import_id = ? GROUP BY severity, code ORDER BY severity, code
        """,
        (row["import_id"],),
    ):
        counts[item["severity"]] += item["files"]
        codes.append({"severity": item["severity"], "code": item["code"], "count": item["files"], "affected_annotations": item["affected"]})
    saved = None
    if row["stage"] == "commit":
        saved = {
            "images": connection.execute("SELECT COUNT(*) FROM images WHERE import_id = ?", (row["import_id"],)).fetchone()[0],
            "annotations": connection.execute("SELECT COUNT(*) FROM annotations WHERE import_id = ?", (row["import_id"],)).fetchone()[0],
        }
    return {
        "import_id": row["import_id"], "name": row["name"], "source_type": row["source_type"], "status": row["status"],
        "stage": row["stage"], "dataset_id": row["dataset_id"], "error": row["error"],
        "progress": {"done": row["progress_done"], "total": row["progress_total"]},
        "uploaded_files": row["uploaded_files"], "uploaded_bytes": row["uploaded_bytes"],
        "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
        "issues": counts, "issue_codes": codes, "saved": saved,
        "created_by": row["created_by"], "created_at": row["created_at"],
        "confirmed_by": row["confirmed_by"], "confirmed_at": row["confirmed_at"], "completed_at": row["completed_at"],
    }
