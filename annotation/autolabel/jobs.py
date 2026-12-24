"""Annotate the remaining photos of a dataset in the background.

A person annotates some photos. Those are the samples. SAM2 then annotates every
photo that has no annotation yet, and stores drafts: a person still has to accept
them. Each photo is saved on its own, so stopping keeps what is done, and a new
start goes on with the photos that are left.

queued -> running -> completed, or failed, cancelled, interrupted.
"""

import json
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from annotation.autolabel.teach import Teacher
from annotation.datasets.manage import reading, record_event, require_editable, require_idle, touch, writing
from annotation.reviews import insert_comment
from annotation.sam2_engine import engine
from annotation.store import AnnotationError, _record_revision, _require_dataset, _write_mask, contained_path
from app_config import logger
from platform_jobs.runner import PROCESS_TOKEN, label_runner
from project_mgmt.schema import PROJECT_FILE
from project_mgmt.service import now
from project_mgmt.storage import read_json
from training.process import gpu

SOURCE = "sam2-auto"  # Stored with each annotation. Outlines that a person made with SAM2 have the source "sam2".
AUTHOR = "SAM2"
GOAL, MINIMUM, MAX_SAMPLES = 20, 3, 60
OPEN = ("queued", "running")
STALE_SECONDS, STARTING_SECONDS = 120, 5
WAITING = {"training": "Waiting until the training on the GPU ends.", "armed": "Waiting, because the camera line is armed.",
           "inspecting": "Waiting for an inspection."}

# A sample is completely the work of a person, or accepted by one.
_SAMPLES = f"""
    SELECT images.* FROM images WHERE dataset_id = ? AND NOT needs_correction
        AND EXISTS (SELECT 1 FROM annotations a WHERE a.image_id = images.image_id AND a.status != 'rejected')
        AND NOT EXISTS (SELECT 1 FROM annotations a WHERE a.image_id = images.image_id AND a.status = 'draft'
            AND (a.needs_correction OR a.source NOT IN ('manual', 'sam2')))
    ORDER BY filename, image_id
"""
_EMPTY = """
    SELECT images.* FROM images WHERE dataset_id = ? AND NOT needs_correction
        AND NOT EXISTS (SELECT 1 FROM annotations a WHERE a.image_id = images.image_id)
    ORDER BY filename, image_id
"""
# Drafts of an earlier start that nobody touched. A photo where a person changed or decided anything is left alone.
_UNTOUCHED = f"""
    SELECT images.image_id FROM images WHERE dataset_id = ? AND NOT needs_correction
        AND EXISTS (SELECT 1 FROM annotations a WHERE a.image_id = images.image_id)
        AND NOT EXISTS (SELECT 1 FROM annotations a WHERE a.image_id = images.image_id AND (a.source != '{SOURCE}' OR a.status != 'draft'
            OR (SELECT COUNT(*) FROM annotation_revisions r WHERE r.annotation_id = a.annotation_id) > 1))
"""


class _Stopped(Exception):
    """The job was cancelled, or its project or dataset is gone."""


# Requests ------------------------------------------------------------------
def overview(folder, project_id, dataset_id):
    """What the page needs to guide someone through the samples and the automatic part."""
    status = engine.status()
    with reading(folder) as connection:
        dataset = _require_dataset(connection, project_id, dataset_id)
        samples = [row["image_id"] for row in connection.execute(_SAMPLES, (dataset_id,))]
        empty = [row["image_id"] for row in connection.execute(_EMPTY, (dataset_id,))]
        images = connection.execute("SELECT COUNT(*) FROM images WHERE dataset_id = ?", (dataset_id,)).fetchone()[0]
        kinds = connection.execute(
            """
            SELECT COUNT(DISTINCT CASE WHEN a.source = 'import' AND a.status = 'draft' THEN a.image_id END) AS imported,
                COUNT(DISTINCT CASE WHEN a.source = ? THEN a.image_id END) AS automatic
            FROM annotations a JOIN images USING (image_id) WHERE dataset_id = ?
            """, (SOURCE, dataset_id)).fetchone()
        job = connection.execute(
            "SELECT * FROM autolabel_jobs WHERE dataset_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1", (dataset_id,)).fetchone()
        return {
            "dataset": {"dataset_id": dataset_id, "name": dataset["name"], "status": dataset["status"]},
            "images": images, "samples": len(samples), "remaining": len(empty), "goal": min(GOAL, images), "minimum": MINIMUM,
            "automatic": kinds["automatic"], "imported_drafts": kinds["imported"],
            "repeatable": connection.execute(f"SELECT COUNT(*) FROM ({_UNTOUCHED})", (dataset_id,)).fetchone()[0],
            "next_sample": _next_sample(connection, dataset_id, set(empty)),
            "available": status["checkpoint_present"],
            "problem": None if status["checkpoint_present"] else f"The model file {status['checkpoint']} is not installed.",
            "job": _public(_current(connection, job)) if job else None,
        }


def _next_sample(connection, dataset_id, empty):
    """Samples should cover all sides and situations, so they are spread evenly over the dataset."""
    if not empty:
        return None
    everything = [row[0] for row in connection.execute(
        "SELECT image_id FROM images WHERE dataset_id = ? ORDER BY filename, image_id", (dataset_id,))]
    count = min(GOAL, len(everything))
    spread = [everything[round(index * (len(everything) - 1) / max(count - 1, 1))] for index in range(count)]
    return next((image for image in [*spread, *everything] if image in empty), None)


def start(folder, project_id, dataset_id, actor, body):
    repeat = body.get("repeat") is True
    if not engine.status()["checkpoint_present"]:
        raise AnnotationError("The SAM2 model file is not installed.", 503)
    job_id, moment = uuid.uuid4().hex, now()
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        require_idle(connection, dataset_id)
        row = connection.execute(
            "SELECT * FROM autolabel_jobs WHERE dataset_id = ? AND status IN ('queued', 'running')", (dataset_id,)).fetchone()
        if row and not _abandoned(row):
            raise AnnotationError("SAM2 already annotates this dataset.", 409)
        samples = len(connection.execute(_SAMPLES, (dataset_id,)).fetchall())
        if samples < MINIMUM:
            raise AnnotationError(f"Annotate at least {MINIMUM} photos by hand first. There are {samples}.", 409)
        total = len(connection.execute(_EMPTY, (dataset_id,)).fetchall())
        total += len(connection.execute(_UNTOUCHED, (dataset_id,)).fetchall()) if repeat else 0
        if not total:
            raise AnnotationError("Every photo has annotations already.", 409)
        connection.execute(
            """
            INSERT INTO autolabel_jobs (job_id, project_id, dataset_id, options_json, status, progress_total, owner, heartbeat_at,
                created_by, created_at, updated_at) VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?)
            """, (job_id, project_id, dataset_id, json.dumps({"repeat": repeat}), total, PROCESS_TOKEN, time.time(), actor, moment, moment))
        if row:
            connection.execute("UPDATE autolabel_jobs SET status = 'interrupted' WHERE job_id = ?", (row["job_id"],))
    label_runner.submit(job_id, lambda: _run(Path(folder), project_id, dataset_id, job_id, actor, repeat))
    return overview(folder, project_id, dataset_id)


def cancel(folder, project_id, dataset_id):
    with writing(folder) as connection:
        _require_dataset(connection, project_id, dataset_id)
        if not connection.execute(
            "UPDATE autolabel_jobs SET status = 'cancelled', note = NULL, updated_at = ? WHERE dataset_id = ? AND status IN ('queued', 'running')",
            (now(), dataset_id)).rowcount:
            raise AnnotationError("Nothing is running for this dataset.", 409)
    return overview(folder, project_id, dataset_id)


# Records -------------------------------------------------------------------
def _abandoned(row):
    if label_runner.is_active(row["job_id"]):
        return False
    patience = STARTING_SECONDS if row["owner"] == PROCESS_TOKEN else STALE_SECONDS
    return time.time() - row["heartbeat_at"] >= patience


def _current(connection, row):
    """Show a job whose worker is gone as interrupted."""
    if row["status"] in OPEN and _abandoned(row):
        connection.execute("UPDATE autolabel_jobs SET status = 'interrupted', note = NULL, updated_at = ? WHERE job_id = ? AND heartbeat_at = ?",
                           (now(), row["job_id"], row["heartbeat_at"]))
        connection.commit()
        return connection.execute("SELECT * FROM autolabel_jobs WHERE job_id = ?", (row["job_id"],)).fetchone()
    return row


def _public(row):
    return {"job_id": row["job_id"], "status": row["status"], "note": row["note"], "error": row["error"],
            "progress": {"done": row["progress_done"], "total": row["progress_total"]},
            "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
            "created_by": row["created_by"], "created_at": row["created_at"], "completed_at": row["completed_at"]}


# Work ----------------------------------------------------------------------
class _Job:
    def __init__(self, folder, project_id, dataset_id, job_id, actor):
        self.folder, self.project_id, self.dataset_id, self.job_id, self.actor = folder, project_id, dataset_id, job_id, actor
        self.summary = {"samples": 0, "images": 0, "annotations": 0, "unsure": 0, "unsure_images": 0, "not_similar": 0, "unreadable": 0, "files": []}

    def check_project(self):
        # Opening the store would recreate a folder that was renamed or recycled, so look first.
        try:
            if read_json(self.folder / PROJECT_FILE).get("projectId") == self.project_id:
                return
        except (OSError, ValueError, AttributeError):
            pass
        raise _Stopped

    def beat(self, connection, **values):
        """Raises when someone cancelled the job. `connection` commits."""
        values = {"heartbeat_at": time.time(), "updated_at": now(), **values}
        names = ", ".join(f"{name} = ?" for name in values)
        if not connection.execute(
            f"UPDATE autolabel_jobs SET {names} WHERE job_id = ? AND status IN ('queued', 'running')", (*values.values(), self.job_id)).rowcount:
            raise _Stopped

    def update(self, **values):
        self.check_project()
        with writing(self.folder) as connection:
            self.beat(connection, **values)

    def give_way(self, lock):
        """The station and trainings go first."""
        noted = None
        while True:
            reason = None if lock is None or lock.acquire_once() else "training"
            reason = reason or gpu.station_busy(gpu.area())
            if reason is None:
                break
            self.update(note=WAITING[reason])
            noted = reason
            time.sleep(1)
        if noted:
            self.update(note=None)

    def skipped(self, kind, image):
        self.summary[kind] += 1
        if len(self.summary["files"]) < 50:
            self.summary["files"].append({"image_id": image["image_id"], "filename": image["filename"], "reason": kind})


class _Lock:
    """Trainings wait while SAM2 annotates, and the other way round. Both need most of the GPU."""

    def __init__(self):
        self._lock = None

    def acquire_once(self):
        self._lock = self._lock or gpu.take_gpu()
        return self._lock is not None

    def release(self):
        if self._lock is not None:
            self._lock.release()


class _Vision:
    """Gives the model back between two photos, so that the studio can use it."""

    model = None

    def embed(self, crops):
        return self.model.embed(crops)

    def outlines(self, crops, boxes):
        return self.model.outlines(crops, boxes)


def _run(folder, project_id, dataset_id, job_id, actor, repeat):
    job, lock = _Job(folder, project_id, dataset_id, job_id, actor), _Lock()
    try:
        gpu.area().mkdir(parents=True, exist_ok=True)
        gpu.station.write()  # From now on the station says when it works.
        job.update(status="running")
        job.give_way(lock)
        _annotate(job, lock, repeat)
        job.check_project()
        with writing(folder) as connection:
            job.beat(connection, status="completed", completed_at=now(), summary_json=json.dumps(job.summary))
            touch(connection, dataset_id)
            _record(connection, job)
    except _Stopped:
        logger.info("Automatic annotation %s stopped", job_id)
        _finish(job)
    except Exception as exc:
        logger.exception("Automatic annotation %s failed", job_id)
        reason = exc.message if isinstance(exc, AnnotationError) else "SAM2 could not go on. See the application log."
        if "out of memory" in str(exc).lower():
            reason = "There was not enough GPU memory. Close other programs that use the GPU and start again."
        _finish(job, status="failed", error=reason)
    finally:
        lock.release()


def _record(connection, job):
    if job.summary["images"]:
        record_event(connection, job.project_id, job.dataset_id, job.actor, "auto_annotated",
                     f"{job.summary['annotations']} annotations on {job.summary['images']} images from {job.summary['samples']} samples")


def _finish(job, **values):
    """A cancelled job keeps its status and gets the numbers of what was done."""
    try:
        job.check_project()
        with writing(job.folder) as connection:
            names = "".join(f", {name} = ?" for name in values)
            connection.execute(f"UPDATE autolabel_jobs SET summary_json = ?, note = NULL, updated_at = ?{names} WHERE job_id = ? AND status != 'completed'",
                               (json.dumps(job.summary), now(), *values.values(), job.job_id))
            _record(connection, job)
    except _Stopped:
        pass


def _annotate(job, lock, repeat):
    vision = _Vision()
    teacher = Teacher(vision)
    with reading(job.folder) as connection:
        samples = _choose(connection, connection.execute(_SAMPLES, (job.dataset_id,)).fetchall())
        images = connection.execute(_EMPTY, (job.dataset_id,)).fetchall()
        if repeat:
            images += [connection.execute("SELECT * FROM images WHERE image_id = ?", (row["image_id"],)).fetchone()
                       for row in connection.execute(_UNTOUCHED, (job.dataset_id,)).fetchall()]
    job.update(note="Learning from your samples.", progress_total=len(images))
    for image, annotations in samples:
        job.give_way(lock)
        photo = _photo(job.folder, image)
        if photo is None:
            continue
        with engine.borrow() as vision.model:
            teacher.learn(photo, annotations)
        job.summary["samples"] += 1
        job.update()
    if not teacher.samples:
        raise AnnotationError("The files of the sample photos could not be read.", 409)
    job.update(note=None)
    for done, image in enumerate(images, 1):
        job.give_way(lock)
        photo = _photo(job.folder, image)
        if photo is None:
            job.skipped("unreadable", image)
            job.update(progress_done=done)
            continue
        with engine.borrow() as vision.model:
            found = teacher.annotate(photo)
        if not found["similar"]:
            job.skipped("not_similar", image)
        _save(job, image, found["parts"], done, repeat)


def _choose(connection, rows):
    """(photo, its annotations). With very many samples, photos of rare categories come first, then an even spread."""
    found = []
    for row in rows:
        items = connection.execute("SELECT * FROM annotations WHERE image_id = ? AND status != 'rejected'", (row["image_id"],)).fetchall()
        found.append((row, [_sample(item, row["width"], row["height"]) for item in items]))
    if len(found) <= MAX_SAMPLES:
        return found
    by_name = {}
    for number, (_row, items) in enumerate(found):
        for name in {item["class_name"] for item in items}:
            by_name.setdefault(name, []).append(number)
    chosen, share = set(), MAX_SAMPLES // (2 * len(by_name)) or 1
    for numbers in sorted(by_name.values(), key=len):
        chosen.update(numbers[::max(1, len(numbers) // share)][:share])
    rest = [number for number in range(len(found)) if number not in chosen]
    free = max(0, MAX_SAMPLES - len(chosen))
    chosen.update(rest[int(index * len(rest) / free)] for index in range(free))
    return [found[number] for number in sorted(chosen)[:MAX_SAMPLES]]


def _sample(row, width, height):
    cx, cy, w, h = row["bbox_cx"] * width, row["bbox_cy"] * height, row["bbox_width"] * width, row["bbox_height"] * height
    points = json.loads(row["polygon_json"]) if row["polygon_json"] else None
    return {"class_name": row["class_name"], "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
            "polygon": [[x * width, y * height] for x, y in points] if points else None}


def _photo(folder, image):
    try:
        with Image.open(contained_path(folder, image["relative_image_path"])) as picture:
            photo = np.array(picture.convert("RGB"))
    except (OSError, ValueError, AnnotationError):
        return None
    return photo if photo.shape[:2] == (image["height"], image["width"]) else None


def _save(job, image, parts, done, repeat):
    """Store one photo. If someone worked on it meanwhile, their work stays and this result is dropped."""
    job.check_project()
    written, image_id, width, height = [], image["image_id"], image["width"], image["height"]
    try:
        with writing(job.folder) as connection:
            require_editable(connection, job.project_id, job.dataset_id)
            job.beat(connection, progress_done=done)
            if repeat and connection.execute(f"{_UNTOUCHED} AND images.image_id = ?", (job.dataset_id, image_id)).fetchone():
                for row in connection.execute("SELECT * FROM annotations WHERE image_id = ?", (image_id,)).fetchall():
                    _record_revision(connection, row, "deleted", job.actor)
                connection.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
            if not connection.execute(f"SELECT 1 FROM ({_EMPTY}) WHERE image_id = ?", (job.dataset_id, image_id)).fetchone():
                return
            classes = {row["class_name"]: row["class_id"] for row in connection.execute("SELECT * FROM classes WHERE dataset_id = ?", (job.dataset_id,))}
            kept = 0
            for part in parts:
                if part["class_name"] in classes:  # A category can be renamed or deleted while this runs.
                    kept += _insert(connection, job, image, part, classes[part["class_name"]], width, height, written)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    unsure = sum(1 for part in parts if part["unsure"] and part["class_name"] in classes)
    job.summary["images"] += bool(kept)
    job.summary["annotations"] += kept
    job.summary["unsure"] += unsure
    job.summary["unsure_images"] += bool(unsure)


def _insert(connection, job, image, part, class_id, width, height, written):
    x1, x2 = (min(max(part["box"][index], 0.0), width) / width for index in (0, 2))
    y1, y2 = (min(max(part["box"][index], 0.0), height) / height for index in (1, 3))
    if (x2 - x1) * width < 1 or (y2 - y1) * height < 1:
        return 0
    annotation_id, moment, mask, points = str(uuid.uuid4()), now(), None, None
    if part["polygon"]:
        points = [[x / width, y / height] for x, y in part["polygon"]]
        mask = f"tools/tool_001/masks/{job.dataset_id}/{annotation_id}.png"
        path = contained_path(job.folder, mask)
        path.parent.mkdir(parents=True, exist_ok=True)
        written.append(path)
        _write_mask(path, None, width, height, points)
    connection.execute(
        """
        INSERT INTO annotations (annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height, polygon_json,
            mask_relative_path, geometry_type, status, source, model_version, prompt_json, created_at, updated_at, created_by, needs_correction)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?, ?, ?, ?, ?, ?)
        """,
        (annotation_id, image["image_id"], class_id, part["class_name"], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1,
         json.dumps(points) if points else None, mask, "polygon" if points else "box", SOURCE, engine.model_version,
         json.dumps({"method": "samples", "score": part["score"], "job_id": job.job_id}), moment, moment, job.actor, int(bool(part["unsure"]))))
    _record_revision(connection, connection.execute("SELECT * FROM annotations WHERE annotation_id = ?", (annotation_id,)).fetchone(), "created", job.actor)
    if part["unsure"]:
        insert_comment(connection, image, annotation_id, AUTHOR, "return", f"{part['unsure']} Check it, then accept, correct, or delete it.")
    return 1
