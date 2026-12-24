"""Export a dataset as a COCO or YOLO ZIP file, in the background.

The source is a published version or the annotations accepted now. The job reads
a snapshot of the database, so people can keep working. The ZIP is kept outside the
project folder, because it can be made again and would only enlarge backups.

queued -> running -> completed, or failed, cancelled, interrupted. A completed
export becomes removed when its file is deleted. Its row stays as a record.
"""

import hashlib
import io
import json
import re
import shutil
import sqlite3
import time
import uuid
import zipfile
from contextlib import closing
from pathlib import Path

from PIL import Image

from annotation.coco_export import _coco_annotation
from annotation.coco_master import SPLIT_OUTPUT, _checksum, _file_sha256, _load_manifest
from annotation.datasets.manage import reading, record_event, writing
from annotation.importing.limits import load_limits
from annotation.store import AnnotationError, _classes, _require_dataset, contained_path
from app_config import logger
from platform_jobs.runner import PROCESS_TOKEN, export_runner
from project_mgmt.rebind import copy_database
from project_mgmt.service import now
from project_mgmt.storage import projects_root

FORMATS = ("coco", "yolo")
OPTIONS = {"complete_only": True, "include_empty": False, "one_file": True}
OPEN = ("queued", "running")
STALE_SECONDS, STARTING_SECONDS = 120, 5
MAX_PROBLEMS = 200
DATABASE = Path("tools") / "tool_001" / "annotations.db"
NO_SPLIT = "no_split"
PROGRESS_SECONDS = 0.5


class _Stopped(Exception):
    """The job was cancelled, or its project moved."""


# Requests ------------------------------------------------------------------
def preview(folder, project_id, body):
    """What an export would hold and what it would leave out. No file is written."""
    request = _request(folder, project_id, body)
    with reading(folder) as connection:
        return _plan(connection, folder, project_id, request)["public"]


def start_export(folder, project_id, actor, body):
    request = _request(folder, project_id, body)
    with reading(folder) as connection:
        plan = _plan(connection, folder, project_id, request)["public"]
    if not plan["images"]:
        raise AnnotationError("There is nothing to export with these choices.", 409)
    export_id, moment = uuid.uuid4().hex, now()
    with writing(folder) as connection:
        connection.execute(
            """
            INSERT INTO export_jobs (export_id, project_id, dataset_id, version_id, title, format, options_json, status,
                progress_total, owner, heartbeat_at, created_by, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?)
            """, (export_id, project_id, request["dataset_id"], request["version_id"], plan["title"], request["format"],
                  json.dumps(request["options"]), plan["images"], PROCESS_TOKEN, time.time(), actor, moment, moment))
    export_runner.submit(export_id, lambda: _run(Path(folder), project_id, export_id, actor, request))
    return get_export(folder, project_id, export_id)


def list_exports(folder, project_id):
    with reading(folder) as connection:
        rows = connection.execute(
            f"{_SELECT} WHERE e.project_id = ? ORDER BY e.created_at DESC, e.rowid DESC LIMIT 100", (project_id,)).fetchall()
        return [_public(_current(connection, project_id, row)) for row in rows]


def get_export(folder, project_id, export_id):
    with reading(folder) as connection:
        return _public(_current(connection, project_id, _require(connection, project_id, export_id)))


def cancel_export(folder, project_id, export_id):
    with writing(folder) as connection:
        _require(connection, project_id, export_id)
        if not connection.execute(
            "UPDATE export_jobs SET status = 'cancelled', updated_at = ? WHERE export_id = ? AND status IN ('queued', 'running')",
            (now(), export_id)).rowcount:
            raise AnnotationError("This export has already ended.", 409)
    return get_export(folder, project_id, export_id)


def remove_file(folder, project_id, export_id):
    """Delete the ZIP. The dataset and the record of the export stay."""
    with writing(folder) as connection:
        _require(connection, project_id, export_id)
        if not connection.execute(
            "UPDATE export_jobs SET status = 'removed', updated_at = ? WHERE export_id = ? AND status = 'completed'",
            (now(), export_id)).rowcount:
            raise AnnotationError("This export has no file.", 409)
    _file(project_id, export_id).unlink(missing_ok=True)
    return get_export(folder, project_id, export_id)


def download(folder, project_id, export_id):
    """The ZIP's path and the name to save it under."""
    item = get_export(folder, project_id, export_id)
    if not item["available"]:
        raise AnnotationError("This file is not available. Export the dataset again.", 404)
    return _file(project_id, export_id), item["file_name"]


def _request(folder, project_id, body):
    if body.get("format") not in FORMATS:
        raise AnnotationError("Choose COCO or YOLO.", 400)
    given = body.get("options") or {}
    if not isinstance(given, dict) or not all(key in OPTIONS and isinstance(value, bool) for key, value in given.items()):
        raise AnnotationError("The export options are not valid.", 400)
    dataset_id, version_id = body.get("dataset_id"), body.get("version_id") or None
    if not isinstance(dataset_id, str) or not isinstance(version_id, (str, type(None))):
        raise AnnotationError("Choose a dataset.", 400)
    with reading(folder) as connection:
        if _require_dataset(connection, project_id, dataset_id)["status"] in ("copying", "importing"):
            raise AnnotationError("This dataset is still being filled. Wait until that is finished.", 409)
    if version_id and _load_manifest(folder, project_id, version_id)["dataset_id"] != dataset_id:
        raise AnnotationError("Dataset version was not found.", 404)
    return {"dataset_id": dataset_id, "version_id": version_id, "format": body["format"], "options": {**OPTIONS, **given}}


# Records -------------------------------------------------------------------
_SELECT = "SELECT e.*, d.name AS dataset FROM export_jobs e LEFT JOIN datasets d ON d.dataset_id = e.dataset_id"


def _require(connection, project_id, export_id):
    row = connection.execute(f"{_SELECT} WHERE e.export_id = ? AND e.project_id = ?", (export_id, project_id)).fetchone()
    if not row:
        raise AnnotationError("Export was not found.", 404)
    return row


def _current(connection, project_id, row):
    """Show a job whose worker is gone as interrupted. The update repeats the check, so a job that just ended is safe."""
    if row["status"] not in OPEN or export_runner.is_active(row["export_id"]):
        return row
    patience = STARTING_SECONDS if row["owner"] == PROCESS_TOKEN else STALE_SECONDS
    if time.time() - row["heartbeat_at"] < patience:
        return row
    changed = connection.execute(
        "UPDATE export_jobs SET status = 'interrupted', updated_at = ? WHERE export_id = ? AND status = ? AND heartbeat_at = ?",
        (now(), row["export_id"], row["status"], row["heartbeat_at"])).rowcount
    connection.commit()
    if changed:
        shutil.rmtree(_area(project_id, row["export_id"]), ignore_errors=True)
    return _require(connection, project_id, row["export_id"])


def _public(row):
    ready = row["status"] == "completed" and _file(row["project_id"], row["export_id"]).is_file()
    return {
        "export_id": row["export_id"], "dataset_id": row["dataset_id"], "dataset": row["dataset"], "version_id": row["version_id"],
        "title": row["title"], "format": row["format"], "options": json.loads(row["options_json"]), "status": row["status"],
        "available": ready, "file_name": _file_name(row), "size": row["size"], "error": row["error"],
        "progress": {"done": row["progress_done"], "total": row["progress_total"]},
        "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
        "created_by": row["created_by"], "created_at": row["created_at"], "completed_at": row["completed_at"],
    }


def _file_name(row):
    clean = re.sub(r"[^\w.-]+", "-", f"{row['dataset'] or 'dataset'}-{row['title']}", flags=re.ASCII).strip("-.")[:100]
    return f"{clean or 'dataset'}-{row['format']}-{row['created_at'][:10]}.zip"


def _root(project_id):
    return projects_root() / "_exports" / uuid.UUID(project_id).hex


def _file(project_id, export_id):
    return _root(project_id) / f"{uuid.UUID(export_id).hex}.zip"


def _area(project_id, export_id):
    return _root(project_id) / f".{uuid.UUID(export_id).hex}"


# Selection -----------------------------------------------------------------
def _plan(connection, folder, project_id, request):
    """The images to export, in order, with counts for the page. The job uses the same choice as the preview."""
    choose = _from_version if request["version_id"] else _from_dataset
    plan = choose(connection, folder, project_id, request)
    public = plan["public"]
    if request["format"] == "yolo" and public["images"]:
        public["warnings"] += [{"code": f"no_{name}", "count": 0} for name in ("train", "val") if not public["splits"][name]]
        if public["outlines"]:
            public["warnings"].append({"code": "outlines_become_boxes", "count": public["outlines"]})
    return plan


def _splits():
    return {"train": 0, "val": 0, "test": 0, NO_SPLIT: 0}


def _from_dataset(connection, folder, project_id, request):
    dataset_id, options = request["dataset_id"], request["options"]
    dataset = _require_dataset(connection, project_id, dataset_id)
    by_split = request["format"] == "yolo" or not options["one_file"]
    classes = {row["class_id"]: {"name": row["class_name"], "annotations": 0} for row in _classes(connection, dataset_id)}
    counts = {}
    for row in connection.execute(
        """
        SELECT a.image_id, a.class_id, a.status, COUNT(*) AS total, SUM(a.polygon_json IS NOT NULL OR a.mask_relative_path IS NOT NULL) AS outlines
        FROM annotations a JOIN images USING (image_id) WHERE images.dataset_id = ? GROUP BY 1, 2, 3
        """, (dataset_id,)):
        counts.setdefault(row["image_id"], []).append(row)
    chosen, splits, left_out = [], _splits(), {}
    annotations = outlines = partial = 0
    for image in connection.execute(
        "SELECT image_id, split, needs_correction FROM images WHERE dataset_id = ? ORDER BY split, filename, image_id", (dataset_id,)):
        rows = counts.get(image["image_id"], [])
        accepted = [row for row in rows if row["status"] == "accepted"]
        waiting = bool(image["needs_correction"]) or any(row["status"] == "draft" for row in rows)
        split = SPLIT_OUTPUT.get(image["split"], NO_SPLIT)
        reason = None
        if waiting and (options["complete_only"] or not accepted):
            reason = "waiting"
        elif not accepted and not options["include_empty"]:
            reason = "no_annotations"
        elif by_split and split == NO_SPLIT:
            reason = NO_SPLIT
        if reason:
            left_out[reason] = left_out.get(reason, 0) + 1
            continue
        chosen.append(image["image_id"])
        splits[split] += 1
        partial += waiting
        for row in accepted:
            annotations += row["total"]
            outlines += row["outlines"]
            if row["class_id"] in classes:
                classes[row["class_id"]]["annotations"] += row["total"]
    return {
        "chosen": chosen,
        "public": {
            "dataset": dataset["name"], "title": "accepted", "images": len(chosen), "annotations": annotations, "outlines": outlines, "splits": splits,
            "left_out": left_out, "warnings": [{"code": "partly_reviewed", "count": partial}] if partial else [],
            "categories": [{"id": key, **value} for key, value in sorted(classes.items())]},
    }


def _from_version(_connection, folder, project_id, request):
    manifest = _load_manifest(folder, project_id, request["version_id"])
    counts = manifest["split"]["counts"]
    documents = _version_documents(folder, manifest)
    classes = {item["class_id"]: {"name": item["class_name"], "annotations": 0} for item in manifest["classes"]}
    outlines = 0
    for document in documents.values():
        for item in document["annotations"]:
            outlines += "segmentation" in item
            if item["category_id"] in classes:
                classes[item["category_id"]]["annotations"] += 1
    return {
        "manifest": manifest, "documents": documents,
        "public": {
            "dataset": manifest["provenance"]["dataset_name"], "title": manifest["version_name"], "images": manifest["image_count"], "annotations": manifest["annotation_count"],
            "outlines": outlines, "splits": {**_splits(), **counts}, "left_out": {}, "warnings": [],
            "categories": [{"id": key, **value} for key, value in sorted(classes.items())]},
    }


def _version_documents(folder, manifest):
    """A version must be exactly what was published, so a changed file stops the export."""
    if manifest["manifest_sha256"] != _checksum(manifest):
        raise AnnotationError("This version was changed after it was published. It cannot be exported.", 409)
    root = contained_path(folder, manifest["relative_dir"])
    known = {item["path"]: item["sha256"] for item in manifest["files"]}
    documents = {}
    for split in ("train", "val", "test"):
        relative = f"coco/instances_{split}.json"
        path = root / relative
        if not path.is_file() or _file_sha256(path) != known.get(relative):
            raise AnnotationError("This version was changed after it was published. It cannot be exported.", 409)
        documents[split] = json.loads(path.read_text(encoding="utf-8"))
    return documents


# Job -----------------------------------------------------------------------
def _run(folder, project_id, export_id, actor, request):
    job = _Job(folder, project_id, export_id)
    try:
        job.start()
        with closing(sqlite3.connect(job.area / "snapshot.db")) as connection:
            connection.row_factory = sqlite3.Row
            plan = _plan(connection, folder, project_id, request)
            items = _version_items(folder, plan) if request["version_id"] else _dataset_items(connection, folder, plan, job)
            summary, size = _write(job, plan["public"], request, items)
        job.finish("completed", actor, request, summary=summary, size=size)
    except _Stopped:
        logger.info("Export %s stopped before it finished", export_id)
    except Exception as exc:
        known = isinstance(exc, AnnotationError)
        if not known:
            logger.exception("Export %s failed", export_id)
        try:
            job.finish("failed", actor, request, error=exc.message if known else
                       "The export stopped because of an unexpected error. See the application log.")
        except _Stopped:
            pass
    finally:
        shutil.rmtree(job.area, ignore_errors=True)


class _Job:
    def __init__(self, folder, project_id, export_id):
        self.folder, self.project_id, self.export_id = folder, project_id, export_id
        self.area = _area(project_id, export_id)
        self.problems, self.counts, self.beaten = [], {}, 0

    def update(self, condition, values, **fields):
        # Opening the database of a project that was moved away would create an empty one.
        if not (self.folder / DATABASE).is_file():
            raise _Stopped
        with writing(self.folder) as connection:
            fields.update(updated_at=now(), heartbeat_at=time.time())
            names = ", ".join(f"{name} = ?" for name in fields)
            if not connection.execute(f"UPDATE export_jobs SET {names} WHERE export_id = ? AND {condition}",
                                      (*fields.values(), self.export_id, *values)).rowcount:
                raise _Stopped

    def start(self):
        self.update("status = 'queued'", (), status="running")
        self.area.mkdir(parents=True)
        copy_database(self.folder / DATABASE, self.area / "snapshot.db")

    def progress(self, done):
        if time.monotonic() - self.beaten >= PROGRESS_SECONDS:
            self.update("status = 'running'", (), progress_done=done)
            self.beaten = time.monotonic()

    def problem(self, code, image, detail=""):
        self.counts[code] = self.counts.get(code, 0) + 1
        if len(self.problems) < MAX_PROBLEMS:
            self.problems.append({"code": code, "file": image, "detail": detail})

    def finish(self, status, actor, request, summary=None, size=None, error=None):
        if status == "completed":
            target = _file(self.project_id, self.export_id)
            (self.area / "export.zip").replace(target)
        try:
            self.update("status = 'running'", (), status=status, error=error, size=size, completed_at=now(),
                        **({"summary_json": json.dumps(summary), "progress_done": summary["images"]} if summary else {}))
        except _Stopped:
            if status == "completed":
                target.unlink(missing_ok=True)
            raise
        if status == "completed":
            with writing(self.folder) as connection:
                record_event(connection, self.project_id, request["dataset_id"], actor, "exported",
                             f"{summary['title']} as {request['format'].upper()}, {summary['images']} images")


def _dataset_items(connection, folder, plan, job):
    """Images with their accepted annotations in COCO form."""
    names = {item["id"] for item in plan["public"]["categories"]}
    for image_id in plan["chosen"]:
        image = connection.execute("SELECT * FROM images WHERE image_id = ?", (image_id,)).fetchone()
        annotations = []
        for row in connection.execute(
            "SELECT * FROM annotations WHERE image_id = ? AND status = 'accepted' ORDER BY created_at, rowid", (image_id,)):
            done = _coco_annotation(row, folder, 0, 0, image["width"], image["height"], int(row["class_id"]))
            error = done["error"] or (None if int(row["class_id"]) in names else "its category does not exist")
            if error:
                job.problem("annotation_left_out", image["filename"], error)
                continue
            if done["note"]:
                job.problem("outline_changed", image["filename"], done["note"])
            annotations.append({**done["annotation"], "source_annotation_id": row["annotation_id"], "source": row["source"]})
        yield {
            "path": contained_path(folder, image["relative_image_path"]), "name": image["filename"], "sha256": image["checksum"],
            "split": SPLIT_OUTPUT.get(image["split"], NO_SPLIT), "width": image["width"], "height": image["height"],
            "source_image_id": image_id, "annotations": annotations, "strict": False}


def _version_items(folder, plan):
    root = contained_path(folder, plan["manifest"]["relative_dir"])
    for split, document in plan["documents"].items():
        annotations = {}
        for item in document["annotations"]:
            annotations.setdefault(item["image_id"], []).append(item)
        for image in document["images"]:
            yield {
                "path": root / "images" / split / image["file_name"], "name": image["file_name"], "sha256": image["sha256"],
                "split": split, "width": image["width"], "height": image["height"], "source_image_id": image["source_image_id"],
                "annotations": annotations.get(image["id"], []), "strict": True}


# Files ---------------------------------------------------------------------
def _write(job, plan, request, items):
    writer = (_Yolo if request["format"] == "yolo" else _Coco)(job, plan, request)
    images = annotations = done = 0
    splits, names = _splits(), {}
    with zipfile.ZipFile(job.area / "export.zip", "x", zipfile.ZIP_STORED) as archive:
        for item in items:
            done += 1
            job.progress(done)
            data = _image_bytes(job, item)
            if data is None:
                continue
            item["name"] = _unique(item, names)
            folder = "" if item["split"] == NO_SPLIT else f"{item['split']}/"
            archive.writestr(f"images/{folder}{item['name']}", data)
            item["sha256"] = hashlib.sha256(data).hexdigest()
            writer.add(archive, item)
            images += 1
            annotations += len(item["annotations"])
            splits[item["split"]] += 1
        if not images:
            raise AnnotationError("No image could be exported. The image files are missing or damaged.", 409)
        writer.close(archive)
    path = job.area / "export.zip"
    with zipfile.ZipFile(path) as archive:  # Reads the index back, so a file that was cut off is noticed here.
        if sum(name.startswith("images/") for name in archive.namelist()) != images:
            raise AnnotationError("The ZIP file is not complete. Check the free disk space.", 500)
    return {"title": plan["title"], "images": images, "annotations": annotations, "splits": splits, "left_out": plan["left_out"],
            "warnings": plan["warnings"], "problems": job.counts, "problem_files": job.problems}, path.stat().st_size


def _image_bytes(job, item):
    path = item["path"]
    problem = None
    if not path.is_file():
        problem = "image_missing"
    else:
        size = path.stat().st_size
        if shutil.disk_usage(job.area).free < size + load_limits().free_bytes:
            raise AnnotationError("There is not enough free disk space for this export.", 507)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            problem = "image_changed"
    if problem:
        if item["strict"]:
            raise AnnotationError(f"{item['name']} is missing or was changed after this version was published.", 409)
        job.problem(problem, item["name"])
        return None
    return _upright(job, item, data)


def _upright(job, item, data):
    """Boxes follow the stored pixels. Training tools turn a photo that has a rotation tag, so the tag is taken out."""
    try:
        found = without_rotation(data)
    except OSError:
        job.problem("image_unreadable", item["name"])
        return data if item["strict"] else None
    if found is None:
        job.problem("rotation_tag", item["name"])
        return data
    return found


def without_rotation(data):
    """The same picture without a rotation tag, or None if this kind of file cannot be changed."""
    with Image.open(io.BytesIO(data)) as image:
        if image.getexif().get(0x0112, 1) in (0, 1):
            return data
        if image.format == "PNG":
            target = io.BytesIO()
            image.save(target, format="PNG")
            return target.getvalue()
        return _without_exif(data) if image.format == "JPEG" else None


def _without_exif(data):
    """Drops the EXIF part of a JPEG. The picture itself is not compressed again."""
    kept, position = [data[:2]], 2
    while position + 4 <= len(data) and data[position] == 0xFF and data[position + 1] != 0xDA:
        if data[position + 1] == 0xFF:  # Padding between parts
            position += 1
            continue
        end = position + 2 + int.from_bytes(data[position + 2:position + 4], "big")
        if not (data[position + 1] == 0xE1 and data[position + 4:position + 10] == b"Exif\0\0"):
            kept.append(data[position:end])
        position = end
    return b"".join((*kept, data[position:]))


def _unique(item, names):
    """Two images may not share a name without its ending, because YOLO would give them the same label file."""
    clean = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", item["name"]).strip(". ") or "image"
    path, used = Path(clean), names.setdefault(item["split"], set())
    stem = path.stem
    if stem.lower() in used:
        stem = f"{stem}-{item['source_image_id'][:8]}"
    while stem.lower() in used:
        stem += "_"
    used.add(stem.lower())
    return stem + path.suffix


class _Yolo:
    """images/<split>, labels/<split>, and data.yaml, as Ultralytics and YOLOv5 expect them."""

    def __init__(self, _job, plan, _request):
        self.plan, self.splits = plan, set()
        # YOLO numbers categories from 0 without gaps.
        self.numbers = {item["id"]: index for index, item in enumerate(plan["categories"])}

    def add(self, archive, item):
        self.splits.add(item["split"])
        lines = []
        for annotation in item["annotations"]:
            left, top, width, height = annotation["bbox"]
            x1, x2 = (min(max(value / item["width"], 0), 1) for value in (left, left + width))
            y1, y2 = (min(max(value / item["height"], 0), 1) for value in (top, top + height))
            lines.append(f"{self.numbers[annotation['category_id']]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
        archive.writestr(f"labels/{item['split']}/{Path(item['name']).stem}.txt", "".join(lines))

    def close(self, archive):
        lines = [f"{name}: images/{name}" for name in ("train", "val", "test") if name in self.splits]
        # A JSON string is also a YAML string, so a name with a quote or colon stays intact.
        lines += [f"nc: {len(self.numbers)}", "names:"] + [
            f"  {index}: {json.dumps(item['name'])}" for index, item in enumerate(self.plan["categories"])]
        archive.writestr("data.yaml", "\n".join(lines) + "\n")


class _Coco:
    """annotations.json for everything, or one file per split. Rows go to disk first, so memory use stays small."""

    def __init__(self, job, plan, request):
        self.area, self.plan, self.one_file, self.documents = job.area, plan, request["options"]["one_file"], {}
        self.images = self.annotations = 0

    def add(self, archive, item):
        split = None if item["split"] == NO_SPLIT else item["split"]
        path = "annotations.json" if self.one_file else f"annotations/instances_{split}.json"
        rows = self.documents.setdefault(path, {})
        self.images += 1
        self._row(rows, "images", {
            "id": self.images, "file_name": f"{split}/{item['name']}" if self.one_file and split else item["name"],
            "width": item["width"], "height": item["height"], "split": split, "sha256": item["sha256"],
            "source_image_id": item["source_image_id"]})
        for annotation in item["annotations"]:
            self.annotations += 1
            self._row(rows, "annotations", {**annotation, "id": self.annotations, "image_id": self.images})

    def _row(self, rows, kind, value):
        if kind not in rows:
            rows[kind] = open(self.area / f"{uuid.uuid4().hex}.rows", "w+", encoding="utf-8")
        rows[kind].write(json.dumps(value) + "\n")

    def close(self, archive):
        moment = now()
        head = {
            "info": {"description": self.plan["dataset"], "version": self.plan["title"], "year": int(moment[:4]),
                     "contributor": "Care Yu dataset export", "date_created": moment},
            "licenses": [],
            "categories": [{"id": item["id"], "name": item["name"], "supercategory": "part"} for item in self.plan["categories"]],
        }
        for path, rows in sorted(self.documents.items()):
            entry = zipfile.ZipInfo(path, time.localtime()[:6])
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            with archive.open(entry, "w", force_zip64=True) as target:
                target.write(json.dumps(head)[:-1].encode())
                for kind in ("images", "annotations"):
                    target.write(f', "{kind}": ['.encode())
                    if kind in rows:
                        with rows[kind] as source:
                            source.seek(0)
                            for number, row in enumerate(source):
                                target.write((("," if number else "") + "\n" + row.rstrip("\n")).encode())
                    target.write(b"]")
                target.write(b"}\n")
