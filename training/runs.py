"""Real training runs: records, metrics, and what a user can do with them.

A run belongs to one job of `training/jobs.py` and uses the leases of
`training/execution/engine.py`. A queued job without a run is a plan only and
is never started. The worker (`training/process/worker.py`) does the work.
"""

import json
import shutil
import sqlite3
import time
import uuid
from contextlib import closing

from annotation.coco_master import list_masters, published_details
from annotation.store import AnnotationError, contained_path
from app_config import logger
from project_mgmt.service import now
from training import backends, jobs
from training.backends import common
from training.base import TrainingError
from training.configuration import create_configuration, validate_configuration
from training.dataset_adapter import verified_once
from training.execution import engine
from training.process import gpu
from training.preflight import PLANNED_OUTPUT

FINAL = ("completed", "failed", "cancelled")
RESUMABLE = ("paused", "interrupted")
SPARE_BYTES = 3 * 1024 ** 3
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS training_runs (
        job_id TEXT PRIMARY KEY REFERENCES training_jobs(job_id),
        project_id TEXT NOT NULL,
        status TEXT NOT NULL,
        request TEXT,
        requested_by TEXT,
        worker_id TEXT,
        queued_at REAL NOT NULL,
        starts INTEGER NOT NULL DEFAULT 0,
        epochs INTEGER NOT NULL,
        epochs_done INTEGER NOT NULL DEFAULT 0,
        best_epoch INTEGER,
        best_map REAL,
        best_map50 REAL,
        seconds REAL NOT NULL DEFAULT 0,
        note TEXT,
        error TEXT,
        started_at TEXT,
        finished_at TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS training_metrics (
        job_id TEXT NOT NULL REFERENCES training_jobs(job_id),
        epoch INTEGER NOT NULL,
        name TEXT NOT NULL,
        value REAL NOT NULL,
        PRIMARY KEY (job_id, epoch, name)
    )""",
)


# Start ---------------------------------------------------------------------
def options(folder, project_id):
    """What the start form offers."""
    versions = []
    names = _dataset_names(folder, project_id)
    for item in reversed(list_masters(folder, project_id)["versions"]):
        try:
            details = published_details(folder, project_id, item["version_id"])
            share = common.object_size(contained_path(folder, details["relative_dir"]))
        except (AnnotationError, OSError, ValueError, KeyError, TypeError):
            continue  # A damaged version cannot be trained.
        versions.append({
            "version_id": item["version_id"], "version_name": item["version_name"], "created_at": item["created_at"],
            "dataset_id": item["dataset_id"], "dataset": names.get(item["dataset_id"], ""), "annotations": item["annotation_count"],
            "splits": details["split_counts"], "categories": [row["class_name"] for row in details["classes"]], "object_share": share,
            "yolo_rate": backends.yolo.learning_rate(max(1, len(details["classes"]))),
        })
    families, sizes = [], []
    for backend in backends.BACKENDS.values():
        problem = backend.missing()
        families += [{"family": key, "name": name, "problem": problem, "schedulers": list(backend.SCHEDULERS)} for key, name in backend.FAMILIES.items()]
        # The rate of YOLO depends on the version, not on the size.
        sizes += [{"architecture": key, "family": backend.family(key), "name": name, "installed": problem is None and backend.weights(key) is not None,
                   "learning_rate": None if problem or backend is backends.yolo else backend.recommended(key, 1)["learning_rate"]}
                  for key, name in backend.SIZES.items()]
    problems = [item["problem"] for item in families]
    return {"problem": problems[0] if all(problems) else None, "versions": versions, "families": families, "sizes": sizes,
            "image_sizes": list(common.IMAGE_SIZES)}


def start(folder, project_id, user, body):
    allowed = {"confirm", "version_id", "architecture", "name", "epochs", "batch_size", "image_size", "learning_rate",
               "warmup_epochs", "scheduler", "seed", "patience"}
    if set(body) - allowed:
        raise TrainingError(f"Unknown setting: {', '.join(sorted(set(body) - allowed))}.", 400)
    version = body.get("version_id")
    details = _version(folder, project_id, version) if isinstance(version, str) and version else None
    if details is None:
        raise TrainingError("Choose a published dataset version.", 400)
    document = _document(body, details)
    found = backends.get(document["trainer_id"]).problems(document, details)
    if found:
        raise TrainingError(found[0], 409)
    _require_disk(folder)
    with verified_once():
        configuration = create_configuration(folder, project_id, user, document)
        validate_configuration(folder, project_id, configuration["configuration_id"], user)
        job_id = jobs.create_job(folder, project_id, user, {"configuration_id": configuration["configuration_id"]})["job_id"]
        checked = jobs.validate_job(folder, project_id, job_id, user)
        if checked["status"] != "ready":
            reason = checked["validation"]["blockers"][0]
            jobs.cancel_job(folder, project_id, job_id, user, reason[:240])
            raise TrainingError(reason, 409)
        jobs.queue_job(folder, project_id, job_id, user)
    with _writing(folder) as connection:
        connection.execute("INSERT INTO training_runs (job_id, project_id, status, requested_by, queued_at, epochs) VALUES (?, ?, 'queued', ?, ?, ?)",
                           (job_id, project_id, user, time.time(), document["epochs"]))
    _launch(asked=True)
    return get(folder, project_id, job_id)


def _document(body, details):
    architecture = body.get("architecture") or "dfine_s"
    backend = backends.find(architecture) if isinstance(architecture, str) else None
    if backend is None:
        raise TrainingError("Choose a model size.", 400)
    if backend.missing():
        raise TrainingError(backend.missing(), 409)
    train = int(details["split_counts"].get("train") or 0)
    epochs, batch = body.get("epochs", 120), body.get("batch_size", 8)
    usable = all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in (epochs, batch))
    base = backend.recommended(architecture, train, *((batch, epochs) if usable else (8, 120)), max(1, len(details["classes"])))
    patience = body.get("patience") or 0
    width, height = common.image_shape(body.get("image_size", 640))
    name = body.get("name") or ""
    if not isinstance(name, str):
        raise TrainingError("Enter a name.", 400)
    return {
        "name": name.strip() or f"{backends.label(architecture)} {time.strftime('%Y-%m-%d %H.%M.%S')} {uuid.uuid4().hex[:4]}",
        "trainer_id": backend.TRAINER, "architecture": architecture, "dataset_version_id": details["version_id"],
        "class_mapping": [{"class_id": item["class_id"], "class_name": item["class_name"]} for item in details["classes"]],
        "image_width": width, "image_height": height,
        "batch_size": batch, "epochs": epochs, "learning_rate": body.get("learning_rate", base["learning_rate"]),
        "optimizer": base["optimizer"], "weight_decay": base["weight_decay"], "scheduler": body.get("scheduler", backend.SCHEDULERS[0]),
        "warmup_epochs": body.get("warmup_epochs", base["warmup_epochs"]), "seed": body.get("seed", 0),
        "mixed_precision": "fp16" if _has_cuda() else "off", "device": "auto", "workers": 4,
        "checkpoint_interval": epochs, "validation_interval": 1,
        "early_stopping": {"enabled": bool(patience), "patience": patience or 10},
    }


# Read ----------------------------------------------------------------------
def list_runs(folder, project_id):
    rows = _rows(folder, project_id)
    names = _dataset_names(folder, project_id)
    if any(row["status"] == "queued" for row in rows):
        _launch()  # A restarted computer has a queue but no worker.
    return [_public(folder, row, names) for row in rows]


def get(folder, project_id, job_id):
    row = _row(folder, project_id, job_id)
    if row["status"] == "queued":
        _launch()
    result = _public(folder, row, _dataset_names(folder, project_id))
    metrics = {}
    with closing(jobs._read(folder)) as connection:
        for item in connection.execute("SELECT epoch, name, value FROM training_metrics WHERE job_id = ? ORDER BY epoch", (job_id,)):
            metrics.setdefault(item["epoch"], {"epoch": item["epoch"] + 1})[item["name"]] = item["value"]
    snapshot = json.loads(row["snapshot_json"])
    result["metrics"] = list(metrics.values())
    result["settings"] = {key: snapshot[key] for key in (
        "architecture", "epochs", "batch_size", "learning_rate", "warmup_epochs", "scheduler", "seed", "mixed_precision", "early_stopping")}
    result["settings"].update(image_size=snapshot["image_width"], image_height=snapshot["image_height"])
    result["categories"] = [item["class_name"] for item in snapshot["class_mapping"]]
    result["splits"] = ((snapshot.get("dataset_master") or {}).get("split") or {}).get("counts") or {}
    result["version_id"] = snapshot["dataset_version_id"]
    return result


def log_tail(folder, project_id, job_id, limit=40000):
    _row(folder, project_id, job_id)
    return tail(run_dir(folder, job_id) / "train.log", limit)


def tail(path, limit=40000):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - limit))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def best_file(folder, project_id, job_id):
    row = _row(folder, project_id, job_id)
    path = _best_path(folder, job_id)
    if path is None:
        raise TrainingError("This run has no saved model yet.", 404)
    return path, f"{_file_name(row['configuration_name'])}-best{path.suffix}"


# Change --------------------------------------------------------------------
def pause(folder, project_id, job_id, user):
    row = _row(folder, project_id, job_id)
    if row["status"] == "queued":
        raise TrainingError("This run has not started yet. Stop it to take it out of the queue.", 409)
    return _request(folder, project_id, job_id, user, "pause")


def stop(folder, project_id, job_id, user):
    row = _row(folder, project_id, job_id)
    if row["status"] == "running":
        return _request(folder, project_id, job_id, user, "stop")
    with _writing(folder) as connection:
        changed = connection.execute(
            "UPDATE training_runs SET status = 'cancelled', finished_at = ? WHERE job_id = ? AND status IN ('queued', 'paused', 'interrupted')",
            (now(), job_id)).rowcount
    if not changed:
        raise TrainingError("This run has already ended or is just starting.", 409)
    jobs.record_execution(folder, project_id, job_id, "cancelled", user, "Training stopped.")
    return get(folder, project_id, job_id)


def resume(folder, project_id, job_id, user):
    row = _row(folder, project_id, job_id)
    if row["status"] not in RESUMABLE:
        raise TrainingError("Only a paused or interrupted run can go on.", 409)
    _require_disk(folder)
    execution = engine.get_execution(folder, project_id, job_id)
    if execution["lease"] and not execution["requeue_eligible"]:
        if execution["recovery_decision"] != "eligible_for_explicit_requeue":
            engine.decide_recovery(folder, project_id, job_id, user, "eligible_for_explicit_requeue", "Training goes on.")
        engine.requeue_execution(folder, project_id, job_id, user, "Training goes on.")
    with _writing(folder) as connection:
        connection.execute("UPDATE training_runs SET status = 'queued', request = NULL, error = NULL, note = NULL, queued_at = ? WHERE job_id = ? AND status = ?",
                           (time.time(), job_id, row["status"]))
    _launch(asked=True)
    return get(folder, project_id, job_id)


def _request(folder, project_id, job_id, user, request):
    with _writing(folder) as connection:
        changed = connection.execute("UPDATE training_runs SET request = ?, requested_by = ? WHERE job_id = ? AND status = 'running'",
                                     (request, user, job_id)).rowcount
    if not changed:
        raise TrainingError("This run is not active.", 409)
    return get(folder, project_id, job_id)


def in_progress(folder, project_id):
    """True while a worker writes to this project, which then must not be moved or replaced."""
    if not jobs._db_path(folder).is_file():
        return False
    return any(row["status"] == "running" for row in _rows(folder, project_id))


# For the worker ------------------------------------------------------------
def next_queued(projects):
    """The longest waiting run of all projects, or None."""
    waiting = []
    for folder, project_id in projects:
        waiting.extend((row["queued_at"], row["job_id"], folder, project_id) for row in _rows(folder, project_id) if row["status"] == "queued")
    return min(waiting)[1:] if waiting else None


def update(folder, job_id, **values):
    with _writing(folder) as connection:
        connection.execute(f"UPDATE training_runs SET {', '.join(f'{name} = ?' for name in values)} WHERE job_id = ?", (*values.values(), job_id))


def requested(folder, job_id):
    with closing(jobs._read(folder)) as connection:
        row = connection.execute("SELECT request, requested_by FROM training_runs WHERE job_id = ?", (job_id,)).fetchone()
    return (row["request"], row["requested_by"]) if row else ("stop", "")


def save_metrics(folder, job_id, epochs, best):
    """`epochs` holds new epochs only."""
    with _writing(folder) as connection:
        connection.executemany("INSERT OR REPLACE INTO training_metrics (job_id, epoch, name, value) VALUES (?, ?, ?, ?)",
                               [(job_id, epoch, name, value) for epoch, values in epochs.items() for name, value in values.items()])
        connection.execute("UPDATE training_runs SET epochs_done = MAX(epochs_done, ?) WHERE job_id = ?", (max(epochs, default=-1) + 1, job_id))
        if best:
            connection.execute("UPDATE training_runs SET best_epoch = ?, best_map = ?, best_map50 = ? WHERE job_id = ?",
                               (best["epoch"], best["map"], best["map50"], job_id))


def snapshot(folder, project_id, job_id):
    return json.loads(_row(folder, project_id, job_id)["snapshot_json"])


def run_dir(folder, job_id):
    if not _is_id(job_id):
        raise TrainingError("Training run was not found.", 404)
    return contained_path(folder, f"{PLANNED_OUTPUT}/{job_id}")


def _is_id(value):
    return isinstance(value, str) and len(value) == 32 and all(letter in "0123456789abcdef" for letter in value)


# Helpers -------------------------------------------------------------------
def _rows(folder, project_id, job_id=None):
    connection = jobs._read(folder)
    if connection is None:
        return []
    with closing(connection):
        if not jobs._has_table(connection, "training_runs"):
            return []
        query = """SELECT training_runs.*, training_jobs.configuration_name, training_jobs.architecture, training_jobs.dataset_version_id,
                          training_jobs.created_by, training_jobs.created_at, training_jobs.snapshot_json
                   FROM training_runs JOIN training_jobs USING (job_id) WHERE training_runs.project_id = ?"""
        rows = connection.execute(query + (" AND job_id = ?" if job_id else "") + " ORDER BY training_runs.rowid DESC",
                                  (project_id, job_id) if job_id else (project_id,)).fetchall()
    stale = [row for row in rows if row["status"] == "running"]
    if stale:
        alive = gpu.current_job(gpu.area())
        lost = [row for row in stale if row["job_id"] != alive]
        if lost and any(_interrupt(folder, project_id, row) for row in lost):
            return _rows(folder, project_id, job_id)
    return rows


def _interrupt(folder, project_id, row):
    """The worker is gone: the computer restarted, or the process was ended."""
    with _writing(folder) as connection:
        # The worker may have finished this run since the row was read.
        changed = connection.execute(
            "UPDATE training_runs SET status = 'interrupted', request = NULL, error = ? WHERE job_id = ? AND status = 'running' AND worker_id IS ?",
            ("The training process ended without a result. The computer may have restarted.", row["job_id"], row["worker_id"])).rowcount
    if changed:
        try:
            release(folder, project_id, row["job_id"], row["worker_id"], "The training process ended.")
        except TrainingError as error:
            logger.warning("The claim of run %s could not be released: %s", row["job_id"], error.message)
    return bool(changed)


def release(folder, project_id, job_id, worker_id, reason):
    """Give the job back, so that a later start can claim it."""
    lease = engine.get_execution(folder, project_id, job_id)["lease"]
    if lease and lease["active"] and lease["worker_id"] == worker_id:
        engine.release_job(folder, project_id, job_id, worker_id, "worker", reason)
    jobs.record_execution(folder, project_id, job_id, "queued", "worker", reason)


def _row(folder, project_id, job_id):
    rows = _rows(folder, project_id, job_id) if _is_id(job_id) else []
    if not rows:
        raise TrainingError("Training run was not found.", 404)
    return rows[0]


def _public(folder, row, names):
    result = {key: row[key] for key in ("job_id", "status", "request", "architecture", "epochs", "epochs_done", "best_map", "best_map50",
                                        "seconds", "note", "error", "created_by", "created_at", "started_at", "finished_at")}
    snapshot = json.loads(row["snapshot_json"])
    master = snapshot.get("dataset_master") or {}
    details = _version(folder, row["project_id"], row["dataset_version_id"])
    result.update({
        "name": row["configuration_name"], "model": backends.label(row["architecture"]),
        "dataset_id": master.get("dataset_id"), "dataset": names.get(master.get("dataset_id"), ""), "version": details["version_name"] if details else "",
        "best_epoch": None if row["best_epoch"] is None else row["best_epoch"] + 1,
        "has_model": _best_path(folder, row["job_id"]) is not None, "progress": None,
    })
    if row["status"] == "running":
        result["progress"] = gpu.read_json(run_dir(folder, row["job_id"]) / common.STATE)
    return result


def _best_path(folder, job_id):
    folder = run_dir(folder, job_id)
    name = (gpu.read_json(folder / common.BEST) or {}).get("file")
    path = folder / str(name)
    return path if name in ("best_stg1.pth", "best_stg2.pth", "best.pt") and path.is_file() else None


def _version(folder, project_id, version_id):
    try:
        return published_details(folder, project_id, version_id)
    except AnnotationError:
        return None


def _dataset_names(folder, project_id):
    """Archived datasets too, because their versions and runs stay."""
    path = contained_path(folder, "tools/tool_001/annotations.db")
    if not path.is_file():
        return {}
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
            return dict(connection.execute("SELECT dataset_id, name FROM datasets WHERE project_id = ?", (project_id,)))
    except sqlite3.Error:
        return {}


def _file_name(name):
    return "".join(letter if letter.isalnum() or letter in "-_." else "-" for letter in name)[:60].strip("-.") or "model"


def _require_disk(folder):
    if shutil.disk_usage(folder).free < SPARE_BYTES:
        raise TrainingError("Less than 3 GB of disk space is free. Training needs it for checkpoints.", 507)


def _has_cuda():
    import torch

    return torch.cuda.is_available()


def _launch(asked=False):
    from training.process.launcher import ensure_worker

    ensure_worker(asked)


class _writing:
    def __init__(self, folder):
        self._folder = folder

    def __enter__(self):
        self._connection = jobs._write(self._folder)
        for statement in _SCHEMA:
            self._connection.execute(statement)
        return self._connection

    def __exit__(self, kind, *_error):
        self._connection.execute("COMMIT" if kind is None else "ROLLBACK")
        self._connection.close()
