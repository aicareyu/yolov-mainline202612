"""Read one project's counts and recent activity. Databases are opened read-only and never upgraded here."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from annotation.datasets.manage import IMAGE_STATE, IMAGE_TOTALS, REVIEW_FILTERS

FORMAT = 2  # Raise this when the stored summary changes, so every project is read again.
TOOL = Path("tools") / "tool_001"
DATABASES = ("annotations.db", "training_dataset_management.db", "training_jobs.db", "model_registry.db")
RECENT = 30
COUNTS = ("datasets", "images", "annotated_images", "pending_annotations", "correction_images", "training_jobs", "active_training_jobs", "models")


def signature(folder, name):
    parts = [FORMAT, name]
    for item in DATABASES:
        try:
            stat = (Path(folder) / TOOL / item).stat()
            parts.append([stat.st_mtime_ns, stat.st_size])
        except OSError:
            parts.append(None)
    return json.dumps(parts)


def collect(folder, project_id):
    counts, activity = dict.fromkeys(COUNTS, 0), []
    root = Path(folder) / TOOL
    for name, reader in (("annotations.db", _annotations), ("training_dataset_management.db", _versions),
                         ("training_jobs.db", _training), ("model_registry.db", _models)):
        path = root / name
        if not path.is_file() or not path.stat().st_size:
            continue
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            reader(connection, tables, project_id, counts, activity)
    activity.sort(key=lambda item: item["at"], reverse=True)
    return {"counts": counts, "activity": activity[:RECENT]}


def _event(at, actor, action, detail="", subject=""):
    return {"at": at, "actor": actor or "", "action": action, "detail": detail, "subject": subject}


def _annotations(connection, tables, project_id, counts, activity):
    if not {"datasets", "images", "annotations"} <= tables:
        return
    columns = {row[1] for row in connection.execute("PRAGMA table_info(datasets)")}
    visible = "AND datasets.status NOT IN ('archived', 'copying')" if "status" in columns else ""
    counts["datasets"] = connection.execute(
        f"SELECT COUNT(*) FROM datasets WHERE project_id = ? {visible}", (project_id,)).fetchone()[0]
    row = connection.execute(
        f"""
        SELECT COUNT(*) AS images, COALESCE(SUM({IMAGE_STATE} IN ('pending', 'reviewed')), 0) AS annotated,
            COALESCE(SUM(a.drafts), 0) AS drafts
        FROM images JOIN datasets USING (dataset_id) LEFT JOIN ({IMAGE_TOTALS.format(where='')}) a ON a.image_id = images.image_id
        WHERE datasets.project_id = ? {visible}
        """, (project_id,)).fetchone()
    counts.update(images=row["images"], annotated_images=row["annotated"], pending_annotations=row["drafts"])
    if "review_comments" in tables:  # An older project has no corrections yet.
        row = connection.execute(
            f"""
            SELECT COALESCE(SUM({REVIEW_FILTERS["correction"]}), 0) AS images,
                COALESCE(SUM((SELECT COUNT(*) FROM annotations b WHERE b.image_id = images.image_id
                    AND b.status = 'draft' AND b.needs_correction)), 0) AS annotations
            FROM images JOIN datasets USING (dataset_id) WHERE datasets.project_id = ? {visible}
            """, (project_id,)).fetchone()
        counts["correction_images"] = row["images"]
        counts["pending_annotations"] -= row["annotations"]
    if "copied_from" in columns:
        activity.extend(_event(row["created_at"], row["created_by"], "dataset_created", "", row["name"]) for row in connection.execute(
            """
            SELECT created_at, created_by, name FROM datasets
            WHERE project_id = ? AND format IS NULL AND copied_from IS NULL ORDER BY created_at DESC LIMIT ?
            """, (project_id, RECENT)))
    if "dataset_events" in tables:
        activity.extend(_event(row["created_at"], row["actor"], row["action"], row["detail"], row["name"]) for row in connection.execute(
            """
            SELECT dataset_events.*, datasets.name FROM dataset_events JOIN datasets USING (dataset_id)
            WHERE dataset_events.project_id = ? ORDER BY event_id DESC LIMIT ?
            """, (project_id, RECENT)))
    if "import_jobs" in tables:
        activity.extend(_event(row["completed_at"], row["confirmed_by"], "imported", row["name"], row["dataset"] or "") for row in connection.execute(
            """
            SELECT import_jobs.*, datasets.name AS dataset FROM import_jobs LEFT JOIN datasets USING (dataset_id)
            WHERE import_jobs.project_id = ? AND import_jobs.status = 'completed' ORDER BY completed_at DESC LIMIT ?
            """, (project_id, RECENT)))
    # Single annotation changes would flood the list, so they are counted per dataset, day, and action.
    activity.extend(_event(row["at"], "", f"annotations_{row['action']}", str(row["total"]), row["name"]) for row in connection.execute(
        """
        SELECT MAX(r.created_at) AS at, r.action, COUNT(*) AS total, datasets.name
        FROM annotation_revisions r JOIN images USING (image_id) JOIN datasets USING (dataset_id)
        WHERE datasets.project_id = ? AND r.action IN ('created', 'edited', 'accepted', 'rejected', 'deleted', 'needs_correction')
        GROUP BY substr(r.created_at, 1, 10), r.action, datasets.dataset_id ORDER BY at DESC LIMIT ?
        """, (project_id, RECENT)))


def _versions(connection, tables, project_id, counts, activity):
    if "coco_master_versions" in tables:
        activity.extend(_event(row["created_at"], "", "version_published", row["version_name"]) for row in connection.execute(
            "SELECT created_at, version_name FROM coco_master_versions WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
            (project_id, RECENT)))


def _training(connection, tables, project_id, counts, activity):
    if "training_jobs" not in tables:
        return
    for row in connection.execute("SELECT status, COUNT(*) FROM training_jobs WHERE project_id = ? GROUP BY status", (project_id,)):
        counts["training_jobs"] += row[1]
        counts["active_training_jobs"] += row[1] if row[0] in ("queued", "running") else 0
    activity.extend(_event(row["created_at"], row["created_by"], "training_job_created", row["configuration_name"]) for row in connection.execute(
        "SELECT created_at, created_by, configuration_name FROM training_jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
        (project_id, RECENT)))


def _models(connection, tables, project_id, counts, activity):
    if "model_packages" not in tables:
        return
    counts["models"] = connection.execute("SELECT COUNT(*) FROM model_packages WHERE project_id = ?", (project_id,)).fetchone()[0]
    activity.extend(_event(row["registered_at"], row["registered_by"], "model_registered", f"{row['model_name']} {row['model_version']}")
                    for row in connection.execute(
        "SELECT registered_at, registered_by, model_name, model_version FROM model_packages WHERE project_id = ? ORDER BY registered_at DESC LIMIT ?",
        (project_id, RECENT)))
