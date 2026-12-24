"""Project inspection results. Schema version 1.0.

Table inspection_results stores one row per completed inspection.
image_path and model_ref are relative. The station detection_results table
is not used by this module.
"""

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from project_mgmt.storage import ProjectError

SCHEMA_VERSION = "1.0"


def ensure_inspection_schema(database):
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('inspection_schema', ?)",
            (SCHEMA_VERSION,),
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inspection_results (
                inspection_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                project_name TEXT NOT NULL,
                created TEXT NOT NULL,
                image_name TEXT,
                image_path TEXT,
                camera_view TEXT,
                model_name TEXT,
                model_version TEXT,
                model_ref TEXT,
                checkpoint_ids TEXT,
                detection_details TEXT,
                confidence_scores TEXT,
                present_count INTEGER,
                missing_count INTEGER,
                verdict TEXT,
                processing_ms INTEGER,
                error TEXT,
                client_request_id TEXT,
                source TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_inspection_request
            ON inspection_results(project_id, client_request_id)
            WHERE client_request_id IS NOT NULL
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_inspection_created ON inspection_results(created)"
        )
        connection.commit()
    except sqlite3.Error as exc:
        connection.rollback()
        raise ProjectError("Inspection result was not saved.", 500) from exc
    finally:
        connection.close()


def find_request(database, project_id, client_request_id):
    if not client_request_id:
        return None
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute(
            """
            SELECT inspection_id, project_id, project_name, verdict
            FROM inspection_results
            WHERE project_id = ? AND client_request_id = ?
            """,
            (project_id, client_request_id),
        ).fetchone()
    finally:
        connection.close()
    if not row:
        return None
    return {
        "inspection_id": row["inspection_id"],
        "project_id": row["project_id"],
        "project_name": row["project_name"],
        "verdict": row["verdict"],
        "duplicate": True,
        "storage": "project",
    }


def insert_inspection(database, row):
    ensure_inspection_schema(database)
    existing = find_request(database, row["project_id"], row.get("client_request_id"))
    if existing:
        return existing
    inspection_id = row.get("inspection_id") or str(uuid.uuid4())
    connection = sqlite3.connect(database)
    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            INSERT INTO inspection_results (
                inspection_id, project_id, project_name, created, image_name, image_path,
                camera_view, model_name, model_version, model_ref, checkpoint_ids,
                detection_details, confidence_scores, present_count, missing_count,
                verdict, processing_ms, error, client_request_id, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inspection_id,
                row["project_id"],
                row["project_name"],
                row.get("created") or datetime.now().astimezone().isoformat(timespec="seconds"),
                row.get("image_name"),
                row.get("image_path"),
                row.get("camera_view"),
                row.get("model_name"),
                row.get("model_version"),
                row.get("model_ref"),
                json.dumps(row.get("checkpoint_ids") or []),
                json.dumps(row.get("detection_details") or []),
                json.dumps(row.get("confidence_scores") or []),
                int(row.get("present_count") or 0),
                int(row.get("missing_count") or 0),
                row.get("verdict"),
                row.get("processing_ms"),
                row.get("error"),
                row.get("client_request_id"),
                row.get("source") or "analyze",
            ),
        )
        connection.commit()
    except sqlite3.IntegrityError:
        connection.rollback()
        existing = find_request(database, row["project_id"], row.get("client_request_id"))
        if existing:
            return existing
        raise ProjectError("Inspection result was not saved.", 500)
    except sqlite3.Error as exc:
        connection.rollback()
        raise ProjectError("Inspection result was not saved.", 500) from exc
    finally:
        connection.close()
    return {
        "inspection_id": inspection_id,
        "project_id": row["project_id"],
        "project_name": row["project_name"],
        "verdict": row.get("verdict"),
        "duplicate": False,
        "storage": "project",
    }


def count_inspections(database):
    path = Path(database)
    if not path.is_file():
        return 0
    connection = sqlite3.connect(path)
    try:
        ensure = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='inspection_results'"
        ).fetchone()
        if not ensure:
            return 0
        return connection.execute("SELECT COUNT(*) FROM inspection_results").fetchone()[0]
    finally:
        connection.close()
