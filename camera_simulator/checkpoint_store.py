"""Checkpoint rows for one camera inside a cycle.

The table is additive. Existing cycle, inspection, and station tables are not altered.
"""

import json
import sqlite3
from pathlib import Path

from camera_simulator.store import now


def database_for(target):
    if target is None:
        from app_config import APP_ROOT
        return Path(APP_ROOT) / "simulator_station.db"
    return Path(target["database"])


def ensure_checkpoint_table(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cycle_checkpoint_observations (
            cycle_id TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            checkpoint_id INTEGER NOT NULL,
            checkpoint_name TEXT,
            category TEXT,
            current_status TEXT,
            confidence REAL,
            bbox TEXT,
            reason TEXT,
            observed_at TEXT NOT NULL,
            inspection_id TEXT,
            PRIMARY KEY (cycle_id, camera_id, checkpoint_id)
        )
        """
    )


def build_checkpoint_observations(cycle_id, camera_id, inspection_id, checkpoint_results, observed_at=None):
    """One row per checkpoint the inspection actually returned."""
    stamp = observed_at or now()
    rows = []
    for item in checkpoint_results or []:
        if not isinstance(item, dict) or item.get("id") is None:
            continue
        bbox = item.get("bbox")
        rows.append({
            "cycle_id": cycle_id,
            "camera_id": camera_id,
            "checkpoint_id": int(item["id"]),
            "checkpoint_name": item.get("name"),
            "category": item.get("status"),
            "current_status": item.get("current_status"),
            "confidence": item.get("confidence"),
            "bbox": bbox if isinstance(bbox, list) else None,
            "reason": item.get("reason"),
            "observed_at": stamp,
            "inspection_id": None if inspection_id is None else str(inspection_id),
        })
    return rows


def save_checkpoint_observations(database, rows):
    if not rows:
        return 0
    path = Path(database)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        ensure_checkpoint_table(connection)
        saved = 0
        for row in rows:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO cycle_checkpoint_observations (
                    cycle_id, camera_id, checkpoint_id, checkpoint_name, category,
                    current_status, confidence, bbox, reason, observed_at, inspection_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["cycle_id"],
                    row["camera_id"],
                    row["checkpoint_id"],
                    row.get("checkpoint_name"),
                    row.get("category"),
                    row.get("current_status"),
                    row.get("confidence"),
                    json.dumps(row["bbox"]) if row.get("bbox") is not None else None,
                    row.get("reason"),
                    row["observed_at"],
                    row.get("inspection_id"),
                ),
            )
            saved += cursor.rowcount
        connection.commit()
        return saved
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def list_checkpoint_observations(database, cycle_id):
    path = Path(database)
    if not path.is_file():
        return []
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        exists = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='cycle_checkpoint_observations'"
        ).fetchone()
        if not exists:
            return []
        found = connection.execute(
            """
            SELECT cycle_id, camera_id, checkpoint_id, checkpoint_name, category,
                   current_status, confidence, bbox, reason, observed_at, inspection_id
            FROM cycle_checkpoint_observations
            WHERE cycle_id = ?
            ORDER BY camera_id, checkpoint_id
            """,
            (cycle_id,),
        ).fetchall()
    finally:
        connection.close()
    rows = []
    for item in found:
        row = dict(item)
        if row.get("bbox"):
            try:
                row["bbox"] = json.loads(row["bbox"])
            except json.JSONDecodeError:
                row["bbox"] = None
        rows.append(row)
    return rows
