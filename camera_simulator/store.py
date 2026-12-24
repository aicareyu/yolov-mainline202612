"""Cycle and observation records. Project rows stay in that project's database."""

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

SCHEMA = "1.0"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ensure_schema(connection):
    connection.execute("BEGIN IMMEDIATE")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS simulator_schema (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "INSERT OR IGNORE INTO simulator_schema(key, value) VALUES ('simulator_schema', ?)",
        (SCHEMA,),
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS simulator_cycles (
            cycle_id TEXT PRIMARY KEY,
            session_id TEXT,
            project_id TEXT,
            project_name TEXT,
            created TEXT NOT NULL,
            status TEXT NOT NULL,
            trigger_mode TEXT,
            pairing TEXT,
            error TEXT,
            client_request_id TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS simulator_observations (
            observation_id TEXT PRIMARY KEY,
            cycle_id TEXT NOT NULL,
            session_id TEXT,
            project_id TEXT,
            camera_id TEXT NOT NULL,
            camera_name TEXT,
            image_name TEXT,
            image_path TEXT,
            captured_at TEXT,
            frame_counter INTEGER,
            capture_status TEXT,
            inspection_status TEXT,
            error TEXT,
            inspection_id TEXT,
            verdict TEXT,
            checkpoint_ids TEXT,
            UNIQUE(cycle_id, camera_id)
        )
        """
    )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_simulator_request
        ON simulator_cycles(session_id, client_request_id)
        WHERE client_request_id IS NOT NULL
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_simulator_session ON simulator_cycles(session_id, created)"
    )
    connection.commit()


def connect(database):
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    ensure_schema(connection)
    return connection


def find_request(database, session_id, client_request_id):
    if not client_request_id:
        return None
    connection = connect(database)
    try:
        row = connection.execute(
            """
            SELECT cycle_id FROM simulator_cycles
            WHERE session_id = ? AND client_request_id = ?
            """,
            (session_id, client_request_id),
        ).fetchone()
    finally:
        connection.close()
    return row["cycle_id"] if row else None


def save_cycle(database, cycle, observations):
    connection = connect(database)
    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            INSERT INTO simulator_cycles (
                cycle_id, session_id, project_id, project_name, created, status,
                trigger_mode, pairing, error, client_request_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cycle["cycle_id"],
                cycle.get("session_id"),
                cycle.get("project_id"),
                cycle.get("project_name"),
                cycle.get("created") or now(),
                cycle["status"],
                cycle.get("trigger_mode"),
                cycle.get("pairing"),
                cycle.get("error"),
                cycle.get("client_request_id"),
            ),
        )
        for item in observations:
            connection.execute(
                """
                INSERT INTO simulator_observations (
                    observation_id, cycle_id, session_id, project_id, camera_id, camera_name,
                    image_name, image_path, captured_at, frame_counter, capture_status,
                    inspection_status, error, inspection_id, verdict, checkpoint_ids
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.get("observation_id") or str(uuid.uuid4()),
                    cycle["cycle_id"],
                    cycle.get("session_id"),
                    cycle.get("project_id"),
                    item["camera_id"],
                    item.get("camera_name"),
                    item.get("image_name"),
                    item.get("image_path"),
                    item.get("captured_at"),
                    item.get("frame_counter"),
                    item.get("capture_status"),
                    item.get("inspection_status"),
                    item.get("error"),
                    item.get("inspection_id"),
                    item.get("verdict"),
                    json.dumps(item.get("checkpoint_ids") or []),
                ),
            )
        connection.commit()
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def load_cycle(database, cycle_id):
    connection = connect(database)
    try:
        cycle = connection.execute(
            "SELECT * FROM simulator_cycles WHERE cycle_id = ?",
            (cycle_id,),
        ).fetchone()
        if not cycle:
            return None
        rows = connection.execute(
            "SELECT * FROM simulator_observations WHERE cycle_id = ? ORDER BY camera_id",
            (cycle_id,),
        ).fetchall()
    finally:
        connection.close()
    payload = dict(cycle)
    payload["observations"] = []
    for row in rows:
        item = dict(row)
        try:
            item["checkpoint_ids"] = json.loads(item.get("checkpoint_ids") or "[]")
        except json.JSONDecodeError:
            item["checkpoint_ids"] = []
        payload["observations"].append(item)
    return payload


def latest_for_session(database, session_id):
    if not Path(database).is_file():
        return None
    connection = connect(database)
    try:
        row = connection.execute(
            """
            SELECT cycle_id FROM simulator_cycles
            WHERE session_id = ?
            ORDER BY created DESC LIMIT 1
            """,
            (session_id,),
        ).fetchone()
    finally:
        connection.close()
    if not row:
        return None
    return load_cycle(database, row["cycle_id"])
