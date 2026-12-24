"""Versioned, additive changes to a project's annotations.db.

The version is kept in PRAGMA user_version. A migration only adds tables,
columns, and indexes. The database is copied to the project's backups folder
before an existing file is changed, and each upgrade is one transaction.
"""

import sqlite3
import uuid
from datetime import datetime

SCHEMA_VERSION = 5

_V1_COLUMNS = (
    ("datasets", "description", "TEXT NOT NULL DEFAULT ''"),
    ("datasets", "status", "TEXT NOT NULL DEFAULT 'active'"),
    ("datasets", "format", "TEXT"),
    ("datasets", "created_by", "TEXT"),
    ("classes", "source_category_id", "TEXT"),
    ("classes", "supercategory", "TEXT"),
    ("images", "source_name", "TEXT"),
    ("images", "source_image_id", "TEXT"),
    ("images", "import_id", "TEXT"),
    ("annotations", "geometry_type", "TEXT"),
    ("annotations", "source_annotation_id", "TEXT"),
    ("annotations", "import_id", "TEXT"),
    ("annotations", "created_by", "TEXT"),
    ("annotation_revisions", "actor", "TEXT"),
)

_V1_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS import_jobs (
        import_id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        name TEXT NOT NULL,
        source_type TEXT NOT NULL,
        status TEXT NOT NULL,
        stage TEXT NOT NULL,
        dataset_id TEXT,
        options_json TEXT NOT NULL DEFAULT '{}',
        summary_json TEXT,
        error TEXT,
        progress_done INTEGER NOT NULL DEFAULT 0,
        progress_total INTEGER NOT NULL DEFAULT 0,
        uploaded_files INTEGER NOT NULL DEFAULT 0,
        uploaded_bytes INTEGER NOT NULL DEFAULT 0,
        owner TEXT,
        heartbeat_at REAL,
        created_by TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        confirmed_by TEXT,
        confirmed_at TEXT,
        completed_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_import_jobs_project ON import_jobs(project_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS import_issues (
        issue_id INTEGER PRIMARY KEY AUTOINCREMENT,
        import_id TEXT NOT NULL,
        phase TEXT NOT NULL,
        severity TEXT NOT NULL,
        code TEXT NOT NULL,
        file TEXT NOT NULL,
        detail TEXT NOT NULL,
        affected_annotations INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (import_id) REFERENCES import_jobs(import_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_import_issues_job ON import_issues(import_id, severity)",
)

_V2_COLUMNS = (
    ("datasets", "archived_at", "TEXT"),
    ("datasets", "copied_from", "TEXT"),
    ("datasets", "copied_at", "TEXT"),
)

_V2_STATEMENTS = (
    # Removed images leave the images table, so exports, versions, and training cannot pick them up.
    """
    CREATE TABLE IF NOT EXISTS removed_images (
        image_id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        filename TEXT NOT NULL,
        checksum TEXT NOT NULL,
        image_json TEXT NOT NULL,
        annotations_json TEXT NOT NULL,
        annotation_count INTEGER NOT NULL,
        removed_by TEXT NOT NULL,
        removed_at TEXT NOT NULL,
        FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_removed_images_dataset ON removed_images(dataset_id, removed_at)",
    """
    CREATE TABLE IF NOT EXISTS dataset_splits (
        split_id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        scope TEXT NOT NULL,
        ratios_json TEXT NOT NULL,
        seed INTEGER NOT NULL,
        counts_json TEXT NOT NULL,
        created_by TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_dataset_splits_dataset ON dataset_splits(dataset_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS dataset_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id TEXT NOT NULL,
        dataset_id TEXT NOT NULL,
        actor TEXT NOT NULL,
        action TEXT NOT NULL,
        detail TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_dataset_events_dataset ON dataset_events(dataset_id, event_id)",
)


_V3_COLUMNS = (
    # Only meaningful while the status is draft. The status itself stays one of the three that exports know.
    ("annotations", "needs_correction", "INTEGER NOT NULL DEFAULT 0"),
    ("images", "needs_correction", "INTEGER NOT NULL DEFAULT 0"),
)

_V3_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS review_comments (
        comment_id INTEGER PRIMARY KEY AUTOINCREMENT,
        dataset_id TEXT NOT NULL,
        image_id TEXT NOT NULL,
        annotation_id TEXT,
        kind TEXT NOT NULL,
        body TEXT NOT NULL,
        author TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_review_comments_image ON review_comments(image_id, comment_id)",
    "CREATE INDEX IF NOT EXISTS idx_review_comments_dataset ON review_comments(dataset_id, comment_id)",
    "CREATE INDEX IF NOT EXISTS idx_revisions_image ON annotation_revisions(image_id, revision_id)",
)


_V4_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS export_jobs (
        export_id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        dataset_id TEXT NOT NULL,
        version_id TEXT,
        title TEXT NOT NULL,
        format TEXT NOT NULL,
        options_json TEXT NOT NULL,
        status TEXT NOT NULL,
        summary_json TEXT,
        error TEXT,
        progress_done INTEGER NOT NULL DEFAULT 0,
        progress_total INTEGER NOT NULL DEFAULT 0,
        size INTEGER,
        owner TEXT NOT NULL,
        heartbeat_at REAL NOT NULL,
        created_by TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        completed_at TEXT,
        FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_export_jobs_project ON export_jobs(project_id, created_at)",
)

_V5_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS autolabel_jobs (
        job_id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        dataset_id TEXT NOT NULL,
        options_json TEXT NOT NULL,
        status TEXT NOT NULL,
        note TEXT,
        summary_json TEXT,
        error TEXT,
        progress_done INTEGER NOT NULL DEFAULT 0,
        progress_total INTEGER NOT NULL DEFAULT 0,
        owner TEXT NOT NULL,
        heartbeat_at REAL NOT NULL,
        created_by TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        completed_at TEXT,
        FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_autolabel_jobs_dataset ON autolabel_jobs(dataset_id, created_at)",
)


class SchemaTooNew(Exception):
    """The database was written by a newer version of the application."""


def schema_version(connection):
    return int(connection.execute("PRAGMA user_version").fetchone()[0])


def migrate(connection, path, existing):
    """Bring one open database to SCHEMA_VERSION. `existing` asks for a backup first."""
    version = schema_version(connection)
    if version == SCHEMA_VERSION:
        return None
    if version > SCHEMA_VERSION:
        raise SchemaTooNew(f"annotations.db uses schema {version}. This application supports {SCHEMA_VERSION}.")
    backup = None
    connection.execute("BEGIN IMMEDIATE")
    try:
        # Another request may have upgraded the file while this one waited for the lock.
        version = schema_version(connection)
        if version < SCHEMA_VERSION:
            if existing:
                backup = _backup(path, version)
            if version < 1:
                _add(connection, _V1_COLUMNS, _V1_STATEMENTS)
            if version < 2:
                _add(connection, _V2_COLUMNS, _V2_STATEMENTS)
            if version < 3:
                _add(connection, _V3_COLUMNS, _V3_STATEMENTS)
            if version < 4:
                _add(connection, (), _V4_STATEMENTS)
            if version < 5:
                _add(connection, (), _V5_STATEMENTS)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return backup


def _add(connection, columns, statements):
    for table, column, declaration in columns:
        present = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        if column not in present:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
    for statement in statements:
        connection.execute(statement)


def _backup(path, version):
    # <project>/tools/tool_001/annotations.db -> <project>/backups
    folder = path.resolve().parents[2] / "backups"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = folder / f"annotations_schema-v{version}_{stamp}_{uuid.uuid4().hex[:6]}.db"
    source = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        copy = sqlite3.connect(target)
        try:
            source.backup(copy)
        finally:
            copy.close()
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        source.close()
    return target
