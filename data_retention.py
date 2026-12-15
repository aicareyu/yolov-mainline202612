"""Local data retention — delete inspection data older than RETENTION_DAYS (default 90)."""
import os
import sqlite3
from datetime import datetime, timedelta

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RETENTION_DAYS = 90

# Folders cleaned by age when files are older than retention period
CLEANUP_DIRS = (
    "uploads",
    os.path.join("uploads", "videos"),
    os.path.join("results", "videos"),
)


def get_retention_days():
    try:
        return max(1, int(os.environ.get("RETENTION_DAYS", DEFAULT_RETENTION_DAYS)))
    except (TypeError, ValueError):
        return DEFAULT_RETENTION_DAYS


def _cutoff_datetime(retention_days):
    return datetime.now() - timedelta(days=retention_days)


def _safe_delete_file(path, allowed_roots):
    """Delete file only if it resolves under an allowed workspace directory."""
    if not path or not os.path.isfile(path):
        return False
    abs_path = os.path.abspath(path)
    for root in allowed_roots:
        root_abs = os.path.abspath(root)
        if abs_path == root_abs or abs_path.startswith(root_abs + os.sep):
            os.remove(abs_path)
            return True
    return False


def _iter_stale_files(directory, cutoff_ts, allowed_roots):
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        try:
            if os.path.getmtime(path) < cutoff_ts:
                if _safe_delete_file(path, allowed_roots):
                    yield path
        except OSError:
            continue


def cleanup_expired_records(get_db_connection, return_db_connection, use_sqlite, upload_folder=None):
    """
    Delete detection DB rows and linked media older than retention period.
    Returns summary dict.
    """
    retention_days = get_retention_days()
    cutoff = _cutoff_datetime(retention_days)
    cutoff_ts = cutoff.timestamp()
    upload_folder = upload_folder or os.path.join(WORKSPACE, "uploads")

    allowed_roots = [
        os.path.join(WORKSPACE, "uploads"),
        os.path.join(WORKSPACE, "results"),
    ]

    deleted_files = []
    deleted_records = 0
    errors = []

    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        if use_sqlite:
            cursor.execute(
                """
                SELECT id, image_path FROM detection_results
                WHERE detection_timestamp < ?
                """,
                (cutoff.isoformat(sep=" ", timespec="seconds"),),
            )
        else:
            cursor.execute(
                """
                SELECT id, image_path FROM detection_results
                WHERE detection_timestamp < %s
                """,
                (cutoff,), 
            )

        rows = cursor.fetchall()
        record_ids = []
        for row in rows:
            record_ids.append(row[0])
            image_path = row[1]
            try:
                if _safe_delete_file(image_path, allowed_roots):
                    deleted_files.append(image_path)
            except OSError as e:
                errors.append(f"file {image_path}: {e}")

        if record_ids:
            if use_sqlite:
                placeholders = ",".join("?" for _ in record_ids)
                cursor.execute(
                    f"DELETE FROM detection_results WHERE id IN ({placeholders})",
                    record_ids,
                )
            else:
                placeholders = ",".join("%s" for _ in record_ids)
                cursor.execute(
                    f"DELETE FROM detection_results WHERE id IN ({placeholders})",
                    record_ids,
                )
            deleted_records = cursor.rowcount

        conn.commit()
    except Exception as e:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        errors.append(str(e))
    finally:
        if conn is not None:
            return_db_connection(conn)

    stale_orphans = []
    for rel_dir in CLEANUP_DIRS:
        directory = os.path.join(WORKSPACE, rel_dir)
        for path in _iter_stale_files(directory, cutoff_ts, allowed_roots):
            stale_orphans.append(path)

    deleted_files.extend(stale_orphans)

    summary = {
        "retention_days": retention_days,
        "cutoff": cutoff.isoformat(),
        "deleted_records": deleted_records,
        "deleted_files": len(deleted_files),
        "errors": errors,
    }
    return summary


def run_retention_standalone(sqlite_db_path="yolo_detection.db"):
    """CLI/cron entrypoint using SQLite only."""
    use_sqlite = True

    def get_conn():
        conn = sqlite3.connect(os.path.join(WORKSPACE, sqlite_db_path))
        return conn

    def return_conn(conn):
        conn.close()

    return cleanup_expired_records(get_conn, return_conn, use_sqlite)


if __name__ == "__main__":
    result = run_retention_standalone()
    print(
        f"Retention cleanup ({result['retention_days']} days): "
        f"{result['deleted_records']} DB rows, "
        f"{result['deleted_files']} files removed "
        f"(cutoff {result['cutoff']})"
    )
    if result["errors"]:
        print("Errors:", result["errors"])
