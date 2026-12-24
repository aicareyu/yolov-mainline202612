"""Keep the summaries in PostgreSQL, or in a small SQLite file when PostgreSQL is not in use.

The station's own history database is not touched. When neither store works,
the summaries are read from the projects each time.
"""

import json
import sqlite3
import threading
from contextlib import contextmanager

from app_config import logger, safe_error
from platform_index.collect import COUNTS, collect, signature
from project_mgmt.schema import PROJECT_FILE
from project_mgmt.service import now
from project_mgmt.storage import load_list, project_dir, projects_root

TABLE = """
    CREATE TABLE IF NOT EXISTS platform_project_index (
        project_id TEXT PRIMARY KEY,
        signature TEXT NOT NULL,
        summary_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
"""


class PlatformIndex:
    def __init__(self, get_connection, return_connection, uses_postgres):
        self._get = get_connection
        self._return = return_connection
        self._uses_postgres = uses_postgres
        self._lock = threading.Lock()

    def overview(self, limit=30):
        """Counts for every listed project, totals, and the newest activity."""
        with self._lock:
            projects = self._refresh()
        totals = {name: sum(item["counts"][name] for item in projects) for name in COUNTS}
        activity = [{**event, "project": item["name"]} for item in projects for event in item.pop("activity")]
        activity.sort(key=lambda event: event["at"], reverse=True)
        return {"totals": totals, "projects": projects, "activity": activity[:limit]}

    def _refresh(self):
        stored, usable = self._load()
        projects, changed, listed = [], [], []
        for entry in load_list()["projects"]:
            project_id, name = entry.get("projectId"), entry.get("name")
            listed.append(project_id)
            item = {"project_id": project_id, "name": name, "available": False, "counts": dict.fromkeys(COUNTS, 0), "activity": []}
            projects.append(item)
            try:
                folder = project_dir(entry.get("folder") or name)
                if not (folder / PROJECT_FILE).is_file():
                    continue
                mark = signature(folder, name)
                known = stored.get(project_id)
                if known and known[0] == mark:
                    summary = json.loads(known[1])
                else:
                    summary = collect(folder, project_id)
                    changed.append((project_id, mark, json.dumps(summary), now()))
                item.update(available=True, **summary)
            except Exception as exc:
                # One unreadable project must not hide the others.
                logger.warning("Dashboard could not read project %s: %s", name, exc)
        gone = [project_id for project_id in stored if project_id not in listed]
        if usable and (changed or gone):
            self._save(changed, gone)
        return projects

    def _load(self):
        try:
            with self._cursor() as (cursor, _mark):
                cursor.execute(TABLE)
                cursor.execute("SELECT project_id, signature, summary_json FROM platform_project_index")
                return {row[0]: (row[1], row[2]) for row in cursor.fetchall()}, True
        except Exception as exc:
            logger.warning("The dashboard index is unavailable: %s", safe_error(exc))
            return {}, False

    def _save(self, changed, gone):
        try:
            with self._cursor() as (cursor, mark):
                for row in changed:
                    cursor.execute(
                        f"""
                        INSERT INTO platform_project_index (project_id, signature, summary_json, updated_at)
                        VALUES ({mark}, {mark}, {mark}, {mark})
                        ON CONFLICT (project_id) DO UPDATE SET signature = excluded.signature,
                            summary_json = excluded.summary_json, updated_at = excluded.updated_at
                        """, row)
                for project_id in gone:
                    cursor.execute(f"DELETE FROM platform_project_index WHERE project_id = {mark}", (project_id,))
        except Exception as exc:
            logger.warning("The dashboard index could not be saved: %s", safe_error(exc))

    @contextmanager
    def _cursor(self):
        """Yield (cursor, parameter mark) in one transaction."""
        if self._uses_postgres():
            connection, give_back = self._get(), self._return
        else:
            path = projects_root() / "_platform" / "index.db"
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(path, timeout=5)
            give_back = sqlite3.Connection.close
        try:
            yield connection.cursor(), "%s" if give_back is self._return else "?"
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            give_back(connection)
