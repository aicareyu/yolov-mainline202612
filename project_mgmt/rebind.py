"""Give a copied project its own project ID everywhere its records are matched by ID.

Published dataset versions include the project ID in their checksum. Their
manifests are stamped again here, and the new checksum replaces the old one in
the files and tables that quote it. A manifest that did not match its checksum
before the copy keeps its old one, so the integrity check still reports it.

Two databases are left alone: inspection results and training jobs describe
work done by the original project.
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

MANIFESTS = {"master_manifest.json", "dataset_manifest.json"}
DATABASES = ("annotations.db", "training_dataset_management.db", "training_configurations.db", "model_registry.db")


def copy_tree_file(source, target):
    """For shutil.copytree: copy a database through SQLite, so a write in progress cannot tear it."""
    import shutil

    if Path(source).suffix != ".db":
        return shutil.copy2(source, target)
    copy_database(source, target)
    return target


def copy_database(source, target):
    uri = f"{Path(source).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as origin, closing(sqlite3.connect(target)) as copy:
        origin.backup(copy)


def rebind_project(folder, old_id, new_id):
    tools = Path(folder) / "tools"
    if not old_id or old_id == new_id or not tools.is_dir():
        return
    changes = {old_id: new_id}
    documents = [path for name in ("coco_masters", "training_datasets") for path in tools.glob(f"*/{name}/*/**/*.json")]
    for path in documents:
        if path.name in MANIFESTS:
            _restamp(path, changes)
    for path in documents:
        if path.name not in MANIFESTS:
            text = path.read_text(encoding="utf-8")
            changed = _replace(text, changes)
            if changed != text:
                path.write_text(changed, encoding="utf-8")
    for tool in tools.iterdir():
        for name in DATABASES:
            if (tool / name).is_file():
                _rewrite_database(tool / name, changes)


def _restamp(path, changes):
    from annotation.coco_master import _checksum  # Both kinds of manifest use this same calculation.

    manifest = json.loads(path.read_text(encoding="utf-8"))
    old_id, new_id = next(iter(changes.items()))
    if manifest.get("project_id") != old_id:
        return
    stamp = manifest.get("manifest_sha256")
    intact = stamp == _checksum(manifest)
    manifest["project_id"] = new_id
    if intact:
        manifest["manifest_sha256"] = _checksum(manifest)
        changes[stamp] = manifest["manifest_sha256"]
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _replace(text, changes):
    for old, new in changes.items():
        text = text.replace(old, new)
    return text


def _rewrite_database(path, changes):
    """Project IDs and checksums are long random strings, so replacing them as text is exact."""
    with closing(sqlite3.connect(path)) as connection, connection:
        tables = [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            columns = [row[1] for row in connection.execute(f'PRAGMA table_info("{table}")') if "TEXT" in (row[2] or "").upper()]
            for column in columns:
                for old, new in changes.items():
                    connection.execute(
                        f'UPDATE "{table}" SET "{column}" = replace("{column}", ?, ?) WHERE instr("{column}", ?) > 0', (old, new, old))
        if "import_jobs" in tables:
            # Uploaded files that are still waiting belong to the original project.
            connection.execute(
                """
                UPDATE import_jobs SET status = 'cancelled', owner = NULL, error = 'This import belongs to the original project.'
                WHERE status NOT IN ('completed', 'cancelled')
                """)
            connection.execute("UPDATE datasets SET status = 'active' WHERE status = 'importing'")
