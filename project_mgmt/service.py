"""Create, open, save, copy, rename, lock, and recover projects."""

import os
import shutil
import socket
import sqlite3
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import os_compat
from app_config import logger
from platform_jobs.runner import import_runner
from project_mgmt.rebind import copy_database, copy_tree_file, rebind_project
from project_mgmt.schema import (
    APPLICATION_VERSION,
    LOCK_FILE,
    PROJECT_FILE,
    RECIPE_FILE,
    SCHEMA_VERSION,
)
from project_mgmt.storage import (
    ProjectError,
    assert_relative_tree,
    find_entry,
    init_results_db,
    load_list,
    minimal_png,
    project_dir,
    projects_root,
    read_json,
    save_list,
    validate_name,
    write_json,
)

_OPEN = {"projectId": None, "user": None, "dirty": False}
_BACKUP_ERRORS = {}
_SETTINGS_SUFFIXES = {".aieproj", ".json", ".db", ".txt", ".log", ".yaml", ".yml", ".csv"}
_VERSION_FOLDERS = {"coco_masters", "training_datasets", "evaluations"}  # Fixed once published.


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def stamp():
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def _entry_view(entry, folder):
    locked, holder = _lock_holder(folder)
    status = "saved"
    if not folder.is_dir() or not (folder / PROJECT_FILE).is_file():
        status = "missing"
    elif _OPEN["projectId"] == entry.get("projectId"):
        status = "open"
    elif locked:
        status = "read-only"
    elif not os.access(folder, os.W_OK):
        status = "read-only"
    return {
        "projectId": entry.get("projectId"),
        "name": entry.get("name"),
        "description": entry.get("description") or "",
        "created": entry.get("created"),
        "modified": entry.get("modified"),
        "lastOpened": entry.get("lastOpened"),
        "status": status,
        "dirty": bool(_OPEN["projectId"] == entry.get("projectId") and _OPEN["dirty"]),
        "toolCount": entry.get("toolCount") or 0,
        "activeModels": entry.get("activeModels") or [],
        "lockedBy": holder,
    }


def list_projects():
    data = load_list()
    rows = []
    for entry in data["projects"]:
        try:
            folder = project_dir(entry.get("folder") or entry.get("name"))
        except ProjectError:
            continue
        rows.append(_entry_view(entry, folder))
    return {"projectsRoot": str(projects_root()), "current": current_summary(), "projects": rows}


def current_summary():
    if not _OPEN["projectId"]:
        return None
    data, entry = find_entry(project_id=_OPEN["projectId"])
    if not entry:
        return {"projectId": _OPEN["projectId"], "dirty": _OPEN["dirty"]}
    folder = project_dir(entry["folder"])
    view = _entry_view(entry, folder)
    view["dirty"] = _OPEN["dirty"]
    view["openedBy"] = _OPEN["user"]
    return view


def _blank_tool():
    return {
        "schemaVersion": SCHEMA_VERSION,
        "toolId": "tool_001",
        "name": "Inspection",
        "type": "yolo",
        "activeModelVersion": "v1",
        "modelPath": "tools/tool_001/models/v1",
    }


def _project_document(project_id, name, description):
    moment = now()
    return {
        "schemaVersion": SCHEMA_VERSION,
        "projectId": project_id,
        "name": name,
        "description": description or "",
        "created": moment,
        "modified": moment,
        "lastOpened": None,
        "applicationVersion": APPLICATION_VERSION,
        "projectVersion": 1,
        "activeRecipe": RECIPE_FILE,
        "tools": ["tool_001"],
        "models": [{"tool": "tool_001", "version": "v1", "path": "tools/tool_001/models/v1"}],
        "datasets": [{"tool": "tool_001", "path": "tools/tool_001/dataset.json"}],
        "settings": {},
    }


def _write_tree(folder, document):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "tools" / "tool_001" / "images").mkdir(parents=True)
    (folder / "tools" / "tool_001" / "labels").mkdir(parents=True)
    (folder / "tools" / "tool_001" / "models" / "v1").mkdir(parents=True)
    (folder / "backups").mkdir()
    (folder / "logs").mkdir()
    (folder / "results").mkdir()
    write_json(folder / PROJECT_FILE, document)
    write_json(folder / RECIPE_FILE, {
        "schemaVersion": SCHEMA_VERSION,
        "cameras": [],
        "thresholds": {},
        "rules": {},
    })
    write_json(folder / "tools" / "tool_001" / "tool.json", _blank_tool())
    write_json(folder / "tools" / "tool_001" / "dataset.json", {
        "schemaVersion": SCHEMA_VERSION,
        "images": "tools/tool_001/images",
        "labels": "tools/tool_001/labels",
        "items": [],
    })
    write_json(folder / "tools" / "tool_001" / "models" / "v1" / "model.json", {
        "schemaVersion": SCHEMA_VERSION,
        "version": "v1",
        "file": None,
        "active": True,
    })
    (folder / "thumbnail.png").write_bytes(minimal_png())
    init_results_db(folder)
    (folder / "logs" / "project.log").write_text(f"{now()} created {document['name']}\n", encoding="utf-8")


def _summarize(document):
    return {
        "projectId": document["projectId"],
        "name": document["name"],
        "folder": document["name"],
        "description": document.get("description") or "",
        "created": document.get("created"),
        "modified": document.get("modified"),
        "lastOpened": document.get("lastOpened"),
        "toolCount": len(document.get("tools") or []),
        "activeModels": [
            f"{item.get('tool')}/{item.get('version')}"
            for item in (document.get("models") or [])
        ],
    }


def create_project(name, description, user):
    _require(user, {"admin"})
    clean = validate_name(name)
    data, existing = find_entry(name=clean)
    if existing:
        raise ProjectError("A project with that name is already in the list.")
    folder = project_dir(clean)
    if folder.exists():
        raise ProjectError("A folder with that name already exists.")
    document = _project_document(str(uuid.uuid4()), clean, description)
    assert_relative_tree(document)
    _write_tree(folder, document)
    data["projects"].append(_summarize(document))
    save_list(data)
    _log(folder, f"created by {user['username']}")
    return _entry_view(_summarize(document), folder)


def _load_document(folder):
    path = folder / PROJECT_FILE
    if not path.is_file():
        raise ProjectError("Project file is missing.", 404)
    document = read_json(path)
    if document.get("schemaVersion") != SCHEMA_VERSION:
        raise ProjectError("Project version is not supported.", 400)
    assert_relative_tree(document)
    return document


def _pid_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os_compat.WINDOWS:
        return os_compat.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_lock(folder):
    path = folder / LOCK_FILE
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def _lock_holder(folder):
    lock = _read_lock(folder)
    if not lock or not _pid_alive(lock.get("pid")):
        return False, None
    return True, lock.get("user")


def _write_lock(folder, user):
    write_json(folder / LOCK_FILE, {
        "schemaVersion": SCHEMA_VERSION,
        "user": user["username"],
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "opened": now(),
    })


def _clear_lock(folder, user):
    lock = _read_lock(folder)
    if not lock:
        return
    if lock.get("user") != user["username"] and lock.get("pid") != os.getpid():
        return
    try:
        (folder / LOCK_FILE).unlink()
    except OSError:
        pass


def open_project(project_id, user, discard=False):
    _require(user, {"admin", "maintenance", "operator"})
    data, entry = find_entry(project_id=project_id)
    if not entry:
        raise ProjectError("Project is not in the list.", 404)
    folder = project_dir(entry["folder"])
    document = _load_document(folder)
    writable = user["role"] in {"admin", "maintenance"}
    held, holder = _lock_holder(folder)
    if _OPEN["projectId"] and _OPEN["projectId"] != project_id and _OPEN["user"] not in (None, user["username"]):
        if writable:
            raise ProjectError("Another project is already open on this station.", 409)
        writable = False
    elif _OPEN["projectId"] and _OPEN["projectId"] != project_id and _OPEN["user"] == user["username"]:
        if _OPEN["dirty"] and not discard:
            raise ProjectError("Save or discard unsaved changes before switching projects.", 409)
        previous = find_entry(project_id=_OPEN["projectId"])[1]
        if previous:
            _clear_lock(project_dir(previous["folder"]), user)
        _OPEN.update(projectId=None, user=None, dirty=False)
    if writable and held and holder != user["username"]:
        raise ProjectError(f"Project is open by {holder}.", 409)
    if writable:
        _write_lock(folder, user)
        _OPEN.update(projectId=project_id, user=user["username"], dirty=False)
    document["lastOpened"] = now()
    write_json(folder / PROJECT_FILE, document)
    entry["lastOpened"] = document["lastOpened"]
    save_list(data)
    view = _entry_view(entry, folder)
    if not writable:
        view["status"] = "read-only"
        view["dirty"] = False
    else:
        view["dirty"] = False
    view["recipe"] = read_json(folder / RECIPE_FILE)
    _log(folder, f"opened by {user['username']}")
    return view


def close_project(user, discard=False):
    _require(user, {"admin", "maintenance", "operator"})
    if _OPEN["projectId"] and _OPEN["user"] == user.get("username"):
        if _OPEN["dirty"] and not discard:
            raise ProjectError("Save or discard unsaved changes before closing.", 409)
        _data, entry = find_entry(project_id=_OPEN["projectId"])
        if entry:
            _clear_lock(project_dir(entry["folder"]), user)
            _log(project_dir(entry["folder"]), f"closed by {user['username']}")
        _OPEN.update(projectId=None, user=None, dirty=False)
    return {"closed": True}


def update_current(user, fields):
    _require(user, {"admin", "maintenance"})
    folder, document, entry, data = _require_open(user)
    if "description" in fields:
        document["description"] = str(fields.get("description") or "")
    if "settings" in fields and isinstance(fields["settings"], dict):
        document["settings"] = fields["settings"]
    assert_relative_tree(document)
    document["modified"] = now()
    write_json(folder / PROJECT_FILE, document)
    entry["description"] = document["description"]
    entry["modified"] = document["modified"]
    save_list(data)
    _OPEN["dirty"] = True
    view = _entry_view(entry, folder)
    view["dirty"] = True
    return view


def save_project(user, reason="save"):
    _require(user, {"admin", "maintenance"})
    folder, document, entry, data = _require_open(user)
    backup_project(folder, document["name"])
    document["modified"] = now()
    document["projectVersion"] = int(document.get("projectVersion") or 1) + 1
    assert_relative_tree(document)
    write_json(folder / PROJECT_FILE, document)
    entry["modified"] = document["modified"]
    entry["description"] = document.get("description") or ""
    entry["toolCount"] = len(document.get("tools") or [])
    entry["activeModels"] = _summarize(document)["activeModels"]
    save_list(data)
    _OPEN["dirty"] = False
    _log(folder, reason)
    _trim_backups(folder)
    view = _entry_view(entry, folder)
    view["dirty"] = False
    view["status"] = "open"
    return view


def autosave_open_project():
    if not _OPEN["projectId"] or not _OPEN["dirty"] or not _OPEN["user"]:
        return {"autosaved": False}
    return save_project({"username": _OPEN["user"], "role": "maintenance"}, reason="autosave")


def duplicate_project(project_id, new_name, user):
    _require(user, {"admin", "maintenance"})
    clean = validate_name(new_name)
    data, source = find_entry(project_id=project_id)
    if not source:
        raise ProjectError("Project is not in the list.", 404)
    if find_entry(name=clean)[1]:
        raise ProjectError("A project with that name is already in the list.")
    src = project_dir(source["folder"])
    dest = project_dir(clean)
    if dest.exists():
        raise ProjectError("A folder with that name already exists.")
    try:
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("backups", ".lock", "*.tmp", "training_runs"), copy_function=copy_tree_file)
        (dest / "backups").mkdir(exist_ok=True)
        document = _load_document(dest)
        document["projectId"] = str(uuid.uuid4())
        document["name"] = clean
        document["created"] = now()
        document["modified"] = document["created"]
        document["projectVersion"] = 1
        write_json(dest / PROJECT_FILE, document)
        rebind_project(dest, source["projectId"], document["projectId"])
        init_results_db(dest)
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)  # A half-made copy would block the name.
        raise
    summary = _summarize(document)
    data["projects"].append(summary)
    save_list(data)
    _log(dest, f"duplicated from {source['name']} by {user['username']}")
    return _entry_view(summary, dest)


def rename_project(project_id, new_name, user):
    _require(user, {"admin"})
    if _OPEN["dirty"] and _OPEN["projectId"] == project_id:
        raise ProjectError("Save the project before renaming.", 409)
    clean = validate_name(new_name)
    data, entry = find_entry(project_id=project_id)
    if not entry:
        raise ProjectError("Project is not in the list.", 404)
    if find_entry(name=clean)[1]:
        raise ProjectError("A project with that name is already in the list.")
    folder = project_dir(entry["folder"])
    _require_no_training(folder, project_id)
    document = _load_document(folder)
    backup_project(folder, document["name"])
    document["name"] = clean
    document["modified"] = now()
    write_json(folder / PROJECT_FILE, document)
    dest = project_dir(clean)
    if dest.exists():
        raise ProjectError("A folder with that name already exists.")
    folder.rename(dest)
    entry["name"] = clean
    entry["folder"] = clean
    entry["modified"] = document["modified"]
    save_list(data)
    _log(dest, f"renamed by {user['username']}")
    return _entry_view(entry, dest)


def delete_project(project_id, confirm_name, user):
    _require(user, {"admin"})
    data, entry = find_entry(project_id=project_id)
    if not entry:
        raise ProjectError("Project is not in the list.", 404)
    if confirm_name != entry["name"]:
        raise ProjectError("Type the project name to confirm delete.")
    if _OPEN["projectId"] == project_id:
        raise ProjectError("Close the project before deleting it.", 409)
    folder = project_dir(entry["folder"])
    held, holder = _lock_holder(folder)
    if held:
        raise ProjectError(f"Project is open by {holder}.", 409)
    _require_no_training(folder, project_id)
    recycled = projects_root() / "_recycle" / f"{entry['name']}_{stamp()}"
    if folder.is_dir():
        shutil.move(str(folder), str(recycled))
    data["projects"] = [item for item in data["projects"] if item.get("projectId") != project_id]
    save_list(data)
    return {"deleted": True, "name": entry["name"]}


def backup_project(folder, name, full=False, label=None):
    """Save a ZIP in the project's backups folder.

    A settings backup holds databases, settings, and label files. A full backup
    also holds images, masks, dataset versions, and models.
    """
    folder = Path(folder)
    backups = folder / "backups"
    backups.mkdir(exist_ok=True)
    moment, kind = stamp(), label or ("full" if full else "settings")
    target, copy_number = backups / f"{name}_{moment}_{kind}.zip", 2
    while target.exists():  # Two in one second must not replace each other.
        target = backups / f"{name}_{moment}-{copy_number}_{kind}.zip"
        copy_number += 1
    temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tempfile.TemporaryDirectory(prefix=".backup-", suffix=".tmp", dir=backups) as area, \
                zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in folder.rglob("*"):
                relative = path.relative_to(folder)
                if relative.parts[0] in ("backups", LOCK_FILE) or path.name.endswith(".tmp") or not path.is_file():
                    continue
                if not full and not _in_settings_backup(relative):
                    continue
                if path.suffix == ".db":
                    copy = Path(area) / "copy.db"
                    copy.unlink(missing_ok=True)
                    copy_database(path, copy)
                    archive.write(copy, relative.as_posix())
                else:
                    # Images and weights are already compressed.
                    packed = path.suffix.lower() in _SETTINGS_SUFFIXES
                    archive.write(path, relative.as_posix(), zipfile.ZIP_DEFLATED if packed else zipfile.ZIP_STORED)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _in_settings_backup(relative):
    if relative.as_posix() == "thumbnail.png":
        return True
    return relative.suffix.lower() in _SETTINGS_SUFFIXES and not _VERSION_FOLDERS.intersection(relative.parts)


def _backup_kind(path):
    for kind in ("settings", "before-restore"):
        if path.stem.endswith(f"_{kind}"):
            return kind
    return "full"  # Backups made before settings backups existed hold the whole project.


def _backups(folder):
    return sorted((Path(folder) / "backups").glob("*.zip"), key=lambda item: item.stat().st_mtime, reverse=True)


def _trim_backups(folder, keep=10):
    """Only automatic backups are removed. Full backups stay until someone deletes them."""
    for kind, limit in (("settings", keep), ("before-restore", 3)):
        for old in [path for path in _backups(folder) if _backup_kind(path) == kind][limit:]:
            old.unlink()


def list_backups(project_id, user):
    _require(user, {"admin", "maintenance"})
    folder = _project_folder(project_id)
    running = import_runner.is_active(f"backup:{project_id}")
    return {
        "running": running,
        "error": None if running else _BACKUP_ERRORS.get(project_id),
        "backups": [
            {
                "name": path.name,
                "kind": _backup_kind(path),
                "bytes": path.stat().st_size,
                "created": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).astimezone().isoformat(timespec="seconds"),
            }
            for path in _backups(folder)
        ],
    }


def start_full_backup(project_id, user):
    """Write a full backup in the background, because it reads every image."""
    _require(user, {"admin", "maintenance"})
    folder = _project_folder(project_id)
    size = sum(path.stat().st_size for path in folder.rglob("*")
               if path.is_file() and path.relative_to(folder).parts[0] != "backups")
    if shutil.disk_usage(folder).free < size + 1024 ** 3:
        raise ProjectError(f"There is not enough free disk space for a full backup ({size // 1048576} MB plus 1 GB spare).", 507)

    def run():
        try:
            document = _load_document(folder)
            if document["projectId"] != project_id:
                raise ProjectError("The project moved before the backup started.", 409)
            path = backup_project(folder, document["name"], full=True)
            _log(folder, f"full backup {path.name} by {user['username']}")
        except Exception as exc:
            logger.exception("Full backup of project %s failed", project_id)
            _BACKUP_ERRORS[project_id] = exc.message if isinstance(exc, ProjectError) else "The full backup failed. See the application log."

    if not import_runner.is_active(f"backup:{project_id}"):
        _BACKUP_ERRORS.pop(project_id, None)
    if not import_runner.submit(f"backup:{project_id}", run):
        raise ProjectError("A full backup is already running.", 409)
    return list_backups(project_id, user)


def _project_folder(project_id):
    _data, entry = find_entry(project_id=project_id)
    if not entry:
        raise ProjectError("Project is not in the list.", 404)
    folder = project_dir(entry["folder"])
    if not folder.is_dir():
        raise ProjectError("The project folder is missing.", 404)
    return folder


def recover_project(project_id, user, backup=None):
    """Restore the named backup, or the newest usable one. Files that the backup does not hold stay as they are."""
    _require(user, {"admin", "maintenance"})
    if _OPEN["projectId"] == project_id:
        raise ProjectError("Close the project before restoring a backup.", 409)
    data, entry = find_entry(project_id=project_id)
    if not entry:
        raise ProjectError("Project is not in the list.", 404)
    folder = project_dir(entry["folder"])
    _require_no_training(folder, project_id)
    if backup is not None:
        candidates = [path for path in _backups(folder) if path.name == backup]
    else:
        candidates = [path for path in _backups(folder) if _backup_kind(path) != "before-restore"]
    full_backups = [path for path in _backups(folder) if _backup_kind(path) == "full"]
    restored = None
    for archive_path in candidates:
        try:
            with zipfile.ZipFile(archive_path) as archive:
                document = json_from_zip(archive, PROJECT_FILE)
            if document.get("schemaVersion") != SCHEMA_VERSION:
                continue
            assert_relative_tree(document)
            restored = archive_path
            break
        except (OSError, ValueError, KeyError, ProjectError, zipfile.BadZipFile):
            continue
    if restored is None:
        raise ProjectError("No valid backup is available.", 404)
    try:
        # A damaged project may not allow this, and that must not block its recovery.
        backup_project(folder, entry["name"], label="before-restore")
    except (OSError, sqlite3.Error, zipfile.BadZipFile) as exc:
        _log(folder, f"state before the restore could not be saved: {exc}")
    _extract_backup(restored, folder)
    if _backup_kind(restored) != "full":
        # A settings backup has no images, masks, or models. Missing ones come from the newest full backup.
        for archive_path in [path for path in full_backups if path != restored]:
            try:
                _extract_backup(archive_path, folder, missing_only=True)
                break
            except (OSError, zipfile.BadZipFile):
                continue
    document = _load_document(folder)
    entry["modified"] = document.get("modified")
    entry["description"] = document.get("description") or ""
    save_list(data)
    _log(folder, f"restored {restored.name} by {user['username']}")
    _trim_backups(folder)
    return _entry_view(entry, folder)


def _extract_backup(path, folder, missing_only=False):
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir() or info.filename == ".lock" or info.filename.startswith("backups/"):
                continue
            target = _safe_target(folder, info.filename)
            if missing_only and (target.exists() or _in_settings_backup(Path(info.filename))):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                with archive.open(info) as source, open(temporary, "wb") as dest:
                    shutil.copyfileobj(source, dest)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)


def json_from_zip(archive, name):
    import json
    with archive.open(name) as handle:
        return json.loads(handle.read().decode("utf-8"))


def _safe_target(folder, member):
    if member.startswith("/") or ".." in Path(member).parts or member.startswith("\\"):
        raise ProjectError("Package contains an unsafe path.", 400)
    target = (Path(folder) / member).resolve()
    root = Path(folder).resolve()
    if root not in target.parents and target != root:
        raise ProjectError("Package contains an unsafe path.", 400)
    return target


def _require_no_training(folder, project_id):
    from training import evaluation, runs  # Training uses this module.

    try:
        busy = runs.in_progress(folder, project_id) or evaluation.in_progress(folder, project_id)
    except sqlite3.Error:
        busy = False  # A damaged training database must not block recovery.
    if busy:
        raise ProjectError("A training or evaluation is running in this project. Pause or stop it first.", 409)


def _require_open(user):
    if not _OPEN["projectId"] or _OPEN["user"] != user["username"]:
        raise ProjectError("Open the project before changing it.", 409)
    data, entry = find_entry(project_id=_OPEN["projectId"])
    if not entry:
        raise ProjectError("Open project is not in the list.", 404)
    folder = project_dir(entry["folder"])
    return folder, _load_document(folder), entry, data


def _require(user, roles):
    if not user or user.get("role") not in roles:
        raise ProjectError("You do not have permission for this project action.", 403)


def _log(folder, message):
    path = Path(folder) / "logs" / "project.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"{now()} {message}\n")
