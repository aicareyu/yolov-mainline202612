"""ZIP project packages. Secrets, locks, and absolute paths stay out."""

import io
import json
import os
import shutil
import uuid
import zipfile
from pathlib import Path

from project_mgmt.rebind import rebind_project
from project_mgmt.schema import PROJECT_FILE, SCHEMA_VERSION
from project_mgmt.service import _log, _summarize
from project_mgmt.storage import (
    ProjectError,
    assert_relative_tree,
    find_entry,
    init_results_db,
    project_dir,
    read_json,
    save_list,
    validate_name,
    write_json,
)

DENIED_NAMES = {
    ".lock",
    ".env",
    "users.json",
    "flask_secret.txt",
    "project_list.json",
}
DENIED_PARTS = {".env", ".lock"}


def _denied(relative):
    name = Path(relative).name
    if name in DENIED_NAMES or name.startswith(".env"):
        return True
    if relative == ".lock" or relative.startswith("backups/"):
        return False
    return False


WEIGHTS = {".pt", ".pth", ".onnx"}
WEIGHT_FOLDERS = {"model_packages", "training_runs"}


def export_project(project_id, options, user):
    from project_mgmt.service import _require
    _require(user, {"admin", "maintenance"})
    data, entry = find_entry(project_id=project_id)
    if not entry:
        raise ProjectError("Project is not in the list.", 404)
    folder = project_dir(entry["folder"])
    include_images = bool(options.get("images"))
    include_labels = bool(options.get("labels"))
    include_models = bool(options.get("models"))
    include_results = bool(options.get("results"))
    buffer = io.BytesIO()
    used = []
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(folder).as_posix()
            if relative == ".lock" or relative.endswith(".tmp") or Path(relative).name in DENIED_NAMES:
                continue
            if relative.startswith("backups/"):
                continue
            if "/images/" in f"/{relative}" and not include_images:
                continue
            if "/labels/" in f"/{relative}" and not include_labels:
                continue
            if "/models/" in f"/{relative}" and path.suffix.lower() in {".pt", ".onnx", ".engine"} and not include_models:
                continue
            if path.suffix.lower() in WEIGHTS and WEIGHT_FOLDERS.intersection(path.relative_to(folder).parts) and not include_models:
                continue
            if relative.startswith("results/") and not include_results:
                continue
            if path.suffix.lower() == ".json":
                payload = read_json(path)
                assert_relative_tree(payload, relative)
            archive.write(path, relative)
            used.append(relative)
    if PROJECT_FILE not in used:
        raise ProjectError("Project file could not be packaged.", 500)
    buffer.seek(0)
    filename = f"{entry['name']}.aiepkg"
    return buffer, filename


def import_project(raw_bytes, new_name, user):
    from project_mgmt.service import _require
    _require(user, {"admin"})
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise ProjectError("Package is not a valid .aiepkg zip.", 400) from exc
    names = archive.namelist()
    for name in names:
        if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
            raise ProjectError("Package contains an unsafe path.", 400)
        if Path(name).name in DENIED_NAMES or Path(name).name.startswith(".env"):
            raise ProjectError("Package contains a file that is not allowed.", 400)
    if PROJECT_FILE not in names:
        raise ProjectError("Package is missing project.aieproj.", 400)
    try:
        document = json.loads(archive.read(PROJECT_FILE).decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ProjectError("Project file in the package is unreadable.", 400) from exc
    if document.get("schemaVersion") != SCHEMA_VERSION:
        raise ProjectError("Package project version is not supported.", 400)
    try:
        assert_relative_tree(document)
    except ProjectError as exc:
        raise ProjectError("Package contains a machine-specific path.", 400) from exc
    original_id = document.get("projectId")
    data, by_id = find_entry(project_id=original_id)
    by_name = find_entry(name=document.get("name"))[1]
    if by_id or by_name:
        if not new_name:
            raise ProjectError("A project with this name or ID already exists. Import it under a new name.", 409)
        clean = validate_name(new_name)
        if find_entry(name=clean)[1]:
            raise ProjectError("A project with that name is already in the list.")
        document["projectId"] = str(uuid.uuid4())
        document["name"] = clean
    else:
        clean = validate_name(document.get("name"))
        document["name"] = clean
    folder = project_dir(clean)
    if folder.exists():
        raise ProjectError("A folder with that name already exists.")
    folder.mkdir(parents=True)
    try:
        for name in names:
            if name.endswith("/"):
                continue
            target = (folder / name).resolve()
            if folder.resolve() not in target.parents and target != folder.resolve():
                raise ProjectError("Package contains an unsafe path.", 400)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, open(target, "wb") as dest:
                dest.write(source.read())
        write_json(folder / PROJECT_FILE, document)
        rebind_project(folder, original_id, document["projectId"])
        init_results_db(folder)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    summary = _summarize(document)
    data["projects"].append(summary)
    save_list(data)
    _log(folder, f"imported by {user['username']}")
    return summary
