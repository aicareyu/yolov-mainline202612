"""Filesystem helpers. Project JSON stores relative paths only."""

import json
import os
import re
from pathlib import Path

import os_compat
from project_mgmt.schema import LIST_FILE, NAME_MAX, NAME_MIN, PROJECT_FILE

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{1,38}[A-Za-z0-9]$")


class ProjectError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def projects_root():
    import app_config
    root = Path(app_config.projects_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "_recycle").mkdir(exist_ok=True)
    return root


def validate_name(name):
    text = (name or "").strip()
    if not (NAME_MIN <= len(text) <= NAME_MAX) or not _NAME.match(text):
        raise ProjectError(
            "Project name must be 3–40 characters and use letters, digits, spaces, _ or -."
        )
    if text.startswith("_"):
        raise ProjectError("Project name cannot start with an underscore.")
    return text


def is_safe_relative(value):
    if not isinstance(value, str) or value == "":
        return True
    if value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", value):
        return False
    parts = Path(value).parts
    return ".." not in parts


def assert_relative_tree(data, where="project file"):
    if isinstance(data, dict):
        for key, value in data.items():
            if key.lower().endswith("path") or key in ("activeRecipe", "images", "labels", "modelPath"):
                if not is_safe_relative(value if isinstance(value, str) else ""):
                    raise ProjectError(f"{where} contains a machine-specific path.", 400)
            assert_relative_tree(value, where)
    elif isinstance(data, list):
        for item in data:
            assert_relative_tree(item, where)


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os_compat.replace(temporary, path)


def list_path():
    return projects_root() / LIST_FILE


def load_list():
    path = list_path()
    if not path.is_file():
        return {"schemaVersion": "1.0", "projects": []}
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("projects"), list):
        raise ProjectError("Project list is unreadable.", 500)
    return data


def save_list(data):
    write_json(list_path(), data)


def project_dir(folder_name):
    root = projects_root()
    name = Path(str(folder_name or "")).name
    if not name or name != str(folder_name) or name.startswith("_") or name in (".", ".."):
        raise ProjectError("Project path is outside the projects root.", 400)
    path = (root / name).resolve()
    if path != root and root not in path.parents:
        raise ProjectError("Project path is outside the projects root.", 400)
    return path


def find_entry(project_id=None, name=None):
    data = load_list()
    for entry in data["projects"]:
        if project_id and entry.get("projectId") == project_id:
            return data, entry
        if name and entry.get("name") == name:
            return data, entry
    return data, None


def init_results_db(folder):
    database = Path(folder) / "results" / "results.db"
    database.parent.mkdir(parents=True, exist_ok=True)
    from project_mgmt.results import ensure_inspection_schema
    ensure_inspection_schema(database)
    return database


def minimal_png():
    import base64
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
