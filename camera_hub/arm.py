"""Server-side project selection for physical triggers.

The Camera Hub cannot choose the project. An authenticated operator arms one.
"""

import threading

from project_mgmt.schema import PROJECT_FILE
from project_mgmt.storage import ProjectError, find_entry, project_dir

_LOCK = threading.Lock()
_ARMED = {
    "armed": False,
    "storage": None,
    "project_id": None,
    "project_name": None,
    "user": None,
}


def arm(user, target):
    with _LOCK:
        if target is None:
            _ARMED.update(
                armed=True,
                storage="station",
                project_id=None,
                project_name=None,
                user=user.get("username"),
            )
        else:
            _ARMED.update(
                armed=True,
                storage="project",
                project_id=target["projectId"],
                project_name=target["name"],
                user=user.get("username"),
            )
        return dict(_ARMED)


def disarm(user):
    with _LOCK:
        _ARMED.update(armed=False, storage=None, project_id=None, project_name=None, user=user.get("username"))
        return dict(_ARMED)


def snapshot():
    with _LOCK:
        return dict(_ARMED)


def resolve_upload(claimed_project_id=None):
    """Return the armed target, or None when station storage was explicitly armed."""
    current = snapshot()
    if not current["armed"]:
        raise ProjectError("Physical cameras are not armed.", 409)
    claimed = (claimed_project_id or "").strip() or None
    if current["storage"] == "station":
        if claimed:
            raise ProjectError("Station storage is armed. The supplied project was not accepted.", 409)
        return None
    if claimed and claimed != current["project_id"]:
        raise ProjectError("The supplied project does not match the armed project.", 409)
    _data, entry = find_entry(project_id=current["project_id"])
    if not entry:
        raise ProjectError("The armed project is no longer available.", 409)
    folder = project_dir(entry.get("folder") or entry.get("name"))
    if not (folder / PROJECT_FILE).is_file():
        raise ProjectError("The armed project is no longer available.", 409)
    return {
        "projectId": entry["projectId"],
        "name": entry["name"],
        "folder": folder,
        "database": folder / "results" / "results.db",
    }
