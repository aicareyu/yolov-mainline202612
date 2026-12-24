"""Per-session inspection project. Not the process-wide editor lock."""

from flask import session

from project_mgmt.schema import PROJECT_FILE
from project_mgmt.storage import ProjectError, find_entry, project_dir

SESSION_ID = "active_project_id"
SESSION_NAME = "active_project_name"


def bind_session(project):
    session[SESSION_ID] = project.get("projectId")
    session[SESSION_NAME] = project.get("name")
    session.modified = True


def clear_session():
    session.pop(SESSION_ID, None)
    session.pop(SESSION_NAME, None)
    session.modified = True


def inspection_target(requested_project_id=None):
    """Return the session project, or None when this user is on the station workflow.

    A requested id that does not match the session is rejected. A session
    project whose files are gone is rejected instead of falling back to the
    station database.
    """
    from new_part.auth import current_user

    active = session.get(SESSION_ID)
    requested = (requested_project_id or "").strip() or None
    if active and not current_user():
        raise ProjectError("This session is not signed in for the open project.", 409)
    if requested and active and requested != active:
        raise ProjectError(
            "This inspection does not match the project open in this session.",
            409,
        )
    if requested and not active:
        raise ProjectError("No project is open in this session.", 409)
    if not active:
        return None
    _data, entry = find_entry(project_id=active)
    if not entry:
        raise ProjectError("The open project is no longer available.", 409)
    folder = project_dir(entry.get("folder") or entry.get("name"))
    if not (folder / PROJECT_FILE).is_file():
        raise ProjectError("The open project files are missing.", 409)
    database = folder / "results" / "results.db"
    return {
        "projectId": entry["projectId"],
        "name": entry["name"],
        "folder": folder,
        "database": database,
    }
