"""HTTP API for project management. Opening a project binds that browser session."""

import threading

from flask import jsonify, request, send_file

from new_part.auth import current_user
from project_mgmt.package import export_project, import_project
from project_mgmt.service import (
    autosave_open_project,
    close_project,
    create_project,
    current_summary,
    delete_project,
    duplicate_project,
    list_projects,
    open_project,
    list_backups,
    recover_project,
    rename_project,
    save_project,
    start_full_backup,
    update_current,
)
from project_mgmt.context import bind_session, clear_session
from project_mgmt.storage import ProjectError


def _user():
    user = current_user()
    if not user:
        raise ProjectError("Please sign in.", 401)
    return user


def _call(fn):
    try:
        return jsonify({"success": True, **fn()})
    except ProjectError as exc:
        return jsonify({"success": False, "error": exc.message}), exc.status
    except Exception:
        return jsonify({"success": False, "error": "Project action failed."}), 500


def register_project_routes(app):
    @app.route("/projects", methods=["GET"])
    def projects_list():
        return _call(lambda: list_projects() if _user() else None)

    @app.route("/projects/current", methods=["GET"])
    def projects_current():
        return _call(lambda: {"project": current_summary()} if _user() else None)

    @app.route("/projects/current", methods=["POST"])
    def projects_update():
        body = request.get_json(silent=True) or {}
        return _call(lambda: {"project": update_current(_user(), body)})

    @app.route("/projects", methods=["POST"])
    def projects_create():
        body = request.get_json(silent=True) or {}
        return _call(lambda: {"project": create_project(body.get("name"), body.get("description"), _user())})

    @app.route("/projects/open", methods=["POST"])
    def projects_open():
        body = request.get_json(silent=True) or {}

        def run():
            project = open_project(body.get("projectId"), _user(), bool(body.get("discard")))
            bind_session(project)
            return {"project": project}

        return _call(run)

    @app.route("/projects/save", methods=["POST"])
    def projects_save():
        return _call(lambda: {"project": save_project(_user())})

    @app.route("/projects/autosave", methods=["POST"])
    def projects_autosave():
        return _call(lambda: autosave_open_project() if _user() else None)

    @app.route("/projects/duplicate", methods=["POST"])
    def projects_duplicate():
        body = request.get_json(silent=True) or {}
        return _call(lambda: {"project": duplicate_project(body.get("projectId"), body.get("name"), _user())})

    @app.route("/projects/rename", methods=["POST"])
    def projects_rename():
        body = request.get_json(silent=True) or {}
        return _call(lambda: {"project": rename_project(body.get("projectId"), body.get("name"), _user())})

    @app.route("/projects/close", methods=["POST"])
    def projects_close():
        body = request.get_json(silent=True) or {}

        def run():
            result = close_project(_user(), bool(body.get("discard")))
            clear_session()
            return result

        return _call(run)

    @app.route("/projects/delete", methods=["POST"])
    def projects_delete():
        body = request.get_json(silent=True) or {}
        return _call(lambda: delete_project(body.get("projectId"), body.get("name"), _user()))

    @app.route("/projects/recover", methods=["POST"])
    def projects_recover():
        body = request.get_json(silent=True) or {}
        return _call(lambda: {"project": recover_project(body.get("projectId"), _user(), body.get("backup"))})

    @app.route("/projects/backups", methods=["GET"])
    def projects_backups():
        return _call(lambda: list_backups(request.args.get("projectId"), _user()))

    @app.route("/projects/backups", methods=["POST"])
    def projects_backup_create():
        body = request.get_json(silent=True) or {}
        return _call(lambda: start_full_backup(body.get("projectId"), _user()))

    @app.route("/projects/export", methods=["POST"])
    def projects_export():
        try:
            user = _user()
            body = request.get_json(silent=True) or {}
            buffer, filename = export_project(body.get("projectId"), body.get("include") or {}, user)
            return send_file(buffer, as_attachment=True, download_name=filename, mimetype="application/zip")
        except ProjectError as exc:
            return jsonify({"success": False, "error": exc.message}), exc.status
        except Exception:
            return jsonify({"success": False, "error": "Export failed."}), 500

    @app.route("/projects/import", methods=["POST"])
    def projects_import():
        try:
            user = _user()
            upload = request.files.get("file")
            if not upload:
                raise ProjectError("Choose an .aiepkg file.")
            project = import_project(upload.read(), request.form.get("name") or "", user)
            return jsonify({"success": True, "project": project})
        except ProjectError as exc:
            return jsonify({"success": False, "error": exc.message}), exc.status
        except Exception:
            return jsonify({"success": False, "error": "Import failed."}), 500

    interval = 600
    try:
        import os
        interval = max(60, int(os.environ.get("AIE_AUTOSAVE_SECONDS", "600")))
    except ValueError:
        interval = 600

    def _loop():
        import time
        while True:
            time.sleep(interval)
            try:
                autosave_open_project()
            except Exception:
                pass

    threading.Thread(target=_loop, name="project-autosave", daemon=True).start()
