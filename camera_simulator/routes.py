"""Simulator HTTP API. Hardware cameras are not opened."""

from flask import jsonify, send_file, session
from flask import request as http_request

from camera_simulator.service import preview_file, reset, resolve_preview_path, start_auto, status, stop_auto, trigger
from new_part.auth import current_user
from project_mgmt.context import inspection_target
from project_mgmt.storage import ProjectError

SESSION_KEY = "simulator_session_id"


def _session_id():
    value = session.get(SESSION_KEY)
    if not value:
        import uuid
        value = str(uuid.uuid4())
        session[SESSION_KEY] = value
        session.modified = True
    return value


def _user():
    user = current_user()
    if not user:
        raise ProjectError("Please sign in.", 401)
    return user


def _target():
    body = http_request.get_json(silent=True) or {}
    return inspection_target(body.get("projectId"))


def _call(fn):
    try:
        _user()
        return jsonify({"success": True, **fn()})
    except ProjectError as exc:
        return jsonify({"success": False, "error": exc.message, "simulation": True}), exc.status
    except Exception:
        return jsonify({"success": False, "error": "Camera simulator action failed.", "simulation": True}), 500


def register_camera_routes(app):
    @app.route("/camera-simulator/status")
    def camera_simulator_status():
        def run():
            target = inspection_target(None)
            remember = status
            from camera_simulator.service import remember_project
            remember_project(_session_id(), target)
            return remember(_session_id())
        return _call(run)

    @app.route("/camera-simulator/trigger", methods=["POST"])
    def camera_simulator_trigger():
        body = http_request.get_json(silent=True) or {}
        mode = body.get("mode") or "manual"
        if mode not in ("manual", "playback", "auto"):
            mode = "manual"

        def run():
            return {"cycle": trigger(_session_id(), _target(), mode=mode, client_request_id=body.get("clientRequestId"))}

        return _call(run)

    @app.route("/camera-simulator/auto/start", methods=["POST"])
    def camera_simulator_auto_start():
        body = http_request.get_json(silent=True) or {}

        def run():
            return start_auto(_session_id(), _target(), body.get("intervalMs"))

        return _call(run)

    @app.route("/camera-simulator/auto/stop", methods=["POST"])
    def camera_simulator_auto_stop():
        return _call(lambda: stop_auto(_session_id()))

    @app.route("/camera-simulator/reset", methods=["POST"])
    def camera_simulator_reset():
        return _call(lambda: reset(_session_id()))

    @app.route("/camera-simulator/preview/<camera_id>")
    def camera_simulator_preview(camera_id):
        try:
            _user()
            if camera_id not in ("R1", "R2"):
                return jsonify({"success": False, "error": "Unknown camera."}), 404
            target = inspection_target(None)
            path = resolve_preview_path(_session_id(), camera_id, target)
            if path is None:
                return jsonify({"success": False, "error": "No captured image for this camera."}), 404
            item = preview_file(_session_id(), camera_id) or {}
            if item.get("image_path") and path.name and item["image_path"].split("/")[-1] != path.name:
                return jsonify({"success": False, "error": "No captured image for this camera."}), 404
            return send_file(path, mimetype="image/jpeg")
        except ProjectError as exc:
            return jsonify({"success": False, "error": exc.message}), exc.status
