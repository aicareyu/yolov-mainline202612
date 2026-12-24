"""Read-only camera map. The route does not call inspection."""

from pathlib import Path

from flask import jsonify

from app_config import APP_ROOT
from camera_simulator.checkpoint_store import database_for, list_checkpoint_observations
from camera_simulator.store import load_cycle
from inspection_map.service import catalog_from_definitions, default_document, load_camera_map, present
from new_part.auth import current_user
from project_mgmt.context import inspection_target
from project_mgmt.storage import ProjectError


def map_path():
    return Path(APP_ROOT) / "config" / "camera_checkpoint_map.json"


def register_camera_map_routes(app):
    @app.route("/inspection/camera-map", methods=["GET"])
    def inspection_camera_map():
        user = current_user()
        if not user:
            return jsonify({"success": False, "error": "Please sign in."}), 401
        try:
            from app import BASE_CHASSIS_CHECKPOINTS
            payload = load_camera_map(map_path(), catalog_from_definitions(BASE_CHASSIS_CHECKPOINTS))
        except ProjectError as exc:
            return jsonify({"success": False, "error": exc.message}), exc.status
        except Exception:
            payload = present(default_document(), "defaults")
        return jsonify({"success": True, **payload})

    @app.route("/inspection/cycles/<cycle_id>/observations", methods=["GET"])
    def inspection_cycle_observations(cycle_id):
        if not current_user():
            return jsonify({"success": False, "error": "Please sign in."}), 401
        if not cycle_id or "/" in cycle_id or "\\" in cycle_id:
            return jsonify({"success": False, "error": "Cycle was not found."}), 404
        try:
            target = inspection_target(None)
        except ProjectError as exc:
            return jsonify({"success": False, "error": exc.message}), exc.status
        database = database_for(target)
        if not Path(database).is_file():
            return jsonify({"success": False, "error": "Cycle was not found."}), 404
        cycle = load_cycle(database, cycle_id)
        if not cycle:
            return jsonify({"success": False, "error": "Cycle was not found."}), 404
        expected = None if target is None else target["projectId"]
        if cycle.get("project_id") != expected:
            return jsonify({"success": False, "error": "Cycle was not found."}), 404
        grouped = {}
        for row in list_checkpoint_observations(database, cycle_id):
            grouped.setdefault(row["camera_id"], []).append({
                "cycle_id": row["cycle_id"],
                "camera_id": row["camera_id"],
                "checkpoint_id": row["checkpoint_id"],
                "checkpoint_name": row["checkpoint_name"],
                "category": row["category"],
                "current_status": row["current_status"],
                "confidence": row["confidence"],
                "bbox": row["bbox"],
                "reason": row["reason"],
                "observed_at": row["observed_at"],
                "inspection_id": row["inspection_id"],
            })
        captured = {item["camera_id"]: item for item in cycle.get("observations") or []}
        cameras = {}
        for camera_id in ("R1", "R2"):
            source = captured.get(camera_id) or {}
            cameras[camera_id] = {
                "capture_status": source.get("capture_status"),
                "inspection_status": source.get("inspection_status"),
                "verdict": source.get("verdict"),
                "observations": grouped.get(camera_id, []),
            }
        return jsonify({
            "success": True,
            "cycle_id": cycle["cycle_id"],
            "verdict": None,
            "cameras": cameras,
        })
