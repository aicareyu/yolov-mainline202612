"""Flask side of the Camera Hub contract. Inspection stays in this process."""

import hmac
import json
import os
import shutil
import uuid
from pathlib import Path

import requests
from flask import jsonify, request
from werkzeug.utils import secure_filename

from app_config import APP_ROOT, logger
from camera_hub.arm import arm, disarm, resolve_upload, snapshot
from camera_simulator.inspection import inspect_rhs, record_inspection
from camera_simulator.store import find_request, load_cycle, now, save_cycle
from new_part.auth import current_user
from project_mgmt.context import inspection_target
from project_mgmt.storage import ProjectError

HUB_URL = os.environ.get("AIE_CAMERA_HUB_URL", "http://127.0.0.1:5088").rstrip("/")


def _token_ok():
    expected = os.environ.get("AIE_CAMERA_HUB_TOKEN") or ""
    supplied = request.headers.get("X-Camera-Hub-Token") or ""
    if not expected or not supplied:
        return False
    return hmac.compare_digest(expected, supplied)


def _user():
    user = current_user()
    if not user:
        raise ProjectError("Please sign in.", 401)
    return user


def _relative(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return Path(path).name


def _hold(cycle_id, files):
    folder = Path(APP_ROOT) / "camera_hub_hold" / cycle_id
    folder.mkdir(parents=True, exist_ok=True)
    kept = []
    for name, src in files:
        if not src:
            continue
        dest = folder / name
        shutil.copy(src, dest)
        kept.append(dest.name)
    return kept


def register_camera_hub_routes(app):
    @app.route("/camera-hub/status")
    def camera_hub_status():
        try:
            _user()
        except ProjectError as exc:
            return jsonify({"success": False, "error": exc.message}), exc.status
        armed = snapshot()
        hub = {"connected": False, "mode": "PHYSICAL CAMERA MODE"}
        try:
            response = requests.get(f"{HUB_URL}/health", timeout=0.4)
            if response.ok:
                hub = response.json()
                hub["connected"] = True
        except requests.RequestException:
            hub["connected"] = False
        return jsonify({
            "success": True,
            "mode": "PHYSICAL CAMERA MODE",
            "simulation": False,
            "armed": armed,
            "hub": hub,
        })

    @app.route("/camera-hub/arm", methods=["POST"])
    def camera_hub_arm():
        try:
            user = _user()
            body = request.get_json(silent=True) or {}
            if body.get("storage") == "station":
                armed = arm(user, None)
            else:
                armed = arm(user, inspection_target(body.get("projectId")))
            return jsonify({"success": True, "armed": armed, "mode": "PHYSICAL CAMERA MODE"})
        except ProjectError as exc:
            return jsonify({"success": False, "error": exc.message}), exc.status

    @app.route("/camera-hub/disarm", methods=["POST"])
    def camera_hub_disarm():
        try:
            user = _user()
            return jsonify({"success": True, "armed": disarm(user)})
        except ProjectError as exc:
            return jsonify({"success": False, "error": exc.message}), exc.status

    @app.route("/camera-hub/cycles", methods=["POST"])
    def camera_hub_cycles():
        if not _token_ok():
            return jsonify({"success": False, "error": "Camera hub authentication failed."}), 401
        try:
            metadata = json.loads(request.form.get("metadata") or "{}")
        except json.JSONDecodeError:
            return jsonify({"success": False, "error": "Cycle metadata is not valid JSON."}), 400
        cycle_id = str(metadata.get("cycleId") or "").strip()
        if not cycle_id:
            return jsonify({"success": False, "error": "Cycle id is required."}), 400
        saved_paths = []
        temp_root = Path(APP_ROOT) / "camera_hub_hold" / "_incoming" / cycle_id
        temp_root.mkdir(parents=True, exist_ok=True)
        try:
            for camera_id in ("R1", "R2"):
                handle = request.files.get(camera_id)
                if handle and handle.filename:
                    name = secure_filename(f"{camera_id}.png")
                    path = temp_root / name
                    handle.save(path)
                    saved_paths.append((camera_id, path))
            try:
                target = resolve_upload(metadata.get("projectId"))
            except ProjectError as exc:
                kept = _hold(cycle_id, [(path.name, path) for _camera_id, path in saved_paths])
                logger.info("camera hub cycle %s held (%s); images %s", cycle_id, exc.message, ",".join(kept))
                return jsonify({
                    "success": False,
                    "error": exc.message,
                    "cycle_id": cycle_id,
                    "held": True,
                    "verdict": None,
                }), exc.status
            return _accept_cycle(metadata, target, saved_paths)
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)


def _accept_cycle(metadata, target, saved_paths):
    from camera_simulator.service import _database_for, _destination_for

    cycle_id = metadata["cycleId"]
    request_id = str(metadata.get("clientRequestId") or "").strip() or None
    database = _database_for(target)
    if request_id and Path(database).is_file():
        existing = find_request(database, "camera-hub", request_id)
        if existing:
            cycle = load_cycle(database, existing)
            cycle["duplicate"] = True
            return jsonify({"success": True, "duplicate": True, "cycle": _public(cycle)})
    by_camera = {camera_id: path for camera_id, path in saved_paths}
    reported = {item.get("cameraId"): item for item in metadata.get("observations") or []}
    destination, project_root = _destination_for(target, "camera-hub", cycle_id, {})
    destination.mkdir(parents=True, exist_ok=True)
    observations = []
    both = True
    for camera_id in ("R1", "R2"):
        reported_row = reported.get(camera_id) or {}
        source = by_camera.get(camera_id)
        status = reported_row.get("captureStatus") or ("captured" if source else "missing")
        image_name = ""
        image_ref = ""
        absolute = None
        if source and source.is_file() and status == "captured":
            image_name = f"{camera_id}.png"
            absolute = destination / image_name
            shutil.copy(source, absolute)
            if project_root is not None:
                image_ref = _relative(absolute, project_root)
            else:
                image_ref = _relative(absolute, APP_ROOT)
        else:
            both = False
            status = status if status != "captured" else "missing"
        observations.append({
            "observation_id": str(uuid.uuid4()),
            "camera_id": camera_id,
            "camera_name": reported_row.get("cameraName") or ("CAM-03" if camera_id == "R1" else "CAM-04"),
            "image_name": image_name,
            "image_path": image_ref,
            "captured_at": reported_row.get("capturedAt") or now(),
            "frame_counter": reported_row.get("frameCounter"),
            "capture_status": status,
            "inspection_status": "pending" if status == "captured" and both else "held",
            "error": reported_row.get("error"),
            "absolute": str(absolute) if absolute else None,
            "checkpoint_ids": [],
        })
    if metadata.get("status") == "incomplete":
        both = False
    if not both:
        for item in observations:
            if item["capture_status"] == "captured":
                item["inspection_status"] = "held"
    errors = [item["error"] for item in observations if item.get("error")]
    if both:
        for item in observations:
            try:
                inspected = inspect_rhs(item["absolute"])
                item["verdict"] = inspected["verdict"]
                item["checkpoint_ids"] = inspected["checkpoint_ids"]
                item["inspection_id"] = record_inspection(
                    target, cycle_id, item["camera_id"], item["image_name"],
                    item["image_path"], item["absolute"], inspected, "camera_hub",
                )
                item["inspection_status"] = "recorded"
            except Exception as exc:
                item["inspection_status"] = "error"
                item["error"] = "Inspection result was not saved."
                errors.append(item["error"])
                logger.info("camera hub inspection failed for %s %s: %s", cycle_id, item["camera_id"], exc)
    for item in observations:
        item.pop("absolute", None)
    cycle = {
        "cycle_id": cycle_id,
        "session_id": "camera-hub",
        "project_id": None if target is None else target["projectId"],
        "project_name": None if target is None else target["name"],
        "created": now(),
        "status": "complete" if both else "incomplete",
        "trigger_mode": "hardware",
        "pairing": "paired" if both else "incomplete",
        "error": "; ".join(error for error in errors if error) or metadata.get("error"),
        "client_request_id": request_id,
        "storage": "station" if target is None else "project",
        "simulation": False,
    }
    save_cycle(database, cycle, observations)
    cycle["observations"] = observations
    if not both:
        return jsonify({
            "success": True,
            "cycle": _public(cycle),
            "verdict": None,
            "inspection": "incomplete",
        })
    return jsonify({"success": True, "cycle": _public(cycle), "verdict": None, "inspection": "separate"})


def _public(cycle):
    observations = []
    for item in cycle.get("observations") or []:
        observations.append({
            "camera_id": item.get("camera_id"),
            "camera_name": item.get("camera_name"),
            "capture_status": item.get("capture_status"),
            "inspection_status": item.get("inspection_status"),
            "image_path": item.get("image_path"),
            "frame_counter": item.get("frame_counter"),
            "verdict": item.get("verdict"),
            "checkpoint_ids": item.get("checkpoint_ids") or [],
            "inspection_id": item.get("inspection_id"),
            "error": item.get("error"),
        })
    return {
        "cycle_id": cycle.get("cycle_id"),
        "project_id": cycle.get("project_id"),
        "project_name": cycle.get("project_name"),
        "status": cycle.get("status"),
        "pairing": cycle.get("pairing"),
        "storage": cycle.get("storage"),
        "duplicate": bool(cycle.get("duplicate")),
        "simulation": False,
        "observations": observations,
        "error": cycle.get("error"),
    }
