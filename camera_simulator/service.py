"""Photo-eye cycles for R1 and R2. Capture workers do not run inspection."""

import shutil
import threading
import uuid
from pathlib import Path

from camera_simulator.config import ensure_layout, load_config
from camera_simulator.driver import FolderCamera, write_demo_frame
from camera_simulator.inspection import inspect_rhs, record_inspection
from camera_simulator.store import find_request, latest_for_session, load_cycle, now, save_cycle
from project_mgmt.storage import ProjectError

_GUARD = threading.Lock()
_SESSIONS = {}


class SimulatorBusy(ProjectError):
    def __init__(self):
        super().__init__("A capture is already running for this session.", 409)


def session_state(session_id):
    with _GUARD:
        state = _SESSIONS.get(session_id)
        if state is None:
            state = {
                "lock": threading.Lock(),
                "index": 1,
                "frames": {"R1": 0, "R2": 0},
                "stop": threading.Event(),
                "thread": None,
                "busy": False,
                "last_database": None,
                "last_cycle_id": None,
                "errors": [],
                "project": None,
                "mode": "idle",
            }
            _SESSIONS[session_id] = state
        return state


def remember_project(session_id, target):
    state = session_state(session_id)
    with state["lock"]:
        state["project"] = target
    return state


def _cameras(config):
    return [FolderCamera(spec, config["root"]) for spec in config["cameras"]]


def _seed(config):
    if not config.get("seedDemo"):
        return
    for camera in _cameras(config):
        sample = camera.folder / "cycle_001" / f"{camera.id.lower()}.{camera.format}"
        if camera.source_for(1) is None:
            write_demo_frame(sample, camera.id)


def _relative(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return Path(path).name


def _capture_worker(camera, index, destination, late, output):
    try:
        result = camera.load(index)
        filename = f"{camera.id}.jpg"
        if late.is_set():
            filename = f"{camera.id}_late.jpg"
        saved = None
        payload = result.get("jpeg")
        if payload:
            destination.mkdir(parents=True, exist_ok=True)
            if late.is_set():
                filename = f"{camera.id}_late.jpg"
            saved = destination / filename
            saved.write_bytes(payload)
        elif result.get("source") and result["status"] == "invalid":
            destination.mkdir(parents=True, exist_ok=True)
            saved = destination / f"{camera.id}_invalid{result['source'].suffix}"
            saved.write_bytes(Path(result["source"]).read_bytes())
        result["saved"] = saved
        result["saved_name"] = filename if saved else None
        output.append(result)
    except Exception as exc:
        output.append({
            "camera_id": camera.id,
            "camera_name": camera.name,
            "index": index,
            "status": "failed",
            "error": f"{camera.id} capture failed.",
            "saved": None,
            "detail": str(exc),
        })


def _database_for(target):
    if target is None:
        from app_config import APP_ROOT
        return Path(APP_ROOT) / "simulator_station.db"
    return Path(target["database"])


def _destination_for(target, session_id, cycle_id, config):
    if target is None:
        from app_config import upload_dir
        folder = Path(upload_dir) / "simulator" / session_id / cycle_id
        return folder, None
    folder = Path(target["folder"]) / "captures" / cycle_id
    return folder, Path(target["folder"])


def trigger(session_id, target, mode="manual", client_request_id=None):
    state = session_state(session_id)
    with state["lock"]:
        if state["busy"]:
            raise SimulatorBusy()
        state["busy"] = True
        state["project"] = target
        index = state["index"]
    try:
        return _trigger_locked(state, session_id, target, mode, client_request_id, index)
    finally:
        with state["lock"]:
            state["busy"] = False


def _trigger_locked(state, session_id, target, mode, client_request_id, index):
    config = ensure_layout(load_config())
    _seed(config)
    request_id = (client_request_id or "").strip() or None
    database = _database_for(target)
    if request_id and database.is_file():
        existing = find_request(database, session_id, request_id)
        if existing:
            cycle = load_cycle(database, existing)
            cycle["duplicate"] = True
            return _public_cycle(cycle, state)

    cycle_id = f"cycle_{int(index):03d}_{uuid.uuid4().hex[:8]}"
    destination, project_root = _destination_for(target, session_id, cycle_id, config)
    late = threading.Event()
    workers = []
    outputs = []
    cameras = _cameras(config)
    for camera in cameras:
        bucket = []
        outputs.append(bucket)
        thread = threading.Thread(
            target=_capture_worker,
            args=(camera, index, destination, late, bucket),
            name=f"capture-{camera.id}",
            daemon=True,
        )
        workers.append((camera, thread, bucket))
        thread.start()
    timeout = config["captureTimeoutMs"] / 1000.0
    for _camera, thread, _bucket in workers:
        thread.join(timeout)
    timed_out = [camera.id for camera, thread, _bucket in workers if thread.is_alive()]
    if timed_out:
        late.set()
        for _camera, thread, _bucket in workers:
            thread.join(timeout + 2)

    if target is not None:
        from project_mgmt.schema import PROJECT_FILE
        if not (Path(target["folder"]) / PROJECT_FILE).is_file():
            hold = Path(config["root"]) / "_held" / session_id / cycle_id
            if destination.exists():
                hold.parent.mkdir(parents=True, exist_ok=True)
                if hold.exists():
                    shutil.rmtree(hold)
                shutil.move(str(destination), str(hold))
            _log(f"{cycle_id} kept in hold; project is unavailable")
            raise ProjectError(
                "The open project is no longer available. Captured images were kept in the simulator hold folder.",
                409,
            )

    observations = []
    errors = []
    with state["lock"]:
        for camera, _thread, bucket in workers:
            state["frames"][camera.id] = int(state["frames"].get(camera.id) or 0) + 1
            frame_counter = state["frames"][camera.id]
            result = bucket[0] if bucket else {
                "camera_id": camera.id,
                "camera_name": camera.name,
                "status": "timeout" if camera.id in timed_out else "failed",
                "error": f"{camera.id} did not return an image.",
                "saved": None,
            }
            status = result.get("status") or "failed"
            if camera.id in timed_out and status == "captured":
                status = "timeout"
                result["error"] = f"{camera.id} exceeded the capture timeout. The image was kept."
            saved = result.get("saved")
            image_ref = ""
            image_name = ""
            if saved is not None and Path(saved).is_file():
                image_name = Path(saved).name
                if project_root is not None:
                    image_ref = _relative(saved, project_root)
                elif target is None:
                    from app_config import APP_ROOT
                    image_ref = _relative(saved, APP_ROOT)
            if status != "captured":
                errors.append(result.get("error") or f"{camera.id} was not captured.")
            observations.append({
                "observation_id": str(uuid.uuid4()),
                "camera_id": camera.id,
                "camera_name": camera.name,
                "image_name": image_name,
                "image_path": image_ref,
                "captured_at": now(),
                "frame_counter": frame_counter,
                "capture_status": status,
                "inspection_status": "pending" if status == "captured" else "not_inspected",
                "error": result.get("error"),
                "absolute": str(saved) if saved else None,
                "checkpoint_ids": [],
            })

    both_captured = all(item["capture_status"] == "captured" for item in observations)
    if both_captured:
        for item in observations:
            try:
                inspected = inspect_rhs(item["absolute"])
                item["verdict"] = inspected["verdict"]
                item["checkpoint_ids"] = inspected["checkpoint_ids"]
                item["inspection_id"] = record_inspection(
                    target, cycle_id, item["camera_id"], item["image_name"],
                    item["image_path"], item["absolute"], inspected, "camera_simulator",
                )
                item["inspection_status"] = "recorded"
                item["model_ref"] = (inspected.get("model") or {}).get("model_ref")
            except Exception as exc:
                item["inspection_status"] = "error"
                item["error"] = "Inspection result was not saved." if "not saved" in str(exc).lower() else "RHS inspection failed."
                errors.append(f"{item['camera_id']} inspection failed.")
                _log(f"{cycle_id} {item['camera_id']} inspection failed: {exc}")
    else:
        for item in observations:
            if item["capture_status"] == "captured":
                item["inspection_status"] = "held"
        _log(f"{cycle_id} incomplete: {'; '.join(errors)}")

    for item in observations:
        item.pop("absolute", None)
    pairing = "paired" if both_captured else "incomplete"
    cycle = {
        "cycle_id": cycle_id,
        "session_id": session_id,
        "project_id": None if target is None else target["projectId"],
        "project_name": None if target is None else target["name"],
        "created": now(),
        "status": "complete" if both_captured else "incomplete",
        "trigger_mode": mode,
        "pairing": pairing,
        "error": "; ".join(errors) if errors else None,
        "client_request_id": request_id,
        "storage": "station" if target is None else "project",
        "simulation": True,
    }
    save_cycle(database, cycle, observations)
    cycle["observations"] = observations
    with state["lock"]:
        state["index"] = index + 1
        state["last_database"] = str(database)
        state["last_cycle_id"] = cycle_id
        state["errors"] = errors
        state["mode"] = mode
    return _public_cycle(cycle, state)


def _log(message):
    try:
        from app_config import logger
        logger.info("camera simulator: %s", message)
    except Exception:
        return


def start_auto(session_id, target, interval_ms=None):
    state = remember_project(session_id, target)
    config = ensure_layout(load_config())
    interval = max(200, int(interval_ms or config["intervalMs"]))
    with state["lock"]:
        state["stop"].clear()
        if state["thread"] and state["thread"].is_alive():
            state["mode"] = "auto"
            return status(session_id)
        state["mode"] = "auto"

        def loop():
            while not state["stop"].is_set():
                with state["lock"]:
                    current = state["project"]
                try:
                    trigger(session_id, current, mode="auto")
                except SimulatorBusy:
                    pass
                except Exception as exc:
                    _log(f"automatic trigger failed: {exc}")
                    with state["lock"]:
                        state["errors"] = [str(exc)]
                if state["stop"].wait(interval / 1000.0):
                    break

        thread = threading.Thread(target=loop, name=f"sim-auto-{session_id[:8]}", daemon=True)
        state["thread"] = thread
        thread.start()
    return status(session_id)


def stop_auto(session_id):
    state = session_state(session_id)
    state["stop"].set()
    thread = state.get("thread")
    if thread and thread.is_alive():
        thread.join(2)
    with state["lock"]:
        if state["mode"] == "auto":
            state["mode"] = "idle"
    return status(session_id)


def reset(session_id):
    stop_auto(session_id)
    state = session_state(session_id)
    with state["lock"]:
        state["index"] = 1
        state["frames"] = {"R1": 0, "R2": 0}
        state["last_cycle_id"] = None
        state["errors"] = []
        state["mode"] = "idle"
    return status(session_id)


def status(session_id):
    config = ensure_layout(load_config())
    _seed(config)
    state = session_state(session_id)
    with state["lock"]:
        database = state["last_database"]
        cycle_id = state["last_cycle_id"]
        frames = dict(state["frames"])
        mode = state["mode"]
        running = bool(state["thread"] and state["thread"].is_alive() and not state["stop"].is_set())
        errors = list(state["errors"])
        index = state["index"]
    cycle = None
    if database and cycle_id:
        cycle = load_cycle(database, cycle_id)
    elif database:
        cycle = latest_for_session(database, session_id)
    cameras = []
    observations = {item["camera_id"]: item for item in (cycle or {}).get("observations") or []}
    for spec in config["cameras"]:
        observed = observations.get(spec["id"]) or {}
        cameras.append({
            "id": spec["id"],
            "name": spec["name"],
            "enabled": spec["enabled"],
            "directory": spec["directory"],
            "width": spec["width"],
            "height": spec["height"],
            "format": spec["format"],
            "frame_counter": frames.get(spec["id"], 0),
            "capture_status": observed.get("capture_status") or "idle",
            "inspection_status": observed.get("inspection_status") or "idle",
            "captured_at": observed.get("captured_at"),
            "image_name": observed.get("image_name"),
            "verdict": observed.get("verdict"),
            "error": observed.get("error"),
            "preview": f"/camera-simulator/preview/{spec['id']}" if observed.get("image_name") else None,
        })
    return {
        "simulation": True,
        "mode_label": "SIMULATION MODE",
        "trigger": "photo-eye",
        "playback_index": index,
        "automatic": running,
        "active_mode": "auto" if running else mode,
        "interval_ms": config["intervalMs"],
        "timeout_ms": config["captureTimeoutMs"],
        "cameras": cameras,
        "cycle": _public_cycle(cycle, state) if cycle else None,
        "errors": errors or ([cycle.get("error")] if cycle and cycle.get("error") else []),
    }


def preview_file(session_id, camera_id):
    snapshot = status(session_id)
    cycle = snapshot.get("cycle") or {}
    for item in cycle.get("observations") or []:
        if item.get("camera_id") == camera_id and item.get("image_path"):
            return item
    return None


def resolve_preview_path(session_id, camera_id, target):
    item = preview_file(session_id, camera_id)
    if not item:
        return None
    relative = item["image_path"]
    if target is not None:
        path = Path(target["folder"]) / relative
    else:
        from app_config import APP_ROOT
        path = Path(APP_ROOT) / relative
    if path.is_file():
        return path
    return None


def _public_cycle(cycle, state):
    if not cycle:
        return None
    observations = []
    for item in cycle.get("observations") or []:
        observations.append({
            "camera_id": item.get("camera_id"),
            "camera_name": item.get("camera_name"),
            "image_name": item.get("image_name"),
            "image_path": item.get("image_path"),
            "captured_at": item.get("captured_at"),
            "frame_counter": item.get("frame_counter"),
            "capture_status": item.get("capture_status"),
            "inspection_status": item.get("inspection_status"),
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
        "trigger_mode": cycle.get("trigger_mode"),
        "storage": cycle.get("storage") or ("project" if cycle.get("project_id") else "station"),
        "created": cycle.get("created"),
        "error": cycle.get("error"),
        "duplicate": bool(cycle.get("duplicate")),
        "simulation": True,
        "observations": observations,
        "frame_counters": dict(state["frames"]) if state else {},
    }
