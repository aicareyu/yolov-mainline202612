"""RHS inspection shared by the folder simulator and the physical camera hub."""

import time

from project_mgmt.storage import ProjectError


def inspect_rhs(path):
    import cv2
    from app import (
        _station_view_engine,
        get_view_detection_config,
        inspect_frame_yolo,
        load_calibrated_checkpoints,
        public_model_fields,
        select_station_model,
    )
    import app as app_module

    app_module.CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()
    model_path = select_station_model("RHS", "auto", "view")
    model, load_error = _station_view_engine(model_path)
    if model is None:
        raise ProjectError(load_error or "Inspection model not found. Please contact administrator.", 500)
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ProjectError("Captured image could not be inspected.", 500)
    view_cfg = get_view_detection_config("RHS")
    started = time.perf_counter()
    _annotated, checkpoints, detections, counts, verdict, _present, _missing = inspect_frame_yolo(
        frame, model, "RHS",
        conf=float(view_cfg.get("conf_default", 0.01)),
        imgsz=int(view_cfg.get("imgsz_default") or 1280),
    )
    return {
        "verdict": verdict,
        "checkpoint_ids": [item.get("id") for item in checkpoints if item.get("id") is not None],
        "checkpoint_results": checkpoints,
        "detections": detections,
        "counts": counts,
        "processing_ms": int((time.perf_counter() - started) * 1000),
        "model": public_model_fields(model_path),
    }


def record_inspection(target, cycle_id, camera_id, image_name, image_ref, absolute_path, inspected, source):
    from app import save_station_inspection
    from camera_simulator.checkpoint_store import (
        build_checkpoint_observations,
        database_for,
        save_checkpoint_observations,
    )
    from project_mgmt.results import insert_inspection

    details = []
    for item in inspected.get("checkpoint_results") or []:
        details.append({
            "id": item.get("id"),
            "name": item.get("name"),
            "status": item.get("status"),
            "current_status": item.get("current_status"),
            "confidence": item.get("confidence"),
        })
    scores = [item.get("confidence", 0) for item in inspected.get("detections") or []]
    model = inspected.get("model") or {}
    if target is None:
        record_id, _duplicate = save_station_inspection(
            image_name=image_name,
            image_path=str(absolute_path),
            detection_data={
                "counts": inspected.get("counts") or {},
                "detections": inspected.get("detections") or [],
                "total_detections": len(inspected.get("detections") or []),
            },
            image_resolution="",
            yolo_size=0,
            client_request_id=f"{cycle_id}:{camera_id}",
        )
        if record_id is None:
            raise ProjectError("Inspection result was not saved.", 500)
        inspection_id = str(record_id)
    else:
        saved = insert_inspection(target["database"], {
            "project_id": target["projectId"],
            "project_name": target["name"],
            "image_name": image_name,
            "image_path": image_ref,
            "camera_view": "RHS",
            "model_name": model.get("model_name"),
            "model_version": "station",
            "model_ref": model.get("model_ref"),
            "checkpoint_ids": inspected.get("checkpoint_ids") or [],
            "detection_details": details,
            "confidence_scores": scores,
            "present_count": int((inspected.get("counts") or {}).get("Present") or 0),
            "missing_count": int((inspected.get("counts") or {}).get("Missing") or 0),
            "verdict": inspected.get("verdict"),
            "processing_ms": inspected.get("processing_ms"),
            "client_request_id": f"{cycle_id}:{camera_id}",
            "source": source,
        })
        inspection_id = saved.get("inspection_id")
    save_checkpoint_observations(
        database_for(target),
        build_checkpoint_observations(
            cycle_id,
            camera_id,
            inspection_id,
            inspected.get("checkpoint_results") or [],
        ),
    )
    return inspection_id
