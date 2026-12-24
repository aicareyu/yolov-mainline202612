"""Load and validate the draft camera checkpoint map.

Callers pass the checkpoint catalog. This module does not run inference.
"""

import json
from pathlib import Path

SCHEMA_VERSION = "1.0"
CAMERAS = ("R1", "R2")
VIEWS = ("LHS", "TOP", "RHS")


def default_document():
    return {
        "schemaVersion": SCHEMA_VERSION,
        "status": "draft",
        "fusionEnabled": False,
        "cameras": {
            "R1": {"deviceUserId": "CAM-03_R1", "view": "RHS", "checkpointIds": []},
            "R2": {"deviceUserId": "CAM-04_R2", "view": "RHS", "checkpointIds": []},
        },
    }


def catalog_from_definitions(definitions):
    catalog = {}
    for view, items in (definitions or {}).items():
        catalog[str(view)] = [int(item["id"]) for item in items if item.get("id") is not None]
    return catalog


def validate_document(document, catalog):
    if not isinstance(document, dict):
        return None, "invalid_structure"
    if document.get("schemaVersion") != SCHEMA_VERSION:
        return None, "invalid_structure"
    if document.get("status") != "draft":
        return None, "invalid_structure"
    if not isinstance(document.get("fusionEnabled"), bool):
        return None, "invalid_structure"
    cameras = document.get("cameras")
    if not isinstance(cameras, dict) or set(cameras) != set(CAMERAS):
        return None, "invalid_structure"
    normalized = {
        "schemaVersion": SCHEMA_VERSION,
        "status": "draft",
        "fusionEnabled": document["fusionEnabled"],
        "cameras": {},
    }
    for camera_id in CAMERAS:
        camera = cameras.get(camera_id)
        if not isinstance(camera, dict):
            return None, "invalid_structure"
        device_user_id = camera.get("deviceUserId")
        view = camera.get("view")
        checkpoint_ids = camera.get("checkpointIds")
        if not isinstance(device_user_id, str) or not device_user_id.strip():
            return None, "invalid_structure"
        if any(mark in device_user_id for mark in ("/", "\\")):
            return None, "invalid_structure"
        if view not in VIEWS:
            return None, "invalid_view"
        if not isinstance(checkpoint_ids, list):
            return None, "invalid_structure"
        allowed = set(catalog.get(view) or [])
        seen = []
        for value in checkpoint_ids:
            if isinstance(value, bool) or not isinstance(value, int):
                return None, "unknown_checkpoint"
            if value not in allowed:
                return None, "unknown_checkpoint"
            if value in seen:
                return None, "duplicate_checkpoint"
            seen.append(value)
        normalized["cameras"][camera_id] = {
            "deviceUserId": device_user_id.strip(),
            "view": view,
            "checkpointIds": seen,
        }
    return normalized, None


def present(document, mapping_state):
    """Public map. The full RHS set stays in use while this phase does not apply ids."""
    return {
        "schemaVersion": document["schemaVersion"],
        "status": document["status"],
        "fusionEnabled": bool(document["fusionEnabled"]),
        "mappingState": mapping_state,
        "checkpointMapping": "not_confirmed",
        "fullRhsCheckpointSet": True,
        "applied": False,
        "cameras": document["cameras"],
    }


def load_camera_map(path, catalog):
    path = Path(path)
    if not path.is_file():
        return present(default_document(), "defaults")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return present(default_document(), "defaults")
    normalized, error = validate_document(document, catalog)
    if error:
        return present(default_document(), "defaults")
    return present(normalized, "draft")
