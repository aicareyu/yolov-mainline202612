"""Simulator settings. Image folders stay relative to the simulator root."""

import json
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent

DEFAULT_CAMERAS = (
    {
        "id": "R1",
        "name": "CAM-03",
        "directory": "R1",
        "width": 2448,
        "height": 2048,
        "format": "jpg",
        "enabled": True,
        "trigger": "photo-eye",
        "delayMs": 0,
    },
    {
        "id": "R2",
        "name": "CAM-04",
        "directory": "R2",
        "width": 2448,
        "height": 2048,
        "format": "jpg",
        "enabled": True,
        "trigger": "photo-eye",
        "delayMs": 0,
    },
)


def simulator_root():
    configured = (os.environ.get("AIE_CAMERA_SIM_ROOT") or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return PACKAGE_ROOT


def load_config():
    root = simulator_root()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.json"
    raw = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
    cameras = []
    supplied = raw.get("cameras") if isinstance(raw.get("cameras"), list) else None
    source = supplied or [dict(item) for item in DEFAULT_CAMERAS]
    for item in source:
        camera_id = str(item.get("id") or "").strip()
        if camera_id not in ("R1", "R2"):
            continue
        directory = str(item.get("directory") or camera_id).strip().replace("\\", "/")
        if directory.startswith("/") or ".." in directory.split("/"):
            directory = camera_id
        cameras.append({
            "id": camera_id,
            "name": str(item.get("name") or ("CAM-03" if camera_id == "R1" else "CAM-04")),
            "directory": directory,
            "width": int(item.get("width") or 2448),
            "height": int(item.get("height") or 2048),
            "format": str(item.get("format") or "jpg").lower().lstrip("."),
            "enabled": bool(item.get("enabled", True)),
            "trigger": str(item.get("trigger") or "photo-eye"),
            "delayMs": max(0, int(item.get("delayMs") or 0)),
        })
    by_id = {item["id"]: item for item in cameras}
    for fallback in DEFAULT_CAMERAS:
        by_id.setdefault(fallback["id"], dict(fallback))
    return {
        "root": root,
        "schemaVersion": "1.0",
        "simulation": True,
        "captureTimeoutMs": max(50, int(raw.get("captureTimeoutMs") or 2000)),
        "intervalMs": max(200, int(raw.get("intervalMs") or 5000)),
        "queueLimit": max(1, int(raw.get("queueLimit") or 4)),
        "seedDemo": bool(raw.get("seedDemo", True)),
        "cameras": [by_id["R1"], by_id["R2"]],
    }


def ensure_layout(config=None):
    config = config or load_config()
    root = config["root"]
    for camera in config["cameras"]:
        (root / camera["directory"]).mkdir(parents=True, exist_ok=True)
    (root / "_held").mkdir(exist_ok=True)
    path = root / "config.json"
    if not path.is_file():
        payload = {
            "schemaVersion": "1.0",
            "simulation": True,
            "captureTimeoutMs": config["captureTimeoutMs"],
            "intervalMs": config["intervalMs"],
            "queueLimit": config["queueLimit"],
            "seedDemo": config["seedDemo"],
            "cameras": config["cameras"],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return config
