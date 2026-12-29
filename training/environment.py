"""Read-only description of the machine. Detection never reserves GPU memory."""

import os
import platform
import shutil
import sys
from pathlib import Path


def inspect_environment(folder=None):
    """Return environment facts. A detection failure is reported, not raised."""
    try:
        return _collect(folder)
    except Exception as exc:
        return {
            "readable": False,
            "error": "Environment inspection failed.",
            "detail": str(exc),
            "execution_available": False,
        }


def _collect(folder):
    pytorch = _pytorch()
    return {
        "readable": True,
        "python": sys.version.split()[0],
        "operating_system": platform.platform(),
        "cpu": _cpu(),
        "memory": _memory(),
        "disk": _disk(folder),
        "pytorch": pytorch,
        "cuda": pytorch.get("cuda") or {"available": False, "version": None},
        "gpu": pytorch.get("gpu") or {"available": False, "count": 0, "devices": []},
        "frameworks": {
            "dfine": _backend("dfine"),
            "yolo_trainer": _backend("yolo_compatible"),
            "rtdetr": _backend("rtdetr"),
        },
        "execution_available": False,
        "message": "Training execution is not available in this development phase.",
    }


def _cpu():
    name = platform.processor() or platform.machine()
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"count": os.cpu_count() or 0, "name": name}


def _memory():
    if os.name == "nt":
        import psutil

        return {"available_bytes": psutil.virtual_memory().available}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return {"available_bytes": int(line.split()[1]) * 1024}
    except (OSError, ValueError, IndexError):
        pass
    return {"available_bytes": None}


def _disk(folder):
    target = Path(folder or os.getcwd())
    try:
        usage = shutil.disk_usage(target if target.exists() else target.parent)
    except OSError as exc:
        return {"available_bytes": None, "error": str(exc)}
    return {"available_bytes": usage.free, "total_bytes": usage.total}


def _pytorch():
    try:
        import torch
    except Exception as exc:
        return {"available": False, "version": None, "error": str(exc), "cuda": {"available": False, "version": None}, "gpu": {"available": False, "count": 0, "devices": [], "error": None}}
    cuda = {"available": False, "version": getattr(torch.version, "cuda", None)}
    gpu = {"available": False, "count": 0, "devices": [], "error": None}
    try:
        cuda["available"] = bool(torch.cuda.is_available())
        if cuda["available"]:
            count = int(torch.cuda.device_count())
            devices = []
            for index in range(count):
                properties = torch.cuda.get_device_properties(index)
                devices.append({
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "memory_bytes": int(getattr(properties, "total_memory", 0)),
                })
            gpu = {"available": True, "count": count, "devices": devices, "error": None}
    except Exception as exc:
        gpu = {"available": False, "count": 0, "devices": [], "error": str(exc)}
    return {"available": True, "version": torch.__version__, "cuda": cuda, "gpu": gpu}


def _backend(name):
    from training import backends

    return backends.get(name).available()
