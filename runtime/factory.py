"""Family-neutral runtime factory.

The cache key is (adapter id, absolute artifact path). This cache is separate
from the station analyze-model cache. POST /analyze keeps its own factory.
POST /detect, POST /detect_video, the RHS simulator, the barcode trigger,
and ProductionAssemblyDetector share the view factory. Registry purpose
asks runtime.guard before any adapter is constructed. Other station routes
do not call this module.
"""

import os
import threading

from runtime.guard import authorize_registered
from runtime.types import LOAD_FAILED, UNSUPPORTED_FAMILY, InferenceResult
from runtime.yolo_compat import YoloCompatibilityRuntime

_ADAPTER_IDS = {"yolo_style": "yolo_compat"}
_PURPOSES = ("analyze", "view", "registry")
_REGISTRY_MESSAGE = "Registry-backed runtime execution is not available."


class RuntimeFactory:
    """Create and reuse runtimes. Family is an explicit argument."""

    def __init__(self):
        self._cache = {}
        self._lock = threading.Lock()

    def resolve(self, family_id, model_ref, *, purpose, task="detection",
                capabilities=(), model_version="", input_layout=None, camera_view=None,
                project_folder=None, project_id=None):
        """Return (runtime, None) when loaded, or (None, failure) with no detection list."""
        del camera_view
        family_id = family_id.strip() if isinstance(family_id, str) else ""
        if purpose not in _PURPOSES:
            return None, _failure(LOAD_FAILED, "Runtime purpose is not supported.", family_id, model_ref)
        if purpose == "registry":
            return _resolve_registry(family_id, model_ref, project_folder, project_id)
        if family_id not in _ADAPTER_IDS:
            return None, _failure(
                UNSUPPORTED_FAMILY,
                f"Model family {family_id or '(missing)'} is not supported.",
                family_id,
                model_ref,
            )
        if not isinstance(model_ref, str) or not model_ref.strip():
            return None, _failure(LOAD_FAILED, "A model path is required.", family_id, model_ref)
        try:
            signature = _signature(task, capabilities, model_version, input_layout)
        except ValueError as exc:
            return None, _failure(LOAD_FAILED, str(exc), family_id, model_ref)
        key = (_ADAPTER_IDS[family_id], os.path.abspath(model_ref.strip()))
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                runtime, cached_signature = cached
                if runtime.status().get("state") == "loaded":
                    if cached_signature != signature:
                        return None, _failure(
                            LOAD_FAILED,
                            "A runtime for this artifact is already cached with a different configuration.",
                            family_id,
                            model_ref,
                        )
                    return runtime, None
                self._cache.pop(key, None)
            runtime = YoloCompatibilityRuntime(
                family_id,
                model_ref.strip(),
                model_version=model_version,
                task=task,
                capabilities=capabilities,
                input_layout=input_layout,
            )
            self._bind_release(key, runtime)
            failed = runtime.load()
            if failed is not None:
                return None, failed
            self._cache[key] = (runtime, signature)
            return runtime, None

    def unload(self, family_id, model_ref):
        """Drop one entry and unload that runtime. Other entries stay."""
        key = _key_for(family_id, model_ref)
        if key is None:
            return
        with self._lock:
            cached = self._cache.pop(key, None)
        if cached is not None:
            cached[0].unload()

    def close_all(self):
        """Close every cached runtime. This is the process-shutdown path."""
        with self._lock:
            entries = list(self._cache.values())
            self._cache.clear()
        for runtime, _signature in entries:
            runtime.close()

    def contains(self, family_id, model_ref):
        """True when a loaded runtime is cached for this family and path."""
        key = _key_for(family_id, model_ref)
        if key is None:
            return False
        with self._lock:
            cached = self._cache.get(key)
        return cached is not None and cached[0].status().get("state") == "loaded"

    def _bind_release(self, key, runtime):
        def release():
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None and cached[0] is runtime:
                    self._cache.pop(key, None)

        runtime._release_cache_entry = release


def _key_for(family_id, model_ref):
    if not isinstance(family_id, str) or family_id.strip() not in _ADAPTER_IDS:
        return None
    if not isinstance(model_ref, str) or not model_ref.strip():
        return None
    return (_ADAPTER_IDS[family_id.strip()], os.path.abspath(model_ref.strip()))


def _signature(task, capabilities, model_version, input_layout):
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Runtime task is required.")
    if capabilities is None:
        capabilities = ()
    if isinstance(capabilities, (str, bytes)) or not hasattr(capabilities, "__iter__"):
        raise ValueError("Runtime capabilities are invalid.")
    names = []
    for item in capabilities:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Runtime capabilities are invalid.")
        names.append(item.strip())
    if input_layout is None:
        layout = ()
    elif not isinstance(input_layout, dict):
        raise ValueError("Runtime input layout is invalid.")
    else:
        layout = tuple(sorted((str(key), str(value)) for key, value in input_layout.items()))
    return (task.strip(), str(model_version or ""), tuple(sorted(set(names))), layout)


def _resolve_registry(family_id, model_ref, project_folder, project_id):
    """Authorize a project package. A disabled adapter is not returned as a runtime."""
    if not isinstance(project_folder, str) or not project_folder.strip():
        return None, _failure(LOAD_FAILED, _REGISTRY_MESSAGE, family_id, model_ref)
    if not isinstance(project_id, str) or not project_id.strip():
        return None, _failure(LOAD_FAILED, _REGISTRY_MESSAGE, family_id, model_ref)
    if _refuses_registry_ref(model_ref):
        return None, _failure(LOAD_FAILED, _REGISTRY_MESSAGE, family_id, model_ref)
    outcome = authorize_registered(project_folder, project_id, model_ref, family_id)
    if not outcome.authorized:
        return None, outcome.inference_result()
    return None, _failure(LOAD_FAILED, _REGISTRY_MESSAGE, family_id, model_ref)


def _refuses_registry_ref(model_ref):
    text = model_ref.strip() if isinstance(model_ref, str) else ""
    if not text:
        return True
    if any(mark in text for mark in ("/", "\\", "..")):
        return True
    return text.lower().endswith(".pt")


def _failure(status, message, family_id, model_ref):
    ref = model_ref.strip() if isinstance(model_ref, str) else ""
    return InferenceResult.failure(status, message, family_id or "", ref)
