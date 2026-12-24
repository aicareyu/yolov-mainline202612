"""Family-neutral runtime contract.

Concrete adapters and the factory are later stages. This module does not
load a checkpoint, call Ultralytics, or select a station weight.
"""

import math
import numbers

from runtime.types import (
    INFERENCE_FAILED,
    INVALID_INPUT,
    LOAD_FAILED,
    UNSUPPORTED_FAMILY,
    DetectionContractError,
    InferenceResult,
    NormalizedDetection,
)

ALLOWED_FAMILIES = ("yolo_style", "dfine")
LIFECYCLE_STATES = ("loaded", "unloaded", "failed")
OPTION_NAMES = ("confidence", "iou", "imgsz", "single_scale", "max_det", "device")


class ModelRuntime:
    """Loading and inference boundary shared by later adapters."""

    def __init__(self, family_id, model_ref, model_version="", task="detection",
                 capabilities=(), class_names=None, input_layout=None):
        if not isinstance(family_id, str) or not family_id.strip():
            raise DetectionContractError("family_id is required.")
        if not isinstance(model_ref, str) or not model_ref.strip():
            raise DetectionContractError("model_ref is required.")
        self.family_id = family_id.strip()
        self.model_ref = model_ref.strip()
        self.model_version = str(model_version or "")
        self.task = str(task or "")
        self.capabilities = tuple(capabilities or ())
        self.class_names = dict(class_names or {})
        self.input_layout = dict(input_layout or {})
        self._state = "unloaded"
        self._error_code = None
        self._engine = None
        self._closed = False

    def metadata(self):
        return {
            "family_id": self.family_id,
            "model_ref": self.model_ref,
            "model_version": self.model_version,
            "task": self.task,
            "capabilities": list(self.capabilities),
            "class_names": dict(self.class_names),
            "input_layout": dict(self.input_layout),
        }

    def status(self):
        return {"state": self._state, "error_code": self._error_code}

    def load(self):
        """Return None when the engine is ready. A failure is an InferenceResult."""
        if self._closed:
            return self._fail_load("Runtime is closed.")
        if self.family_id not in ALLOWED_FAMILIES:
            self._state = "failed"
            self._error_code = UNSUPPORTED_FAMILY
            self._engine = None
            return InferenceResult.failure(
                UNSUPPORTED_FAMILY,
                f"Model family {self.family_id} is not supported.",
                self.family_id,
                self.model_ref,
            )
        try:
            engine = self._load_engine()
        except NotImplementedError:
            raise
        except Exception as exc:
            return self._fail_load(str(exc) or "Model loading failed.")
        if engine is None:
            return self._fail_load("Model loading failed.")
        self._engine = engine
        self._state = "loaded"
        self._error_code = None
        return None

    def _load_engine(self):
        raise NotImplementedError

    def validate_input(self, frame, options):
        """Return an invalid_input result, or None when the frame can be inferred."""
        message = _frame_problem(frame) or _options_problem(options)
        if message is None:
            return None
        self._error_code = INVALID_INPUT
        return InferenceResult.failure(INVALID_INPUT, message, self.family_id, self.model_ref)

    def preprocess(self, frame, options):
        """Default preprocess keeps the frame. Adapters replace this."""
        return frame

    def infer(self, frame, options):
        if self._state != "loaded" or self._engine is None:
            code = self._error_code or LOAD_FAILED
            if code not in (LOAD_FAILED, UNSUPPORTED_FAMILY):
                code = LOAD_FAILED
            message = "Runtime is not loaded."
            return InferenceResult.failure(code, message, self.family_id, self.model_ref)
        rejected = self.validate_input(frame, options)
        if rejected is not None:
            return rejected
        try:
            prepared = self.preprocess(frame, options)
            raw = self._predict(prepared, options)
            detections = self.postprocess(raw, getattr(frame, "shape", None))
        except NotImplementedError:
            raise
        except Exception as exc:
            self._state = "failed"
            self._error_code = INFERENCE_FAILED
            self._engine = None
            message = str(exc) or "Inference failed."
            return InferenceResult.failure(INFERENCE_FAILED, message, self.family_id, self.model_ref)
        self._error_code = None
        return InferenceResult.success(detections, self.family_id, self.model_ref)

    def _predict(self, frame, options):
        raise NotImplementedError

    def postprocess(self, raw, frame_shape):
        """Convert engine output to normalized detections. Coordinates stay as given."""
        del frame_shape
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise DetectionContractError("Engine output is not a detection list.")
        detections = []
        for item in raw:
            if isinstance(item, NormalizedDetection):
                detections.append(item)
                continue
            if not isinstance(item, dict):
                raise DetectionContractError("Engine output is not a detection list.")
            detections.append(NormalizedDetection(
                item.get("class_id"),
                item.get("class_name"),
                item.get("confidence"),
                item.get("bbox"),
            ))
        return detections

    def unload(self):
        self._engine = None
        self._state = "unloaded"

    def close(self):
        """Release the engine. Cache removal is a no-op until the factory exists."""
        self.unload()
        self._closed = True
        self._release_cache_entry()

    def _release_cache_entry(self):
        return None

    def _fail_load(self, message):
        self._state = "failed"
        self._error_code = LOAD_FAILED
        self._engine = None
        return InferenceResult.failure(LOAD_FAILED, message, self.family_id, self.model_ref)


def _frame_problem(frame):
    if frame is None:
        return "Input frame is missing."
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) != 3:
        return "Input frame must be a 3-channel image."
    height, width, channels = shape[0], shape[1], shape[2]
    if height == 0 or width == 0 or channels != 3:
        return "Input frame must be a 3-channel image."
    return None


def _options_problem(options):
    if not isinstance(options, dict):
        return "Inference options are missing."
    missing = [name for name in OPTION_NAMES if name not in options]
    if missing:
        return f"Inference option {missing[0]} is missing."
    confidence = options["confidence"]
    iou = options["iou"]
    if isinstance(confidence, bool) or not isinstance(confidence, numbers.Real) or not _finite(confidence):
        return "Inference option confidence is invalid."
    if isinstance(iou, bool) or not isinstance(iou, numbers.Real) or not _finite(iou):
        return "Inference option iou is invalid."
    imgsz = options["imgsz"]
    max_det = options["max_det"]
    if isinstance(imgsz, bool) or not isinstance(imgsz, numbers.Integral) or int(imgsz) <= 0:
        return "Inference option imgsz is invalid."
    if isinstance(max_det, bool) or not isinstance(max_det, numbers.Integral) or int(max_det) <= 0:
        return "Inference option max_det is invalid."
    if not isinstance(options["single_scale"], bool):
        return "Inference option single_scale is invalid."
    device = options["device"]
    if not isinstance(device, str) or not device.strip():
        return "Inference option device is invalid."
    return None


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)
