"""Inference status and normalized detection values.

This module does not load a checkpoint or run a model.
"""

import math
import numbers

OK = "ok"
INVALID_INPUT = "invalid_input"
LOAD_FAILED = "load_failed"
UNSUPPORTED_FAMILY = "unsupported_family"
INFERENCE_FAILED = "inference_failed"

STATUSES = (
    OK,
    INVALID_INPUT,
    LOAD_FAILED,
    UNSUPPORTED_FAMILY,
    INFERENCE_FAILED,
)
FAILURE_STATUSES = (
    INVALID_INPUT,
    LOAD_FAILED,
    UNSUPPORTED_FAMILY,
    INFERENCE_FAILED,
)


class DetectionContractError(ValueError):
    """A detection value does not match the runtime contract."""


class ResultContractError(ValueError):
    """An inference result mixes a failure with a detection list."""


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise DetectionContractError(f"{label} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise DetectionContractError(f"{label} must be a finite number.")
    return number


class NormalizedDetection:
    """One box in the runtime contract. Coordinates are not clamped."""

    __slots__ = ("class_id", "class_name", "confidence", "bbox")

    def __init__(self, class_id, class_name, confidence, bbox):
        if isinstance(class_id, bool) or not isinstance(class_id, numbers.Integral) or int(class_id) < 0:
            raise DetectionContractError("class_id must be an integer greater than or equal to zero.")
        if not isinstance(class_name, str):
            raise DetectionContractError("class_name must be a string.")
        if isinstance(bbox, (str, bytes)) or not hasattr(bbox, "__len__") or len(bbox) != 4:
            raise DetectionContractError("bbox must contain center_x, center_y, width, and height.")
        self.class_id = int(class_id)
        self.class_name = class_name
        self.confidence = _finite_number(confidence, "confidence")
        self.bbox = tuple(_finite_number(bbox[index], "bbox") for index in range(4))

    @property
    def center_x(self):
        return self.bbox[0]

    @property
    def center_y(self):
        return self.bbox[1]

    @property
    def width(self):
        return self.bbox[2]

    @property
    def height(self):
        return self.bbox[3]

    def as_dict(self):
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
        }


class InferenceResult:
    """A finished inference call. Failures do not carry a detection list."""

    __slots__ = ("status", "error", "family_id", "model_ref", "_detections")

    def __init__(self, status, detections, error, family_id, model_ref):
        if status not in STATUSES:
            raise ResultContractError(f"Status {status} is not a runtime status.")
        self.status = status
        self.family_id = str(family_id or "")
        self.model_ref = str(model_ref or "")
        if status == OK:
            if error:
                raise ResultContractError("A successful result has no error message.")
            if not isinstance(detections, list):
                raise ResultContractError("A successful result needs a detection list.")
            if any(not isinstance(item, NormalizedDetection) for item in detections):
                raise ResultContractError("A successful result lists normalized detections.")
            self._detections = list(detections)
            self.error = None
            return
        if detections is not None:
            raise ResultContractError("A failure cannot carry a detection list.")
        if not isinstance(error, str) or not error.strip():
            raise ResultContractError("A failure needs an error message.")
        self._detections = None
        self.error = error

    @classmethod
    def success(cls, detections, family_id, model_ref):
        return cls(OK, list(detections), None, family_id, model_ref)

    @classmethod
    def failure(cls, status, error, family_id, model_ref):
        return cls(status, None, error, family_id, model_ref)

    @property
    def detections(self):
        if self.status != OK:
            raise ResultContractError("A failure has no detection list.")
        return list(self._detections)

    @property
    def empty_success(self):
        return self.status == OK and not self._detections

    def as_dict(self):
        payload = {
            "status": self.status,
            "family_id": self.family_id,
            "model_ref": self.model_ref,
            "error": self.error,
        }
        if self.status == OK:
            payload["detections"] = [item.as_dict() for item in self._detections]
        return payload
