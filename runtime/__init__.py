"""Family-neutral model runtime types. Importing this package does not load a model."""

from runtime.base import ALLOWED_FAMILIES, LIFECYCLE_STATES, ModelRuntime
from runtime.types import (
    FAILURE_STATUSES,
    STATUSES,
    DetectionContractError,
    InferenceResult,
    NormalizedDetection,
    ResultContractError,
)
from runtime.factory import RuntimeFactory
from runtime.yolo_compat import YoloCompatibilityRuntime

__all__ = [
    "ALLOWED_FAMILIES",
    "FAILURE_STATUSES",
    "LIFECYCLE_STATES",
    "STATUSES",
    "DetectionContractError",
    "InferenceResult",
    "ModelRuntime",
    "NormalizedDetection",
    "ResultContractError",
    "RuntimeFactory",
    "YoloCompatibilityRuntime",
]
