"""Disabled D-FINE ONNX adapter.

Execution and inference stay unavailable. This module does not install a
package, download a weight, export ONNX, or open a session. The runtime
factory does not construct this adapter. Stage 10 owns registry loading
and the five approval gates.

The package schema declares input size, channel count, NCHW layout, rgb or
bgr, stretch or letterbox, and 0-1 or imagenet normalization. It does not
declare a letterbox pad value, and it does not declare how an ONNX tensor
encodes boxes. Those two gaps are not guessed. Box conversion validates the
existing center-size contract. Letterbox is refused.
"""

import numbers

import numpy as np

from runtime.base import ModelRuntime
from runtime.types import (
    INFERENCE_FAILED,
    LOAD_FAILED,
    UNSUPPORTED_FAMILY,
    DetectionContractError,
    InferenceResult,
    NormalizedDetection,
)

EXECUTION_AVAILABLE = False
INFERENCE_AVAILABLE = False

_REQUIRED_CAPABILITIES = frozenset({"classification", "bounding_boxes"})
_REFUSED_CAPABILITIES = ("segmentation_masks", "rotated_boxes", "angles", "keypoints")
_RESIZE = frozenset({"letterbox", "stretch"})
_NORMALIZE = frozenset({"0-1", "imagenet"})
_COLORS = frozenset({"rgb", "bgr"})
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def capability_rejection(task, capabilities):
    """Return a message when the task or capabilities are outside D-FINE, else None."""
    if task != "detection":
        shown = task if isinstance(task, str) and task.strip() else "(missing)"
        return f"Task {shown} is not valid for D-FINE."
    if capabilities is None:
        capabilities = ()
    if isinstance(capabilities, (str, bytes)) or not hasattr(capabilities, "__iter__"):
        return "D-FINE capabilities are invalid."
    names = []
    for item in capabilities:
        if not isinstance(item, str) or not item.strip():
            return "D-FINE capabilities are invalid."
        names.append(item.strip())
    unique = set(names)
    for banned in _REFUSED_CAPABILITIES:
        if banned in unique:
            return f"Capability {banned} is not valid for D-FINE."
    if unique != _REQUIRED_CAPABILITIES:
        missing = sorted(_REQUIRED_CAPABILITIES - unique)
        extra = sorted(unique - _REQUIRED_CAPABILITIES)
        if missing:
            return f"D-FINE requires {missing[0]}."
        return f"Capability {extra[0]} is not valid for D-FINE."
    return None


def prepare_input(frame, input_spec, preprocessing, frame_color):
    """Build one NCHW tensor from declared input and preprocessing fields.

    This does not open a session. Letterbox is refused because the schema
    does not declare a pad value.
    """
    spec = _input_spec(input_spec)
    steps = _preprocessing_spec(preprocessing)
    if steps["resize"] == "letterbox":
        raise DetectionContractError("Letterbox padding is not declared by the package schema.")
    if frame_color not in _COLORS:
        raise DetectionContractError("Frame color is not declared.")
    image = _as_hwc(frame)
    if image.shape[0] != spec["height"] or image.shape[1] != spec["width"]:
        image = _stretch(image, spec["height"], spec["width"])
    if frame_color != spec["color"]:
        image = image[:, :, ::-1]
    array = image.astype(np.float32)
    if array.dtype.kind in "ui" or float(np.max(array)) > 1.0:
        array = array / 255.0
    if steps["normalize"] == "imagenet":
        array = (array - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(array, (2, 0, 1))[None, ...]


class DFineOnnxRuntime(ModelRuntime):
    """Family `dfine`. The ONNX engine stays closed while execution is false."""

    execution_available = False
    inference_available = False

    def __init__(self, family_id, model_ref, model_version="", task="detection",
                 capabilities=(), class_names=None, input_layout=None,
                 preprocessing=None, session_factory=None):
        super().__init__(
            family_id,
            model_ref,
            model_version=model_version,
            task=task,
            capabilities=capabilities,
            class_names=class_names,
            input_layout=input_layout,
        )
        self.preprocessing = dict(preprocessing or {})
        self._session_factory = session_factory
        self.execution_available = False
        self.inference_available = False

    def metadata(self):
        data = super().metadata()
        data["preprocessing"] = dict(self.preprocessing)
        data["execution_available"] = False
        data["inference_available"] = False
        return data

    def load(self):
        """Refuse every load. No session is created and no file is opened."""
        if self._closed:
            return super().load()
        if self.family_id != "dfine":
            self._state = "failed"
            self._error_code = UNSUPPORTED_FAMILY
            self._engine = None
            return InferenceResult.failure(
                UNSUPPORTED_FAMILY,
                f"Model family {self.family_id} is not supported.",
                self.family_id,
                self.model_ref,
            )
        if _is_pytorch_checkpoint(self.model_ref):
            return self._fail_load("D-FINE does not load PyTorch checkpoint files.")
        rejected = capability_rejection(self.task, self.capabilities)
        if rejected:
            return self._fail_load(rejected)
        return self._fail_load("D-FINE execution is not available.")

    def infer(self, frame, options):
        """A disabled adapter cannot return ok, including an empty detection list."""
        if not self.execution_available:
            return InferenceResult.failure(
                LOAD_FAILED,
                "D-FINE execution is not available.",
                self.family_id,
                self.model_ref,
            )
        return super().infer(frame, options)

    def interpret(self, raw):
        """Validate synthetic boxes. This does not run ONNX Runtime."""
        try:
            detections = self._detections_from_raw(raw)
        except DetectionContractError as exc:
            return InferenceResult.failure(
                INFERENCE_FAILED,
                str(exc),
                self.family_id,
                self.model_ref,
            )
        return InferenceResult.success(detections, self.family_id, self.model_ref)

    def postprocess(self, raw, frame_shape):
        del frame_shape
        return self._detections_from_raw(raw)

    def _detections_from_raw(self, raw):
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
            named = _with_class_name(item, self.class_names)
            detections.append(NormalizedDetection(
                named.get("class_id"),
                named.get("class_name"),
                named.get("confidence"),
                named.get("bbox"),
            ))
        return detections


def _with_class_name(item, class_names):
    if item.get("class_name") is not None:
        return item
    class_id = item.get("class_id")
    if isinstance(class_id, bool) or not isinstance(class_id, numbers.Integral):
        return item
    named = dict(item)
    named["class_name"] = class_names.get(int(class_id), "")
    return named


def _is_pytorch_checkpoint(model_ref):
    name = str(model_ref or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.endswith(".pt")


def _input_spec(value):
    if not isinstance(value, dict):
        raise DetectionContractError("Input metadata is required.")
    width = value.get("width")
    height = value.get("height")
    if isinstance(width, bool) or not isinstance(width, numbers.Integral):
        raise DetectionContractError("Input width and height must be positive integers.")
    if isinstance(height, bool) or not isinstance(height, numbers.Integral):
        raise DetectionContractError("Input width and height must be positive integers.")
    if int(width) < 32 or int(height) < 32 or int(width) > 4096 or int(height) > 4096 or int(width) % 32 or int(height) % 32:
        raise DetectionContractError("Input width and height must be multiples of 32 from 32 to 4096.")
    if value.get("channels") != 3:
        raise DetectionContractError("Input channels must be 3.")
    if value.get("layout", "NCHW") != "NCHW":
        raise DetectionContractError("Input layout must be NCHW.")
    color = value.get("color", "rgb")
    if color not in _COLORS:
        raise DetectionContractError("Input color must be rgb or bgr.")
    return {"width": int(width), "height": int(height), "channels": 3, "layout": "NCHW", "color": color}


def _preprocessing_spec(value):
    if not isinstance(value, dict):
        raise DetectionContractError("Preprocessing metadata must be an object.")
    resize = value.get("resize", "letterbox")
    normalize = value.get("normalize", "0-1")
    if resize not in _RESIZE:
        raise DetectionContractError("Preprocessing resize is not supported.")
    if normalize not in _NORMALIZE:
        raise DetectionContractError("Preprocessing normalize is not supported.")
    return {"resize": resize, "normalize": normalize}


def _as_hwc(frame):
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3 or array.shape[0] == 0 or array.shape[1] == 0:
        raise DetectionContractError("Input frame must be a 3-channel image.")
    return array


def _stretch(frame, height, width):
    source_height, source_width = frame.shape[:2]
    rows = np.rint(np.linspace(0, source_height - 1, height)).astype(int)
    columns = np.rint(np.linspace(0, source_width - 1, width)).astype(int)
    return frame[rows][:, columns]


def _load_onnxruntime():
    """Import the engine only after execution is enabled. It is not enabled."""
    if not EXECUTION_AVAILABLE:
        raise RuntimeError("D-FINE execution is not available.")
    import onnxruntime as runtime_engine

    return runtime_engine
