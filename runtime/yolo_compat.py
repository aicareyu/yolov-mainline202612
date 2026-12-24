"""YOLO compatibility runtime.

This wraps the station loader and one predict call. It does not choose a
family from a filename, and station routes do not call it yet.
"""

import re

from runtime.base import ModelRuntime
from runtime.types import UNSUPPORTED_FAMILY, DetectionContractError, InferenceResult

_PATH = re.compile(r"(?:[A-Za-z]:\\[^\s'\"]+|/(?:[^\s'\"]+))")


def _station_loader(weights_path):
    """Use the existing cached loader. Both engine branches stay there."""
    import app as station

    return station.load_detection_model(weights_path)


def _safe_error(exc, fallback, hidden=""):
    """Keep the exception type and text, and remove filesystem paths."""
    text = str(exc) or ""
    if hidden:
        text = text.replace(hidden, "[path]")
    text = _PATH.sub("[path]", text)
    text = " ".join(text.split())
    if not text or text.replace("[path]", "").strip(" :") == "":
        return fallback
    return f"{type(exc).__name__}: {text}"[:240]


def _detections_from_result(results):
    """Copy class id, class name, confidence, and xywhn. Do not map Present or Missing."""
    if not isinstance(results, list) or not results:
        raise DetectionContractError("Inference returned no result.")
    result = results[0]
    class_names = getattr(result, "names", None)
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    if not isinstance(class_names, dict):
        raise DetectionContractError("Inference result has no class names.")
    try:
        xywhn = boxes.xywhn.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
    except AttributeError:
        raise DetectionContractError("Inference result is missing detection fields.") from None
    detections = []
    for index in range(len(cls_ids)):
        class_id = int(cls_ids[index])
        class_name = class_names.get(class_id, "")
        if not isinstance(class_name, str):
            raise DetectionContractError("Inference result has a non-text class name.")
        row = xywhn[index]
        bbox = row.tolist() if hasattr(row, "tolist") else list(row)
        detections.append({
            "class_id": class_id,
            "class_name": class_name,
            "confidence": float(confs[index]),
            "bbox": bbox,
        })
    return detections


class YoloCompatibilityRuntime(ModelRuntime):
    """Family `yolo_style` only. The station loader chooses YOLOv5 or Ultralytics."""

    def __init__(self, family_id, model_ref, model_version="", task="detection",
                 capabilities=(), class_names=None, input_layout=None):
        super().__init__(
            family_id,
            model_ref,
            model_version=model_version,
            task=task,
            capabilities=capabilities,
            class_names=class_names,
            input_layout=input_layout,
        )
        self.skip_bolt_filters = False

    def load(self):
        if self._closed:
            return super().load()
        if self.family_id != "yolo_style":
            self._state = "failed"
            self._error_code = UNSUPPORTED_FAMILY
            self._engine = None
            self.skip_bolt_filters = False
            return InferenceResult.failure(
                UNSUPPORTED_FAMILY,
                f"Model family {self.family_id} is not supported.",
                self.family_id,
                self.model_ref,
            )
        return super().load()

    def _load_engine(self):
        try:
            model = _station_loader(self.model_ref)
        except Exception as exc:
            raise RuntimeError(_safe_error(exc, "Model loading failed.", self.model_ref)) from None
        if model is None:
            raise RuntimeError("Model loading failed.")
        self.skip_bolt_filters = bool(getattr(model, "skip_bolt_filters", False))
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            self.class_names = dict(names)
        return model

    def _predict(self, frame, options):
        """Forward one BGR frame. Color conversion stays inside YoloV5Adapter.predict."""
        try:
            results = self._engine.predict(
                source=frame,
                imgsz=int(options["imgsz"]),
                device=options["device"],
                conf=float(options["confidence"]),
                iou=float(options["iou"]),
                verbose=False,
                max_det=int(options["max_det"]),
            )
            return _detections_from_result(results)
        except DetectionContractError:
            raise
        except Exception as exc:
            raise RuntimeError(_safe_error(exc, "Inference failed.", self.model_ref)) from None

    def unload(self):
        super().unload()
        self.skip_bolt_filters = False
