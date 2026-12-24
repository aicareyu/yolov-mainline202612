"""In-process SAM 2.1 lifecycle. Flask startup does not load the model."""

import contextlib
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from annotation.sam2_engine.runtime import (
    CHECKPOINT_NAME,
    CHECKPOINT_URL,
    MODEL_VERSION,
    OfficialPredictor,
)
from annotation.store import AnnotationError
from app_config import APP_ROOT

try:
    import cv2
except Exception:
    cv2 = None


def default_checkpoint_path():
    override = (os.environ.get("AIE_SAM2_CHECKPOINT") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path(APP_ROOT) / "weights" / "sam2" / CHECKPOINT_NAME


def idle_seconds():
    raw = (os.environ.get("AIE_SAM2_IDLE_SECONDS") or "300").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 300


# Each preview holds a full-size mask, and the studio asks for new ones after every point.
MAX_CANDIDATES = 30


class Sam2Engine:
    """One model for annotation requests. Unrelated Flask routes do not take this lock."""

    def __init__(self):
        self.checkpoint_path = default_checkpoint_path()
        self.model_version = MODEL_VERSION
        self.idle_limit = idle_seconds()
        self.factory = self._official_factory
        self._lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self._loading = threading.Condition(self._lock)
        self._state = "unloaded"
        self._error = None
        self._predictor = None
        self._device = None
        self._last_used = None
        self._timer = None
        self._candidates = {}

    def _official_factory(self, checkpoint):
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        return OfficialPredictor(checkpoint, device)

    def reset_for_tests(self):
        with self._lock:
            self._cancel_timer()
            self._predictor = None
            self._state = "unloaded"
            self._error = None
            self._device = None
            self._last_used = None
            self._candidates = {}
            self.factory = self._official_factory
            self.checkpoint_path = default_checkpoint_path()
            self.idle_limit = idle_seconds()

    def status(self):
        with self._lock:
            self._expire_if_idle()
            present = self.checkpoint_path.is_file()
            return {
                "state": self._state,
                "model_version": self.model_version,
                "checkpoint": CHECKPOINT_NAME,
                "checkpoint_path": str(self.checkpoint_path),
                "checkpoint_url": CHECKPOINT_URL,
                "checkpoint_present": present,
                "device": self._device,
                "idle_seconds": self.idle_limit,
                "error": self._error,
            }

    def load(self):
        with self._lock:
            self._expire_if_idle()
            if self._state == "ready" and self._predictor is not None:
                self._touch()
                return self._status_locked()
            if self._state == "loading":
                while self._state == "loading":
                    self._loading.wait()
                return self._status_locked()
            if not self.checkpoint_path.is_file():
                self._state = "failed"
                self._error = (
                    f"SAM 2.1 Base Plus checkpoint was not found at {self.checkpoint_path}. "
                    f"Download {CHECKPOINT_NAME} from {CHECKPOINT_URL} and place it there. "
                    "Manual box annotation is still available."
                )
                return self._status_locked()
            self._state = "loading"
            self._error = None
            factory = self.factory
            checkpoint = self.checkpoint_path
        try:
            predictor = factory(checkpoint)
        except Exception as exc:
            with self._lock:
                self._state = "failed"
                self._predictor = None
                self._error = f"SAM 2.1 could not be loaded. Manual box annotation is still available. {exc}"
                self._loading.notify_all()
                return self._status_locked()
        with self._lock:
            self._predictor = predictor
            self._state = "ready"
            self._error = None
            self._touch()
            self._loading.notify_all()
            return self._status_locked()

    def unload(self):
        with self._infer_lock:
            with self._lock:
                self._state = "unloading"
                self._cancel_timer()
                predictor = self._predictor
                self._predictor = None
                self._candidates = {}
        if predictor is not None:
            del predictor
            self._release_gpu()
        with self._lock:
            self._state = "unloaded"
            self._error = None
            self._device = None
            self._last_used = None
            return self._status_locked()

    def predict(self, image_path, prompts, project_id, image_id, width, height):
        status = self.load()
        if status["state"] != "ready":
            raise AnnotationError(status["error"] or "SAM 2.1 is not ready.", 503)
        with self._infer_lock:
            with self._lock:
                predictor = self._predictor
                if predictor is None or self._state != "ready":
                    raise AnnotationError("SAM 2.1 is not ready.", 503)
            image = np.array(Image.open(image_path).convert("RGB"))
            if image.shape[1] != width or image.shape[0] != height:
                raise AnnotationError("Image dimensions do not match the stored image.", 400)
            try:
                masks, scores = predictor.predict(image, prompts)
            except Exception as exc:
                raise AnnotationError(f"SAM 2.1 could not segment this image. {exc}", 500) from exc
            candidates = []
            for index, mask in enumerate(self._as_masks(masks)):
                score = float(scores[index]) if scores is not None else None
                polygon = mask_to_polygon(mask)
                if len(polygon) < 3:
                    continue
                bbox = polygon_bbox(polygon, width, height)
                candidate_id = str(uuid.uuid4())
                record = {
                    "candidate_id": candidate_id,
                    "project_id": project_id,
                    "image_id": image_id,
                    "score": score,
                    "polygon": polygon,
                    "bbox": bbox,
                    "prompts": prompts,
                    "width": width,
                    "height": height,
                    "model_version": self.model_version,
                    "checkpoint": CHECKPOINT_NAME,
                    "mask": mask,
                }
                with self._lock:
                    self._candidates[candidate_id] = record
                    while len(self._candidates) > MAX_CANDIDATES:
                        self._candidates.pop(next(iter(self._candidates)))
                    self._touch()
                candidates.append(self._public_candidate(record))
        if not candidates:
            raise AnnotationError("SAM 2.1 did not return a mask for those prompts.", 422)
        candidates.sort(key=lambda item: item["score"] or 0, reverse=True)
        return {
            "model_version": self.model_version,
            "checkpoint": CHECKPOINT_NAME,
            "image_width": width,
            "image_height": height,
            "candidates": candidates,
        }

    @contextlib.contextmanager
    def borrow(self):
        """The loaded model for one short piece of work. Requests from the studio wait until it is given back."""
        status = self.load()
        if status["state"] != "ready":
            raise AnnotationError(status["error"] or "SAM 2.1 is not ready.", 503)
        with self._infer_lock:
            with self._lock:
                predictor = self._predictor
                if predictor is None or self._state != "ready":
                    raise AnnotationError("SAM 2.1 is not ready.", 503)
            yield predictor
            with self._lock:
                self._touch()

    def candidate(self, candidate_id, project_id, image_id):
        with self._lock:
            record = self._candidates.get(candidate_id)
        if not record or record["project_id"] != project_id or record["image_id"] != image_id:
            raise AnnotationError("Segmentation preview was not found for this image.", 404)
        return record

    def discard_candidate(self, candidate_id):
        with self._lock:
            self._candidates.pop(candidate_id, None)

    def _as_masks(self, masks):
        array = np.asarray(masks)
        if array.ndim == 2:
            return [array > 0]
        return [array[index] > 0 for index in range(array.shape[0])]

    def _public_candidate(self, record):
        return {
            "candidate_id": record["candidate_id"],
            "score": record["score"],
            "bbox": record["bbox"],
            "polygon": record["polygon"],
            "image_width": record["width"],
            "image_height": record["height"],
            "model_version": record["model_version"],
            "checkpoint": record["checkpoint"],
        }

    def _status_locked(self):
        return {
            "state": self._state,
            "model_version": self.model_version,
            "checkpoint": CHECKPOINT_NAME,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_url": CHECKPOINT_URL,
            "checkpoint_present": self.checkpoint_path.is_file(),
            "device": self._device,
            "idle_seconds": self.idle_limit,
            "error": self._error,
        }

    def _touch(self):
        self._last_used = time.monotonic()
        self._cancel_timer()
        self._timer = threading.Timer(self.idle_limit, self._idle_unload)
        self._timer.daemon = True
        self._timer.start()

    def _cancel_timer(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _expire_if_idle(self):
        if self._state != "ready" or self._last_used is None:
            return
        if time.monotonic() - self._last_used < self.idle_limit:
            return
        if not self._infer_lock.acquire(blocking=False):
            return
        try:
            predictor = self._predictor
            self._predictor = None
            self._state = "unloaded"
            self._device = None
            self._last_used = None
            self._candidates = {}
            self._cancel_timer()
        finally:
            self._infer_lock.release()
        if predictor is not None:
            del predictor

    def _idle_unload(self):
        with self._lock:
            if self._state != "ready" or self._last_used is None:
                return
            if time.monotonic() - self._last_used < self.idle_limit:
                return
        self.unload()

    def _release_gpu(self):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def mask_to_polygon(mask):
    binary = np.asarray(mask).astype(np.uint8)
    if binary.max() == 0:
        return []
    if cv2 is not None:
        contours, _hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        contour = max(contours, key=cv2.contourArea)
        epsilon = max(1.0, 0.002 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True)
        return [[float(point[0][0]), float(point[0][1])] for point in approx]
    points = np.argwhere(binary > 0)
    if len(points) == 0:
        return []
    top, left = points.min(axis=0)
    bottom, right = points.max(axis=0)
    return [[float(left), float(top)], [float(right), float(top)], [float(right), float(bottom)], [float(left), float(bottom)]]


def polygon_bbox(polygon, width, height):
    width = float(width)
    height = float(height)
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    left = min(max(min(xs), 0.0), width - 1.0)
    right = min(max(max(xs), left + 1.0), width)
    top = min(max(min(ys), 0.0), height - 1.0)
    bottom = min(max(max(ys), top + 1.0), height)
    return {
        "bbox_cx": ((left + right) / 2.0) / width,
        "bbox_cy": ((top + bottom) / 2.0) / height,
        "bbox_width": (right - left) / width,
        "bbox_height": (bottom - top) / height,
    }


def validate_prompts(body, width, height):
    body = body or {}
    width = float(width)
    height = float(height)

    def points(value, label):
        if value is None:
            return []
        if not isinstance(value, list):
            raise AnnotationError(f"{label} prompts are not valid.", 400)
        cleaned = []
        for item in value:
            if not isinstance(item, dict):
                raise AnnotationError(f"{label} prompts are not valid.", 400)
            try:
                x = float(item.get("x"))
                y = float(item.get("y"))
            except (TypeError, ValueError) as exc:
                raise AnnotationError(f"{label} prompts are not valid.", 400) from exc
            if x < 0 or y < 0 or x > width or y > height:
                raise AnnotationError(f"{label} prompt is outside the image.", 400)
            cleaned.append({"x": x, "y": y})
        return cleaned

    positive = points(body.get("positive_points"), "Positive")
    negative = points(body.get("negative_points"), "Negative")
    raw_box = body.get("box")
    box = None
    if raw_box is not None:
        if not isinstance(raw_box, dict):
            raise AnnotationError("Bounding-box prompt is not valid.", 400)
        try:
            x1 = float(raw_box.get("x1"))
            y1 = float(raw_box.get("y1"))
            x2 = float(raw_box.get("x2"))
            y2 = float(raw_box.get("y2"))
        except (TypeError, ValueError) as exc:
            raise AnnotationError("Bounding-box prompt is not valid.", 400) from exc
        if x2 <= x1 or y2 <= y1:
            raise AnnotationError("Bounding-box prompt is not valid.", 400)
        if min(x1, y1, x2, y2) < 0 or x1 > width or x2 > width or y1 > height or y2 > height:
            raise AnnotationError("Bounding-box prompt is outside the image.", 400)
        box = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    if not positive and not negative and box is None:
        raise AnnotationError("Add a positive point, a negative point, or a box prompt.", 400)
    return {"positive_points": positive, "negative_points": negative, "box": box}


engine = Sam2Engine()
