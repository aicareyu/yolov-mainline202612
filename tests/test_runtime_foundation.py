"""Foundation contract for the family-neutral runtime. No checkpoint is opened."""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime import (
    FAILURE_STATUSES,
    STATUSES,
    DetectionContractError,
    InferenceResult,
    ModelRuntime,
    NormalizedDetection,
    ResultContractError,
)
from runtime.base import ALLOWED_FAMILIES


class _Frame:
    def __init__(self, shape=(8, 8, 3)):
        self.shape = shape


def _options(**overrides):
    values = {
        "confidence": 0.012,
        "iou": 0.45,
        "imgsz": 1280,
        "single_scale": False,
        "max_det": 80,
        "device": "cpu",
    }
    values.update(overrides)
    return values


class _FakeRuntime(ModelRuntime):
    """Test double. It does not load a weight or call a model."""

    def __init__(self, raw=None, load_error=None, predict_error=None, **kwargs):
        values = {
            "family_id": "yolo_style",
            "model_ref": "ws/lhs_best.pt",
            "model_version": "station",
            "task": "detection",
            "capabilities": ("classification", "bounding_boxes"),
            "class_names": {0: "missing", 1: "present"},
            "input_layout": {"layout": "NHWC", "color": "bgr"},
        }
        values.update(kwargs)
        super().__init__(**values)
        self.raw = [] if raw is None else raw
        self.load_error = load_error
        self.predict_error = predict_error
        self.released = False

    def _load_engine(self):
        if self.load_error:
            raise RuntimeError(self.load_error)
        return {"engine": "fake"}

    def _predict(self, frame, options):
        del frame, options
        if self.predict_error:
            raise RuntimeError(self.predict_error)
        return self.raw

    def _release_cache_entry(self):
        self.released = True


def _box():
    return NormalizedDetection(1, "present", 0.2, (0.5, 0.4, 0.1, 0.2))


class RuntimeFoundationTests(unittest.TestCase):
    def test_valid_detection_keeps_normalized_box(self):
        detection = NormalizedDetection(0, "", 0.012, [-0.2, 1.4, 0.1, 0.05])
        self.assertEqual(detection.class_id, 0)
        self.assertEqual(detection.class_name, "")
        self.assertEqual(detection.center_x, -0.2)
        self.assertEqual(detection.center_y, 1.4)
        self.assertEqual(detection.width, 0.1)
        self.assertEqual(detection.height, 0.05)
        self.assertEqual(detection.as_dict()["bbox"], [-0.2, 1.4, 0.1, 0.05])
        self.assertNotIn("class", detection.as_dict())

    def test_invalid_detection_values_are_rejected(self):
        cases = (
            (-1, "present", 0.2, (0.1, 0.1, 0.1, 0.1)),
            (True, "present", 0.2, (0.1, 0.1, 0.1, 0.1)),
            (1.5, "present", 0.2, (0.1, 0.1, 0.1, 0.1)),
            (1, None, 0.2, (0.1, 0.1, 0.1, 0.1)),
            (1, "present", float("nan"), (0.1, 0.1, 0.1, 0.1)),
            (1, "present", float("inf"), (0.1, 0.1, 0.1, 0.1)),
            (1, "present", True, (0.1, 0.1, 0.1, 0.1)),
            (1, "present", 0.2, (0.1, 0.1, 0.1)),
            (1, "present", 0.2, (0.1, 0.1, float("nan"), 0.1)),
        )
        for args in cases:
            with self.assertRaises(DetectionContractError):
                NormalizedDetection(*args)

    def test_success_with_detections_and_empty_success(self):
        found = InferenceResult.success([_box()], "yolo_style", "ws/lhs_best.pt")
        empty = InferenceResult.success([], "yolo_style", "ws/lhs_best.pt")
        self.assertEqual(found.status, "ok")
        self.assertEqual(len(found.detections), 1)
        self.assertFalse(found.empty_success)
        self.assertIsNone(found.error)
        self.assertEqual(empty.status, "ok")
        self.assertEqual(empty.detections, [])
        self.assertTrue(empty.empty_success)
        self.assertIn("detections", empty.as_dict())

    def test_each_failure_status_has_no_detection_list(self):
        self.assertEqual(STATUSES, ("ok", "invalid_input", "load_failed", "unsupported_family", "inference_failed"))
        for status in FAILURE_STATUSES:
            result = InferenceResult.failure(status, f"{status} happened", "yolo_style", "ws/lhs_best.pt")
            self.assertEqual(result.status, status)
            self.assertFalse(result.empty_success)
            self.assertNotIn("detections", result.as_dict())
            with self.assertRaises(ResultContractError):
                result.detections

    def test_failure_cannot_be_built_as_an_empty_success(self):
        with self.assertRaises(ResultContractError):
            InferenceResult("load_failed", [], "Model loading failed.", "yolo_style", "ws/lhs_best.pt")
        with self.assertRaises(ResultContractError):
            InferenceResult("ok", None, None, "yolo_style", "ws/lhs_best.pt")
        with self.assertRaises(ResultContractError):
            InferenceResult("ok", [], "hidden failure", "yolo_style", "ws/lhs_best.pt")
        with self.assertRaises(ResultContractError):
            InferenceResult("missing_status", None, "no", "yolo_style", "ws/lhs_best.pt")

    def test_metadata_lifecycle_and_interface(self):
        runtime = _FakeRuntime()
        for name in ("metadata", "load", "validate_input", "preprocess", "infer", "postprocess", "status", "unload", "close"):
            self.assertTrue(callable(getattr(runtime, name)))
        self.assertEqual(runtime.family_id, "yolo_style")
        self.assertEqual(runtime.status(), {"state": "unloaded", "error_code": None})
        meta = runtime.metadata()
        self.assertEqual(meta["model_ref"], "ws/lhs_best.pt")
        self.assertEqual(meta["model_version"], "station")
        self.assertEqual(meta["task"], "detection")
        self.assertEqual(meta["capabilities"], ["classification", "bounding_boxes"])
        self.assertEqual(meta["class_names"][0], "missing")
        self.assertEqual(meta["input_layout"]["color"], "bgr")
        self.assertIsNone(runtime.load())
        self.assertEqual(runtime.status()["state"], "loaded")
        frame = _Frame()
        self.assertIs(runtime.preprocess(frame, _options()), frame)
        runtime.unload()
        self.assertEqual(runtime.status()["state"], "unloaded")
        missed = runtime.infer(frame, _options())
        self.assertEqual(missed.status, "load_failed")
        self.assertFalse(missed.empty_success)
        runtime.load()
        runtime.close()
        self.assertTrue(runtime.released)
        self.assertEqual(runtime.status()["state"], "unloaded")
        closed = runtime.load()
        self.assertEqual(closed.status, "load_failed")
        self.assertIn("closed", closed.error)

    def test_fake_runtime_inference_statuses(self):
        found = _FakeRuntime(raw=[{"class_id": 0, "class_name": "missing", "confidence": 0.2, "bbox": (0.3, 0.4, 0.05, 0.06)}])
        self.assertIsNone(found.load())
        result = found.infer(_Frame(), _options())
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.detections[0].class_name, "missing")
        self.assertEqual(result.detections[0].bbox, (0.3, 0.4, 0.05, 0.06))

        empty = _FakeRuntime(raw=None)
        empty.load()
        quiet = empty.infer(_Frame(), _options())
        self.assertTrue(quiet.empty_success)
        self.assertEqual(quiet.detections, [])

        for shape in (None, (8, 8), (0, 8, 3), (8, 8, 1)):
            frame = None if shape is None else _Frame(shape)
            rejected = empty.infer(frame, _options())
            self.assertEqual(rejected.status, "invalid_input")
            self.assertFalse(rejected.empty_success)
        self.assertEqual(empty.infer(_Frame(), None).status, "invalid_input")
        self.assertEqual(empty.infer(_Frame(), _options(confidence=math.nan)).status, "invalid_input")
        self.assertEqual(empty.status()["state"], "loaded")

        broken = _FakeRuntime(predict_error="predict exploded")
        broken.load()
        failed = broken.infer(_Frame(), _options())
        self.assertEqual(failed.status, "inference_failed")
        self.assertIn("predict exploded", failed.error)
        self.assertFalse(failed.empty_success)
        with self.assertRaises(ResultContractError):
            failed.detections
        self.assertEqual(broken.status(), {"state": "failed", "error_code": "inference_failed"})

        bad_box = _FakeRuntime(raw=[{"class_id": -1, "class_name": "missing", "confidence": 0.2, "bbox": (0, 0, 1, 1)}])
        bad_box.load()
        rejected_box = bad_box.infer(_Frame(), _options())
        self.assertEqual(rejected_box.status, "inference_failed")
        self.assertNotIn("detections", rejected_box.as_dict())

        unloaded = _FakeRuntime(load_error="unreadable")
        loaded = unloaded.load()
        self.assertEqual(loaded.status, "load_failed")
        self.assertIn("unreadable", loaded.error)
        self.assertFalse(loaded.empty_success)

        unknown = _FakeRuntime(family_id="other")
        unsupported = unknown.load()
        self.assertEqual(unsupported.status, "unsupported_family")
        self.assertFalse(unsupported.empty_success)
        self.assertEqual(unknown.status()["error_code"], "unsupported_family")
        self.assertEqual(ALLOWED_FAMILIES, ("yolo_style", "dfine"))

    def test_package_does_not_touch_station_loaders(self):
        app_source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("from runtime.factory import RuntimeFactory", app_source)
        self.assertNotIn("from runtime.yolo_compat", app_source)
        self.assertNotIn("import runtime.yolo_compat", app_source)
        for name in ("types.py", "base.py", "__init__.py"):
            source = (ROOT / "runtime" / name).read_text(encoding="utf-8")
            for banned in ("ultralytics", "onnxruntime", "torch", "import app", "map_detections_to_checkpoints"):
                self.assertNotIn(banned, source)


if __name__ == "__main__":
    unittest.main()
