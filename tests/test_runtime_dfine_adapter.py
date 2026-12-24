"""D-FINE adapter. Synthetic boxes and mocked sessions only. No checkpoint is opened."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.dfine_onnx import (
    DFineOnnxRuntime,
    capability_rejection,
    prepare_input,
)
from runtime.factory import RuntimeFactory
from runtime.types import ResultContractError
from training.models.families import get_family


def _runtime(model_ref="model.onnx", **kwargs):
    values = {
        "task": "detection",
        "capabilities": ("classification", "bounding_boxes"),
        "class_names": {0: "bolt"},
    }
    values.update(kwargs)
    return DFineOnnxRuntime("dfine", model_ref, **values)


def _box(**overrides):
    item = {
        "class_id": 0,
        "class_name": "bolt",
        "confidence": 0.5,
        "bbox": [0.5, 0.25, 0.2, 0.1],
    }
    item.update(overrides)
    return item


def _options():
    return {
        "confidence": 0.01,
        "iou": 0.45,
        "imgsz": 640,
        "single_scale": True,
        "max_det": 80,
        "device": "cpu",
    }


class _Frame:
    def __init__(self, shape=(8, 8, 3)):
        self.shape = shape


class DFineAdapterTests(unittest.TestCase):
    def test_detection_accepts_only_classification_and_boxes(self):
        self.assertIsNone(capability_rejection("detection", ["classification", "bounding_boxes"]))
        self.assertIsNone(capability_rejection("detection", ("bounding_boxes", "classification")))
        self.assertIn("segmentation", capability_rejection("segmentation", ("classification", "bounding_boxes")))
        self.assertIn("not valid", capability_rejection("classification", ("classification", "bounding_boxes")))

    def test_refused_capabilities(self):
        base = ["classification", "bounding_boxes"]
        for extra in ("segmentation_masks", "rotated_boxes", "angles", "keypoints"):
            message = capability_rejection("detection", base + [extra])
            self.assertIn(extra, message)
            loaded = _runtime(capabilities=tuple(base + [extra])).load()
            self.assertEqual(loaded.status, "load_failed")
            self.assertIn(extra, loaded.error)
            self.assertNotIn("detections", loaded.as_dict())

    def test_valid_boxes_use_the_normalized_contract(self):
        result = _runtime().interpret([_box(), _box(class_id=2, class_name="cover", confidence=0.25, bbox=[0.1, 0.2, 0.3, 0.4])])
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(result.detections), 2)
        first = result.detections[0].as_dict()
        self.assertEqual(set(first), {"class_id", "class_name", "confidence", "bbox"})
        self.assertEqual(first["class_id"], 0)
        self.assertEqual(first["class_name"], "bolt")
        self.assertEqual(first["confidence"], 0.5)
        self.assertEqual(first["bbox"], [0.5, 0.25, 0.2, 0.1])
        self.assertNotIn("class", first)
        self.assertNotIn("Present", first.values())
        self.assertNotIn("Missing", first.values())

    def test_invalid_boxes_fail_the_whole_call(self):
        runtime = _runtime()
        cases = (
            _box(class_id=1.5),
            _box(class_id=-1),
            _box(confidence=float("nan")),
            _box(confidence=float("inf")),
            _box(bbox=[0.1, 0.2, 0.3]),
            _box(bbox=[0.1, 0.2, float("nan"), 0.4]),
        )
        for item in cases:
            failed = runtime.interpret([item])
            self.assertEqual(failed.status, "inference_failed")
            self.assertNotIn("detections", failed.as_dict())
            self.assertFalse(failed.empty_success)
            with self.assertRaises(ResultContractError):
                failed.detections
        mixed = runtime.interpret([_box(), _box(confidence=float("nan"))])
        self.assertEqual(mixed.status, "inference_failed")
        self.assertNotIn("detections", mixed.as_dict())
        with self.assertRaises(ResultContractError):
            mixed.detections

    def test_no_boxes_are_an_empty_success_only_for_interpretation(self):
        runtime = _runtime()
        for raw in ([], None):
            empty = runtime.interpret(raw)
            self.assertEqual(empty.status, "ok")
            self.assertEqual(empty.detections, [])
            self.assertTrue(empty.empty_success)

    def test_execution_stays_disabled_and_cannot_return_ok(self):
        session = Mock()
        session.run.side_effect = AssertionError("session opened")
        created = []
        runtime = _runtime(session_factory=lambda path: created.append(path) or session)
        self.assertFalse(runtime.execution_available)
        self.assertFalse(runtime.inference_available)
        self.assertFalse(runtime.metadata()["execution_available"])
        self.assertFalse(runtime.metadata()["inference_available"])
        family = get_family("dfine").describe()
        self.assertFalse(family["execution_available"])
        self.assertFalse(family["inference_available"])
        self.assertEqual(family["licence_status"], "not_reviewed")
        with patch("builtins.open", side_effect=AssertionError("file opened")):
            loaded = runtime.load()
            inferred = runtime.infer(_Frame(), _options())
        self.assertEqual(loaded.status, "load_failed")
        self.assertNotEqual(loaded.status, "ok")
        self.assertFalse(loaded.empty_success)
        self.assertNotIn("detections", loaded.as_dict())
        self.assertEqual(inferred.status, "load_failed")
        self.assertNotEqual(inferred.status, "ok")
        self.assertFalse(inferred.empty_success)
        self.assertNotIn("detections", inferred.as_dict())
        self.assertEqual(created, [])
        session.run.assert_not_called()
        self.assertIsNone(runtime._engine)

    def test_pytorch_checkpoints_are_not_loaded(self):
        session = Mock()
        opened = []
        runtime = _runtime("ws/lhs_best.pt", session_factory=lambda path: opened.append(path) or session)
        with patch("builtins.open", side_effect=AssertionError("checkpoint opened")):
            loaded = runtime.load()
            inferred = runtime.infer(_Frame(), _options())
        self.assertEqual(loaded.status, "load_failed")
        self.assertIn("checkpoint", loaded.error)
        self.assertNotIn("detections", loaded.as_dict())
        self.assertNotEqual(inferred.status, "ok")
        self.assertFalse(inferred.empty_success)
        self.assertEqual(opened, [])
        session.run.assert_not_called()

    def test_factory_still_refuses_dfine_without_a_detection_list(self):
        factory = RuntimeFactory()
        with patch("runtime.yolo_compat._station_loader") as loader:
            runtime, failure = factory.resolve("dfine", "ws/lhs_best.pt", purpose="analyze")
        loader.assert_not_called()
        self.assertIsNone(runtime)
        self.assertEqual(failure.status, "unsupported_family")
        self.assertNotIn("detections", failure.as_dict())
        self.assertFalse(failure.empty_success)
        with self.assertRaises(ResultContractError):
            failure.detections

    def test_import_does_not_open_onnxruntime_or_station_code(self):
        source = (ROOT / "runtime" / "dfine_onnx.py").read_text(encoding="utf-8")
        for banned in (
            "import app",
            "ultralytics",
            "map_detections_to_checkpoints",
            "detection_results",
            "YOLO(",
            "urlopen",
            "pip install",
        ):
            self.assertNotIn(banned, source)
        self.assertIn("import onnxruntime as runtime_engine", source)
        before = "onnxruntime" in sys.modules
        import runtime.dfine_onnx as adapter
        self.assertEqual(before, "onnxruntime" in sys.modules)
        with patch("builtins.__import__", side_effect=AssertionError("onnxruntime imported")):
            with self.assertRaises(RuntimeError) as caught:
                adapter._load_onnxruntime()
        self.assertIn("not available", str(caught.exception))

    def test_preprocessing_follows_declared_fields_and_refuses_undeclared_padding(self):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :, 0] = 10
        frame[:, :, 1] = 20
        frame[:, :, 2] = 30
        spec = {"width": 32, "height": 32, "channels": 3, "layout": "NCHW", "color": "rgb"}
        tensor = prepare_input(frame, spec, {"resize": "stretch", "normalize": "0-1"}, frame_color="bgr")
        self.assertEqual(tensor.shape, (1, 3, 32, 32))
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 30 / 255, places=5)
        self.assertAlmostEqual(float(tensor[0, 2, 0, 0]), 10 / 255, places=5)
        kept = prepare_input(
            frame,
            {"width": 32, "height": 32, "channels": 3, "layout": "NCHW", "color": "bgr"},
            {"resize": "stretch", "normalize": "0-1"},
            frame_color="bgr",
        )
        self.assertAlmostEqual(float(kept[0, 0, 0, 0]), 10 / 255, places=5)
        with self.assertRaises(Exception) as letterbox:
            prepare_input(frame, spec, {"resize": "letterbox", "normalize": "0-1"}, frame_color="bgr")
        self.assertIn("padding", str(letterbox.exception))


if __name__ == "__main__":
    unittest.main()
