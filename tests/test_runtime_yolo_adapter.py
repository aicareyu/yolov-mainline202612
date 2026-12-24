"""YOLO compatibility adapter. Constructors and predict are mocked. No checkpoint is opened."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.types import ResultContractError
from runtime.yolo_compat import YoloCompatibilityRuntime, _detections_from_result


class _Frame:
    def __init__(self, shape=(8, 8, 3)):
        self.shape = shape
        self.ndim = 3


class _Values:
    def __init__(self, values):
        import numpy as np

        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Boxes:
    def __init__(self, rows, classes, confidences):
        self.xywhn = _Values(rows)
        self.cls = _Values(classes)
        self.conf = _Values(confidences)

    def __len__(self):
        return len(self.cls.values)


class _Result:
    def __init__(self, names, boxes):
        self.names = names
        self.boxes = boxes


class _Engine:
    def __init__(self, names, results, skip_bolt_filters=None):
        self.names = names
        self.results = results
        self.calls = []
        if skip_bolt_filters is not None:
            self.skip_bolt_filters = skip_bolt_filters

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.results, Exception):
            raise self.results
        return self.results


def _options(**overrides):
    values = {
        "confidence": 0.012,
        "iou": 0.45,
        "imgsz": 1280,
        "single_scale": True,
        "max_det": 80,
        "device": "cpu",
    }
    values.update(overrides)
    return values


def _runtime(model_ref="ws/lhs_best.pt", family_id="yolo_style"):
    return YoloCompatibilityRuntime(
        family_id,
        model_ref,
        model_version="station",
        capabilities=("classification", "bounding_boxes"),
        input_layout={"color": "bgr", "layout": "NHWC"},
    )


def _detected_result():
    boxes = _Boxes([[0.5, 0.25, 0.1, 0.2], [0.2, 0.3, 0.05, 0.04]], [0, 2], [0.2, 0.9])
    return [_Result({0: "missing", 2: "bolt_cover"}, boxes)]


class YoloCompatibilityAdapterTests(unittest.TestCase):
    def test_family_is_explicit_and_loader_branches_stay_in_station(self):
        source = (ROOT / "runtime" / "yolo_compat.py").read_text(encoding="utf-8")
        station = (ROOT / "app.py").read_text(encoding="utf-8")
        loader = station.split("def load_detection_model", 1)[1].split("\ndef predict_yolo_multiscale", 1)[0]
        self.assertIn("load_detection_model", source)
        self.assertIn("YoloV5Adapter", loader)
        self.assertIn("from ultralytics import YOLO", loader)
        self.assertIn('if "verbose" not in str(e)', loader)
        self.assertNotIn("normalize_detection_class", source)
        self.assertNotIn("predict_yolo_multiscale", source)
        self.assertNotIn("map_detections_to_checkpoints", source)
        for relative in (
            "app.py",
            "production_detector.py",
            "camera_simulator/inspection.py",
            "barcode_software_trigger.py",
        ):
            text = (ROOT / relative).read_text(encoding="utf-8")
            self.assertNotIn("YoloCompatibilityRuntime", text)
            self.assertNotIn("yolo_compat", text)

    def test_yolov5_and_ultralytics_engines_keep_their_filter_flag(self):
        yolov5 = _Engine({0: "missing"}, _detected_result(), skip_bolt_filters=True)
        ultralytics_engine = _Engine({0: "missing"}, _detected_result())
        with patch("runtime.yolo_compat._station_loader", return_value=yolov5) as loader:
            runtime = _runtime("labeled-yolov5.pt")
            self.assertIsNone(runtime.load())
            loader.assert_called_once_with("labeled-yolov5.pt")
        self.assertTrue(runtime.skip_bolt_filters)
        self.assertEqual(runtime.metadata()["class_names"][0], "missing")
        self.assertEqual(runtime.metadata()["family_id"], "yolo_style")

        with patch("runtime.yolo_compat._station_loader", return_value=ultralytics_engine) as loader:
            other = _runtime("labeled-ultralytics.pt")
            self.assertIsNone(other.load())
            loader.assert_called_once_with("labeled-ultralytics.pt")
        self.assertFalse(other.skip_bolt_filters)
        self.assertFalse(hasattr(ultralytics_engine, "skip_bolt_filters"))

    def test_station_loader_selects_both_existing_branches(self):
        if "app" not in sys.modules:
            os.environ.setdefault("AIE_PROJECTS_ROOT", tempfile.mkdtemp(prefix="yolo-adapter-projects-"))
            os.environ.setdefault("AIE_CAMERA_SIM_ROOT", tempfile.mkdtemp(prefix="yolo-adapter-sim-"))
        import app

        path = "/tmp/phase593-not-a-real-weight.pt"
        cached = os.path.abspath(path)
        yolov5 = _Engine({0: "missing"}, [_Result({0: "missing"}, None)], skip_bolt_filters=True)
        ultralytics_engine = _Engine({1: "present"}, [_Result({1: "present"}, None)])
        try:
            with patch.object(app, "_checkpoint_is_yolov5", return_value=True), \
                    patch.object(app, "YoloV5Adapter", return_value=yolov5) as adapter, \
                    patch("ultralytics.YOLO") as yolo:
                runtime = _runtime(path)
                self.assertIsNone(runtime.load())
                adapter.assert_called_once_with(cached)
                yolo.assert_not_called()
            self.assertTrue(runtime.skip_bolt_filters)
            app._ANALYZE_MODEL_CACHE.pop(cached, None)

            with patch.object(app, "_checkpoint_is_yolov5", return_value=False), \
                    patch.object(app, "YoloV5Adapter") as adapter, \
                    patch("ultralytics.YOLO", return_value=ultralytics_engine) as yolo:
                second = _runtime(path)
                self.assertIsNone(second.load())
                yolo.assert_called_once_with(cached)
                adapter.assert_not_called()
            self.assertFalse(second.skip_bolt_filters)
            app._ANALYZE_MODEL_CACHE.pop(cached, None)

            with patch.object(app, "_checkpoint_is_yolov5", return_value=False), \
                    patch("ultralytics.YOLO", side_effect=TypeError("fuse() missing verbose")), \
                    patch.object(app, "YoloV5Adapter", return_value=yolov5) as adapter:
                third = _runtime(path)
                self.assertIsNone(third.load())
                adapter.assert_called_once_with(cached)
            self.assertTrue(third.skip_bolt_filters)
        finally:
            app._ANALYZE_MODEL_CACHE.pop(cached, None)

    def test_unsupported_family_does_not_guess_from_the_filename(self):
        with patch("runtime.yolo_compat._station_loader") as loader:
            refused = _runtime("ws/dfine_detector.pt", family_id="dfine")
            result = refused.load()
            plain = _runtime("ws/lhs_best.pt", family_id="other")
            other = plain.load()
        loader.assert_not_called()
        self.assertEqual(result.status, "unsupported_family")
        self.assertEqual(other.status, "unsupported_family")
        self.assertFalse(result.empty_success)
        self.assertNotIn("detections", result.as_dict())
        with self.assertRaises(ResultContractError):
            result.detections

    def test_inference_forwards_arguments_and_maps_boxes(self):
        engine = _Engine({0: "missing", 2: "bolt_cover"}, _detected_result(), skip_bolt_filters=True)
        frame = _Frame((40, 60, 3))
        with patch("runtime.yolo_compat._station_loader", return_value=engine):
            runtime = _runtime()
            runtime.load()
            found = runtime.infer(frame, _options(confidence=0.018, iou=0.5, imgsz=1536, max_det=80, device="cpu"))
        self.assertEqual(found.status, "ok")
        self.assertEqual(len(found.detections), 2)
        self.assertIs(engine.calls[0]["source"], frame)
        self.assertEqual(engine.calls[0]["conf"], 0.018)
        self.assertEqual(engine.calls[0]["iou"], 0.5)
        self.assertEqual(engine.calls[0]["imgsz"], 1536)
        self.assertEqual(engine.calls[0]["max_det"], 80)
        self.assertEqual(engine.calls[0]["device"], "cpu")
        self.assertFalse(engine.calls[0]["verbose"])
        first = found.detections[0]
        self.assertEqual(first.class_id, 0)
        self.assertEqual(first.class_name, "missing")
        self.assertEqual(first.confidence, 0.2)
        self.assertEqual([first.center_x, first.center_y, first.width, first.height], [0.5, 0.25, 0.1, 0.2])
        self.assertNotIn("class", first.as_dict())
        self.assertEqual(found.detections[1].class_name, "bolt_cover")

    def test_empty_boxes_are_success_and_failures_stay_failures(self):
        empty_engine = _Engine({0: "missing"}, [_Result({0: "missing"}, None)])
        frame = _Frame()
        with patch("runtime.yolo_compat._station_loader", return_value=empty_engine):
            runtime = _runtime()
            runtime.load()
            quiet = runtime.infer(frame, _options())
        self.assertTrue(quiet.empty_success)
        self.assertEqual(quiet.detections, [])

        with patch("runtime.yolo_compat._station_loader", return_value=empty_engine):
            runtime.load()
            rejected = runtime.infer(None, _options())
            bad_shape = runtime.infer(_Frame((8, 8)), _options())
        self.assertEqual(rejected.status, "invalid_input")
        self.assertEqual(bad_shape.status, "invalid_input")
        self.assertFalse(rejected.empty_success)
        self.assertEqual(runtime.status()["state"], "loaded")

        secret = "/home/careyu/secret/ws/lhs_best.pt"
        with patch("runtime.yolo_compat._station_loader", side_effect=FileNotFoundError(secret)):
            broken = _runtime(secret)
            failed = broken.load()
        self.assertEqual(failed.status, "load_failed")
        self.assertNotIn("/home", failed.error)
        self.assertNotIn("lhs_best.pt", failed.error)
        self.assertNotIn("detections", failed.as_dict())
        with self.assertRaises(ResultContractError):
            failed.detections

        exploding = _Engine({0: "missing"}, RuntimeError(f"predict failed for {secret}"))
        with patch("runtime.yolo_compat._station_loader", return_value=exploding):
            runtime = _runtime(secret)
            runtime.load()
            inferred = runtime.infer(frame, _options())
        self.assertEqual(inferred.status, "inference_failed")
        self.assertNotIn(secret, inferred.error)
        self.assertNotIn("/home", inferred.error)
        self.assertFalse(inferred.empty_success)
        self.assertEqual(runtime.status()["error_code"], "inference_failed")

    def test_extraction_matches_station_fields_without_class_mapping(self):
        if "app" not in sys.modules:
            os.environ.setdefault("AIE_PROJECTS_ROOT", tempfile.mkdtemp(prefix="yolo-adapter-projects-"))
            os.environ.setdefault("AIE_CAMERA_SIM_ROOT", tempfile.mkdtemp(prefix="yolo-adapter-sim-"))
        from app import extract_yolo_detections

        result = _detected_result()[0]
        station, _names = extract_yolo_detections(result)
        adapted = _detections_from_result([result])
        self.assertEqual(len(adapted), len(station))
        for ours, existing in zip(adapted, station):
            self.assertEqual(ours["class_id"], existing["class_id"])
            self.assertEqual(ours["class_name"], existing["class_name"])
            self.assertEqual(ours["confidence"], existing["confidence"])
            self.assertEqual(ours["bbox"], existing["bbox"])
            self.assertNotIn("class", ours)
            self.assertIn(existing["class"], ("Present", "Missing"))
        self.assertEqual(_detections_from_result([_Result({0: "missing"}, None)]), [])

    def test_unload_and_close_drop_the_runtime_engine_only(self):
        engine = _Engine({0: "missing"}, [_Result({0: "missing"}, None)], skip_bolt_filters=True)
        with patch("runtime.yolo_compat._station_loader", return_value=engine) as loader:
            runtime = _runtime()
            runtime.load()
            runtime.unload()
            self.assertEqual(runtime.status(), {"state": "unloaded", "error_code": None})
            self.assertFalse(runtime.skip_bolt_filters)
            missed = runtime.infer(_Frame(), _options())
            self.assertEqual(missed.status, "load_failed")
            runtime.load()
            runtime.close()
            closed = runtime.load()
        self.assertEqual(loader.call_count, 2)
        self.assertEqual(closed.status, "load_failed")
        self.assertIn("closed", closed.error)
        self.assertNotIn("_ANALYZE_MODEL_CACHE", (ROOT / "runtime" / "yolo_compat.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
