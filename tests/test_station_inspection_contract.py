"""Characterize the current station inspection contract. These tests do not score a model."""

import inspect
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ.setdefault("AIE_PROJECTS_ROOT", tempfile.mkdtemp(prefix="contract-projects-"))
    os.environ.setdefault("AIE_CAMERA_SIM_ROOT", tempfile.mkdtemp(prefix="contract-sim-"))

import app
from app_config import resolve_model_path, sqlite_path
from checkpoint_calibration import COMMON_COUNTS, get_view_detection_config


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


class _Value:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values

    def __len__(self):
        return len(self.values)


class _Boxes:
    def __init__(self, xywhn, classes, confidence):
        self.xywhn = _Value(xywhn)
        self.cls = _Value(classes)
        self.conf = _Value(confidence)

    def __len__(self):
        return len(self.cls)


class _Result:
    def __init__(self, names, boxes):
        self.names = names
        self.boxes = boxes


def _frame(height, width):
    return np.zeros((height, width, 3), dtype=np.uint8)


def _stored():
    return {
        "db_record_id": None,
        "storage": "station",
        "project_id": None,
        "project_name": None,
        "inspection_id": None,
        "duplicate": False,
    }


def _inspection_result(frame):
    return (frame, [], [], {"Present": 0, "Missing": 0, "Not Detected": 1, "Part NA": 0, "RFQ Matched": 0}, "OK", [], [])


class StationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()
        cls.weights_before = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during contract tests")
        weights_after = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))
        if weights_after != cls.weights_before:
            raise AssertionError("model weights changed during contract tests")

    def tearDown(self):
        app._ANALYZE_MODEL_CACHE.clear()
        app._VIEW_RUNTIME_FACTORY.close_all()
        app._ANALYZE_RUNTIME_FACTORY.close_all()

    def test_model_selection_rules(self):
        self.assertTrue(app.ANALYZE_WEIGHTS.endswith("best0-3.pt"))
        self.assertTrue(app.DEFAULT_VIEW_WEIGHTS["LHS"].endswith("lhs_best.pt"))
        self.assertTrue(app.DEFAULT_VIEW_WEIGHTS["RHS"].endswith("rhs_best.pt"))
        self.assertTrue(app.DEFAULT_VIEW_WEIGHTS["TOP"].endswith("top_best.pt"))
        self.assertTrue(app.FALLBACK_WEIGHTS.endswith("bestyolo11-640.pt"))
        self.assertEqual(app.select_station_model("LHS", None, "analyze"), app.ANALYZE_WEIGHTS)
        self.assertEqual(app.select_station_model("LHS", "auto", "view"), app.DEFAULT_VIEW_WEIGHTS["LHS"])
        self.assertEqual(app.select_station_model("RHS", "", "view"), app.DEFAULT_VIEW_WEIGHTS["RHS"])
        self.assertEqual(app.select_station_model("TOP", None, "view"), app.DEFAULT_VIEW_WEIGHTS["TOP"])
        self.assertEqual(app.select_station_model("FRONT", None, "view"), app.FALLBACK_WEIGHTS)
        self.assertEqual(
            app.select_station_model("LHS", None, "view"),
            app.DEFAULT_VIEW_WEIGHTS["LHS"],
        )
        with tempfile.TemporaryDirectory() as folder:
            chosen = Path(folder) / "explicit.pt"
            chosen.write_bytes(b"fixture")
            self.assertEqual(resolve_model_path(str(chosen), app.FALLBACK_WEIGHTS), str(chosen))
            missing = str(Path(folder) / "absent-contract-weight.pt")
            self.assertEqual(resolve_model_path(missing, app.FALLBACK_WEIGHTS), missing)
            named = Path(folder) / "named-contract.pt"
            named.write_bytes(b"fixture")
            with patch("app_config.model_dir", folder):
                self.assertEqual(resolve_model_path("named-contract.pt", app.FALLBACK_WEIGHTS), str(named))
        listed = ["ws/lhs_best.pt", "ws/top_best.pt", "ws/rhs_best.pt", "ws/best0-3.pt", "ws/bestyolo11-640.pt"]
        self.assertEqual([item[0] for item in app.STATION_MODEL_FILES], listed)
        client = app.app.test_client()
        with patch.object(app, "STATION_MODEL_FILES", (("ws/shown.pt", "/tmp/shown.pt"), ("ws/hidden.pt", "/tmp/hidden.pt"))), \
                patch("app.os.path.isfile", side_effect=lambda path: path == "/tmp/shown.pt"):
            response = client.get("/get_available_models")
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["models"], [{
            "name": "ws/shown.pt",
            "path": "ws/shown.pt",
            "model_ref": "ws/shown.pt",
            "model_version": "station",
        }])

    def test_loader_branches_cache_and_detect_split(self):
        app._ANALYZE_MODEL_CACHE.clear()
        sentinel = object()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "branch.pt")
            with patch.object(app, "_ensure_fuse_verbose_compat"), \
                    patch.object(app, "_checkpoint_is_yolov5", return_value=True), \
                    patch.object(app, "YoloV5Adapter", return_value=sentinel) as adapter, \
                    patch("ultralytics.YOLO") as yolo:
                loaded = app.load_detection_model(path)
            self.assertIs(loaded, sentinel)
            adapter.assert_called_once()
            yolo.assert_not_called()

            app._ANALYZE_MODEL_CACHE.clear()
            ultralytics_model = object()
            with patch.object(app, "_ensure_fuse_verbose_compat"), \
                    patch.object(app, "_checkpoint_is_yolov5", return_value=False), \
                    patch("ultralytics.YOLO", return_value=ultralytics_model) as yolo:
                first = app.load_detection_model(path)
                second = app.load_detection_model(path)
            self.assertIs(first, ultralytics_model)
            self.assertIs(second, first)
            self.assertEqual(yolo.call_count, 1)

            app._ANALYZE_MODEL_CACHE.clear()
            with patch.object(app, "_ensure_fuse_verbose_compat"), \
                    patch.object(app, "_checkpoint_is_yolov5", return_value=False), \
                    patch("ultralytics.YOLO", side_effect=TypeError("fuse() missing verbose")), \
                    patch.object(app, "YoloV5Adapter", return_value=sentinel) as adapter:
                self.assertIs(app.load_detection_model(path), sentinel)
            adapter.assert_called_once()

            app._ANALYZE_MODEL_CACHE.clear()
            with patch.object(app, "_ensure_fuse_verbose_compat"), \
                    patch.object(app, "_checkpoint_is_yolov5", return_value=False), \
                    patch("ultralytics.YOLO", side_effect=TypeError("unrelated")):
                with self.assertRaises(TypeError):
                    app.load_detection_model(path)

        class _Model:
            pass

        _Model.__module__ = "models.yolo.detect"
        with patch("torch.load", return_value={"model": _Model()}) as loader:
            self.assertTrue(app._checkpoint_is_yolov5("/tmp/contract-not-a-real-weight.pt"))
        loader.assert_called_once()
        _Model.__module__ = "ultralytics.nn.tasks"
        with patch("torch.load", return_value={"model": _Model()}):
            self.assertFalse(app._checkpoint_is_yolov5("/tmp/contract-not-a-real-weight.pt"))
        with patch("torch.load", side_effect=OSError("unread")):
            self.assertFalse(app._checkpoint_is_yolov5("/tmp/contract-not-a-real-weight.pt"))

        def _refuse_real_checkpoint(*_args, **_kwargs):
            raise AssertionError("contract test refused to read a checkpoint")

        with patch("torch.load", side_effect=_refuse_real_checkpoint), \
                patch.object(app, "load_detection_model") as loader:
            app._preload_analyze_model()
        loader.assert_called_once_with(app.ANALYZE_WEIGHTS)
        self.assertIn("verbose", inspect.getsource(app.load_detection_model))
        detect_source = inspect.getsource(app.detect_objects)
        self.assertIn('_view_detection_engine', detect_source)
        self.assertNotIn("from ultralytics import YOLO", detect_source)
        self.assertNotIn("load_detection_model", detect_source)
        helper_source = inspect.getsource(app._view_detection_engine)
        self.assertIn('"yolo_style"', helper_source)
        self.assertIn('purpose="view"', helper_source)
        analyze_source = inspect.getsource(app.analyze_image)
        self.assertIn("_analyze_detection_engine", analyze_source)
        self.assertNotIn("load_detection_model", analyze_source)
        self.assertNotIn("_VIEW_RUNTIME_FACTORY", analyze_source)
        self.assertNotIn("_DetectFilterEngine", analyze_source)
        analyze_helper = inspect.getsource(app._analyze_detection_engine)
        self.assertIn('"yolo_style"', analyze_helper)
        self.assertIn('purpose="analyze"', analyze_helper)
        self.assertIn('task="detection"', analyze_helper)
        self.assertIn('model_version="station"', analyze_helper)
        self.assertIn("_ANALYZE_RUNTIME_FACTORY", analyze_helper)
        self.assertNotIn("_VIEW_RUNTIME_FACTORY", analyze_helper)

    def test_detection_extraction_and_class_names(self):
        names = {0: "missing", 1: "present", 2: "bolt"}
        extracted, returned_names = app.extract_yolo_detections(_Result(names, _Boxes(
            [[0.5, 0.4, 0.02, 0.03], [0.2, 0.3, 0.01, 0.01]],
            [0, 2],
            [0.2, 0.9],
        )))
        self.assertEqual(returned_names, names)
        self.assertEqual(extracted[0]["class_id"], 0)
        self.assertEqual(extracted[0]["class_name"], "missing")
        self.assertEqual(extracted[0]["class"], "Missing")
        self.assertEqual(extracted[0]["confidence"], 0.2)
        self.assertEqual(extracted[0]["bbox"], [0.5, 0.4, 0.02, 0.03])
        self.assertEqual(extracted[1]["class"], "Present")
        self.assertEqual(extracted[1]["bbox"][0], 0.2)
        empty, _names = app.extract_yolo_detections(_Result(names, _Boxes([], [], [])))
        self.assertEqual(empty, [])
        none_boxes, _names = app.extract_yolo_detections(_Result(names, None))
        self.assertEqual(none_boxes, [])
        class _UnreadableBoxes:
            def __len__(self):
                return 1

        with self.assertRaises(AttributeError):
            app.extract_yolo_detections(_Result(names, _UnreadableBoxes()))
        self.assertEqual(app.normalize_detection_class({0: "missing"}, 0), "Missing")
        self.assertEqual(app.normalize_detection_class({0: "absent"}, 0), "Missing")
        self.assertEqual(app.normalize_detection_class({0: "NG"}, 0), "Missing")
        self.assertEqual(app.normalize_detection_class({0: "present"}, 0), "Present")
        self.assertEqual(app.normalize_detection_class({0: "bolt_cover"}, 0), "Present")
        self.assertEqual(app.normalize_detection_class({}, 3), "Present")

    def test_verdict_matching_and_empty_result(self):
        original = app.CHASSIS_CHECKPOINTS
        app.CHASSIS_CHECKPOINTS = {
            "LHS": [
                {"id": 1, "acpd": 1, "name": "Bolt", "status": "Common", "roi": [0.50, 0.50]},
                {"id": 2, "acpd": 2, "name": "Other", "status": "Common", "roi": [0.10, 0.10]},
                {"id": 3, "acpd": 3, "name": "Skipped", "status": "Part NA", "roi": [0.20, 0.20]},
            ]
        }
        try:
            present = app.map_detections_to_checkpoints(
                [{"class": "Present", "confidence": 0.4, "bbox": [0.50, 0.50, 0.02, 0.03]}],
                "LHS", threshold=0.18, loose_threshold=0.28,
            )
            self.assertEqual(present[0]["current_status"], "Present")
            self.assertEqual(present[1]["current_status"], "Not Detected")
            self.assertEqual(present[2]["current_status"], "Part NA")
            missing = app.map_detections_to_checkpoints(
                [{"class": "Missing", "confidence": 0.4, "bbox": [0.50, 0.50, 0.02, 0.03]}],
                "LHS", threshold=0.18, loose_threshold=0.28,
            )
            self.assertEqual(missing[0]["current_status"], "Missing")
            untouched = app.map_detections_to_checkpoints([], "LHS", threshold=0.18, loose_threshold=0.28)
            self.assertEqual(untouched[0]["current_status"], "Not Detected")
            self.assertTrue(all(item["current_status"] != "Missing" for item in untouched))

            frame = _frame(80, 80)
            with patch.object(app, "predict_yolo_multiscale", return_value=[]), \
                    patch("app.cv2.putText") as text:
                _annotated, checkpoints, detections, _counts, verdict, _present, missing_parts = app.inspect_frame_yolo(
                    frame, object(), "LHS", conf=0.012, imgsz=640, single_scale=True)
            self.assertEqual(detections, [])
            self.assertEqual(verdict, "OK")
            self.assertEqual(missing_parts, [])
            self.assertTrue(all(item["current_status"] != "Missing" for item in checkpoints if item["status"] == "Common" or True))
            drawn = [call.args[1] for call in text.call_args_list]
            self.assertTrue(any("No bolt detections at current confidence" in item for item in drawn))

            detection = {"class": "Missing", "class_id": 0, "class_name": "missing", "confidence": 0.4, "bbox": [0.50, 0.50, 0.02, 0.03]}
            with patch.object(app, "predict_yolo_multiscale", return_value=[detection]):
                _annotated, _checkpoints, _detections, _counts, verdict, _present, missing_parts = app.inspect_frame_yolo(
                    frame, object(), "LHS", conf=0.012, imgsz=640, single_scale=True)
            self.assertEqual(verdict, "NG")
            self.assertEqual(missing_parts[0]["id"], 1)
        finally:
            app.CHASSIS_CHECKPOINTS = original

    def test_thresholds_sizes_and_multiscale(self):
        lhs = get_view_detection_config("LHS")
        top = get_view_detection_config("TOP")
        rhs = get_view_detection_config("RHS")
        self.assertEqual(lhs["conf_default"], 0.012)
        self.assertEqual(top["conf_default"], 0.008)
        self.assertEqual(rhs["conf_default"], 0.018)
        self.assertEqual((lhs["match_threshold"], lhs["match_loose"]), (0.18, 0.28))
        self.assertEqual((top["match_threshold"], top["match_loose"]), (0.16, 0.26))
        self.assertEqual((rhs["match_threshold"], rhs["match_loose"]), (0.13, 0.24))
        self.assertEqual(lhs["iou_nms"], 0.30)
        self.assertEqual(rhs["iou_nms"], 0.30)
        self.assertEqual(top["iou_nms"], 0.26)
        self.assertEqual(top["imgsz_default"], 1536)
        self.assertEqual(COMMON_COUNTS, {"LHS": 11, "TOP": 3, "RHS": 8})
        seen = []

        def predict(model, frame, conf, imgsz, device="cpu", iou=0.45, single_scale=False):
            seen.append((frame.shape[1], frame.shape[0], iou, single_scale))
            return []

        with patch.object(app, "predict_yolo_multiscale", side_effect=predict):
            app.inspect_frame_yolo(_frame(10, 10), object(), "RHS")
            app.inspect_frame_yolo(_frame(10, 10), object(), "LHS")
        self.assertEqual(seen[0][2], 0.50)
        self.assertEqual(seen[1][2], 0.45)
        recorded = []

        def nms(detections, iou_threshold=0.35):
            recorded.append(iou_threshold)
            return detections

        with patch.object(app, "predict_yolo_multiscale", return_value=[]), patch.object(app, "deduplicate_detections_nms", side_effect=nms):
            app.inspect_frame_yolo(_frame(10, 10), object(), "TOP")
            app.inspect_frame_yolo(_frame(10, 10), object(), "LHS")
        self.assertEqual(recorded, [0.26, 0.30])
        self.assertEqual(inspect.signature(app.YoloV5Adapter.predict).parameters["max_det"].default, 80)
        calls = []

        class _Model:
            def predict(self, source, imgsz, device, conf, iou, verbose, max_det):
                calls.append((imgsz, max_det))
                return [_Result({0: "present"}, None)]

        with patch.object(app, "extract_yolo_detections", return_value=([], {})):
            app.predict_yolo_multiscale(_Model(), _frame(1000, 1000), 0.01, 640)
            short = list(calls)
            calls.clear()
            app.predict_yolo_multiscale(_Model(), _frame(1000, 2000), 0.01, 640)
            wide = list(calls)
            calls.clear()
            app.predict_yolo_multiscale(_Model(), _frame(1000, 4000), 0.01, 640)
            huge = list(calls)
            calls.clear()
            app.predict_yolo_multiscale(_Model(), _frame(1000, 4000), 0.01, 1280, single_scale=True)
            single = list(calls)
        self.assertEqual([item[0] for item in short], [640])
        self.assertEqual([item[0] for item in wide], [640, 1280])
        self.assertEqual([item[0] for item in huge], [640, 1280, 1536])
        self.assertEqual([item[0] for item in single], [1280])
        self.assertTrue(all(item[1] == 80 for item in short + wide + huge + single))
        shrunk = app._downscale_bgr(_frame(3000, 4000), 1920)
        self.assertEqual(max(shrunk.shape[:2]), 1920)
        small = _frame(100, 100)
        self.assertIs(app._downscale_bgr(small, 1920), small)
        self.assertEqual(app.get_inference_imgsz("lhs_best.pt", 640, (2160, 3840)), 1536)
        self.assertEqual(app.get_inference_imgsz("lhs_best.pt", 640, (1080, 1920)), 1280)
        self.assertGreaterEqual(app.get_inference_imgsz("top_best.pt", 640), 1280)

    def test_filter_paths_stay_distinct(self):
        outside = {"confidence": 0.9, "bbox": [0.01, 0.01, 0.02, 0.02]}
        inside = {"confidence": 0.9, "bbox": [0.40, 0.50, 0.02, 0.03]}
        low = {"confidence": 0.001, "bbox": [0.40, 0.50, 0.02, 0.03]}
        self.assertEqual(app.filter_detections_in_zone([outside, inside, low], "LHS"), [inside])
        huge = {"confidence": 0.9, "bbox": [0.40, 0.50, 0.20, 0.20]}
        self.assertEqual(app.filter_bolt_sized_detections([inside, huge], "LHS"), [inside])
        wide = {"confidence": 0.9, "bbox": [0.40, 0.50, 0.05, 0.005]}
        self.assertEqual(app.filter_quality_detections([inside, wide], "LHS"), [inside])
        wheel = {"confidence": 0.9, "bbox": [0.10, 0.60, 0.02, 0.03]}
        self.assertEqual(app.filter_excluded_zones([inside, wheel], "LHS"), [inside])
        self.assertTrue(app.detection_in_exclude_zone(wheel, "LHS"))
        self.assertIn("self.skip_bolt_filters = True", inspect.getsource(app.YoloV5Adapter.__init__))
        short = MagicMock()
        short.skip_bolt_filters = True
        full = object()
        with patch.object(app, "predict_yolo_multiscale", return_value=[inside]), \
                patch.object(app, "filter_detections_in_zone", wraps=app.filter_detections_in_zone) as zone, \
                patch.object(app, "filter_bolt_sized_detections", wraps=app.filter_bolt_sized_detections) as bolts, \
                patch.object(app, "filter_quality_detections", wraps=app.filter_quality_detections) as quality:
            app.inspect_frame_yolo(_frame(40, 40), short, "LHS", single_scale=True)
            short_calls = (zone.called, bolts.called, quality.called)
            zone.reset_mock()
            bolts.reset_mock()
            quality.reset_mock()
            app.inspect_frame_yolo(_frame(40, 40), full, "LHS", single_scale=True)
        self.assertEqual(short_calls, (False, False, False))
        self.assertTrue(zone.called and bolts.called and quality.called)

    def test_detect_keeps_full_filters_when_cached_adapter_skips_them(self):
        class _Engine:
            def __init__(self):
                self.skip_bolt_filters = True

            def predict(self, *args, **kwargs):
                return []

        engine = _Engine()
        client = app.app.test_client()
        upload = Path(app.app.config["UPLOAD_FOLDER"]) / "contract-filter.jpg"
        upload.write_bytes(b"fixture")
        frame = _frame(3000, 4000)
        inside = {"class": "Present", "class_id": 0, "class_name": "present", "confidence": 0.9, "bbox": [0.40, 0.50, 0.02, 0.03]}
        seen = []
        real_resolve = app._VIEW_RUNTIME_FACTORY.resolve

        def _resolve(family_id, model_ref, **kwargs):
            seen.append((family_id, kwargs.get("purpose")))
            return real_resolve(family_id, model_ref, **kwargs)

        try:
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.load_detection_model", return_value=engine), \
                    patch.object(app._VIEW_RUNTIME_FACTORY, "resolve", _resolve), \
                    patch.object(app, "predict_yolo_multiscale", return_value=[inside]) as scales, \
                    patch.object(app, "filter_detections_in_zone", wraps=app.filter_detections_in_zone) as zone, \
                    patch.object(app, "filter_bolt_sized_detections", wraps=app.filter_bolt_sized_detections) as bolts, \
                    patch.object(app, "filter_quality_detections", wraps=app.filter_quality_detections) as quality, \
                    patch("app.persist_inspection_result", return_value=_stored()), \
                    patch("new_part.inspection.inspect_registered_parts", return_value=[]) as dino:
                app._VIEW_RUNTIME_FACTORY.close_all()
                detected = client.post("/detect", json={"filename": upload.name, "camera_view": "LHS", "model_path": "auto"})
                body = detected.get_json()
                self.assertEqual(detected.status_code, 200, body)
                self.assertTrue(body["success"])
                self.assertIn(body["verdict"], ("OK", "NG"))
                self.assertEqual(seen, [("yolo_style", "view")])
                self.assertTrue(engine.skip_bolt_filters)
                self.assertTrue(zone.called and bolts.called and quality.called)
                self.assertEqual(zone.call_args.args[0], [inside])
                dino.assert_called_once()
                zone.reset_mock()
                bolts.reset_mock()
                quality.reset_mock()
                app.inspect_frame_yolo(frame, engine, "LHS", single_scale=True)
                self.assertFalse(zone.called or bolts.called or quality.called)
                scales.reset_mock()
                topped = client.post("/detect", json={"filename": upload.name, "camera_view": "TOP", "model_path": "auto", "resolution": 640})
                self.assertEqual(topped.status_code, 200, topped.get_json())
                self.assertGreaterEqual(scales.call_args.args[3], 1536)
                self.assertFalse(scales.call_args.kwargs["single_scale"])
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.load_detection_model", side_effect=FileNotFoundError("/home/careyu/secret/rhs_best.pt")), \
                    patch("app.inspect_frame_yolo") as failed_frame, \
                    patch("app.persist_inspection_result", return_value=_stored()), \
                    patch("new_part.inspection.inspect_registered_parts", return_value=[]) as failed_dino:
                app._VIEW_RUNTIME_FACTORY.close_all()
                failed = client.post("/detect", json={"filename": upload.name, "camera_view": "RHS", "model_path": "auto"})
            failed_body = failed.get_json()
            self.assertFalse(failed_body["success"])
            self.assertNotIn("verdict", failed_body)
            self.assertNotEqual(failed_body.get("verdict"), "OK")
            self.assertNotIn("No bolt detections", str(failed_body))
            self.assertEqual(failed_body.get("detections"), None)
            failed_frame.assert_not_called()
            failed_dino.assert_not_called()
            self.assertTrue(engine.skip_bolt_filters)
        finally:
            upload.unlink(missing_ok=True)
            app._VIEW_RUNTIME_FACTORY.close_all()

    def test_analyze_uses_its_own_factory(self):
        class _Engine:
            def __init__(self):
                self.skip_bolt_filters = True

            def predict(self, *args, **kwargs):
                return []

        engine = _Engine()
        client = app.app.test_client()
        upload = Path(app.app.config["UPLOAD_FOLDER"]) / "contract-analyze.jpg"
        upload.write_bytes(b"fixture")
        frame = _frame(3000, 4000)
        analyze_seen = []
        view_seen = []
        real_analyze = app._ANALYZE_RUNTIME_FACTORY.resolve
        real_view = app._VIEW_RUNTIME_FACTORY.resolve

        def _analyze_resolve(family_id, model_ref, **kwargs):
            analyze_seen.append((family_id, kwargs.get("purpose"), kwargs.get("task"), kwargs.get("model_version"), model_ref))
            return real_analyze(family_id, model_ref, **kwargs)

        def _view_resolve(family_id, model_ref, **kwargs):
            view_seen.append((family_id, kwargs.get("purpose"), model_ref))
            return real_view(family_id, model_ref, **kwargs)

        real_inspect = app.inspect_frame_yolo

        def _inspect(image, model, *args, **kwargs):
            inspections.append((image.shape, model, kwargs.get("imgsz"), kwargs.get("single_scale")))
            return real_inspect(image, model, *args, **kwargs)

        inspections = []
        try:
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.cv2.imencode", return_value=(True, np.array([1], dtype=np.uint8))), \
                    patch("app.load_detection_model", return_value=engine) as loader, \
                    patch.object(app._ANALYZE_RUNTIME_FACTORY, "resolve", _analyze_resolve), \
                    patch.object(app._VIEW_RUNTIME_FACTORY, "resolve", _view_resolve), \
                    patch("app.inspect_frame_yolo", side_effect=_inspect), \
                    patch.object(app, "predict_yolo_multiscale", return_value=[]), \
                    patch.object(app, "filter_detections_in_zone") as zone, \
                    patch.object(app, "filter_bolt_sized_detections") as bolts, \
                    patch.object(app, "filter_quality_detections") as quality, \
                    patch("app.persist_inspection_result", return_value=_stored()), \
                    patch("new_part.inspection.inspect_registered_parts") as dino, \
                    patch("florence2.get_service") as florence:
                app._ANALYZE_RUNTIME_FACTORY.close_all()
                app._VIEW_RUNTIME_FACTORY.close_all()
                first = client.post("/analyze", json={"filename": upload.name, "camera_view": "LHS", "model_path": "auto", "analyze_mode": "offline"})
                second = client.post("/analyze", json={"filename": upload.name, "camera_view": "RHS", "model_path": "auto", "analyze_mode": "offline"})
            body = first.get_json()
            self.assertEqual(first.status_code, 200, body)
            self.assertTrue(body["success"])
            self.assertEqual(body["verdict"], "OK")
            self.assertEqual(body["detections"], [])
            self.assertEqual(second.status_code, 200, second.get_json())
            self.assertEqual(len(analyze_seen), 2)
            family, purpose, task, version, model_ref = analyze_seen[0]
            self.assertEqual((family, purpose, task, version), ("yolo_style", "analyze", "detection", "station"))
            self.assertTrue(str(model_ref).endswith("best0-3.pt"))
            self.assertTrue(str(analyze_seen[1][4]).endswith("best0-3.pt"))
            self.assertNotIn("lhs_best.pt", str(model_ref))
            self.assertEqual(loader.call_count, 1)
            self.assertTrue(app._ANALYZE_RUNTIME_FACTORY.contains("yolo_style", model_ref))
            self.assertFalse(app._VIEW_RUNTIME_FACTORY.contains("yolo_style", model_ref))
            self.assertEqual(view_seen, [])
            self.assertEqual(len(inspections), 2)
            shape, model, imgsz, single_scale = inspections[0]
            self.assertEqual(max(shape[:2]), 1920)
            self.assertEqual(imgsz, 1280)
            self.assertTrue(single_scale)
            self.assertIs(model, engine)
            self.assertTrue(engine.skip_bolt_filters)
            self.assertFalse(isinstance(model, app._DetectFilterEngine))
            zone.assert_not_called()
            bolts.assert_not_called()
            quality.assert_not_called()
            dino.assert_not_called()
            florence.assert_not_called()
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.cv2.imencode", return_value=(True, np.array([1], dtype=np.uint8))), \
                    patch("app.load_detection_model", return_value=engine), \
                    patch("app.inspect_frame_yolo", side_effect=_inspect), \
                    patch.object(app, "predict_yolo_multiscale", return_value=[]), \
                    patch("app.persist_inspection_result", return_value=_stored()), \
                    patch("new_part.inspection.inspect_registered_parts", return_value=[]) as hybrid_dino, \
                    patch("florence2.get_service") as hybrid_florence:
                hybrid_florence.return_value.run_test.return_value = {"detections": [], "caption": "mock", "device": "cpu"}
                hybrid = client.post("/analyze", json={"filename": upload.name, "camera_view": "LHS", "model_path": "auto", "analyze_mode": "hybrid"})
            self.assertEqual(hybrid.status_code, 200, hybrid.get_json())
            hybrid_dino.assert_called_once()
            hybrid_florence.return_value.run_test.assert_called_once()
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.load_detection_model", side_effect=FileNotFoundError("/home/careyu/secret/best0-3.pt")), \
                    patch("app.inspect_frame_yolo") as failed_frame, \
                    patch("new_part.inspection.inspect_registered_parts") as failed_dino, \
                    patch("florence2.get_service") as failed_florence:
                app._ANALYZE_RUNTIME_FACTORY.close_all()
                failed = client.post("/analyze", json={"filename": upload.name, "camera_view": "LHS", "model_path": "auto", "analyze_mode": "hybrid"})
            failed_body = failed.get_json()
            self.assertEqual(failed.status_code, 200, failed_body)
            self.assertFalse(failed_body["success"])
            self.assertNotIn("verdict", failed_body)
            self.assertNotIn("No bolt detections", str(failed_body))
            self.assertNotIn("/home", failed_body["error"])
            self.assertIsNone(failed_body.get("detections"))
            failed_frame.assert_not_called()
            failed_dino.assert_not_called()
            failed_florence.assert_not_called()
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.cv2.imencode", return_value=(True, np.array([1], dtype=np.uint8))), \
                    patch("app.load_detection_model", return_value=engine), \
                    patch.object(app._VIEW_RUNTIME_FACTORY, "resolve", _view_resolve), \
                    patch("app.inspect_frame_yolo", side_effect=_inspect) as detect_frame, \
                    patch.object(app, "filter_detections_in_zone", wraps=app.filter_detections_in_zone) as detect_zone, \
                    patch.object(app, "predict_yolo_multiscale", return_value=[]), \
                    patch("app.persist_inspection_result", return_value=_stored()), \
                    patch("new_part.inspection.inspect_registered_parts", return_value=[]):
                app._VIEW_RUNTIME_FACTORY.close_all()
                detected = client.post("/detect", json={"filename": upload.name, "camera_view": "LHS", "model_path": "auto"})
            self.assertEqual(detected.status_code, 200, detected.get_json())
            self.assertEqual(view_seen[0][0], "yolo_style")
            self.assertEqual(view_seen[0][1], "view")
            self.assertTrue(str(view_seen[0][2]).endswith("lhs_best.pt"))
            self.assertFalse(detect_frame.call_args.kwargs.get("single_scale", False))
            self.assertIsInstance(detect_frame.call_args.args[1], app._DetectFilterEngine)
            self.assertTrue(detect_zone.called)
            self.assertFalse(app._ANALYZE_RUNTIME_FACTORY.contains("yolo_style", view_seen[0][2]))
        finally:
            upload.unlink(missing_ok=True)
            app._ANALYZE_RUNTIME_FACTORY.close_all()
            app._VIEW_RUNTIME_FACTORY.close_all()

    def test_routes_and_integrations_use_existing_loaders(self):
        client = app.app.test_client()
        upload = Path(app.app.config["UPLOAD_FOLDER"]) / "contract-still.jpg"
        upload.write_bytes(b"fixture")
        frame = _frame(3000, 4000)
        try:
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.cv2.imencode", return_value=(True, np.array([1, 2, 3], dtype=np.uint8))), \
                    patch("app.load_detection_model", return_value=object()) as cached, \
                    patch("ultralytics.YOLO") as direct, \
                    patch("app.inspect_frame_yolo", side_effect=lambda image, model, *args, **kwargs: _inspection_result(image)) as inspect_frame, \
                    patch("app.persist_inspection_result", return_value=_stored()), \
                    patch("new_part.inspection.inspect_registered_parts", return_value=[]) as dino:
                app._VIEW_RUNTIME_FACTORY.close_all()
                detected = client.post("/detect", json={"filename": upload.name, "camera_view": "LHS", "model_path": "auto"})
                detected_again = client.post("/detect", json={"filename": upload.name, "camera_view": "LHS", "model_path": "auto"})
                analyzed = client.post("/analyze", json={"filename": upload.name, "camera_view": "LHS", "model_path": "auto", "analyze_mode": "offline"})
            self.assertEqual(detected.status_code, 200, detected.get_json())
            self.assertEqual(detected_again.status_code, 200, detected_again.get_json())
            self.assertEqual(analyzed.status_code, 200, analyzed.get_json())
            direct.assert_not_called()
            self.assertEqual(cached.call_count, 2)
            self.assertTrue(str(cached.call_args_list[0].args[0]).endswith("lhs_best.pt"))
            self.assertTrue(str(cached.call_args_list[1].args[0]).endswith("best0-3.pt"))
            detect_call = inspect_frame.call_args_list[0]
            analyze_call = inspect_frame.call_args_list[2]
            self.assertFalse(detect_call.args[1].skip_bolt_filters)
            self.assertIs(detect_call.args[1]._engine, cached.return_value)
            self.assertIs(analyze_call.args[1], cached.return_value)
            self.assertNotIsInstance(analyze_call.args[1], app._DetectFilterEngine)
            analyze_path = cached.call_args_list[1].args[0]
            view_path = cached.call_args_list[0].args[0]
            self.assertTrue(app._ANALYZE_RUNTIME_FACTORY.contains("yolo_style", analyze_path))
            self.assertFalse(app._VIEW_RUNTIME_FACTORY.contains("yolo_style", analyze_path))
            self.assertTrue(app._VIEW_RUNTIME_FACTORY.contains("yolo_style", view_path))
            self.assertFalse(app._ANALYZE_RUNTIME_FACTORY.contains("yolo_style", view_path))
            self.assertEqual(max(analyze_call.args[0].shape[:2]), 1920)
            self.assertEqual(analyze_call.kwargs["imgsz"], 1280)
            self.assertTrue(analyze_call.kwargs["single_scale"])
            self.assertNotIn("single_scale", detect_call.kwargs)
            self.assertEqual(dino.call_count, 2)
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.cv2.imencode", return_value=(True, np.array([1], dtype=np.uint8))), \
                    patch("app.load_detection_model", side_effect=FileNotFoundError("/home/careyu/secret/rhs_best.pt")), \
                    patch("app.inspect_frame_yolo") as failed_frame, \
                    patch("app.persist_inspection_result", return_value=_stored()), \
                    patch("new_part.inspection.inspect_registered_parts", return_value=[]) as failed_dino:
                failed = client.post("/detect", json={"filename": upload.name, "camera_view": "RHS", "model_path": "auto"})
            failed_body = failed.get_json()
            self.assertEqual(failed.status_code, 200, failed_body)
            self.assertFalse(failed_body["success"])
            self.assertNotIn("verdict", failed_body)
            self.assertNotIn("No bolt detections", str(failed_body))
            self.assertNotIn("/home", failed_body["error"])
            failed_frame.assert_not_called()
            failed_dino.assert_not_called()
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.imread", return_value=frame), \
                    patch("app.cv2.imencode", return_value=(True, np.array([1], dtype=np.uint8))), \
                    patch("app.load_detection_model", return_value=object()), \
                    patch("ultralytics.YOLO", return_value=object()), \
                    patch("app.inspect_frame_yolo", side_effect=lambda image, model, *args, **kwargs: _inspection_result(image)) as inspect_frame, \
                    patch("app.persist_inspection_result", return_value=_stored()):
                topped = client.post("/detect", json={"filename": upload.name, "camera_view": "TOP", "model_path": "auto", "resolution": 640})
            self.assertEqual(topped.status_code, 200, topped.get_json())
            self.assertGreaterEqual(inspect_frame.call_args.kwargs["imgsz"], 1536)
        finally:
            upload.unlink(missing_ok=True)
            app._VIEW_RUNTIME_FACTORY.close_all()

        video = Path(app.app.config["VIDEO_FOLDER"]) / "contract-video.mp4"
        video.write_bytes(b"fixture")

        class _Capture:
            def __init__(self, *_args, **_kwargs):
                self.left = 1

            def isOpened(self):
                return True

            def get(self, prop):
                values = {
                    app.cv2.CAP_PROP_FRAME_WIDTH: 640,
                    app.cv2.CAP_PROP_FRAME_HEIGHT: 480,
                    app.cv2.CAP_PROP_FPS: 25,
                    app.cv2.CAP_PROP_FRAME_COUNT: 3,
                }
                return values.get(prop, 0)

            def read(self):
                if self.left <= 0:
                    return False, None
                self.left -= 1
                return True, _frame(480, 640)

            def release(self):
                return None

        class _Writer:
            def isOpened(self):
                return True

            def write(self, _frame_bgr):
                return None

            def release(self):
                return None

        try:
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.VideoCapture", _Capture), \
                    patch("app._open_result_writer", return_value=(_Writer(), "contract-result.webm")), \
                    patch("app.cv2.imencode", return_value=(True, np.array([1], dtype=np.uint8))), \
                    patch("app.load_detection_model", return_value=object()) as cached, \
                    patch("ultralytics.YOLO") as direct, \
                    patch("app.inspect_frame_yolo", side_effect=lambda image, model, *args, **kwargs: _inspection_result(image)) as inspect_frame, \
                    patch("app.persist_inspection_result", return_value=_stored()):
                response = client.post("/detect_video", json={"filename": video.name, "camera_view": "RHS", "model_path": "auto"})
            self.assertEqual(response.status_code, 200, response.get_json())
            cached.assert_called_once()
            direct.assert_not_called()
            self.assertTrue(inspect_frame.call_args.kwargs["single_scale"])
            self.assertTrue(str(cached.call_args.args[0]).endswith("rhs_best.pt"))
            self.assertIs(inspect_frame.call_args.args[1], cached.return_value)
            self.assertNotIsInstance(inspect_frame.call_args.args[1], app._DetectFilterEngine)
        finally:
            video.unlink(missing_ok=True)

        import io
        with patch("mimetypes.guess_type", return_value=("video/mp4", None)), \
                patch("app.os.path.isfile", return_value=True), \
                patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                patch("app.cv2.VideoCapture", _Capture), \
                patch("app._open_result_writer", return_value=(_Writer(), "contract-result.webm")), \
                patch("app.cv2.imencode", return_value=(True, np.array([1], dtype=np.uint8))), \
                patch("app.load_detection_model", return_value=object()), \
                patch("app.inspect_frame_yolo", side_effect=lambda image, model, *args, **kwargs: _inspection_result(image)), \
                patch("app.persist_inspection_result", return_value=_stored()), \
                patch("app.detect_video", wraps=app.detect_video) as video_route:
            uploaded = client.post(
                "/inspect_video",
                data={"file": (io.BytesIO(b"fixture"), "line.mp4"), "camera_view": "LHS"},
                content_type="multipart/form-data",
            )
        self.assertEqual(uploaded.status_code, 200, uploaded.get_json())
        video_route.assert_called_once()
        for leftover in Path(app.app.config["VIDEO_FOLDER"]).glob("video_*_line.mp4"):
            leftover.unlink(missing_ok=True)

        from camera_simulator.inspection import inspect_rhs
        app._VIEW_RUNTIME_FACTORY.close_all()
        with patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                patch("app.load_detection_model", return_value=object()) as cached, \
                patch("app.cv2.imread", return_value=_frame(20, 20)), \
                patch("app.inspect_frame_yolo", side_effect=lambda image, model, *args, **kwargs: _inspection_result(image)):
            inspected = inspect_rhs("/tmp/contract-rhs.png")
        cached.assert_called_once()
        self.assertTrue(str(cached.call_args.args[0]).endswith("rhs_best.pt"))
        self.assertIn("verdict", inspected)

        from barcode_software_trigger import BarcodeSoftwareTrigger, inspect_view
        controller = BarcodeSoftwareTrigger(demo=False)
        checkpoints = app.CHASSIS_CHECKPOINTS
        app._VIEW_RUNTIME_FACTORY.close_all()
        with patch("barcode_software_trigger.os.path.isfile", return_value=True), \
                patch("app.load_detection_model", return_value=object()) as cached, \
                patch("barcode_software_trigger.load_calibrated_checkpoints", return_value=checkpoints):
            controller.load_models()
        self.assertEqual(cached.call_count, 3)
        app.CHASSIS_CHECKPOINTS = checkpoints
        with patch("barcode_software_trigger.inspect_frame_yolo", side_effect=lambda image, model, *args, **kwargs: _inspection_result(image)) as inspect_frame:
            view = inspect_view(_frame(20, 20), "LHS", {"LHS": object()})
        inspect_frame.assert_called_once()
        self.assertIn("verdict", view)

        import production_detector
        checkpoints = app.CHASSIS_CHECKPOINTS
        app._VIEW_RUNTIME_FACTORY.close_all()
        with patch("app.load_detection_model", return_value=object()) as cached, \
                patch("production_detector.load_calibrated_checkpoints", return_value=checkpoints):
            detector = production_detector.ProductionAssemblyDetector(
                "/tmp/contract-prod.pt", source="folder", camera_view="LHS")
        cached.assert_called_once()
        self.assertTrue(str(cached.call_args.args[0]).endswith("contract-prod.pt"))
        self.assertIsInstance(detector.model, app._DetectFilterEngine)
        self.assertNotIn("YOLO(", inspect.getsource(production_detector.ProductionAssemblyDetector.__init__))
        app.CHASSIS_CHECKPOINTS = checkpoints

    def test_video_resolves_the_view_factory_once_per_request(self):
        class _Engine:
            def __init__(self):
                self.skip_bolt_filters = True

            def predict(self, *args, **kwargs):
                return []

        class _Capture:
            def __init__(self, *_args, **_kwargs):
                self.left = 3

            def isOpened(self):
                return True

            def get(self, prop):
                values = {
                    app.cv2.CAP_PROP_FRAME_WIDTH: 640,
                    app.cv2.CAP_PROP_FRAME_HEIGHT: 480,
                    app.cv2.CAP_PROP_FPS: 25,
                    app.cv2.CAP_PROP_FRAME_COUNT: 3,
                }
                return values.get(prop, 0)

            def read(self):
                if self.left <= 0:
                    return False, None
                self.left -= 1
                return True, _frame(480, 640)

            def release(self):
                return None

        class _Writer:
            def isOpened(self):
                return True

            def write(self, _frame_bgr):
                return None

            def release(self):
                return None

        engine = _Engine()
        client = app.app.test_client()
        video = Path(app.app.config["VIDEO_FOLDER"]) / "contract-video-factory.mp4"
        video.write_bytes(b"fixture")
        seen = []
        real_resolve = app._VIEW_RUNTIME_FACTORY.resolve

        def _resolve(family_id, model_ref, **kwargs):
            seen.append((family_id, kwargs.get("purpose"), kwargs.get("task"), kwargs.get("model_version"), model_ref))
            return real_resolve(family_id, model_ref, **kwargs)

        opened = []

        def _capture(*args, **kwargs):
            opened.append(args)
            return _Capture()

        try:
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.VideoCapture", side_effect=_capture), \
                    patch("app._open_result_writer", return_value=(_Writer(), "contract-result.webm")), \
                    patch("app.cv2.imencode", return_value=(True, np.array([1], dtype=np.uint8))), \
                    patch("app.load_detection_model", return_value=engine) as loader, \
                    patch.object(app._VIEW_RUNTIME_FACTORY, "resolve", _resolve), \
                    patch("app.inspect_frame_yolo", side_effect=lambda image, model, *args, **kwargs: _inspection_result(image)) as inspect_frame, \
                    patch.object(app, "filter_detections_in_zone") as zone, \
                    patch("app.persist_inspection_result", return_value=_stored()):
                app._VIEW_RUNTIME_FACTORY.close_all()
                first = client.post("/detect_video", json={"filename": video.name, "camera_view": "RHS", "model_path": "auto", "frame_stride": 1})
                second = client.post("/detect_video", json={"filename": video.name, "camera_view": "RHS", "model_path": "auto", "frame_stride": 1})
            body = first.get_json()
            self.assertEqual(first.status_code, 200, body)
            self.assertTrue(body["success"])
            self.assertEqual(body["verdict"], "OK")
            self.assertEqual(body["processed_frames"], 3)
            self.assertEqual(body["frame_stride"], 1)
            self.assertEqual(body["ok_frames"], 3)
            self.assertEqual(body["ng_frames"], 0)
            self.assertEqual(second.status_code, 200, second.get_json())
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][:4], ("yolo_style", "view", "detection", "station"))
            self.assertTrue(str(seen[0][4]).endswith("rhs_best.pt"))
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(inspect_frame.call_count, 6)
            self.assertTrue(all(call.kwargs["single_scale"] for call in inspect_frame.call_args_list))
            self.assertTrue(all(call.kwargs["imgsz"] == 1280 for call in inspect_frame.call_args_list))
            self.assertTrue(all(call.args[1] is engine for call in inspect_frame.call_args_list))
            self.assertTrue(engine.skip_bolt_filters)
            zone.assert_not_called()
            self.assertTrue(app._VIEW_RUNTIME_FACTORY.contains("yolo_style", seen[0][4]))
            self.assertFalse(app._ANALYZE_RUNTIME_FACTORY.contains("yolo_style", seen[0][4]))
            with patch("app.os.path.isfile", return_value=True), \
                    patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.cv2.VideoCapture", side_effect=AssertionError("video opened without a model")), \
                    patch("app.load_detection_model", side_effect=FileNotFoundError("/home/careyu/secret/rhs_best.pt")), \
                    patch("app.inspect_frame_yolo") as failed_frame, \
                    patch("app.persist_inspection_result") as persist:
                app._VIEW_RUNTIME_FACTORY.close_all()
                failed = client.post("/detect_video", json={"filename": video.name, "camera_view": "RHS", "model_path": "auto"})
            failed_body = failed.get_json()
            self.assertEqual(failed.status_code, 200, failed_body)
            self.assertFalse(failed_body["success"])
            self.assertNotIn("verdict", failed_body)
            self.assertNotIn("/home", failed_body["error"])
            failed_frame.assert_not_called()
            persist.assert_not_called()
            upload_source = inspect.getsource(app.inspect_uploaded_video)
            self.assertIn("return detect_video()", upload_source)
            self.assertNotIn("load_detection_model", upload_source)
            for relative in ("camera_simulator/inspection.py", "barcode_software_trigger.py"):
                text = (ROOT / relative).read_text(encoding="utf-8")
                self.assertIn("_station_view_engine", text)
                self.assertNotIn("load_detection_model", text)
                self.assertNotIn("RuntimeFactory", text)
                self.assertNotIn("_DetectFilterEngine", text)
            import production_detector
            production = (ROOT / "production_detector.py").read_text(encoding="utf-8")
            constructor = inspect.getsource(production_detector.ProductionAssemblyDetector.__init__)
            self.assertIn("_station_view_engine", constructor)
            self.assertIn("_DetectFilterEngine", constructor)
            self.assertNotIn("YOLO(", constructor)
            self.assertNotIn("RuntimeFactory", production)
            self.assertNotIn("YoloCompatibilityRuntime", production)
            self.assertNotIn("yolo_compat", production)
            self.assertNotIn("_ANALYZE_RUNTIME_FACTORY", production)
            self.assertNotIn("close_all", production)
            self.assertIn("load_detection_model", inspect.getsource(app._preload_analyze_model))
        finally:
            video.unlink(missing_ok=True)
            app._VIEW_RUNTIME_FACTORY.close_all()

    def test_simulator_and_barcode_use_the_view_factory(self):
        from barcode_software_trigger import BarcodeSoftwareTrigger
        from camera_simulator.inspection import inspect_rhs
        from project_mgmt.storage import ProjectError

        class _Engine:
            def __init__(self):
                self.skip_bolt_filters = True

        engine = _Engine()
        seen = []
        recorded = []
        real_resolve = app._VIEW_RUNTIME_FACTORY.resolve

        def _resolve(family_id, model_ref, **kwargs):
            seen.append((family_id, kwargs.get("purpose"), kwargs.get("task"), kwargs.get("model_version"), model_ref))
            return real_resolve(family_id, model_ref, **kwargs)

        def _inspect(image, model, camera_view, conf=0.01, imgsz=640, single_scale=False):
            recorded.append((model, camera_view, conf, imgsz, single_scale))
            return _inspection_result(image)

        try:
            with patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.load_detection_model", return_value=engine) as loader, \
                    patch.object(app._VIEW_RUNTIME_FACTORY, "resolve", _resolve), \
                    patch("cv2.imread", return_value=_frame(720, 1280)), \
                    patch("app.inspect_frame_yolo", side_effect=_inspect):
                app._VIEW_RUNTIME_FACTORY.close_all()
                first = inspect_rhs("/tmp/contract-r1.png")
                second = inspect_rhs("/tmp/contract-r2.png")
            self.assertEqual(first["verdict"], "OK")
            self.assertEqual(second["verdict"], "OK")
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][:4], ("yolo_style", "view", "detection", "station"))
            self.assertTrue(str(seen[0][4]).endswith("rhs_best.pt"))
            self.assertEqual(len(recorded), 2)
            model, view, conf, imgsz, single_scale = recorded[0]
            self.assertIs(model, engine)
            self.assertEqual(view, "RHS")
            self.assertEqual(conf, 0.018)
            self.assertEqual(imgsz, 1280)
            self.assertFalse(single_scale)
            self.assertTrue(engine.skip_bolt_filters)
            self.assertNotIsInstance(model, app._DetectFilterEngine)
            with patch("app.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.load_detection_model", side_effect=FileNotFoundError("/home/careyu/secret/rhs_best.pt")), \
                    patch("cv2.imread", side_effect=AssertionError("image read without a model")), \
                    patch("app.inspect_frame_yolo") as failed_frame:
                app._VIEW_RUNTIME_FACTORY.close_all()
                with self.assertRaises(ProjectError) as caught:
                    inspect_rhs("/tmp/contract-r1.png")
            self.assertNotIn("/home", caught.exception.message)
            failed_frame.assert_not_called()
            controller = BarcodeSoftwareTrigger(demo=False)
            with patch("barcode_software_trigger.os.path.isfile", return_value=True), \
                    patch("app.load_detection_model", return_value=engine) as barcode_loader, \
                    patch("barcode_software_trigger.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS):
                app._VIEW_RUNTIME_FACTORY.close_all()
                controller.load_models()
                controller.load_models()
            self.assertEqual(barcode_loader.call_count, 3)
            names = [os.path.basename(str(call.args[0])) for call in barcode_loader.call_args_list]
            self.assertEqual(names, ["lhs_best.pt", "top_best.pt", "rhs_best.pt"])
            self.assertIs(controller.models["LHS"], engine)
            self.assertIs(controller.models["TOP"], engine)
            self.assertIs(controller.models["RHS"], engine)
            self.assertFalse(any(isinstance(item, app._DetectFilterEngine) for item in controller.models.values()))
            with patch("barcode_software_trigger.os.path.isfile", return_value=True), \
                    patch("barcode_software_trigger.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("app.load_detection_model", side_effect=FileNotFoundError("/home/careyu/secret/top_best.pt")):
                app._VIEW_RUNTIME_FACTORY.close_all()
                broken = BarcodeSoftwareTrigger(demo=False)
                with self.assertRaises(RuntimeError) as barcode_error:
                    broken.load_models()
            self.assertNotIn("/home", str(barcode_error.exception))
            self.assertNotIn("LHS", broken.models)
            self.assertNotIn("TOP", broken.models)
        finally:
            app._VIEW_RUNTIME_FACTORY.close_all()

    def test_production_detector_uses_the_view_factory(self):
        import production_detector
        from production_detector import ProductionAssemblyDetector

        class _Engine:
            def __init__(self):
                self.skip_bolt_filters = True

        engine = _Engine()
        seen = []
        real_resolve = app._VIEW_RUNTIME_FACTORY.resolve

        def _resolve(family_id, model_ref, **kwargs):
            seen.append((family_id, kwargs.get("purpose"), kwargs.get("task"), kwargs.get("model_version"), model_ref))
            return real_resolve(family_id, model_ref, **kwargs)

        def _counts(verdict, missing, matched, detections):
            counts = {
                "Present": len(detections),
                "Missing": missing,
                "Not Detected": 0,
                "Part NA": 0,
                "RFQ Matched": matched,
            }
            return (_frame(8, 8), [], detections, counts, verdict, [], [])

        try:
            with patch("app.load_detection_model", return_value=engine) as loader, \
                    patch.object(app._VIEW_RUNTIME_FACTORY, "resolve", _resolve), \
                    patch("production_detector.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS):
                app._VIEW_RUNTIME_FACTORY.close_all()
                first = ProductionAssemblyDetector("/tmp/contract-prod.pt", source="folder", camera_view="LHS")
                second = ProductionAssemblyDetector("/tmp/contract-prod.pt", source="folder", camera_view="LHS")
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][:4], ("yolo_style", "view", "detection", "station"))
            self.assertTrue(str(seen[0][4]).endswith("contract-prod.pt"))
            self.assertIsInstance(first.model, app._DetectFilterEngine)
            self.assertIsInstance(second.model, app._DetectFilterEngine)
            self.assertIs(first.model._engine, engine)
            self.assertIs(second.model._engine, engine)
            self.assertFalse(first.model.skip_bolt_filters)
            self.assertTrue(engine.skip_bolt_filters)
            self.assertTrue(app._VIEW_RUNTIME_FACTORY.contains("yolo_style", "/tmp/contract-prod.pt"))
            self.assertFalse(app._ANALYZE_RUNTIME_FACTORY.contains("yolo_style", "/tmp/contract-prod.pt"))
            self.assertNotIn("YOLO(", inspect.getsource(ProductionAssemblyDetector.__init__))
            self.assertNotIn("_station_view_engine", inspect.getsource(ProductionAssemblyDetector.process_frame))
            self.assertIn("ALL_PARTS_PRESENT", inspect.getsource(ProductionAssemblyDetector.process_frame))
            self.assertEqual(first.decision_history.maxlen, 5)
            self.assertEqual(first.stable_threshold, 3)
            self.assertEqual(first.rfq_total, COMMON_COUNTS["LHS"])

            recorded = []

            def _inspect(image, model, camera_view, conf=0.01, imgsz=640, single_scale=False):
                recorded.append((model, camera_view, conf, imgsz, single_scale))
                return _counts("OK", 0, COMMON_COUNTS["LHS"], [{"class": "Present"}])

            with patch("production_detector.inspect_frame_yolo", side_effect=_inspect):
                present = first.process_frame(_frame(480, 640))
                first.process_frame(_frame(480, 640))
            self.assertEqual(loader.call_count, 1)
            self.assertIs(recorded[0][0], first.model)
            self.assertEqual(recorded[0][1], "LHS")
            self.assertEqual(recorded[0][2], get_view_detection_config("LHS")["conf_default"])
            self.assertEqual(recorded[0][3], 1280)
            self.assertFalse(recorded[0][4])
            self.assertEqual(present["current_status"], "ALL_PARTS_PRESENT")
            self.assertEqual(present["status"], "ALL_PARTS_PRESENT")

            frame = _frame(32, 32)
            with patch("app.predict_yolo_multiscale", return_value=[]), \
                    patch("app.filter_detections_in_zone", side_effect=lambda dets, view: dets) as zone, \
                    patch("app.filter_bolt_sized_detections", side_effect=lambda dets, view=None: dets) as bolts, \
                    patch("app.filter_quality_detections", side_effect=lambda dets, view: dets) as quality:
                app.inspect_frame_yolo(frame, first.model, "LHS", conf=0.012, imgsz=1280)
                self.assertEqual(zone.call_count, 1)
                self.assertEqual(bolts.call_count, 1)
                self.assertEqual(quality.call_count, 1)
                app.inspect_frame_yolo(frame, engine, "LHS", conf=0.012, imgsz=1280)
            self.assertEqual(zone.call_count, 1)
            self.assertEqual(bolts.call_count, 1)
            self.assertEqual(quality.call_count, 1)
            self.assertTrue(engine.skip_bolt_filters)

            cases = (
                ("NG", 0, COMMON_COUNTS["LHS"], [{"class": "Present"}], "PARTS_MISSING"),
                ("OK", 1, COMMON_COUNTS["LHS"], [{"class": "Missing"}], "PARTS_MISSING"),
                ("OK", 0, COMMON_COUNTS["LHS"] - 1, [{"class": "Present"}], "PARTS_MISSING"),
                ("OK", 0, 0, [], "PARTS_MISSING"),
            )
            for verdict, missing, matched, detections, expected in cases:
                first.decision_history.clear()
                with patch("production_detector.inspect_frame_yolo", return_value=_counts(verdict, missing, matched, detections)):
                    result = first.process_frame(_frame(32, 32))
                self.assertEqual(result["current_status"], expected)
                self.assertEqual(result["status"], expected)
                self.assertNotEqual(result["current_status"], "ALL_PARTS_PRESENT")
            self.assertEqual(cases[-1][3], [])

            with patch("app.load_detection_model", side_effect=FileNotFoundError("/home/careyu/secret/lhs_best.pt")), \
                    patch("production_detector.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS), \
                    patch("production_detector.inspect_frame_yolo") as failed_frame:
                app._VIEW_RUNTIME_FACTORY.close_all()
                with self.assertRaises(RuntimeError) as caught:
                    ProductionAssemblyDetector("/tmp/contract-prod-missing.pt", source="folder", camera_view="LHS")
            self.assertNotIn("/home", str(caught.exception))
            failed_frame.assert_not_called()

            with patch("app.load_detection_model", return_value=engine) as view_loader, \
                    patch("production_detector.load_calibrated_checkpoints", return_value=app.CHASSIS_CHECKPOINTS):
                app._VIEW_RUNTIME_FACTORY.close_all()
                rhs = ProductionAssemblyDetector("auto", source="folder", camera_view="RHS")
                unknown = ProductionAssemblyDetector("auto", source="folder", camera_view="FRONT")
            self.assertTrue(rhs.model_path.endswith("rhs_best.pt"))
            self.assertTrue(unknown.model_path.endswith("lhs_best.pt"))
            self.assertEqual(view_loader.call_count, 2)
            self.assertIsInstance(rhs.model, app._DetectFilterEngine)
            self.assertTrue(rhs.model._engine.skip_bolt_filters)
        finally:
            app._VIEW_RUNTIME_FACTORY.close_all()
