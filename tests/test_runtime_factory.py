"""Runtime factory cache and family selection. No checkpoint is opened."""

import inspect
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.factory import RuntimeFactory
from runtime.types import ResultContractError
from runtime.yolo_compat import YoloCompatibilityRuntime


class _Engine:
    def __init__(self, skip_bolt_filters=None):
        self.names = {0: "missing"}
        if skip_bolt_filters is not None:
            self.skip_bolt_filters = skip_bolt_filters


class RuntimeFactoryTests(unittest.TestCase):
    def test_factory_does_not_own_the_station_cache_or_guess_family(self):
        source = (ROOT / "runtime" / "factory.py").read_text(encoding="utf-8")
        for banned in (
            "_ANALYZE_MODEL_CACHE",
            "select_station_model",
            "onnxruntime",
            "import app",
            "ultralytics",
            "licence_status",
            "model_registry",
        ):
            self.assertNotIn(banned, source)
        app_source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("from runtime.factory import RuntimeFactory", app_source)
        self.assertIn("_VIEW_RUNTIME_FACTORY", app_source)
        self.assertIn("_ANALYZE_RUNTIME_FACTORY", app_source)
        analyze_source = app_source.split("def analyze_image", 1)[1].split("@app.route('/detect'", 1)[0]
        self.assertIn("_analyze_detection_engine", analyze_source)
        self.assertNotIn("load_detection_model", analyze_source)
        self.assertNotIn("_VIEW_RUNTIME_FACTORY", analyze_source)
        self.assertNotIn("_DetectFilterEngine", analyze_source)
        helper_source = app_source.split("def _analyze_detection_engine", 1)[1].split("\ndef ", 1)[0]
        self.assertIn('"yolo_style"', helper_source)
        self.assertIn('purpose="analyze"', helper_source)
        self.assertIn('task="detection"', helper_source)
        self.assertIn('model_version="station"', helper_source)
        self.assertNotIn("_VIEW_RUNTIME_FACTORY", helper_source)
        self.assertNotIn("_DetectFilterEngine", helper_source)
        video_source = app_source.split("def detect_video", 1)[1].split("\n@app.route", 1)[0]
        self.assertIn("_video_detection_engine", video_source)
        self.assertNotIn("load_detection_model", video_source)
        self.assertNotIn("_DetectFilterEngine", video_source)
        self.assertNotIn("_ANALYZE_RUNTIME_FACTORY", video_source)
        upload_source = app_source.split("def inspect_uploaded_video", 1)[1].split("\n@app.route", 1)[0]
        self.assertIn("return detect_video()", upload_source)
        self.assertNotIn("load_detection_model", upload_source)
        self.assertNotIn("_video_detection_engine", upload_source)
        video_helper = app_source.split("def _video_detection_engine", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("_VIEW_RUNTIME_FACTORY", video_helper)
        self.assertIn('"yolo_style"', video_helper)
        self.assertIn('purpose="view"', video_helper)
        self.assertIn('task="detection"', video_helper)
        self.assertIn('model_version="station"', video_helper)
        self.assertNotIn("_DetectFilterEngine", video_helper)
        parameters = inspect.signature(RuntimeFactory.resolve).parameters
        self.assertNotIn("confidence", parameters)
        self.assertIn("family_id", parameters)
        self.assertIn("purpose", parameters)

    def test_yolo_runtime_is_cached_by_adapter_and_absolute_path(self):
        engine = _Engine(skip_bolt_filters=True)
        other = _Engine(skip_bolt_filters=False)
        relative = "factory-not-a-real-weight.pt"
        absolute = os.path.abspath(relative)
        calls = []

        def loader(path):
            calls.append(path)
            return engine if path == relative else other

        factory = RuntimeFactory()
        with patch("runtime.yolo_compat._station_loader", side_effect=loader):
            first, failure = factory.resolve(
                "yolo_style", relative, purpose="analyze", camera_view="LHS",
                capabilities=("bounding_boxes", "classification"),
            )
            second, second_failure = factory.resolve(
                "yolo_style", absolute, purpose="view", camera_view="RHS",
                capabilities=("classification", "bounding_boxes"),
            )
        self.assertIsNone(failure)
        self.assertIsNone(second_failure)
        self.assertIsInstance(first, YoloCompatibilityRuntime)
        self.assertIs(second, first)
        self.assertEqual(calls, [relative])
        self.assertTrue(first.skip_bolt_filters)
        self.assertTrue(factory.contains("yolo_style", absolute))
        self.assertEqual(first.family_id, "yolo_style")

        plain = _Engine()
        with patch("runtime.yolo_compat._station_loader", return_value=plain):
            ultralytics_runtime, failed = factory.resolve("yolo_style", "/tmp/factory-ultra.pt", purpose="view")
        self.assertIsNone(failed)
        self.assertFalse(ultralytics_runtime.skip_bolt_filters)
        self.assertIsNot(ultralytics_runtime, first)

    def test_family_is_not_taken_from_the_filename(self):
        factory = RuntimeFactory()
        with patch("runtime.yolo_compat._station_loader") as loader:
            refused, failure = factory.resolve("dfine", "ws/lhs_best.pt", purpose="analyze")
            missing, missing_failure = factory.resolve("", "ws/dfine_best.pt", purpose="view")
            registry_runtime, registry_failure = factory.resolve(
                "yolo_style", "ws/lhs_best.pt", purpose="registry",
            )
        loader.assert_not_called()
        self.assertIsNone(refused)
        self.assertIsNone(missing)
        self.assertIsNone(registry_runtime)
        self.assertEqual(failure.status, "unsupported_family")
        self.assertEqual(missing_failure.status, "unsupported_family")
        self.assertEqual(registry_failure.status, "load_failed")
        self.assertIn("not available", registry_failure.error)
        for result in (failure, missing_failure, registry_failure):
            self.assertFalse(result.empty_success)
            self.assertNotIn("detections", result.as_dict())
            with self.assertRaises(ResultContractError):
                result.detections
        self.assertFalse(factory.contains("yolo_style", "ws/lhs_best.pt"))

    def test_different_configuration_does_not_reuse_or_evict(self):
        engine = _Engine(skip_bolt_filters=True)
        factory = RuntimeFactory()
        with patch("runtime.yolo_compat._station_loader", return_value=engine) as loader:
            runtime, failure = factory.resolve(
                "yolo_style", "/tmp/factory-config.pt", purpose="analyze", task="detection", model_version="station",
            )
            mismatched, mismatch = factory.resolve(
                "yolo_style", "/tmp/factory-config.pt", purpose="analyze", task="segmentation", model_version="station",
            )
        self.assertIsNone(failure)
        self.assertIsNone(mismatched)
        self.assertEqual(mismatch.status, "load_failed")
        self.assertIn("different configuration", mismatch.error)
        self.assertFalse(mismatch.empty_success)
        self.assertEqual(loader.call_count, 1)
        self.assertTrue(factory.contains("yolo_style", "/tmp/factory-config.pt"))
        self.assertEqual(runtime.status()["state"], "loaded")
        self.assertEqual(runtime.task, "detection")

    def test_failed_load_is_not_cached_and_retry_can_succeed(self):
        secret = "/home/careyu/secret/factory-missing.pt"
        engine = _Engine()
        calls = {"count": 0}

        def loader(path):
            calls["count"] += 1
            if calls["count"] == 1:
                raise FileNotFoundError(secret)
            return engine

        factory = RuntimeFactory()
        with patch("runtime.yolo_compat._station_loader", side_effect=loader):
            runtime, failed = factory.resolve("yolo_style", secret, purpose="analyze")
            self.assertIsNone(runtime)
            self.assertEqual(failed.status, "load_failed")
            self.assertNotIn("/home", failed.error)
            self.assertNotIn("factory-missing.pt", failed.error)
            self.assertFalse(factory.contains("yolo_style", secret))
            loaded, failure = factory.resolve("yolo_style", secret, purpose="analyze")
        self.assertIsNone(failure)
        self.assertIs(loaded._engine, engine)
        self.assertEqual(calls["count"], 2)
        self.assertTrue(factory.contains("yolo_style", secret))

    def test_close_and_unload_affect_only_the_addressed_runtime(self):
        left = _Engine(skip_bolt_filters=True)
        right = _Engine()
        engines = {"/tmp/factory-left.pt": left, "/tmp/factory-right.pt": right}
        factory = RuntimeFactory()
        with patch("runtime.yolo_compat._station_loader", side_effect=lambda path: engines[path]) as loader:
            lhs, _failure = factory.resolve("yolo_style", "/tmp/factory-left.pt", purpose="view")
            rhs, _failure = factory.resolve("yolo_style", "/tmp/factory-right.pt", purpose="view")
            factory.unload("yolo_style", "/tmp/factory-left.pt")
            self.assertEqual(lhs.status()["state"], "unloaded")
            self.assertFalse(factory.contains("yolo_style", "/tmp/factory-left.pt"))
            self.assertTrue(factory.contains("yolo_style", "/tmp/factory-right.pt"))
            again, _failure = factory.resolve("yolo_style", "/tmp/factory-right.pt", purpose="analyze")
            self.assertIs(again, rhs)
            rhs.close()
            self.assertFalse(factory.contains("yolo_style", "/tmp/factory-right.pt"))
            replaced, _failure = factory.resolve("yolo_style", "/tmp/factory-left.pt", purpose="view")
            self.assertIsNot(replaced, lhs)
            self.assertTrue(replaced.skip_bolt_filters)
            factory.close_all()
            self.assertFalse(factory.contains("yolo_style", "/tmp/factory-left.pt"))
            self.assertFalse(factory.contains("yolo_style", "/tmp/factory-right.pt"))
            self.assertEqual(loader.call_count, 3)

    def test_a_runtime_that_is_no_longer_loaded_is_not_returned_as_ready(self):
        engine = _Engine()
        factory = RuntimeFactory()
        with patch("runtime.yolo_compat._station_loader", return_value=engine) as loader:
            runtime, _failure = factory.resolve("yolo_style", "/tmp/factory-stale.pt", purpose="analyze")
            runtime._state = "failed"
            runtime._engine = None
            self.assertFalse(factory.contains("yolo_style", "/tmp/factory-stale.pt"))
            fresh, failure = factory.resolve("yolo_style", "/tmp/factory-stale.pt", purpose="analyze")
        self.assertIsNone(failure)
        self.assertIsNot(fresh, runtime)
        self.assertEqual(loader.call_count, 2)
        self.assertEqual(fresh.status()["state"], "loaded")

    def test_concurrent_resolve_reuses_one_load(self):
        entered = threading.Barrier(2)
        calls = []

        def loader(path):
            calls.append(path)
            time.sleep(0.05)
            return _Engine()

        factory = RuntimeFactory()
        results = []

        def resolve():
            entered.wait()
            runtime, failure = factory.resolve("yolo_style", "/tmp/factory-concurrent.pt", purpose="analyze")
            results.append((runtime, failure))

        with patch("runtime.yolo_compat._station_loader", side_effect=loader):
            threads = [threading.Thread(target=resolve), threading.Thread(target=resolve)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(len(calls), 1)
        self.assertIs(results[0][0], results[1][0])
        self.assertIsNone(results[0][1])
        self.assertIsNone(results[1][1])


if __name__ == "__main__":
    unittest.main()
