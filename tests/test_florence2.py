#!/usr/bin/env python3
"""Florence-2 new-part test cases (TC01–TC12). Production inspection is not modified here."""

import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ["ENABLE_FLORENCE_TEST"] = "true"
os.environ["FLORENCE2_MOCK"] = "1"

from florence2 import get_service, is_enabled, reset_service
from florence2.comparison import build_comparison
from florence2.config_loader import load_florence_config
from florence2.exceptions import FlorenceImageError, FlorenceInferenceError
from florence2.inference import run_task
from florence2.preprocessing import load_bgr_image
from florence2.result_parser import parse_florence_output
from florence2.visualization import draw_florence_detections


def _make_image(path, color=(40, 80, 120), size=(240, 320)):
    img = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    img[:] = color
    cv2.rectangle(img, (20, 20), (120, 100), (200, 200, 200), -1)
    cv2.imwrite(path, img)
    return path


class Florence2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_service()
        cls.svc = get_service()
        cls.tmpdir = tempfile.mkdtemp(prefix="f2test_")
        cls.img = _make_image(os.path.join(cls.tmpdir, "part_a.jpg"))
        cls.img_b = _make_image(os.path.join(cls.tmpdir, "part_b.jpg"), (10, 10, 10))
        cls.img_light = _make_image(os.path.join(cls.tmpdir, "part_light.jpg"), (220, 220, 220))
        cls.img_rot = _make_image(os.path.join(cls.tmpdir, "part_rot.jpg"), (80, 40, 10))
        rot = cv2.rotate(cv2.imread(cls.img_rot), cv2.ROTATE_90_CLOCKWISE)
        cv2.imwrite(cls.img_rot, rot)

    def test_tc01_model_loading(self):
        st = self.svc.load()
        self.assertTrue(st["loaded"])
        self.assertEqual(st["message"], "Model loaded successfully")
        self.assertIsNotNone(st["load_time_ms"])
        first = st["load_time_ms"]
        st2 = self.svc.load()
        self.assertTrue(st2["loaded"])
        self.assertEqual(st2["load_time_ms"], first)

    def test_tc02_gpu_inference_or_skip(self):
        try:
            import torch
            cuda = torch.cuda.is_available()
        except Exception:
            cuda = False
        self.svc.load()
        if not cuda:
            self.skipTest("NOT TESTED: CUDA/GPU not available in this environment")
        out = run_task(self.svc.loader, load_bgr_image(self.img), "od")
        self.assertIn("detections", out)

    def test_tc03_cpu_fallback(self):
        self.svc.load()
        self.assertEqual(self.svc.loader.device, "cpu")
        out = run_task(self.svc.loader, load_bgr_image(self.img), "caption")
        self.assertTrue(out.get("caption") or out.get("detections") is not None)

    def test_tc04_single_new_part_image(self):
        r = self.svc.run_test(self.img, part_id="new_part_001", camera_view="LHS")
        self.assertEqual(r["model"], "Florence-2")
        self.assertTrue(len(r["detections"]) >= 1)
        self.assertIn("bbox", r["detections"][0])
        self.assertTrue(r["experimental"])

    def test_tc05_multiple_images_same_part(self):
        batch = self.svc.run_batch([self.img, self.img_b], part_id="new_part_001")
        self.assertEqual(batch["summary"]["successful_runs"], 2)
        self.assertEqual(batch["summary"]["failed_runs"], 0)
        self.assertIsNotNone(batch["summary"]["average_inference_time_ms"])

    def test_tc06_different_orientations(self):
        r = self.svc.run_test(self.img_rot, part_id="new_part_001")
        self.assertGreaterEqual(len(r["detections"]), 1)

    def test_tc07_different_lighting(self):
        r = self.svc.run_test(self.img_light, part_id="new_part_001")
        self.assertGreaterEqual(len(r["detections"]), 1)

    def test_tc08_invalid_image(self):
        bad = os.path.join(self.tmpdir, "bad.txt")
        with open(bad, "w") as f:
            f.write("not an image")
        with self.assertRaises(FlorenceImageError):
            load_bgr_image(bad)
        with self.assertRaises(FlorenceImageError):
            load_bgr_image(os.path.join(self.tmpdir, "missing.jpg"))
        empty = os.path.join(self.tmpdir, "empty.jpg")
        open(empty, "wb").close()
        with self.assertRaises(FlorenceImageError):
            load_bgr_image(empty)

    def test_tc09_inference_failure(self):
        self.svc.load()

        class Boom:
            def generate(self, **kwargs):
                raise RuntimeError("simulated inference failure")

        old = self.svc.loader.model
        self.svc.loader.model = Boom()
        try:
            with self.assertRaises(FlorenceInferenceError):
                run_task(self.svc.loader, load_bgr_image(self.img), "od")
        finally:
            self.svc.loader.model = old

    def test_tc10_existing_inspection_when_disabled(self):
        os.environ["ENABLE_FLORENCE_TEST"] = "false"
        try:
            self.assertFalse(is_enabled())
            cfg = load_florence_config()
            self.assertFalse(cfg["enable_florence_test"])
            app_src = os.path.join(ROOT, "app.py")
            with open(app_src, encoding="utf-8") as f:
                src = f.read()
            self.assertIn("def inspect_frame_yolo(", src)
            self.assertIn("@app.route('/detect'", src)
            self.assertIn("inspect_frame_yolo(", src)
        finally:
            os.environ["ENABLE_FLORENCE_TEST"] = "true"

    def test_tc11_both_models_same_image(self):
        r = self.svc.run_test(
            self.img, compare_existing=True,
            yolo_payload={
                "detections": [{"bbox": [0.5, 0.5, 0.1, 0.1], "class": "Present", "checkpoint_id": 1}],
                "checkpoint_results": [{"id": 1, "current_status": "Present"}],
                "counts": {"RFQ Matched": 1},
                "verdict": "OK",
                "inference_time_ms": 12.0,
                "device": "cpu",
            },
        )
        self.assertIsNotNone(r.get("comparison"))
        self.assertTrue(r["comparison"]["rows"])
        cmp = build_comparison({"detections": [{"bbox": [0, 0, 1, 1]}], "verdict": "OK"}, r)
        self.assertEqual(cmp["existing_model"]["name"], "YOLO + ROI")

    def test_tc12_result_visualization(self):
        img = load_bgr_image(self.img)
        vis = draw_florence_detections(img, [{"label": "bolt", "bbox": [10, 10, 80, 80], "confidence": 0.9}])
        self.assertEqual(vis.shape, img.shape)
        self.assertFalse(np.array_equal(vis, img))
        parsed = parse_florence_output(
            {"<OD>": {"bboxes": [[1, 2, 30, 40]], "labels": ["component"]}}, 100, 80)
        self.assertEqual(parsed["detections"][0]["label"], "component")
        unexpected = parse_florence_output("plain caption", 10, 10)
        self.assertEqual(unexpected["caption"], "plain caption")

    def test_parser_rejects_none(self):
        from florence2.exceptions import FlorenceInferenceError as E
        with self.assertRaises(E):
            parse_florence_output(None, 10, 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
