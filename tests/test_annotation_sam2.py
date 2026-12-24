"""SAM 2.1 annotation preview. The model is mocked and is not used for inspection."""

import io
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="sam-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="sam-sim-")

import app
from annotation.sam2_engine.lifecycle import engine
from app_config import sqlite_path

PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")


def _png(width=40, height=20):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (240, 240, 240)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakePredictor:
    def __init__(self):
        self.calls = 0

    def predict(self, image, prompts):
        self.calls += 1
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=bool)
        mask[4:14, 6:22] = True
        return np.asarray([mask]), np.asarray([0.91])


class AnnotationSam2Tests(unittest.TestCase):
    def setUp(self):
        engine.reset_for_tests()
        self.checkpoint = Path(tempfile.mkdtemp(prefix="sam-ckpt-")) / "sam2.1_hiera_base_plus.pt"
        engine.checkpoint_path = self.checkpoint
        engine.idle_limit = 300
        self.factory_calls = 0
        self.predictor = FakePredictor()

        def factory(path):
            self.factory_calls += 1
            time.sleep(0.05)
            return self.predictor

        engine.factory = factory
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Sam{uuid.uuid4().hex[:8]}", "description": "sam"})
        self.project = created.get_json()["project"]
        self.client.post("/projects/open", json={"projectId": self.project["projectId"]})
        self.folder = Path(app.projects_root) / self.project["name"]
        dataset = self.client.post("/annotation/datasets", json={"name": "SAM view", "view": "RHS"})
        self.dataset = dataset.get_json()["dataset"]
        image = self.client.post(
            f"/annotation/datasets/{self.dataset['dataset_id']}/images",
            data={"split": "capture", "file": (io.BytesIO(_png()), "frame.png")},
            content_type="multipart/form-data",
        )
        self.image = image.get_json()["image"]
        self.station_before = sqlite3.connect(sqlite_path).execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0]

    def tearDown(self):
        engine.reset_for_tests()
        connection = sqlite3.connect(sqlite_path)
        try:
            self.assertEqual(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0], self.station_before)
        finally:
            connection.close()

    def _ready(self):
        self.checkpoint.write_bytes(b"not-a-real-checkpoint")

    def test_missing_checkpoint_and_package_failure_keep_manual_boxes(self):
        missing = self.client.post("/annotation/sam2/load")
        body = missing.get_json()
        self.assertEqual(missing.status_code, 200, body)
        self.assertEqual(body["sam2"]["state"], "failed")
        self.assertIn("checkpoint", body["sam2"]["error"].lower())
        self.assertEqual(self.factory_calls, 0)
        def broken(path):
            raise ImportError("sam2 is not installed")

        engine.factory = broken
        self._ready()
        failed = self.client.post("/annotation/sam2/load").get_json()["sam2"]
        self.assertEqual(failed["state"], "failed")
        self.assertIn("Manual box annotation", failed["error"])
        manual = self.client.post(
            f"/annotation/images/{self.image['image_id']}/annotations",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        self.assertEqual(manual.status_code, 200, manual.get_json())
        self.assertEqual(manual.get_json()["annotation"]["source"], "manual")
        self.assertIn('id="annDrawBtn"', PAGE)
        self.assertIn("annSegment()", PAGE)

    def test_load_once_unload_and_idle(self):
        self._ready()
        first = self.client.post("/annotation/sam2/load").get_json()["sam2"]
        second = self.client.post("/annotation/sam2/load").get_json()["sam2"]
        self.assertEqual(first["state"], "ready")
        self.assertEqual(second["state"], "ready")
        self.assertEqual(self.factory_calls, 1)
        self.assertEqual(first["model_version"], "sam2.1_hiera_base_plus")
        engine.unload()
        threads = [threading.Thread(target=engine.load) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(self.factory_calls, 2)
        unloaded = self.client.post("/annotation/sam2/unload").get_json()["sam2"]
        self.assertEqual(unloaded["state"], "unloaded")
        self._ready()
        engine.load()
        engine.idle_limit = 1
        engine._last_used = time.monotonic() - 5
        self.assertEqual(engine.status()["state"], "unloaded")

    def test_predict_accept_reject_and_isolation(self):
        self._ready()
        bad_point = self.client.post(
            f"/annotation/images/{self.image['image_id']}/sam2/predict",
            json={"positive_points": [{"x": -1, "y": 2}]},
        )
        self.assertEqual(bad_point.status_code, 400)
        bad_box = self.client.post(
            f"/annotation/images/{self.image['image_id']}/sam2/predict",
            json={"box": {"x1": 30, "y1": 5, "x2": 10, "y2": 15}},
        )
        self.assertEqual(bad_box.status_code, 400)
        outside = self.client.post(
            f"/annotation/images/{self.image['image_id']}/sam2/predict",
            json={"box": {"x1": 0, "y1": 0, "x2": 80, "y2": 10}},
        )
        self.assertEqual(outside.status_code, 400)
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Hide{uuid.uuid4().hex[:6]}", "description": "hide"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        self.assertEqual(other.post(f"/annotation/images/{self.image['image_id']}/sam2/predict", json={"positive_points": [{"x": 8, "y": 6}]}).status_code, 404)
        predicted = self.client.post(
            f"/annotation/images/{self.image['image_id']}/sam2/predict",
            json={"positive_points": [{"x": 10, "y": 8}], "negative_points": [{"x": 1, "y": 1}]},
        )
        body = predicted.get_json()
        self.assertEqual(predicted.status_code, 200, body)
        candidate = body["candidates"][0]
        for key in ("candidate_id", "score", "bbox", "polygon", "image_width", "image_height", "model_version", "checkpoint"):
            self.assertIn(key, candidate)
        self.assertEqual(body["image_width"], 40)
        self.assertEqual(body["image_height"], 20)
        self.assertGreaterEqual(len(candidate["polygon"]), 3)
        self.assertEqual(self.client.get(f"/annotation/images/{self.image['image_id']}/annotations").get_json()["annotations"], [])
        accepted = self.client.post(
            f"/annotation/images/{self.image['image_id']}/sam2/accept",
            json={"candidate_id": candidate["candidate_id"], "class_name": "present"},
        )
        saved = accepted.get_json()["annotation"]
        self.assertEqual(accepted.status_code, 200, accepted.get_json())
        self.assertEqual(saved["source"], "sam2")
        self.assertEqual(saved["status"], "draft")
        self.assertEqual(saved["model_version"], "sam2.1_hiera_base_plus")
        self.assertIsNotNone(saved["polygon_json"])
        self.assertTrue((self.folder / saved["mask_relative_path"]).is_file())
        self.assertNotIn("..", Path(saved["mask_relative_path"]).parts)
        again = self.client.post(
            f"/annotation/images/{self.image['image_id']}/sam2/predict",
            json={"box": {"x1": 4, "y1": 4, "x2": 20, "y2": 16}},
        )
        rejected = self.client.post(
            f"/annotation/images/{self.image['image_id']}/sam2/reject",
            json={"candidate_id": again.get_json()["candidates"][0]["candidate_id"], "class_name": "present"},
        )
        self.assertEqual(rejected.get_json()["annotation"]["status"], "rejected")
        rows = self.client.get(f"/annotation/images/{self.image['image_id']}/annotations").get_json()["annotations"]
        kept = next(row for row in rows if row["annotation_id"] == saved["annotation_id"])
        self.assertEqual(kept["status"], "draft")
        self.assertEqual(kept["bbox_cx"], saved["bbox_cx"])
        database = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        try:
            actions = [row[0] for row in database.execute("SELECT action FROM annotation_revisions ORDER BY revision_id")]
        finally:
            database.close()
        self.assertEqual(actions, ["created", "rejected"])
        results = sqlite3.connect(self.folder / "results" / "results.db")
        try:
            names = {row[0] for row in results.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            results.close()
        self.assertNotIn("annotations", names)
        self.assertTrue(self.client.get("/inspection/camera-map").get_json()["success"])
        manual = self.client.post(
            f"/annotation/images/{self.image['image_id']}/annotations",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2, "source": "sam2"},
        )
        self.assertEqual(manual.status_code, 400)
