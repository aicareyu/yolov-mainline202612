"""Annotation details use the stored source, and unsaved boxes stay in the browser."""

import io
import os
import sqlite3
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-ui-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-ui-sim-")

import app
from annotation.store import save_mask_annotation
from app_config import sqlite_path

PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")


def _png(width=40, height=20):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (255, 255, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


class AnnotationUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during annotation UI tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Ui{uuid.uuid4().hex[:8]}", "description": "ui"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        dataset = self.client.post("/annotation/datasets", json={"name": "UI set", "view": "RHS"})
        self.dataset = dataset.get_json()["dataset"]
        image = self.client.post(
            f"/annotation/datasets/{self.dataset['dataset_id']}/images",
            data={"split": "train", "file": (io.BytesIO(_png()), "frame.png")},
            content_type="multipart/form-data",
        )
        self.image = image.get_json()["image"]

    def test_details_read_the_stored_source_field(self):
        self.assertNotIn("'Source: manual'", PAGE)
        self.assertIn("'Source: ' + (box.source == null ? '' : String(box.source))", PAGE)
        self.assertNotIn("polygon_json ? 'sam2'", PAGE)
        self.assertNotIn("mask_relative_path ? 'sam2'", PAGE)
        self.assertIn("source:'manual'", PAGE)
        manual = self.client.post(
            f"/annotation/images/{self.image['image_id']}/annotations",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.1},
        )
        self.assertEqual(manual.status_code, 200, manual.get_json())
        self.assertEqual(manual.get_json()["annotation"]["source"], "manual")
        self.assertIsNone(manual.get_json()["annotation"]["polygon_json"])
        mask = np.zeros((20, 40), dtype=np.uint8)
        mask[2:8, 4:12] = 1
        saved = save_mask_annotation(
            self.folder,
            self.project_id,
            self.image["image_id"],
            "present",
            [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
            {"bbox_cx": 0.25, "bbox_cy": 0.25, "bbox_width": 0.3, "bbox_height": 0.3},
            "accepted",
            {"positive_points": [{"x": 8, "y": 4}]},
            "sam2.1_hiera_base_plus",
            mask,
        )
        self.assertEqual(saved["source"], "sam2")
        database = self.folder / "tools" / "tool_001" / "annotations.db"
        before = database.read_bytes()
        listed = self.client.get(f"/annotation/images/{self.image['image_id']}/annotations")
        body = listed.get_json()
        self.assertEqual(listed.status_code, 200, body)
        sources = {row["annotation_id"]: row["source"] for row in body["annotations"]}
        self.assertEqual(sources[manual.get_json()["annotation"]["annotation_id"]], "manual")
        self.assertEqual(sources[saved["annotation_id"]], "sam2")
        self.assertEqual(database.read_bytes(), before)
        connection = sqlite3.connect(database)
        try:
            revisions = connection.execute("SELECT COUNT(*) FROM annotation_revisions").fetchone()[0]
        finally:
            connection.close()
        self.client.get(f"/annotation/images/{self.image['image_id']}/annotations")
        connection = sqlite3.connect(database)
        try:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM annotation_revisions").fetchone()[0], revisions)
        finally:
            connection.close()

    def test_unsaved_boxes_are_not_persisted_or_saved_on_navigation(self):
        self.assertIn('id="annUnsaved"', PAGE)
        self.assertIn("Discard unsaved boxes", PAGE)
        self.assertIn("function annHasUnsaved()", PAGE)
        self.assertIn("function annDatasetChanged(", PAGE)
        self.assertIn("annPromptDiscard('project'", PAGE)
        self.assertIn("annPromptDiscard('dataset'", PAGE)
        self.assertIn("annPromptDiscard('image'", PAGE)
        self.assertIn("beforeunload", PAGE)
        self.assertNotIn("localStorage.setItem('ann", PAGE)
        self.assertNotIn("sessionStorage", PAGE)
        self.assertIn("saved.annotations || []", PAGE)
        self.assertIn("unsaved in this browser", PAGE)
        self.assertIn("not saved", PAGE)
        database = self.folder / "tools" / "tool_001" / "annotations.db"
        before = database.read_bytes()
        page = self.client.get("/station")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Discard unsaved boxes", page.data)
        self.assertNotIn(b"'Source: manual'", page.data)
        listed = self.client.get(f"/annotation/images/{self.image['image_id']}/annotations").get_json()
        self.assertEqual(listed["annotations"], [])
        self.assertEqual(database.read_bytes(), before)
