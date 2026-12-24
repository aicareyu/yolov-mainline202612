"""Project-local manual annotations stay out of inspection storage."""

import hashlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-sim-")

import app
from annotation.store import AnnotationError, contained_path
from app_config import sqlite_path

RHS = ROOT / "datasets" / "rhs"
BOX = {"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.1}


def _png(width=40, height=20, color=(255, 255, 255)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        row = connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()
        return int(row[0])
    finally:
        connection.close()


class AnnotationStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rhs_hash = hashlib.sha256((RHS / "data.yaml").read_bytes()).hexdigest()
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        cls.assert_rhs = hashlib.sha256((RHS / "data.yaml").read_bytes()).hexdigest()
        if cls.assert_rhs != cls.rhs_hash:
            raise AssertionError("datasets/rhs/data.yaml changed during annotation tests")
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during annotation tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Ann{uuid.uuid4().hex[:8]}", "description": "annotation"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        folder = Path(app.projects_root) / self.project["name"]
        self.folder = folder
        self.project_bytes = (folder / "project.aieproj").read_bytes()
        self.dataset_bytes = (folder / "tools" / "tool_001" / "dataset.json").read_bytes()

    def tearDown(self):
        self.assertEqual((self.folder / "tools" / "tool_001" / "dataset.json").read_bytes(), self.dataset_bytes)

    def _dataset(self, name="RHS boxes", view="RHS"):
        response = self.client.post("/annotation/datasets", json={"name": name, "view": view})
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["dataset"]

    def _image(self, dataset_id, data=None, filename="frame.png", split="train"):
        payload = data if data is not None else _png()
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": split, "file": (io.BytesIO(payload), filename)},
            content_type="multipart/form-data",
        )
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["image"]

    def test_dataset_create_list_and_project_required(self):
        guest = app.app.test_client()
        self.assertEqual(guest.get("/annotation/datasets").status_code, 401)
        unsigned = app.app.test_client()
        unsigned.post("/auth/login", json={"username": "admin", "password": "admin123"})
        missing = unsigned.post("/annotation/datasets", json={"name": "Loose", "view": "RHS"})
        self.assertEqual(missing.status_code, 409)
        self.assertIn("Open a project", missing.get_json()["error"])
        dataset = self._dataset()
        self.assertEqual(dataset["view"], "RHS")
        self.assertEqual(dataset["classes"][0]["class_name"], "present")
        listed = self.client.get("/annotation/datasets").get_json()["datasets"]
        self.assertEqual([item["dataset_id"] for item in listed], [dataset["dataset_id"]])
        opened = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}").get_json()["dataset"]
        self.assertEqual(opened["name"], "RHS boxes")

    def test_image_registration_listing_and_duplicate_checksum(self):
        dataset = self._dataset()
        data = _png(30, 16, (10, 20, 30))
        image = self._image(dataset["dataset_id"], data, "bolt.png", "valid")
        self.assertEqual(image["width"], 30)
        self.assertEqual(image["height"], 16)
        self.assertEqual(image["split"], "valid")
        self.assertFalse(image["relative_image_path"].startswith("/"))
        self.assertNotIn("..", Path(image["relative_image_path"]).parts)
        listed = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/images").get_json()["images"]
        self.assertEqual(listed[0]["image_id"], image["image_id"])
        self.assertEqual(listed[0]["draft_count"], 0)
        again = self._image(dataset["dataset_id"], data, "bolt.png", "valid")
        self.assertTrue(again["duplicate"])
        self.assertEqual(again["image_id"], image["image_id"])
        self.assertEqual(len(self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/images").get_json()["images"]), 1)
        bad = self.client.post(
            f"/annotation/datasets/{dataset['dataset_id']}/images",
            data={"file": (io.BytesIO(b"not-an-image"), "notes.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad.status_code, 400)

    def test_annotation_lifecycle_and_reopen(self):
        dataset = self._dataset()
        image = self._image(dataset["dataset_id"])
        created = self.client.post(f"/annotation/images/{image['image_id']}/annotations", json=BOX)
        body = created.get_json()
        self.assertEqual(created.status_code, 200, body)
        annotation = body["annotation"]
        self.assertEqual(annotation["status"], "draft")
        self.assertEqual(annotation["source"], "manual")
        self.assertIsNone(annotation["polygon_json"])
        self.assertIsNone(annotation["mask_relative_path"])
        self.assertIsNone(annotation["model_version"])
        edited = self.client.put(
            f"/annotation/annotations/{annotation['annotation_id']}",
            json={"class_name": "present", "bbox_cx": 0.4, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        self.assertEqual(edited.status_code, 200, edited.get_json())
        self.assertEqual(edited.get_json()["annotation"]["bbox_cx"], 0.4)
        self.assertEqual(edited.get_json()["annotation"]["status"], "draft")
        accepted = self.client.post(f"/annotation/annotations/{annotation['annotation_id']}/accept")
        self.assertEqual(accepted.get_json()["annotation"]["status"], "accepted")
        reopened = self.client.get(f"/annotation/images/{image['image_id']}/annotations").get_json()["annotations"]
        self.assertEqual(reopened[0]["bbox_cx"], 0.4)
        self.assertEqual(reopened[0]["status"], "accepted")
        label = self.folder / "tools" / "tool_001" / "labels" / dataset["dataset_id"] / "frame.txt"
        self.assertIn("0 0.400000 0.400000 0.200000 0.200000", label.read_text(encoding="utf-8"))
        rejected = self.client.post(f"/annotation/annotations/{annotation['annotation_id']}/reject")
        self.assertEqual(rejected.get_json()["annotation"]["status"], "rejected")
        self.assertEqual(label.read_text(encoding="utf-8"), "")
        removed = self.client.delete(f"/annotation/annotations/{annotation['annotation_id']}")
        self.assertTrue(removed.get_json()["deleted"])
        self.assertEqual(self.client.get(f"/annotation/images/{image['image_id']}/annotations").get_json()["annotations"], [])
        database = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        try:
            actions = [row[0] for row in database.execute("SELECT action FROM annotation_revisions ORDER BY revision_id")]
        finally:
            database.close()
        self.assertEqual(actions, ["created", "edited", "accepted", "rejected", "deleted"])
        self.assertEqual((self.folder / "project.aieproj").read_bytes(), self.project_bytes)

    def test_box_validation_and_manual_only(self):
        dataset = self._dataset()
        image = self._image(dataset["dataset_id"])
        url = f"/annotation/images/{image['image_id']}/annotations"
        outside = dict(BOX, bbox_cx=0.05, bbox_width=0.2)
        self.assertEqual(self.client.post(url, json=outside).status_code, 400)
        self.assertEqual(self.client.post(url, json=dict(BOX, bbox_width=0)).status_code, 400)
        self.assertEqual(self.client.post(url, json=dict(BOX, bbox_cy=1.2)).status_code, 400)
        self.assertEqual(self.client.post(url, json=dict(BOX, source="sam2")).status_code, 400)
        self.assertEqual(self.client.post(url, json=dict(BOX, polygon_json="[[0,0]]")).status_code, 400)
        saved = self.client.post(url, json=BOX).get_json()["annotation"]
        self.assertEqual(saved["source"], "manual")

    def test_project_isolation_and_path_safety(self):
        dataset = self._dataset()
        image = self._image(dataset["dataset_id"], filename="../../datasets/rhs/train/images/evil.png")
        stored = (self.folder / image["relative_image_path"]).resolve()
        self.assertEqual(stored.parent.parent, (self.folder / "tools" / "tool_001" / "images").resolve())
        self.assertTrue(stored.is_file())
        with self.assertRaises(AnnotationError):
            contained_path(self.folder, "tools/tool_001/images/../../datasets/rhs/data.yaml")
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Other{uuid.uuid4().hex[:6]}", "description": "other"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/annotation/datasets/{dataset['dataset_id']}").status_code, 404)
        self.assertEqual(other.get(f"/annotation/images/{image['image_id']}").status_code, 404)
        self.assertEqual(other.get(f"/annotation/images/{image['image_id']}/file").status_code, 404)
        other_db = Path(app.projects_root) / created.get_json()["project"]["name"] / "tools" / "tool_001" / "annotations.db"
        if other_db.is_file():
            connection = sqlite3.connect(other_db)
            try:
                count = connection.execute("SELECT COUNT(*) FROM images").fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(count, 0)
        own = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        try:
            self.assertEqual(own.execute("SELECT COUNT(*) FROM images").fetchone()[0], 1)
        finally:
            own.close()
        results = sqlite3.connect(self.folder / "results" / "results.db")
        try:
            names = {row[0] for row in results.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            results.close()
        self.assertNotIn("annotations", names)
        self.assertTrue(self.client.get("/inspection/camera-map").get_json()["success"])

    def test_operator_can_read_and_cannot_change(self):
        dataset = self._dataset()
        operator = app.app.test_client()
        self.assertTrue(operator.post("/auth/login", json={"username": "operator", "password": "operator123"}).get_json()["success"])
        operator.post("/projects/open", json={"projectId": self.project_id})
        listed = operator.get("/annotation/datasets")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.get_json()["datasets"][0]["dataset_id"], dataset["dataset_id"])
        denied = operator.post("/annotation/datasets", json={"name": "Operator set", "view": "LHS"})
        self.assertEqual(denied.status_code, 403)
