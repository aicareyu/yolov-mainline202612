"""Editing a box keeps the stored source and segmentation record."""

import io
import json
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
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-sim-")

import app
from annotation.store import save_mask_annotation
from app_config import sqlite_path


def _jpeg(width, height, color):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


class AnnotationLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during lifecycle tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Life{uuid.uuid4().hex[:8]}", "description": "lifecycle"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"

    def _dataset(self):
        response = self.client.post("/annotation/datasets", json={"name": "Lifecycle set", "view": "RHS"})
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["dataset"]

    def _image(self, dataset_id, color):
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": "train", "file": (io.BytesIO(_jpeg(40, 20, color)), f"{color[0]}.jpg")},
            content_type="multipart/form-data",
        )
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["image"]

    def _sam2(self, image):
        mask = np.zeros((image["height"], image["width"]), dtype=np.uint8)
        mask[2:8, 4:12] = 255
        polygon = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5], [0.1, 0.5]]
        return save_mask_annotation(
            self.folder,
            self.project_id,
            image["image_id"],
            "present",
            polygon,
            {"bbox_cx": 0.25, "bbox_cy": 0.3, "bbox_width": 0.3, "bbox_height": 0.4},
            "accepted",
            {"positive_points": [{"x": 8, "y": 4}]},
            "sam2.1_hiera_base_plus",
            mask,
        )

    def _records(self, annotation_id):
        connection = sqlite3.connect(self.database)
        connection.row_factory = sqlite3.Row
        try:
            row = connection.execute(
                "SELECT * FROM annotations WHERE annotation_id = ?",
                (annotation_id,),
            ).fetchone()
            revisions = connection.execute(
                """
                SELECT revision_id, action, payload_json, created_at
                FROM annotation_revisions WHERE annotation_id = ? ORDER BY revision_id
                """,
                (annotation_id,),
            ).fetchall()
            return dict(row), [dict(item) for item in revisions]
        finally:
            connection.close()

    def _snapshot(self):
        connection = sqlite3.connect(self.database)
        try:
            annotations = connection.execute("SELECT * FROM annotations ORDER BY annotation_id").fetchall()
            revisions = connection.execute(
                "SELECT revision_id, annotation_id, action, payload_json, created_at FROM annotation_revisions ORDER BY revision_id"
            ).fetchall()
        finally:
            connection.close()
        return annotations, revisions

    def test_editing_preserves_sam2_and_manual_source(self):
        dataset = self._dataset()
        image = self._image(dataset["dataset_id"], (20, 30, 40))
        saved = self._sam2(image)
        mask_bytes = (self.folder / saved["mask_relative_path"]).read_bytes()
        edited = self.client.put(
            f"/annotation/annotations/{saved['annotation_id']}",
            json={
                "class_name": "present",
                "bbox_cx": 0.5,
                "bbox_cy": 0.5,
                "bbox_width": 0.2,
                "bbox_height": 0.2,
                "source": "sam2",
            },
        )
        body = edited.get_json()["annotation"]
        self.assertEqual(edited.status_code, 200, edited.get_json())
        self.assertEqual(body["source"], "sam2")
        self.assertEqual(body["status"], "draft")
        self.assertEqual(body["bbox_cx"], 0.5)
        self.assertEqual(body["polygon_json"], saved["polygon_json"])
        self.assertEqual(body["mask_relative_path"], saved["mask_relative_path"])
        self.assertEqual(body["model_version"], "sam2.1_hiera_base_plus")
        self.assertEqual(body["prompt_json"], saved["prompt_json"])
        self.assertEqual((self.folder / saved["mask_relative_path"]).read_bytes(), mask_bytes)

        manual = self.client.post(
            f"/annotation/images/{image['image_id']}/annotations",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        manual_id = manual.get_json()["annotation"]["annotation_id"]
        changed = self.client.put(
            f"/annotation/annotations/{manual_id}",
            json={"class_name": "present", "bbox_cx": 0.45, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        manual_body = changed.get_json()["annotation"]
        self.assertEqual(changed.status_code, 200, changed.get_json())
        self.assertEqual(manual_body["source"], "manual")
        self.assertIsNone(manual_body["polygon_json"])
        self.assertIsNone(manual_body["mask_relative_path"])
        self.assertIsNone(manual_body["model_version"])
        self.assertIsNone(manual_body["prompt_json"])

    def test_revisions_accept_and_reject_keep_the_stored_source(self):
        dataset = self._dataset()
        image = self._image(dataset["dataset_id"], (50, 60, 70))
        saved = self._sam2(image)
        _row, created = self._records(saved["annotation_id"])
        self.assertEqual([item["action"] for item in created], ["created"])
        created_payload = created[0]["payload_json"]
        self.assertEqual(json.loads(created_payload)["source"], "sam2")
        edited = self.client.put(
            f"/annotation/annotations/{saved['annotation_id']}",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        self.assertEqual(edited.status_code, 200, edited.get_json())
        accepted = self.client.post(f"/annotation/annotations/{saved['annotation_id']}/accept")
        rejected = self.client.post(f"/annotation/annotations/{saved['annotation_id']}/reject")
        self.assertEqual(accepted.get_json()["annotation"]["source"], "sam2")
        self.assertEqual(rejected.get_json()["annotation"]["source"], "sam2")
        self.assertEqual(rejected.get_json()["annotation"]["polygon_json"], saved["polygon_json"])
        self.assertEqual(rejected.get_json()["annotation"]["mask_relative_path"], saved["mask_relative_path"])
        row, revisions = self._records(saved["annotation_id"])
        self.assertEqual(row["source"], "sam2")
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(row["bbox_cx"], 0.5)
        self.assertEqual([item["action"] for item in revisions], ["created", "edited", "accepted", "rejected"])
        self.assertEqual(revisions[0]["payload_json"], created_payload)
        self.assertEqual(revisions[0]["created_at"], created[0]["created_at"])
        for item in revisions:
            payload = json.loads(item["payload_json"])
            self.assertEqual(payload["source"], "sam2")
            self.assertEqual(payload["polygon_json"], saved["polygon_json"])
            self.assertEqual(payload["mask_relative_path"], saved["mask_relative_path"])
            self.assertEqual(payload["model_version"], "sam2.1_hiera_base_plus")
        self.assertEqual(json.loads(revisions[0]["payload_json"])["bbox_cx"], saved["bbox_cx"])
        self.assertEqual(json.loads(revisions[1]["payload_json"])["bbox_cx"], 0.5)

        manual = self.client.post(
            f"/annotation/images/{image['image_id']}/annotations",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.2},
        ).get_json()["annotation"]
        self.client.put(
            f"/annotation/annotations/{manual['annotation_id']}",
            json={"class_name": "present", "bbox_cx": 0.42, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        self.client.post(f"/annotation/annotations/{manual['annotation_id']}/accept")
        self.client.post(f"/annotation/annotations/{manual['annotation_id']}/reject")
        _row, manual_revisions = self._records(manual["annotation_id"])
        self.assertEqual([item["action"] for item in manual_revisions], ["created", "edited", "accepted", "rejected"])
        self.assertTrue(all(json.loads(item["payload_json"])["source"] == "manual" for item in manual_revisions))

    def test_failed_update_leaves_the_record_unchanged(self):
        dataset = self._dataset()
        image = self._image(dataset["dataset_id"], (80, 90, 100))
        saved = self._sam2(image)
        before = self._snapshot()
        attempts = [
            {"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0, "bbox_height": 0.2},
            {"class_name": "present", "bbox_cx": 1.4, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2},
            {"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2, "source": "manual"},
            {"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2, "polygon": [[0, 0], [1, 0], [1, 1]]},
            {"class_name": "absent", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2},
        ]
        for payload in attempts:
            response = self.client.put(f"/annotation/annotations/{saved['annotation_id']}", json=payload)
            self.assertEqual(response.status_code, 400, response.get_json())
            self.assertEqual(self._snapshot(), before)
        row, _revisions = self._records(saved["annotation_id"])
        self.assertEqual(row["source"], "sam2")
        self.assertEqual(row["status"], "accepted")
        self.assertEqual(row["bbox_cx"], saved["bbox_cx"])
        self.assertEqual(row["polygon_json"], saved["polygon_json"])
        self.assertTrue((self.folder / saved["mask_relative_path"]).is_file())

    def test_coco_and_quality_review_follow_the_stored_source(self):
        dataset = self._dataset()
        image = self._image(dataset["dataset_id"], (110, 120, 130))
        saved = self._sam2(image)
        manual = self.client.post(
            f"/annotation/images/{image['image_id']}/annotations",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.2},
        ).get_json()["annotation"]
        preview = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/coco/preview").get_json()["preview"]
        self.assertEqual(preview["exported_annotations"], 1)
        self.assertEqual(preview["excluded_draft"], 1)
        self.assertEqual(preview["segmentation"]["polygon"], 1)

        edited = self.client.put(
            f"/annotation/annotations/{saved['annotation_id']}",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        self.assertEqual(edited.get_json()["annotation"]["source"], "sam2")
        held = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/coco/preview").get_json()["preview"]
        self.assertEqual(held["exported_annotations"], 0)
        self.assertEqual(held["excluded_draft"], 2)
        self.assertEqual(held["written"], False)

        review = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/quality").get_json()["review"]
        self.assertEqual(review["sources"]["sam2"]["status"]["draft"], 1)
        self.assertEqual(review["sources"]["sam2"]["status"]["accepted"], 0)
        self.assertEqual(review["sources"]["manual"]["status"]["draft"], 1)
        self.assertFalse(review["written"])

        accepted = self.client.post(f"/annotation/annotations/{saved['annotation_id']}/accept")
        self.assertEqual(accepted.get_json()["annotation"]["source"], "sam2")
        self.assertEqual(accepted.get_json()["annotation"]["polygon_json"], saved["polygon_json"])
        exported = self.client.post(
            f"/annotation/datasets/{dataset['dataset_id']}/coco",
            json={"confirm": True},
        ).get_json()["report"]
        document = json.loads((self.folder / exported["relative_dir"] / "instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual(len(document["annotations"]), 1)
        self.assertIn("segmentation", document["annotations"][0])
        self.assertGreaterEqual(len(document["annotations"][0]["segmentation"][0]), 6)

        first = self.client.post(
            f"/annotation/datasets/{dataset['dataset_id']}/quality",
            json={"confirm": True},
        ).get_json()["report"]
        first_path = self.folder / first["relative_dir"] / "quality_report.json"
        first_bytes = first_path.read_bytes()
        self.client.put(
            f"/annotation/annotations/{manual['annotation_id']}",
            json={"class_name": "present", "bbox_cx": 0.42, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        second = self.client.post(
            f"/annotation/datasets/{dataset['dataset_id']}/quality",
            json={"confirm": True},
        ).get_json()["report"]
        self.assertNotEqual(first["relative_dir"], second["relative_dir"])
        self.assertEqual(first_path.read_bytes(), first_bytes)
        second_report = json.loads((self.folder / second["relative_dir"] / "quality_report.json").read_text(encoding="utf-8"))
        self.assertEqual(second_report["sources"]["sam2"]["status"]["accepted"], 1)
        self.assertEqual(second_report["sources"]["manual"]["total"], 1)
        self.assertEqual(json.loads(first_bytes)["sources"]["sam2"]["status"]["accepted"], 1)
