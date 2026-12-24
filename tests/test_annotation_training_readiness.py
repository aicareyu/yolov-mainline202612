"""Training readiness reads annotations and existing COCO files without changing them."""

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

PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")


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


class TrainingReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during training readiness tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Ready{uuid.uuid4().hex[:8]}", "description": "readiness"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"

    def _dataset(self, name):
        response = self.client.post("/annotation/datasets", json={"name": name, "view": "RHS"})
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["dataset"]

    def _image(self, dataset_id, name, split, color, width=40, height=20):
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": split, "file": (io.BytesIO(_jpeg(width, height, color)), name)},
            content_type="multipart/form-data",
        )
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["image"]

    def _box(self, image_id, cx=0.5, cy=0.4, width=0.2, height=0.1, accept=True):
        response = self.client.post(
            f"/annotation/images/{image_id}/annotations",
            json={"class_name": "present", "bbox_cx": cx, "bbox_cy": cy, "bbox_width": width, "bbox_height": height},
        )
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        annotation = body["annotation"]
        if accept:
            accepted = self.client.post(f"/annotation/annotations/{annotation['annotation_id']}/accept")
            self.assertEqual(accepted.status_code, 200, accepted.get_json())
            annotation = accepted.get_json()["annotation"]
        return annotation

    def _insert(self, image_id, **fields):
        values = {
            "annotation_id": str(uuid.uuid4()),
            "image_id": image_id,
            "class_id": 0,
            "class_name": "present",
            "bbox_cx": 0.5,
            "bbox_cy": 0.5,
            "bbox_width": 0.2,
            "bbox_height": 0.2,
            "polygon_json": None,
            "mask_relative_path": None,
            "status": "accepted",
            "source": "manual",
            "model_version": None,
            "prompt_json": None,
            "created_at": "2026-12-16T00:00:00",
            "updated_at": "2026-12-16T00:00:00",
        }
        values.update(fields)
        connection = sqlite3.connect(self.database)
        connection.execute(
            """
            INSERT INTO annotations (
                annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height,
                polygon_json, mask_relative_path, status, source, model_version, prompt_json, created_at, updated_at
            ) VALUES (
                :annotation_id, :image_id, :class_id, :class_name, :bbox_cx, :bbox_cy, :bbox_width, :bbox_height,
                :polygon_json, :mask_relative_path, :status, :source, :model_version, :prompt_json, :created_at, :updated_at
            )
            """,
            values,
        )
        connection.commit()
        connection.close()
        return values["annotation_id"]

    def _assessment(self):
        response = self.client.get("/annotation/training-readiness")
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["assessment"]

    def _by_name(self, assessment, name):
        return next(item for item in assessment["datasets"] if item["dataset_name"] == name)

    def test_inventory_counts_classes_and_sources(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        self.assertIn("Assess training readiness", PAGE)
        self.assertNotIn("annAssessTraining", screen)
        self.assertFalse(self.database.exists())
        empty = self._assessment()
        self.assertEqual(empty["dataset_count"], 0)
        self.assertEqual(empty["project_recommendation"]["level"], "not_suitable")
        self.assertFalse(self.database.exists())
        self.assertFalse((self.folder / "tools" / "tool_001" / "reports").exists())

        dataset = self._dataset("Counted")
        empty_dataset = self._dataset("Empty set")
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (11, 22, 33))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (21, 32, 43))
        test = self._image(dataset["dataset_id"], "test.jpg", "test", (31, 42, 53))
        self._image(dataset["dataset_id"], "capture.jpg", "capture", (41, 52, 63))
        accepted = self._box(train["image_id"])
        self._box(train["image_id"], cx=0.3, cy=0.3, width=0.2, height=0.2, accept=False)
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        rejected = self._box(test["image_id"], cx=0.5, cy=0.5, width=0.2, height=0.2)
        self.client.post(f"/annotation/annotations/{rejected['annotation_id']}/reject")
        removed = self._box(train["image_id"], cx=0.6, cy=0.4, width=0.1, height=0.1)
        self.client.delete(f"/annotation/annotations/{removed['annotation_id']}")
        connection = sqlite3.connect(self.database)
        connection.execute(
            "INSERT INTO classes (dataset_id, class_id, class_name, created_at) VALUES (?, 2, 'bracket', '2026-12-16T00:00:00')",
            (dataset["dataset_id"],),
        )
        connection.commit()
        connection.close()
        before = self.database.read_bytes()
        assessment = self._assessment()
        counted = self._by_name(assessment, "Counted")
        counts = counted["counts"]
        self.assertEqual(counts["images"], 4)
        self.assertEqual(counts["train_images"], 1)
        self.assertEqual(counts["validation_images"], 1)
        self.assertEqual(counts["test_images"], 1)
        self.assertEqual(counts["capture_images"], 1)
        self.assertEqual(counts["annotation_rows"], 4)
        self.assertEqual(counts["accepted"], 2)
        self.assertEqual(counts["draft"], 1)
        self.assertEqual(counts["rejected"], 1)
        self.assertEqual(counts["deleted"], 1)
        self.assertEqual(counts["images_with_no_accepted"], 2)
        self.assertEqual(counted["splits"]["train"]["accepted"], 1)
        self.assertEqual(counted["splits"]["train"]["draft"], 1)
        self.assertEqual(counted["splits"]["valid"]["accepted"], 1)
        self.assertEqual(counted["splits"]["test"]["rejected"], 1)
        present = next(item for item in counted["classes"] if item["class_name"] == "present")
        bracket = next(item for item in counted["classes"] if item["class_name"] == "bracket")
        self.assertEqual(present["class_id"], 0)
        self.assertEqual(present["accepted"], 2)
        self.assertEqual(present["draft"], 1)
        self.assertEqual(present["rejected"], 1)
        self.assertEqual(present["splits"]["train"]["draft"], 1)
        self.assertEqual(present["splits"]["valid"]["accepted"], 1)
        self.assertEqual(bracket["accepted"], 0)
        self.assertEqual(counted["zero_accepted_classes"], [{"class_id": 2, "class_name": "bracket"}])
        self.assertEqual(counted["sources"]["manual"]["status"]["accepted"], 2)
        self.assertEqual(counted["sources"]["manual"]["splits"]["train"]["accepted"], 1)
        self.assertEqual(counted["sources"]["sam2"]["total"], 0)
        self.assertEqual(counted["recommendation"]["level"], "suitable_after_corrections")
        self.assertIn(empty_dataset["dataset_id"], assessment["datasets_with_no_images"])
        self.assertIn(empty_dataset["dataset_id"], assessment["datasets_with_no_accepted"])
        self.assertEqual(assessment["recommendations"]["not_suitable"], 1)
        self.assertEqual(assessment["recommendations"]["suitable_after_corrections"], 1)
        self.assertIn("no dataset is selected automatically", assessment["selection"].lower())
        self.assertIn("sufficient to train", assessment["note"])
        self.assertEqual(self.database.read_bytes(), before)
        self.assertFalse((self.folder / "tools" / "tool_001" / "reports").exists())
        self.assertEqual(accepted["source"], "manual")

    def test_structural_problems_and_duplicate_geometry(self):
        dataset = self._dataset("Problems")
        train = self._image(dataset["dataset_id"], "bad-box.jpg", "train", (12, 23, 34))
        broken = self._image(dataset["dataset_id"], "bad-size.jpg", "train", (13, 24, 35))
        valid = self._image(dataset["dataset_id"], "overlap.jpg", "valid", (14, 25, 36))
        missing = self._image(dataset["dataset_id"], "gone.jpg", "test", (15, 26, 37))
        capture = self._image(dataset["dataset_id"], "outside.jpg", "capture", (16, 27, 38))
        box = self._box(train["image_id"])
        self._box(broken["image_id"], cx=0.5, cy=0.5, width=0.2, height=0.2)
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        self._insert(valid["image_id"], bbox_cx=1.2, bbox_cy=0.5, bbox_width=0.2, bbox_height=0.2)
        self._box(missing["image_id"], cx=0.5, cy=0.5, width=0.2, height=0.2)
        connection = sqlite3.connect(self.database)
        connection.execute("UPDATE annotations SET bbox_width = 0 WHERE annotation_id = ?", (box["annotation_id"],))
        connection.execute("UPDATE images SET width = 0 WHERE image_id = ?", (broken["image_id"],))
        connection.execute("UPDATE images SET relative_image_path = ? WHERE image_id = ?", ("../outside.jpg", capture["image_id"]))
        connection.execute(
            """
            INSERT INTO images (
                image_id, dataset_id, filename, relative_image_path, width, height, split, checksum, created_at
            ) VALUES (?, ?, 'overlap.jpg', ?, 40, 20, 'valid', ?, '2026-12-16T00:00:00')
            """,
            (str(uuid.uuid4()), dataset["dataset_id"], valid["relative_image_path"], uuid.uuid4().hex),
        )
        connection.commit()
        connection.close()
        self._insert(valid["image_id"], class_id=9, class_name="missing", bbox_cx=0.25, bbox_cy=0.25, bbox_width=0.2, bbox_height=0.2)
        (self.folder / missing["relative_image_path"]).unlink()
        assessment = self._by_name(self._assessment(), "Problems")
        codes = {item["code"] for item in assessment["errors"]}
        warning_codes = {item["code"] for item in assessment["warnings"]}
        self.assertIn("non_positive", codes)
        self.assertIn("outside_bounds", codes)
        self.assertIn("invalid_dimensions", codes)
        self.assertIn("missing_image", codes)
        self.assertIn("missing_class", codes)
        self.assertIn("duplicate_geometry", warning_codes)
        self.assertIn("duplicate_filename", warning_codes)
        self.assertIn("invalid_reference", warning_codes)
        self.assertEqual(assessment["recommendation"]["level"], "not_suitable")
        self.assertTrue((self.folder / missing["relative_image_path"]).exists() is False)

    def test_sam2_coco_consistency_and_saved_reports(self):
        dataset = self._dataset("Export set")
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (17, 28, 39))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (18, 29, 40))
        test = self._image(dataset["dataset_id"], "test.jpg", "test", (19, 30, 41))
        self._box(train["image_id"])
        self._box(train["image_id"], cx=0.3, cy=0.3, width=0.2, height=0.2)
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        self._box(test["image_id"], cx=0.45, cy=0.45, width=0.2, height=0.2)
        mask = np.zeros((train["height"], train["width"]), dtype=np.uint8)
        mask[2:8, 4:12] = 255
        saved = save_mask_annotation(
            self.folder,
            self.project_id,
            train["image_id"],
            "present",
            [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5], [0.1, 0.5]],
            {"bbox_cx": 0.25, "bbox_cy": 0.3, "bbox_width": 0.3, "bbox_height": 0.4},
            "accepted",
            {"positive_points": [{"x": 8, "y": 4}]},
            "sam2.1_hiera_base_plus",
            mask,
        )
        exported = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/coco", json={"confirm": True})
        self.assertEqual(exported.status_code, 200, exported.get_json())
        export_dir = self.folder / exported.get_json()["report"]["relative_dir"]
        export_bytes = (export_dir / "instances_train.json").read_bytes()
        database_before = self.database.read_bytes()
        ready = self._by_name(self._assessment(), "Export set")
        self.assertEqual(self.database.read_bytes(), database_before)
        self.assertEqual(len(ready["coco"]["exports"]), 1)
        self.assertTrue(ready["coco"]["exports"][0]["matches_current"])
        self.assertFalse(ready["coco"]["exports"][0]["outdated"])
        self.assertEqual(ready["sources"]["sam2"]["status"]["accepted"], 1)
        self.assertEqual(ready["sources"]["manual"]["status"]["accepted"], 4)
        self.assertEqual(ready["recommendation"]["level"], "suitable_for_preparation")
        self.assertEqual((export_dir / "instances_train.json").read_bytes(), export_bytes)

        edited = self.client.put(
            f"/annotation/annotations/{saved['annotation_id']}",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        self.assertEqual(edited.get_json()["annotation"]["source"], "sam2")
        self.assertEqual(edited.get_json()["annotation"]["polygon_json"], saved["polygon_json"])
        after_edit = self.database.read_bytes()
        changed = self._by_name(self._assessment(), "Export set")
        self.assertEqual(self.database.read_bytes(), after_edit)
        self.assertEqual(changed["sources"]["sam2"]["status"]["draft"], 1)
        self.assertEqual(changed["sam2_box_edits"][0]["annotation_id"], saved["annotation_id"])
        self.assertIn("polygon", changed["sam2_box_edits"][0]["message"])
        self.assertTrue(changed["coco"]["exports"][0]["outdated"])
        self.assertIn("annotation count", " ".join(changed["coco"]["exports"][0]["differences"]))
        self.assertEqual((export_dir / "instances_train.json").read_bytes(), export_bytes)
        self.assertEqual(changed["recommendation"]["level"], "suitable_after_corrections")

        revision_count = sqlite3.connect(self.database).execute("SELECT COUNT(*) FROM annotation_revisions").fetchone()[0]
        first_report = self.client.post("/annotation/training-readiness", json={"confirm": True})
        self.assertEqual(first_report.status_code, 200, first_report.get_json())
        first_dir = self.folder / first_report.get_json()["report"]["relative_dir"]
        first_bytes = (first_dir / "training_readiness.json").read_bytes()
        html_text = (first_dir / "training_readiness.html").read_text(encoding="utf-8")
        self.assertNotIn("/home", html_text)
        self.assertNotIn(str(self.folder), html_text)
        self.assertIn("Suitable", html_text)
        denied = self.client.post("/annotation/training-readiness", json={"confirm": False})
        self.assertEqual(denied.status_code, 400)
        second_report = self.client.post("/annotation/training-readiness", json={"confirm": True})
        second_dir = second_report.get_json()["report"]["relative_dir"]
        self.assertNotEqual(first_report.get_json()["report"]["relative_dir"], second_dir)
        self.assertEqual((first_dir / "training_readiness.json").read_bytes(), first_bytes)
        self.assertEqual(sqlite3.connect(self.database).execute("SELECT COUNT(*) FROM annotation_revisions").fetchone()[0], revision_count)
        self.assertEqual((export_dir / "instances_train.json").read_bytes(), export_bytes)

        guest = app.app.test_client()
        self.assertEqual(guest.get("/annotation/training-readiness").status_code, 401)
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Other{uuid.uuid4().hex[:6]}", "description": "other"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        hidden = other.get("/annotation/training-readiness").get_json()["assessment"]
        self.assertEqual(hidden["dataset_count"], 0)
        self.assertFalse(any(item["dataset_id"] == dataset["dataset_id"] for item in hidden["datasets"]))
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        self.assertEqual(operator.get("/annotation/training-readiness").status_code, 409)
