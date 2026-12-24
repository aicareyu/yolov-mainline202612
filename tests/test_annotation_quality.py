"""Dataset quality review reads annotations and does not change them."""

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
from annotation.roboflow_import import source_tree_sha256
from annotation.store import save_mask_annotation
from app_config import sqlite_path

RHS = ROOT / "datasets" / "rhs"
PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")


def _jpeg(width, height, color=(30, 40, 50)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


class QualityReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_hash = source_tree_sha256(RHS)
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if source_tree_sha256(RHS) != cls.source_hash:
            raise AssertionError("datasets/rhs changed during quality review tests")
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during quality review tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Qual{uuid.uuid4().hex[:8]}", "description": "quality"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"

    def _dataset(self, name="Quality set"):
        response = self.client.post("/annotation/datasets", json={"name": name, "view": "RHS"})
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["dataset"]

    def _image(self, dataset_id, name, split, width=80, height=60, color=(30, 40, 50)):
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": split, "file": (io.BytesIO(_jpeg(width, height, color)), name)},
            content_type="multipart/form-data",
        )
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["image"]

    def _box(self, image_id, cx=0.5, cy=0.5, width=0.2, height=0.2, accept=True):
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

    def test_review_is_explicit_and_reports_counts(self):
        self.assertIn("Review dataset quality", PAGE)
        self.assertIn("if(name==='annotate'){ annRefresh(); annSamStatus(); }", PAGE)
        self.assertIn("annReviewOnly", PAGE)
        self.assertIn("function annStoredPolygon(", PAGE)
        self.assertNotIn("method:'POST'", PAGE[PAGE.index("async function annReviewImage"):PAGE.index("function annLeaveReview")])
        dataset = self._dataset()
        train = self._image(dataset["dataset_id"], "train.jpg", "train", color=(10, 20, 30))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", color=(20, 30, 40))
        test = self._image(dataset["dataset_id"], "test.jpg", "test", color=(30, 40, 50))
        capture = self._image(dataset["dataset_id"], "capture.jpg", "capture", color=(40, 50, 60))
        self._box(train["image_id"], 0.4, 0.4, 0.2, 0.2, accept=True)
        self._box(train["image_id"], 0.7, 0.3, 0.15, 0.15, accept=False)
        rejected = self._box(test["image_id"], 0.4, 0.4, 0.2, 0.2, accept=True)
        self.client.post(f"/annotation/annotations/{rejected['annotation_id']}/reject")
        self._box(capture["image_id"], 0.5, 0.5, 0.2, 0.2, accept=True)
        connection = sqlite3.connect(self.database)
        connection.execute(
            "INSERT INTO classes (dataset_id, class_id, class_name, created_at) VALUES (?, 2, 'bracket', '2026-12-16T00:00:00')",
            (dataset["dataset_id"],),
        )
        connection.commit()
        connection.close()
        before = self.database.read_bytes()
        preview = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/quality")
        body = preview.get_json()["review"]
        self.assertEqual(preview.status_code, 200, preview.get_json())
        self.assertFalse(body["written"])
        self.assertEqual(body["counts"]["images"], 4)
        self.assertEqual(body["counts"]["annotation_rows"], 4)
        self.assertEqual(body["counts"]["accepted"], 2)
        self.assertEqual(body["counts"]["draft"], 1)
        self.assertEqual(body["counts"]["rejected"], 1)
        self.assertEqual(body["counts"]["images_without_annotations"], 1)
        self.assertEqual(body["counts"]["images_with_accepted"], 2)
        self.assertEqual(body["splits"]["train"]["accepted"], 1)
        self.assertEqual(body["splits"]["train"]["draft"], 1)
        self.assertEqual(body["splits"]["valid"]["images"], 1)
        self.assertEqual(body["splits"]["valid"]["accepted"], 0)
        self.assertEqual(body["splits"]["test"]["rejected"], 1)
        self.assertEqual(body["splits"]["capture"]["accepted"], 1)
        present = next(item for item in body["classes"] if item["class_name"] == "present")
        self.assertEqual(present["class_id"], 0)
        self.assertEqual(present["accepted"], 2)
        self.assertEqual(present["draft"], 1)
        self.assertEqual(present["rejected"], 1)
        self.assertEqual(present["splits"]["train"]["draft"], 1)
        self.assertEqual(body["zero_accepted_classes"], [{"class_id": 2, "class_name": "bracket"}])
        self.assertEqual(body["sources"]["manual"]["status"]["accepted"], 2)
        self.assertEqual(body["sources"]["manual"]["splits"]["capture"]["accepted"], 1)
        self.assertEqual(body["sources"]["sam2"]["total"], 0)
        self.assertEqual(body["readiness"]["level"], "ready_with_warnings")
        self.assertIn("sufficient to train", body["readiness"]["reasons"][-1])
        self.assertFalse((self.folder / "tools" / "tool_001" / "reports").exists())
        self.assertEqual(self.database.read_bytes(), before)
        self.assertEqual(valid["filename"], "valid.jpg")

    def test_structural_problems_duplicates_and_overlap(self):
        dataset = self._dataset("Problems")
        bad = self._image(dataset["dataset_id"], "bad.jpg", "train", color=(11, 12, 13))
        outside = self._image(dataset["dataset_id"], "outside.jpg", "train", color=(21, 22, 23))
        dup = self._image(dataset["dataset_id"], "dup.jpg", "valid", color=(31, 32, 33))
        over = self._image(dataset["dataset_id"], "over.jpg", "test", color=(41, 42, 43))
        gone = self._image(dataset["dataset_id"], "gone.jpg", "capture", color=(51, 52, 53))
        small = self._image(dataset["dataset_id"], "small.jpg", "train", color=(61, 62, 63))
        large = self._image(dataset["dataset_id"], "large.jpg", "valid", color=(71, 72, 73))
        self._insert(bad["image_id"], bbox_width=0, bbox_height=0.2)
        self._insert(outside["image_id"], bbox_cx=1.2)
        self._insert(dup["image_id"], bbox_cx=0.4, bbox_cy=0.4)
        self._insert(dup["image_id"], bbox_cx=0.4, bbox_cy=0.4)
        self._insert(over["image_id"], bbox_cx=0.5, bbox_cy=0.5, bbox_width=0.4, bbox_height=0.4)
        self._insert(over["image_id"], bbox_cx=0.52, bbox_cy=0.5, bbox_width=0.4, bbox_height=0.4)
        self._insert(gone["image_id"])
        self._insert(small["image_id"], bbox_width=0.005, bbox_height=0.2)
        self._insert(large["image_id"], bbox_cx=0.5, bbox_cy=0.5, bbox_width=0.98, bbox_height=0.98)
        image_path = self.folder / gone["relative_image_path"]
        image_bytes = image_path.read_bytes()
        image_path.unlink()
        connection = sqlite3.connect(self.database)
        connection.execute(
            "UPDATE images SET relative_image_path = ? WHERE image_id = ?",
            ("../outside.jpg", outside["image_id"]),
        )
        connection.commit()
        before = connection.execute("SELECT annotation_id, bbox_width, source, status FROM annotations ORDER BY annotation_id").fetchall()
        connection.close()
        review = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/quality").get_json()["review"]
        codes = {item["code"] for item in review["issues"]}
        self.assertIn("non_positive", codes)
        self.assertIn("outside_bounds", codes)
        self.assertIn("invalid_reference", codes)
        self.assertIn("missing_image", codes)
        warning_codes = {item["code"] for item in review["warnings"]}
        self.assertIn("duplicate_geometry", warning_codes)
        self.assertIn("high_overlap", warning_codes)
        self.assertIn("extremely_small", warning_codes)
        self.assertIn("extremely_large", warning_codes)
        self.assertEqual(review["readiness"]["level"], "not_ready")
        connection = sqlite3.connect(self.database)
        after = connection.execute("SELECT annotation_id, bbox_width, source, status FROM annotations ORDER BY annotation_id").fetchall()
        connection.close()
        self.assertEqual(after, before)
        self.assertFalse(image_path.exists())
        self.assertGreater(len(image_bytes), 0)

    def test_sam2_empty_dataset_and_saved_reports(self):
        empty = self._dataset("Empty")
        empty_review = self.client.get(f"/annotation/datasets/{empty['dataset_id']}/quality").get_json()["review"]
        self.assertEqual(empty_review["counts"]["images"], 0)
        self.assertEqual(empty_review["counts"]["annotation_rows"], 0)
        self.assertEqual(empty_review["counts"]["deleted"], 0)
        self.assertEqual(empty_review["readiness"]["level"], "not_ready")
        dataset = self._dataset("SAM set")
        train = self._image(dataset["dataset_id"], "sam.jpg", "train", 40, 20, color=(12, 13, 14))
        valid = self._image(dataset["dataset_id"], "val.jpg", "valid", 40, 20, color=(22, 23, 24))
        test = self._image(dataset["dataset_id"], "hold.jpg", "test", 40, 20, color=(32, 33, 34))
        self._box(valid["image_id"], accept=True)
        self._box(test["image_id"], accept=True)
        mask = np.zeros((20, 40), dtype=np.uint8)
        mask[2:10, 4:16] = 1
        saved = save_mask_annotation(
            self.folder,
            self.project_id,
            train["image_id"],
            "present",
            [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5]],
            {"bbox_cx": 0.25, "bbox_cy": 0.3, "bbox_width": 0.3, "bbox_height": 0.4},
            "accepted",
            {"positive_points": [{"x": 8, "y": 4}]},
            "sam2.1_hiera_base_plus",
            mask,
        )
        self.assertEqual(saved["source"], "sam2")
        self._insert(train["image_id"], source="sam2", polygon_json=None, mask_relative_path=None, bbox_cx=0.7, bbox_cy=0.7)
        removed = self._box(train["image_id"], 0.3, 0.3, 0.1, 0.1, accept=True)
        deleted = self.client.delete(f"/annotation/annotations/{removed['annotation_id']}")
        self.assertEqual(deleted.status_code, 200, deleted.get_json())
        database_before = self.database.read_bytes()
        counted = sqlite3.connect(self.database)
        revisions = counted.execute("SELECT COUNT(*) FROM annotation_revisions").fetchone()[0]
        counted.close()
        review = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/quality").get_json()["review"]
        self.assertEqual(review["sam2"]["accepted"], 2)
        self.assertGreaterEqual(review["sam2"]["valid_polygons"], 1)
        self.assertGreaterEqual(review["sam2"]["valid_masks"], 1)
        self.assertEqual(review["sam2"]["without_usable_segmentation"], 1)
        self.assertEqual(review["sam2"]["needs_review"][0]["reason"].startswith("SAM2"), True)
        self.assertEqual(review["counts"]["deleted"], 1)
        self.assertEqual(review["sources"]["sam2"]["status"]["accepted"], 2)
        self.assertEqual(review["sources"]["manual"]["status"]["accepted"], 2)
        self.assertIn("manual review", " ".join(item["message"] for item in review["warnings"]))
        self.assertEqual(self.database.read_bytes(), database_before)
        connection = sqlite3.connect(self.database)
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM annotation_revisions").fetchone()[0], revisions)
        connection.close()
        labels = sorted((self.folder / "tools" / "tool_001" / "labels").rglob("*.txt"))
        label_bytes = [path.read_bytes() for path in labels]
        first = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/quality", json={"confirm": True})
        report = first.get_json()["report"]
        self.assertEqual(first.status_code, 200, first.get_json())
        self.assertTrue(report["written"])
        folder = self.folder / report["relative_dir"]
        self.assertTrue((folder / "quality_report.json").is_file())
        self.assertTrue((folder / "quality_report.html").is_file())
        saved_json = json.loads((folder / "quality_report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_json["dataset_name"], "SAM set")
        self.assertEqual(saved_json["counts"]["deleted"], 1)
        self.assertNotIn("/home", (folder / "quality_report.html").read_text(encoding="utf-8"))
        self.assertIn("Ready", (folder / "quality_report.html").read_text(encoding="utf-8"))
        second = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/quality", json={"confirm": True}).get_json()["report"]
        self.assertNotEqual(second["relative_dir"], report["relative_dir"])
        self.assertEqual((folder / "quality_report.json").read_bytes(), json.dumps(saved_json, indent=2).encode("utf-8"))
        self.assertEqual(self.database.read_bytes(), database_before)
        self.assertEqual([path.read_bytes() for path in labels], label_bytes)
        image_file = self.folder / train["relative_image_path"]
        original = image_file.read_bytes()
        overlay = self.client.get(f"/annotation/images/{train['image_id']}/file")
        listed = self.client.get(f"/annotation/images/{train['image_id']}/annotations")
        self.assertEqual(overlay.status_code, 200)
        overlay.get_data()
        overlay.close()
        self.assertEqual(listed.status_code, 200)
        self.assertTrue(any(row["source"] == "sam2" and row["polygon_json"] for row in listed.get_json()["annotations"]))
        self.assertEqual(image_file.read_bytes(), original)
        self.assertEqual(self.database.read_bytes(), database_before)
        guest = app.app.test_client()
        self.assertEqual(guest.get(f"/annotation/datasets/{dataset['dataset_id']}/quality").status_code, 401)
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Hide{uuid.uuid4().hex[:6]}", "description": "hide"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/annotation/datasets/{dataset['dataset_id']}/quality").status_code, 404)
        signed_out = app.app.test_client()
        signed_out.post("/auth/login", json={"username": "operator", "password": "operator123"})
        self.assertEqual(signed_out.get(f"/annotation/datasets/{dataset['dataset_id']}/quality").status_code, 409)
        denied = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/quality", json={"confirm": False})
        self.assertEqual(denied.status_code, 400)
        self.assertFalse((self.folder / "tools" / "tool_001" / "exports").exists())
