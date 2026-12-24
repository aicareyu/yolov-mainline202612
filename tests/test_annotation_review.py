"""Annotation review loads drafts, flags audit findings, and keeps source files unchanged."""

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
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-review-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-review-sim-")

import app
from annotation.roboflow_import import source_tree_sha256
from app_config import sqlite_path

RHS = ROOT / "datasets" / "rhs"
PILOT = ROOT / "projects" / "RHS - 640px Roboflow Pilot"
PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")
BOX = {"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.1}
SMALL = {
    "class_name": "present",
    "bbox_cx": 0.1,
    "bbox_cy": 0.24765625,
    "bbox_width": 0.00546875,
    "bbox_height": 0.01015625,
}
OVERLAP_A = {"class_name": "present", "bbox_cx": 0.40, "bbox_cy": 0.40, "bbox_width": 0.20, "bbox_height": 0.20}
OVERLAP_B = {"class_name": "present", "bbox_cx": 0.48, "bbox_cy": 0.40, "bbox_width": 0.20, "bbox_height": 0.20}


def _jpeg(width=640, height=640, color=(20, 40, 60)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


def _file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AnnotationReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_hash = source_tree_sha256(RHS)
        cls.station_before = _station_max()
        cls.pilot_db = PILOT / "tools" / "tool_001" / "annotations.db"
        cls.pilot_hash = _file_sha(cls.pilot_db) if cls.pilot_db.is_file() else None
        cls.pilot_opened = None
        project_file = PILOT / "project.aieproj"
        if project_file.is_file():
            cls.pilot_opened = project_file.read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        if source_tree_sha256(RHS) != cls.source_hash:
            raise AssertionError("datasets/rhs changed during annotation review tests")
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during annotation review tests")
        if cls.pilot_hash is not None and _file_sha(cls.pilot_db) != cls.pilot_hash:
            raise AssertionError("RHS pilot annotations changed during annotation review tests")
        project_file = PILOT / "project.aieproj"
        if cls.pilot_opened is not None and project_file.read_text(encoding="utf-8") != cls.pilot_opened:
            raise AssertionError("RHS pilot project file changed during annotation review tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Rev{uuid.uuid4().hex[:8]}", "description": "review"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        dataset = self.client.post("/annotation/datasets", json={"name": "Review set", "view": "RHS"})
        self.dataset = dataset.get_json()["dataset"]
        image = self.client.post(
            f"/annotation/datasets/{self.dataset['dataset_id']}/images",
            data={"split": "train", "file": (io.BytesIO(_jpeg()), "review.jpg")},
            content_type="multipart/form-data",
        )
        self.image = image.get_json()["image"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"

    def _create(self, payload):
        response = self.client.post(
            f"/annotation/images/{self.image['image_id']}/annotations",
            json=payload,
        )
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        return body["annotation"]

    def test_draft_annotations_load_with_rendering_fields(self):
        draft = self._create(BOX)
        self.assertEqual(draft["status"], "draft")
        self.assertEqual(draft["source"], "manual")
        listed = self.client.get(f"/annotation/images/{self.image['image_id']}/annotations")
        body = listed.get_json()
        self.assertEqual(listed.status_code, 200, body)
        self.assertEqual(len(body["annotations"]), 1)
        row = body["annotations"][0]
        self.assertEqual(row["annotation_id"], draft["annotation_id"])
        self.assertEqual(row["status"], "draft")
        self.assertEqual(row["class_name"], "present")
        for key in ("bbox_cx", "bbox_cy", "bbox_width", "bbox_height"):
            self.assertEqual(row[key], BOX[key])
        image = self.client.get(f"/annotation/images/{self.image['image_id']}").get_json()["image"]
        self.assertEqual(image["width"], 640)
        self.assertEqual(image["height"], 640)
        images = self.client.get(f"/annotation/datasets/{self.dataset['dataset_id']}/images").get_json()["images"]
        self.assertEqual(images[0]["draft_count"], 1)
        self.assertEqual(images[0]["accepted_count"], 0)
        self.assertIn("(box.bbox_cx - box.bbox_width / 2) * annImage.naturalWidth", PAGE)
        self.assertIn("box.status === 'accepted' ? '#16a34a' : (box.status === 'rejected' ? '#dc2626' : '#f59e0b')", PAGE)
        self.assertIn("Class: ' + (box.class_name || 'present')", PAGE)
        self.assertIn("'Status: ' + (local ? 'unsaved' : box.status)", PAGE)
        self.assertIn("pixel width", PAGE)
        self.assertIn("function annSelectBox(", PAGE)
        self.assertIn("function annHitBox(", PAGE)
        self.assertIn("function annSetFilter(", PAGE)
        self.assertIn("data-ann-filter=\"small\"", PAGE)
        self.assertIn("data-ann-filter=\"overlap\"", PAGE)
        self.assertIn("Previous image", PAGE)
        self.assertIn("Zoom to box", PAGE)

    def test_review_flags_mark_small_and_partial_overlap_without_changing_status(self):
        small = self._create(SMALL)
        left = self._create(OVERLAP_A)
        right = self._create(OVERLAP_B)
        before = self.database.read_bytes()
        response = self.client.get(f"/annotation/datasets/{self.dataset['dataset_id']}/review-flags")
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        review = body["review"]
        self.assertEqual(review["counts"]["draft"], 3)
        self.assertEqual(review["counts"]["accepted"], 0)
        self.assertEqual(review["counts"]["small"], 1)
        self.assertEqual(review["counts"]["overlap_pairs"], 1)
        flags = {item["annotation_id"]: item for item in review["annotations"]}
        self.assertTrue(flags[small["annotation_id"]]["small"])
        self.assertFalse(flags[left["annotation_id"]]["small"])
        self.assertTrue(flags[left["annotation_id"]]["overlap"])
        self.assertTrue(flags[right["annotation_id"]]["overlap"])
        self.assertEqual(flags[small["annotation_id"]]["status"], "draft")
        self.assertEqual(self.database.read_bytes(), before)
        listed = self.client.get(f"/annotation/images/{self.image['image_id']}/annotations").get_json()["annotations"]
        self.assertTrue(all(item["status"] == "draft" for item in listed))

    def test_individual_accept_and_reject_keep_other_boxes_and_revisions(self):
        first = self._create(BOX)
        second = self._create({"class_name": "present", "bbox_cx": 0.2, "bbox_cy": 0.2, "bbox_width": 0.1, "bbox_height": 0.1})
        accepted = self.client.post(f"/annotation/annotations/{first['annotation_id']}/accept")
        self.assertEqual(accepted.status_code, 200, accepted.get_json())
        self.assertEqual(accepted.get_json()["annotation"]["status"], "accepted")
        listed = {
            item["annotation_id"]: item
            for item in self.client.get(f"/annotation/images/{self.image['image_id']}/annotations").get_json()["annotations"]
        }
        self.assertEqual(listed[first["annotation_id"]]["status"], "accepted")
        self.assertEqual(listed[second["annotation_id"]]["status"], "draft")
        rejected = self.client.post(f"/annotation/annotations/{second['annotation_id']}/reject")
        self.assertEqual(rejected.get_json()["annotation"]["status"], "rejected")
        listed = {
            item["annotation_id"]: item
            for item in self.client.get(f"/annotation/images/{self.image['image_id']}/annotations").get_json()["annotations"]
        }
        self.assertEqual(listed[first["annotation_id"]]["status"], "accepted")
        self.assertEqual(listed[second["annotation_id"]]["status"], "rejected")
        history = self.client.get(f"/annotation/annotations/{first['annotation_id']}/revisions").get_json()["revisions"]
        self.assertEqual([item["action"] for item in history], ["created", "accepted"])
        other = self.client.get(f"/annotation/annotations/{second['annotation_id']}/revisions").get_json()["revisions"]
        self.assertEqual([item["action"] for item in other], ["created", "rejected"])
        flags = self.client.get(f"/annotation/datasets/{self.dataset['dataset_id']}/review-flags").get_json()["review"]
        self.assertEqual(flags["counts"]["accepted"], 1)
        self.assertEqual(flags["counts"]["rejected"], 1)
        self.assertEqual(flags["counts"]["draft"], 0)

    def test_edit_writes_project_only_and_keeps_revision_history(self):
        draft = self._create(BOX)
        source_before = source_tree_sha256(RHS)
        edited = self.client.put(
            f"/annotation/annotations/{draft['annotation_id']}",
            json={"class_name": "present", "bbox_cx": 0.45, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.1},
        )
        self.assertEqual(edited.status_code, 200, edited.get_json())
        self.assertEqual(edited.get_json()["annotation"]["status"], "draft")
        self.assertEqual(edited.get_json()["annotation"]["bbox_cx"], 0.45)
        history = self.client.get(f"/annotation/annotations/{draft['annotation_id']}/revisions").get_json()["revisions"]
        self.assertEqual([item["action"] for item in history], ["created", "edited"])
        self.assertEqual(source_tree_sha256(RHS), source_before)
        self.assertEqual(source_tree_sha256(RHS), self.source_hash)
        label = self.folder / "tools" / "tool_001" / "labels" / self.dataset["dataset_id"] / "review.txt"
        self.assertTrue(label.is_file())

    def test_review_routes_stay_inside_the_open_project(self):
        draft = self._create(BOX)
        other = self.client.post("/projects", json={"name": f"Iso{uuid.uuid4().hex[:8]}", "description": "other"})
        other_id = other.get_json()["project"]["projectId"]
        missing = self.client.get(f"/annotation/datasets/{self.dataset['dataset_id']}/review-flags")
        self.assertEqual(missing.status_code, 200, missing.get_json())
        self.assertTrue(self.client.post("/projects/open", json={"projectId": other_id}).get_json()["success"])
        hidden = self.client.get(f"/annotation/datasets/{self.dataset['dataset_id']}/review-flags")
        self.assertEqual(hidden.status_code, 404)
        hidden_history = self.client.get(f"/annotation/annotations/{draft['annotation_id']}/revisions")
        self.assertEqual(hidden_history.status_code, 404)
        current = self.client.get("/projects/current").get_json()
        self.assertEqual(current["project"]["projectId"], other_id)
        self.assertNotEqual(current["project"]["projectId"], "75d4dc10-41d7-4a22-bf9a-fb781471ba30")
        page = self.client.get("/station")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn(b"75d4dc10-41d7-4a22-bf9a-fb781471ba30", page.data)

    def test_startup_and_review_reads_do_not_open_the_rhs_pilot(self):
        current = self.client.get("/projects/current").get_json()
        self.assertNotEqual((current.get("project") or {}).get("projectId"), "75d4dc10-41d7-4a22-bf9a-fb781471ba30")
        before = self.database.read_bytes()
        self.client.get(f"/annotation/datasets/{self.dataset['dataset_id']}/review-flags")
        self.client.get(f"/annotation/images/{self.image['image_id']}/annotations")
        self.assertEqual(self.database.read_bytes(), before)
        self.assertEqual(source_tree_sha256(RHS), self.source_hash)
        if self.pilot_hash is not None:
            self.assertEqual(_file_sha(self.pilot_db), self.pilot_hash)
