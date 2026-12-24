"""Studio changes: polygons, undo, conflicts, SAM2 correction, and what each role can do."""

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
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="studio-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="studio-sim-")

import app
from annotation import assist
from annotation.sam2_engine import engine

WIDTH, HEIGHT = 80, 40
BOX = {"bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.25, "bbox_height": 0.5}
TRIANGLE = [[0.25, 0.25], [0.75, 0.25], [0.5, 0.75]]


def picture(shade=200):
    buffer = io.BytesIO()
    Image.new("RGB", (WIDTH, HEIGHT), (shade, shade, shade)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakePredictor:
    """Returns a mask with a hole, which a polygon cannot hold."""

    def predict(self, image, prompts):
        mask = np.zeros(image.shape[:2], dtype=bool)
        right = 40 if prompts["negative_points"] else 60
        mask[8:32, 10:right] = True
        mask[16:20, 20:24] = False
        return np.asarray([mask]), np.asarray([0.9])


class StudioCase(unittest.TestCase):
    def setUp(self):
        engine.reset_for_tests()
        self.addCleanup(engine.reset_for_tests)
        self.client = self.login("admin", "admin123")
        self.project = self.client.post("/projects", json={"name": f"Studio{uuid.uuid4().hex[:8]}"}).get_json()["project"]
        self.client.post("/projects/open", json={"projectId": self.project["projectId"]})
        self.folder = Path(app.projects_root) / self.project["name"]
        self.dataset = self.client.post("/annotation/datasets", json={"name": "Set", "view": "RHS"}).get_json()["dataset"]
        self.base = f"/annotation/datasets/{self.dataset['dataset_id']}"
        self.images = [self.upload(f"frame-{index}.png", 200 + index) for index in range(3)]
        self.image = self.images[1]

    def login(self, name, password):
        client = app.app.test_client()
        self.assertTrue(client.post("/auth/login", json={"username": name, "password": password}).get_json()["success"])
        return client

    def upload(self, name, shade):
        return self.client.post(f"{self.base}/images", data={"split": "train", "file": (io.BytesIO(picture(shade)), name)},
                                content_type="multipart/form-data").get_json()["image"]["image_id"]

    def change(self, *changes, status=200, client=None, image=None):
        answer = (client or self.client).post(f"/annotation/images/{image or self.image}/changes", json={"changes": list(changes)})
        body = answer.get_json()
        self.assertEqual(answer.status_code, status, body)
        return {row["annotation_id"]: row for row in body["annotations"]} if status == 200 else body["error"]

    def add(self, **shape):
        key = str(uuid.uuid4())
        return self.change({"action": "save", "annotation_id": key, "class_name": "present", **(shape or {"box": BOX})})[key]

    def save(self, row, **shape):
        return {"action": "save", "annotation_id": row["annotation_id"], "revision": row["revision"], "class_name": row["class_name"], **shape}

    def rows(self, sql, *values):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        try:
            return connection.execute(sql, values).fetchall()
        finally:
            connection.close()

    def revisions(self, key):
        return [row[0] for row in self.rows("SELECT action FROM annotation_revisions WHERE annotation_id = ? ORDER BY revision_id", key)]


class ChangeTests(StudioCase):
    def test_boxes_and_polygons_are_drafts_with_an_author(self):
        box, polygon = self.add(), self.add(polygon=TRIANGLE)
        self.assertEqual((box["status"], box["source"], box["polygon_json"]), ("draft", "manual", None))
        self.assertEqual(json.loads(polygon["polygon_json"]), TRIANGLE)
        self.assertEqual([polygon[key] for key in ("bbox_cx", "bbox_cy", "bbox_width", "bbox_height")], [0.5, 0.5, 0.5, 0.5])
        self.assertIsNone(polygon["mask_relative_path"])
        self.assertEqual(self.rows("SELECT DISTINCT actor FROM annotation_revisions"), [("admin",)])
        self.assertEqual(self.rows("SELECT geometry_type, created_by FROM annotations WHERE annotation_id = ?", polygon["annotation_id"]),
                         [("polygon", "admin")])

    def test_invalid_shapes_are_refused_and_nothing_is_saved(self):
        good = {"action": "save", "annotation_id": str(uuid.uuid4()), "class_name": "present", "box": BOX}
        for shape in (
            {"polygon": TRIANGLE[:2]},                                   # two points
            {"polygon": [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]]},           # a line has no area
            {"polygon": [[0.1, 0.1], [1.5, 0.1], [0.5, 0.9]]},           # outside
            {"polygon": [[0.1, 0.1], ["a", 0.1], [0.5, 0.9]]},
            {"polygon": [[float("nan"), 0.1], [0.5, 0.1], [0.5, 0.9]]},
            {"polygon": [[0.5, 0.5]] * 6000},
            {"box": {**BOX, "bbox_cx": 0.95}},
            {"box": BOX, "polygon": TRIANGLE},
            {"mask": True},
            {},
        ):
            with self.subTest(shape=str(shape)[:60]):
                self.change(good, {**good, "annotation_id": str(uuid.uuid4()), "box": None, **shape}, status=400)
        self.change({**good, "annotation_id": "../x"}, status=400)
        self.change({**good, "class_name": "unknown"}, status=400)
        self.change({**good, "action": "approve"}, status=400)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM annotations"), [(0,)])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM annotation_revisions"), [(0,)])

    def test_repeating_a_change_has_no_second_effect(self):
        change = {"action": "save", "annotation_id": str(uuid.uuid4()), "class_name": "present", "polygon": TRIANGLE}
        first = self.change(change)
        self.assertEqual(self.change(change), first)
        delete = {"action": "delete", "annotation_id": change["annotation_id"], "revision": first[change["annotation_id"]]["revision"]}
        self.change(delete)
        self.assertEqual(self.change(delete), {})
        self.assertEqual(self.revisions(change["annotation_id"]), ["created", "deleted"])

    def test_an_edit_from_an_older_revision_is_refused(self):
        row = self.add()
        moved = {**BOX, "bbox_cx": 0.4}
        self.change(self.save(row, box=moved))
        for change in (self.save(row, box={**BOX, "bbox_cx": 0.6}), {**self.save(row), "action": "delete"}, {**self.save(row), "action": "accept"}):
            self.assertIn("Someone else", self.change(change, status=409))
        self.assertEqual(self.rows("SELECT bbox_cx FROM annotations"), [(0.4,)])

    def test_editing_an_accepted_annotation_returns_it_to_draft(self):
        row = self.add()
        row = self.change({**self.save(row), "action": "accept"})[row["annotation_id"]]
        self.assertEqual(row["status"], "accepted")
        label = next((self.folder / "tools" / "tool_001" / "labels").rglob("frame-1.txt"))
        self.assertTrue(label.read_text())
        self.assertEqual(self.change(self.save(row, box=BOX))[row["annotation_id"]]["status"], "accepted")  # Nothing changed.
        self.assertEqual(self.change(self.save(row, box={**BOX, "bbox_cx": 0.4}))[row["annotation_id"]]["status"], "draft")
        self.assertEqual(label.read_text(), "")

    def test_annotations_of_other_images_and_projects_are_out_of_reach(self):
        row = self.add()
        self.change({**self.save(row), "action": "delete"}, image=self.images[0], status=404)
        self.change({**self.save(row), "action": "delete"})
        self.change(self.save(row, box=BOX), image=self.images[0], status=404)
        other = self.login("admin", "admin123")
        project = other.post("/projects", json={"name": f"Other{uuid.uuid4().hex[:8]}"}).get_json()["project"]
        other.post("/projects/open", json={"projectId": project["projectId"]})
        self.change(self.save(row, box=BOX), client=other, status=404)

    def test_operators_read_and_archived_datasets_do_not_change(self):
        row = self.add()
        operator = self.login("operator", "operator123")
        operator.post("/projects/open", json={"projectId": self.project["projectId"]})
        self.assertEqual(operator.get(f"/annotation/images/{self.image}/studio").status_code, 200)
        self.change({**self.save(row), "action": "accept"}, client=operator, status=403)
        self.assertEqual(operator.post(f"/annotation/images/{self.image}/assist/sam2/predict", json={}).status_code, 403)
        self.client.delete(self.base)
        self.change({**self.save(row), "action": "accept"}, status=409)

    def test_neighbours_follow_the_filter(self):
        def look(image, query=""):
            body = self.client.get(f"/annotation/images/{image}/studio{query}").get_json()
            return body["previous"], body["next"], body["position"], body["total"]

        first, middle, last = self.images
        self.assertEqual(look(middle), (first, last, 2, 3))
        self.assertEqual(look(first), (None, middle, 1, 3))
        row = self.add()
        self.assertEqual(look(first, "?state=pending"), (None, middle, None, 1))
        self.change({**self.save(row), "action": "accept"})
        self.assertEqual(look(middle, "?state=unannotated"), (first, last, None, 2))


class AssistTests(StudioCase):
    def setUp(self):
        super().setUp()
        checkpoint = Path(tempfile.mkdtemp(prefix="studio-ckpt-")) / "model.pt"
        checkpoint.write_bytes(b"test")
        engine.checkpoint_path = checkpoint
        engine.factory = lambda path: FakePredictor()
        self.url = f"/annotation/images/{self.image}/assist/sam2"

    def preview(self, **prompts):
        body = self.client.post(f"{self.url}/predict", json=prompts or {"positive_points": [{"x": 30, "y": 20}]}).get_json()
        return body["candidates"][0]["candidate_id"]

    def keep(self, status=200, **body):
        answer = self.client.post(f"{self.url}/keep", json={"class_name": "present", **body})
        self.assertEqual(answer.status_code, status, answer.get_json())
        body = answer.get_json()
        return next(row for row in body["annotations"] if row["annotation_id"] == body["annotation_id"]) if status == 200 else body["error"]

    def mask(self, row):
        return np.asarray(Image.open(self.folder / row["mask_relative_path"])) > 0

    def test_a_kept_mask_is_a_draft(self):
        row = self.keep(candidate_id=self.preview())
        self.assertEqual((row["status"], row["source"]), ("draft", "sam2"))
        self.assertEqual(self.client.get(f"/annotation/annotations/{row['annotation_id']}/mask").mimetype, "image/png")

    def test_correcting_a_mask_and_undoing_it(self):
        row = self.keep(candidate_id=self.preview())
        original, points = self.mask(row), json.loads(row["polygon_json"])
        self.assertFalse(original[18, 22])
        moved = [[x * 0.5, y] for x, y in points]
        edited = self.change(self.save(row, polygon=moved))[row["annotation_id"]]
        self.assertEqual((edited["source"], edited["prompt_json"]), ("sam2", row["prompt_json"]))
        self.assertFalse(self.mask(edited)[20, 50])
        self.assertTrue(self.mask(edited)[20, 20])
        restored = self.change(self.save(edited, polygon=points))[row["annotation_id"]]
        self.assertEqual(restored["mask_relative_path"], row["mask_relative_path"])  # The original, with its hole.
        self.assertTrue((self.mask(restored) == original).all())
        self.change({**self.save(restored), "action": "delete"})
        back = self.change(self.save(restored, polygon=points))[row["annotation_id"]]
        for key in ("source", "model_version", "prompt_json", "mask_relative_path", "created_at"):
            self.assertEqual(back[key], row[key], key)
        self.assertEqual(back["status"], "draft")

    def test_new_points_replace_the_mask_of_the_same_annotation(self):
        row = self.keep(candidate_id=self.preview())
        better = self.preview(positive_points=[{"x": 30, "y": 20}], negative_points=[{"x": 55, "y": 20}])
        self.assertIn("Someone else", self.keep(409, candidate_id=better, annotation_id=row["annotation_id"], revision=0))
        new = self.keep(candidate_id=better, annotation_id=row["annotation_id"], revision=row["revision"])
        self.assertLess(new["bbox_width"], row["bbox_width"])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM annotations"), [(1,)])
        manual = self.add()
        self.keep(400, candidate_id=self.preview(), annotation_id=manual["annotation_id"], revision=manual["revision"])
        folder = (self.folder / new["mask_relative_path"]).parent
        self.assertEqual(len(list(folder.iterdir())), 2)  # The refused ones left no file.

    def test_a_mask_without_a_polygon_can_be_edited_and_undone(self):
        row = self.keep(candidate_id=self.preview())
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        connection.execute("UPDATE annotations SET polygon_json = NULL, source = 'import'")
        connection.commit()
        connection.close()
        self.change(self.save(row, box=BOX), status=400)
        recategorised = self.change(self.save(row, class_name="missing"), status=400)
        self.assertIn("Class", recategorised)
        self.client.post(f"{self.base}/categories", json={"name": "missing"})
        row = self.change(self.save(row, class_name="missing"))[row["annotation_id"]]
        self.assertIsNone(row["polygon_json"])
        outline = self.client.get(f"/annotation/annotations/{row['annotation_id']}/outline").get_json()
        self.assertGreaterEqual(len(outline["polygon"]), 4)
        moved = [[x * 0.9, y] for x, y in outline["polygon"]]
        edited = self.change(self.save(row, polygon=moved))[row["annotation_id"]]
        self.assertNotEqual(edited["mask_relative_path"], row["mask_relative_path"])
        restored = self.change(self.save(edited, mask=True))[row["annotation_id"]]
        self.assertEqual((restored["polygon_json"], restored["mask_relative_path"]), (None, row["mask_relative_path"]))

    def test_manual_work_continues_without_the_model(self):
        engine.checkpoint_path = Path("/nonexistent/model.pt")
        listed = self.client.get("/annotation/assist").get_json()["assistants"][0]
        self.assertFalse(listed["available"])
        self.assertIn("by hand", listed["error"])
        self.assertNotIn("nonexistent", listed["error"])
        self.assertEqual(self.client.post(f"{self.url}/predict", json={"positive_points": [{"x": 1, "y": 1}]}).status_code, 503)
        self.assertEqual(self.add()["status"], "draft")

    def test_another_model_needs_only_a_registration(self):
        class Other(assist.Sam2Assistant):
            label, source = "Other", "other"

        assist.ASSISTANTS["other"] = Other()
        self.addCleanup(assist.ASSISTANTS.pop, "other")
        self.assertEqual([item["id"] for item in self.client.get("/annotation/assist").get_json()["assistants"]], ["sam2", "other"])
        candidate = self.client.post(self.url.replace("sam2", "other") + "/predict", json={"positive_points": [{"x": 30, "y": 20}]}).get_json()["candidates"][0]
        saved = self.client.post(self.url.replace("sam2", "other") + "/keep", json={"class_name": "present", "candidate_id": candidate["candidate_id"]}).get_json()
        self.assertEqual([(row["source"], row["status"]) for row in saved["annotations"]], [("other", "draft")])
        self.assertEqual(self.client.post(self.url.replace("sam2", "none") + "/predict", json={}).status_code, 404)

    def test_previews_do_not_pile_up(self):
        for _ in range(35):
            self.preview()
        self.assertLessEqual(len(engine._candidates), 30)


if __name__ == "__main__":
    unittest.main()
