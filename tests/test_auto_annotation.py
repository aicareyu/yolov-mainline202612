"""Automatic annotation: learning from samples, what a job may touch, and the progress of the steps."""

import io
import json
import sqlite3
import sys
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import test_annotation_studio as studio_tests
from annotation import migrations, store
from annotation.autolabel import jobs
from annotation.autolabel.teach import CATEGORY_UNCLEAR, LOOKS_DIFFERENT, Teacher
from platform_jobs.runner import label_runner

W, H = 640, 480
AT = {"bolt": (200, 160), "clip": (440, 300)}
RADIUS = 14


def scene(seed=1, shift=(0, 0), bolt="PRESENT", clip="PRESENT"):
    """A textured photo with two places. `shift` moves the whole view like a camera would."""
    random = np.random.default_rng(seed)
    picture = np.full((H + 80, W + 80, 3), 120, np.uint8)
    for _ in range(420):
        x, y, r = (int(random.integers(0, limit)) for limit in (W + 80, H + 80, 16))
        cv2.circle(picture, (x, y), r + 3, tuple(int(v) for v in random.integers(30, 230, 3)), -1)
    for (x, y), state in ((AT["bolt"], bolt), (AT["clip"], clip)):
        spot = (x + 40, y + 40)
        cv2.circle(picture, spot, 30, (90, 90, 90), -1)
        if state == "PRESENT":
            cv2.circle(picture, spot, RADIUS, (240, 240, 240), -1)
            cv2.line(picture, (spot[0] - 9, spot[1]), (spot[0] + 9, spot[1]), (10, 10, 10), 4)
            cv2.line(picture, (spot[0], spot[1] - 9), (spot[0], spot[1] + 9), (10, 10, 10), 4)
        elif state == "ABSENT":
            cv2.circle(picture, spot, RADIUS, (15, 15, 15), 5)
        elif state == "ODD":
            cv2.rectangle(picture, (spot[0] - 26, spot[1] - 5), (spot[0] + 20, spot[1] + 22), (250, 40, 40), -1)
    dx, dy = shift
    return picture[40 - dy:40 - dy + H, 40 - dx:40 - dx + W].copy()


def box(name, shift=(0, 0)):
    x, y = AT[name][0] + shift[0], AT[name][1] + shift[1]
    return [x - RADIUS, y - RADIUS, x + RADIUS, y + RADIUS]


class FakeVision:
    """Describes each cell by the brightness around it, which is enough for drawn parts."""

    before = staticmethod(lambda: None)

    def embed(self, crops):
        import torch

        self.before()
        small = np.stack([cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA) for crop in crops])
        maps = torch.nn.functional.unfold(torch.from_numpy(small[:, None]).float(), 5, padding=2).reshape(len(crops), 25, 64, 64)
        return maps - maps.mean(dim=1, keepdim=True) + 0.01

    def outlines(self, crops, boxes):
        found = []
        for crop, (x1, y1, x2, y2) in zip(crops, boxes):
            mask = np.zeros(crop.shape[:2], np.uint8)
            cv2.ellipse(mask, (int((x1 + x2) / 2), int((y1 + y2) / 2)), (int((x2 - x1) / 2), int((y2 - y1) / 2)), 0, 0, 360, 1, -1)
            found.append(np.stack([np.ones_like(mask), mask]) > 0)
        return found


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.teacher = Teacher(FakeVision())

    def learn(self, seed=1, shift=(0, 0), names=("bolt", "clip"), polygon=None, **states):
        self.teacher.learn(scene(seed, shift, **states), [
            {"class_name": states.get(name, "PRESENT"), "box": box(name, shift), "polygon": polygon and polygon(name, shift)} for name in names])

    def near(self, found, wanted, within=3):
        self.assertLess(np.abs(np.array(found) - wanted).max(), within, (found, wanted))

    def test_places_and_categories_follow_the_samples(self):
        self.learn()
        self.learn(shift=(6, -4), bolt="ABSENT")
        self.learn(shift=(-8, 5), clip="ABSENT")
        for bolt, clip in (("PRESENT", "PRESENT"), ("ABSENT", "PRESENT"), ("PRESENT", "ABSENT")):
            with self.subTest(bolt=bolt, clip=clip):
                result = self.teacher.annotate(scene(shift=(17, 11), bolt=bolt, clip=clip))
                parts = sorted(result["parts"], key=lambda part: part["box"][0])
                self.assertEqual([part["class_name"] for part in parts], [bolt, clip])
                self.assertEqual([part["unsure"] for part in parts], [None, None])
                self.near(parts[0]["box"], box("bolt", (17, 11)))
                self.near(parts[1]["box"], box("clip", (17, 11)))

    def test_what_no_sample_shows_is_marked(self):
        for shift in ((0, 0), (5, 5), (-5, 3)):
            self.learn(shift=shift)
        parts = sorted(self.teacher.annotate(scene(bolt="ODD"))["parts"], key=lambda part: part["box"][0])
        self.assertEqual([part["unsure"] for part in parts], [LOOKS_DIFFERENT, None])

    def test_samples_that_disagree_are_marked(self):
        photo = scene()
        for name in ("PRESENT", "ABSENT"):
            self.teacher.learn(photo, [{"class_name": name, "box": box("bolt"), "polygon": None}])
        self.assertEqual([part["unsure"] for part in self.teacher.annotate(photo)["parts"]], [CATEGORY_UNCLEAR])

    def test_another_scene_stays_empty(self):
        self.learn()
        self.assertEqual(self.teacher.annotate(scene(seed=9)), {"similar": False, "parts": []})
        self.assertEqual(self.teacher.annotate(np.full((H, W, 3), 128, np.uint8)), {"similar": False, "parts": []})

    def test_sides_do_not_mix(self):
        self.learn(seed=1, names=("bolt",))
        self.learn(seed=2, names=("clip",))
        self.assertEqual(len(self.teacher.annotate(scene(seed=2, shift=(4, 4)))["parts"]), 1)
        self.near(self.teacher.annotate(scene(seed=2, shift=(4, 4)))["parts"][0]["box"], box("clip", (4, 4)))

    def test_outlines_give_outlines(self):
        circle = lambda name, shift: [[AT[name][0] + shift[0] + RADIUS * np.cos(a), AT[name][1] + shift[1] + RADIUS * np.sin(a)]
                                      for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
        self.learn(names=("bolt",), polygon=circle)
        part, = self.teacher.annotate(scene(shift=(12, 3)))["parts"]
        self.assertGreater(len(part["polygon"]), 8)
        self.near(part["box"], box("bolt", (12, 3)))


class AutoCase(studio_tests.StudioCase):
    """A dataset with 8 photos of the scene. Each is moved a little."""

    COUNT = 8

    def setUp(self):
        super().setUp()
        for image in self.images:  # The small grey pictures of the studio tests.
            self.client.delete(f"/annotation/images/{image}")
        self.dataset = self.client.post("/annotation/datasets", json={"name": "Side", "view": "LHS"}).get_json()["dataset"]
        self.base = f"/annotation/datasets/{self.dataset['dataset_id']}"
        self.shifts = [(3 * index - 10, 2 * index - 7) for index in range(self.COUNT)]
        self.images = [self.photo(f"side-{index}.png", scene(shift=shift)) for index, shift in enumerate(self.shifts)]
        self.vision = FakeVision()
        for target, value in (("borrow", self.borrow), ("status", lambda: {"checkpoint_present": True, "checkpoint": "test.pt"})):
            patcher = patch.object(jobs.engine, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.wait)

    @contextmanager
    def borrow(self):
        yield self.vision

    def photo(self, name, pixels):
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        return self.client.post(f"{self.base}/images", data={"split": "train", "file": (io.BytesIO(buffer.getvalue()), name)},
                                content_type="multipart/form-data").get_json()["image"]["image_id"]

    def sample(self, index, **values):
        shift = self.shifts[index]
        shapes = []
        for name in AT:
            x1, y1, x2, y2 = box(name, shift)
            shapes.append({"bbox_cx": (x1 + x2) / 2 / W, "bbox_cy": (y1 + y2) / 2 / H, "bbox_width": (x2 - x1) / W, "bbox_height": (y2 - y1) / H})
        import uuid

        return self.change(*[{"action": "save", "annotation_id": str(uuid.uuid4()), "class_name": "present", "box": shape} for shape in shapes],
                           image=self.images[index], **values)

    def ok(self, answer, status=200):
        self.assertEqual(answer.status_code, status, answer.get_json())
        return answer.get_json()

    def auto(self):
        return self.ok(self.client.get(f"{self.base}/auto"))["auto"]

    def start(self, status=200, client=None, **values):
        return self.ok((client or self.client).post(f"{self.base}/auto", json={"confirm": True, **values}), status)

    def wait(self):
        for job, in self.rows("SELECT job_id FROM autolabel_jobs"):
            self.assertTrue(label_runner.wait(job, 60))

    def finish(self, **values):
        self.start(**values)
        self.wait()
        return self.auto()

    def drafts(self, index):
        return self.client.get(f"/annotation/images/{self.images[index]}/studio").get_json()["annotations"]

    def sql(self, statement, *values):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        with connection:
            connection.execute(statement, values)
        connection.close()


class JobTests(AutoCase):
    def test_the_other_photos_get_drafts_only(self):
        for index in (0, 3, 6):
            self.sample(index)
        before = self.auto()
        self.assertEqual((before["samples"], before["remaining"], before["goal"], before["job"]), (3, 5, 8, None))
        info = self.finish()
        self.assertEqual((info["job"]["status"], info["job"]["error"], info["remaining"], info["automatic"]), ("completed", None, 0, 5))
        summary = info["job"]["summary"]
        self.assertEqual([summary[key] for key in ("samples", "images", "annotations", "unsure", "not_similar")], [3, 5, 10, 0, 0])
        rows = sorted(self.drafts(1), key=lambda row: row["bbox_cx"])
        self.assertEqual({(row["status"], row["source"], row["class_name"], row["polygon_json"]) for row in rows}, {("draft", "sam2-auto", "present", None)})
        self.assertAlmostEqual(rows[0]["bbox_cx"] * W, AT["bolt"][0] + self.shifts[1][0], delta=2)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM annotations WHERE status = 'accepted'"), [(0,)])
        self.assertEqual({row["source"] for row in self.drafts(0)}, {"manual"})
        self.assertEqual(self.start(409)["error"], "Every photo has annotations already.")
        # Its own drafts are not samples until a person accepts them.
        self.assertEqual(info["samples"], 3)
        self.client.post(f"/annotation/images/{self.images[1]}/changes", json={"changes": [
            {"action": "accept", "annotation_id": row["annotation_id"], "revision": row["revision"]} for row in self.drafts(1)]})
        self.assertEqual(self.auto()["samples"], 4)

    def test_too_few_samples_and_roles(self):
        self.sample(0)
        self.assertIn("at least 3", self.start(409)["error"])
        self.sample(1), self.sample(2)
        operator = self.login("operator", "operator123")
        operator.post("/projects/open", json={"projectId": self.project["projectId"]})
        self.start(403, client=operator)
        self.assertEqual(operator.get(f"{self.base}/auto").status_code, 200)
        self.assertEqual(self.client.post(f"{self.base}/auto", json={}).status_code, 400)
        self.assertEqual(studio_tests.app.app.test_client().post(f"{self.base}/auto", json={"confirm": True}).status_code, 401)
        self.assertEqual(self.client.post(f"{self.base}/auto/cancel").status_code, 409)
        self.assertEqual(self.client.get("/annotation/datasets/none/auto").status_code, 404)

    def test_unreviewed_imports_and_sent_back_photos_are_no_samples(self):
        for index in range(4):
            self.sample(index)
        self.sql("UPDATE annotations SET source = 'import' WHERE image_id = ?", self.images[0])
        self.client.post(f"/annotation/images/{self.images[1]}/correction", json={"needed": True, "comment": "Wrong"})
        self.sql("UPDATE images SET needs_correction = 1 WHERE image_id = ?", self.images[1])
        info = self.auto()
        self.assertEqual((info["samples"], info["imported_drafts"], info["remaining"]), (2, 1, 4))

    def test_unsure_and_unlike_photos_wait_for_a_person(self):
        for index in (0, 3, 6):
            self.sample(index)
        self.photo("odd.png", scene(bolt="ODD")), self.photo("other.png", scene(seed=9))
        summary = self.finish()["job"]["summary"]
        self.assertEqual((summary["unsure"], summary["unsure_images"], summary["not_similar"]), (1, 1, 1))
        self.assertEqual([(item["filename"], item["reason"]) for item in summary["files"]], [("other.png", "not_similar")])
        self.assertEqual(self.rows("SELECT needs_correction, status FROM annotations WHERE needs_correction"), [(1, "draft")])
        self.assertEqual(self.rows("SELECT author, kind FROM review_comments"), [("SAM2", "return")])
        # Accepting everything on the page leaves the unsure one.
        page = self.ok(self.client.get(f"{self.base}/review?state=review"))
        every = [row[0] for row in self.rows("SELECT image_id FROM images WHERE dataset_id = ?", self.dataset["dataset_id"])]
        body = {"confirm": True, "image_ids": every, "seen": page["seen"]}
        plain = self.ok(self.client.post(f"{self.base}/review/accept", json=body))
        self.assertEqual((plain["accepted"], plain["left"]["made_by_model"]), (6, 11))
        full = self.ok(self.client.post(f"{self.base}/review/accept", json={**body, "include_model": True}))
        self.assertEqual((full["accepted"], full["left"]["needs_correction"]), (11, 1))

    def test_repeating_keeps_what_a_person_touched(self):
        for index in (0, 3, 6):
            self.sample(index)
        self.finish()
        mine = self.drafts(1)
        self.change({"action": "save", "annotation_id": mine[0]["annotation_id"], "revision": mine[0]["revision"], "class_name": "present",
                     "box": {**studio_tests.BOX, "bbox_width": 0.1}}, image=self.images[1])
        kept, old = self.drafts(1), {row["annotation_id"] for row in self.drafts(2)}
        self.assertEqual(self.auto()["repeatable"], 4)
        info = self.finish(repeat=True)
        self.assertEqual((info["job"]["status"], info["job"]["summary"]["images"]), ("completed", 4))
        self.assertEqual(self.drafts(1), kept)
        self.assertEqual(len(self.drafts(2)), 2)
        self.assertFalse(old & {row["annotation_id"] for row in self.drafts(2)})
        self.assertEqual({self.revisions(key)[-1] for key in old}, {"deleted"})

    def test_work_done_meanwhile_wins_and_stopping_keeps_results(self):
        for index in (0, 3, 6):
            self.sample(index)
        done = []

        def before():
            done.append(1)
            if len(done) == 4:  # The first new photo is being compared.
                self.sample(1)
            if len(done) == 6:
                self.ok(self.client.post(f"{self.base}/auto/cancel"))

        self.vision.before = before
        info = self.finish()
        self.assertEqual({row["source"] for row in self.drafts(1)}, {"manual"})
        self.assertEqual((info["job"]["status"], info["job"]["summary"]["images"]), ("cancelled", 1))
        self.assertEqual(info["remaining"], 3)
        self.vision.before = lambda: None
        self.assertEqual(self.finish()["remaining"], 0)

    def test_the_station_and_trainings_go_first(self):
        for index in (0, 3, 6):
            self.sample(index)
        answers = iter(["armed", "inspecting"])
        notes = []
        update = jobs._Job.update
        with patch.object(jobs.gpu, "station_busy", lambda _area: next(answers, None)), patch.object(jobs.time, "sleep"), \
                patch.object(jobs._Job, "update", lambda job, **values: (notes.append(values.get("note")), update(job, **values))):
            self.assertEqual(self.finish()["job"]["status"], "completed")
        self.assertEqual(notes[1:4], [jobs.WAITING["armed"], jobs.WAITING["inspecting"], None])

    def test_a_failure_is_shown_and_a_lost_worker_can_be_replaced(self):
        for index in (0, 3, 6):
            self.sample(index)

        def broken():
            raise RuntimeError("CUDA out of memory at /secret/path")

        self.vision.before = broken
        job = self.finish()["job"]
        self.assertEqual(job["status"], "failed")
        self.assertIn("not enough GPU memory", job["error"])
        self.assertNotIn("secret", json.dumps(job))
        self.sql("UPDATE autolabel_jobs SET status = 'running', owner = 'gone', heartbeat_at = ?", time.time())
        self.assertIn("already", self.start(409)["error"])
        self.sql("UPDATE autolabel_jobs SET heartbeat_at = 0")
        self.assertEqual(self.auto()["job"]["status"], "interrupted")
        self.vision.before = lambda: None
        self.assertEqual(self.finish()["job"]["status"], "completed")

    def test_the_steps_follow_the_work(self):
        def steps():
            return {step["id"]: step for step in self.ok(self.client.get(f"/platform/workflow?dataset={self.dataset['dataset_id']}"))["steps"]}

        first = steps()
        self.assertEqual(list(first), ["upload", "annotate", "auto", "review", "download", "train", "use"])
        self.assertEqual([step["done"] for step in first.values()], [True] + [False] * 6)
        self.assertEqual(first["annotate"]["next_sample"], self.images[0])
        for index in (0, 3, 6):
            self.sample(index)
        self.finish()
        now = steps()
        self.assertEqual((now["annotate"]["done"], now["auto"]["done"], now["review"]["done"], now["review"]["to_review"]), (True, True, False, 16))
        self.assertEqual(studio_tests.app.app.test_client().get("/platform/workflow").status_code, 401)

    def test_an_older_database_gets_the_table_and_a_backup(self):
        folder = self.folder / "old"
        (folder / "tools" / "tool_001").mkdir(parents=True)
        with patch.object(migrations, "SCHEMA_VERSION", 4), patch.object(migrations, "_V5_STATEMENTS", ()):
            store._connect(folder).close()
        connection = store._connect(folder)
        self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 5)
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM autolabel_jobs").fetchone()[0], 0)
        connection.close()
        self.assertEqual(len(list((folder / "backups").iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
