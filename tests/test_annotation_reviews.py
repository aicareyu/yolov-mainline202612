"""Review: sending work back, comments, accepting many at once, the history, and who may do what."""

import csv
import io
import sqlite3
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import test_annotation_studio as studio_tests
from annotation import migrations, store

BOX, TRIANGLE = studio_tests.BOX, studio_tests.TRIANGLE


class ReviewCase(studio_tests.StudioCase):
    def ok(self, answer, status=200):
        body = answer.get_json()
        self.assertEqual(answer.status_code, status, body)
        return body

    def send(self, path, body, status=200, client=None):
        return self.ok((client or self.client).post(path, json=body), status)

    def act(self, row, action, status=200, **values):
        body = self.change({"action": action, "annotation_id": row["annotation_id"], "revision": row["revision"], **values}, status=status)
        return body[row["annotation_id"]] if status == 200 else body

    def on(self, image, **shape):
        self.image = image
        return self.add(**shape)

    def review(self, image=None):
        return self.ok(self.client.get(f"/annotation/images/{image or self.image}/review"))

    def queue(self, state="review", **query):
        return self.ok(self.client.get(f"{self.base}/review", query_string={"state": state, **query}))

    def names(self, state):
        return [item["filename"] for item in self.queue(state)["images"]]

    def accept(self, *images, seen=None, status=200, **values):
        return self.send(f"{self.base}/review/accept", {"confirm": True, "image_ids": list(images),
                                                        "seen": self.queue()["seen"] if seen is None else seen, **values}, status)

    def summary(self):
        return self.ok(self.client.get("/annotation/datasets/summary"))["datasets"][0]

    def made_by_model(self, row):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        with connection:
            connection.execute("UPDATE annotations SET source = 'sam2' WHERE annotation_id = ?", (row["annotation_id"],))
        connection.close()


class CorrectionTests(ReviewCase):
    def test_an_annotation_goes_back_and_returns_to_review_when_it_is_changed(self):
        row = self.add()
        self.act(row, "return", status=400)
        self.act(row, "return", status=400, comment="   ")
        back = self.act(row, "return", comment="Too wide")
        self.assertEqual((back["status"], back["needs_correction"]), ("draft", True))
        self.assertEqual((self.names("review"), self.names("correction")), ([], ["frame-1.png"]))
        self.assertEqual((self.summary()["pending_annotations"], self.summary()["correction_images"]), (0, 1))
        fixed = self.change(self.save(back, box={**BOX, "bbox_width": 0.2}))[row["annotation_id"]]
        self.assertFalse(fixed["needs_correction"])
        self.assertEqual((self.names("review"), self.names("correction")), (["frame-1.png"], []))

    def test_every_decision_ends_the_correction(self):
        for action, status in (("accept", "accepted"), ("reject", "rejected"), ("reopen", "draft")):
            with self.subTest(action):
                back = self.act(self.add(), "return", comment="Check")
                done = self.act(back, action)
                self.assertEqual((done["status"], done["needs_correction"]), (status, False))

    def test_an_accepted_annotation_that_goes_back_leaves_the_labels(self):
        labels = lambda: "".join(path.read_text() for path in (self.folder / "tools" / "tool_001").rglob("*.txt"))
        row = self.act(self.add(), "accept")
        self.assertTrue(labels().strip())
        self.act(row, "return", comment="Wrong part")
        self.assertFalse(labels().strip())

    def test_an_older_page_cannot_send_back(self):
        row = self.add()
        self.change(self.save(row, box={**BOX, "bbox_width": 0.2}))
        self.act(row, "return", status=409, comment="Too wide")
        self.assertEqual(self.review()["history"][0]["action"], "edited")

    def test_undoing_a_delete_keeps_the_request(self):
        back = self.act(self.add(), "return", comment="Too wide")
        self.change({"action": "delete", "annotation_id": back["annotation_id"], "revision": back["revision"]})
        again = self.change({"action": "save", "annotation_id": back["annotation_id"], "class_name": "present", "box": BOX})
        self.assertTrue(again[back["annotation_id"]]["needs_correction"])
        self.assertIn("undeleted", [item["action"] for item in self.review()["history"]])

    def test_a_whole_image_goes_back(self):
        path = f"/annotation/images/{self.image}/correction"
        self.send(path, {"needed": True}, 400)
        self.assertTrue(self.send(path, {"needed": True, "text": "The clip is missing"})["needs_correction"])
        self.assertEqual(self.names("correction"), ["frame-1.png"])
        self.assertFalse(self.send(path, {"needed": False})["needs_correction"])
        self.assertEqual(self.names("correction"), [])
        self.assertEqual([item["action"] for item in self.review()["history"]], ["corrected", "needs_correction"])

    def test_the_station_screen_ends_a_correction_and_is_recorded(self):
        back = self.act(self.add(), "return", comment="Too wide")
        key = back["annotation_id"]
        self.ok(self.client.put(f"/annotation/annotations/{key}", json={"class_name": "present", **BOX}))
        self.assertEqual(self.names("correction"), [])
        self.ok(self.client.post(f"/annotation/annotations/{key}/accept"))
        self.assertEqual(self.rows("SELECT action, actor FROM annotation_revisions ORDER BY revision_id DESC LIMIT 2"),
                         [("accepted", "admin"), ("edited", "admin")])


class CommentTests(ReviewCase):
    def test_comments_have_an_author_and_stay(self):
        row, path = self.add(), f"/annotation/images/{self.image}/comments"
        self.send(path, {"text": " <b>Looks</b> good "})
        found = self.send(path, {"text": "Edge is off", "annotation_id": row["annotation_id"]})["history"]
        self.assertEqual([(item["detail"], item["actor"], item["annotation_id"]) for item in found[:2]],
                         [("Edge is off", "admin", row["annotation_id"]), ("<b>Looks</b> good", "admin", None)])
        for text in ("", "  ", None, 5, "x" * 2001):
            self.send(path, {"text": text}, 400)
        other = self.on(self.images[0])
        self.send(path, {"text": "Hi", "annotation_id": other["annotation_id"]}, 404)
        self.assertEqual(self.client.delete(path).status_code, 405)

    def test_edits_in_a_row_are_one_entry_until_the_work_is_sent_back(self):
        row = self.add()
        for width in (0.2, 0.21, 0.22):
            row = self.change(self.save(row, box={**BOX, "bbox_width": width}))[row["annotation_id"]]
        row = self.act(row, "return", comment="Too wide")
        self.change(self.save(row, box={**BOX, "bbox_width": 0.1}))
        found = {(item["action"], item["times"]) for item in self.review()["history"]}
        self.assertEqual(found, {("created", 1), ("edited", 3), ("edited", 1), ("needs_correction", 1)})


class QueueTests(ReviewCase):
    def test_the_queue_shows_shapes_and_filters(self):
        self.add()
        self.on(self.images[2], polygon=TRIANGLE)
        page = self.queue(limit=1)
        self.assertEqual((page["total"], len(page["images"]), len(page["images"][0]["annotations"])), (2, 1, 1))
        self.assertEqual(len(self.queue("")["images"]), 3)
        self.assertEqual(self.ok(self.client.get(f"{self.base}/review?state=other"), 400)["success"], False)

    def test_close_ups_show_each_annotation_in_order(self):
        row = self.add()
        path = f"/annotation/images/{self.image}/close-ups"
        gone = "00000000-0000-4000-8000-000000000000"
        answer = self.client.get(path, query_string={"ids": ",".join([gone, row["annotation_id"], gone, gone])})
        sheet = studio_tests.Image.open(io.BytesIO(answer.data)).convert("RGB")
        self.assertEqual(sheet.size, (480, 320))
        self.assertGreater(min(sheet.getpixel((80, 80))), 225)  # Empty
        self.assertLessEqual(max(abs(value - 201) for value in sheet.getpixel((240, 80))), 3)  # The photo's grey
        other = self.on(self.images[0])["annotation_id"]
        foreign = studio_tests.Image.open(io.BytesIO(self.client.get(path, query_string={"ids": other}).data)).convert("RGB")
        self.assertGreater(min(foreign.getpixel((80, 80))), 225)
        for ids in ("", ",".join([gone] * 25)):
            self.assertEqual(self.client.get(path, query_string={"ids": ids}).status_code, 400)
        self.assertEqual(self.login("operator", "operator123").get(path, query_string={"ids": other}).status_code, 409)

    def test_accepting_many(self):
        first, second = self.on(self.images[0]), self.on(self.images[1])
        self.on(self.images[2])
        result = self.accept(*self.images[:2])
        self.assertEqual((result["accepted"], result["images"], result["left"]),
                         (2, 2, {"made_by_model": 0, "changed": 0, "needs_correction": 0}))
        self.assertEqual([self.revisions(row["annotation_id"]) for row in (first, second)], [["created", "accepted"]] * 2)
        self.assertEqual(self.names("review"), ["frame-2.png"])
        self.assertEqual(self.accept(*self.images[:2])["accepted"], 0)

    def test_model_output_is_never_accepted_in_bulk(self):
        row = self.add()
        self.made_by_model(row)
        self.assertTrue(self.queue()["images"][0]["annotations"][0]["made_by_model"])
        result = self.accept(self.image)
        self.assertEqual((result["accepted"], result["left"]["made_by_model"]), (0, 1))
        self.assertEqual(self.rows("SELECT status FROM annotations"), [("draft",)])
        self.assertEqual(self.act(row, "accept")["status"], "accepted")  # One person, one annotation.

    def test_what_changed_after_the_page_loaded_is_left(self):
        row = self.add()
        seen = self.queue()["seen"]
        self.change(self.save(row, box={**BOX, "bbox_width": 0.2}))
        self.add(polygon=TRIANGLE)
        result = self.accept(self.image, seen=seen)
        self.assertEqual((result["accepted"], result["left"]["changed"]), (0, 2))

    def test_work_that_was_sent_back_is_left(self):
        self.act(self.add(), "return", comment="Too wide")
        self.on(self.images[2])
        self.send(f"/annotation/images/{self.images[2]}/correction", {"needed": True, "text": "Clip missing"})
        self.assertEqual(self.accept(*self.images[1:])["left"]["needs_correction"], 2)

    def test_bad_requests_change_nothing(self):
        self.add()
        self.accept(self.image, confirm=False, status=400)
        self.accept(self.image, seen="1", status=400)
        self.accept(status=400)
        self.accept(self.image, "unknown", status=404)
        self.assertEqual(self.rows("SELECT status FROM annotations"), [("draft",)])


class AccessTests(ReviewCase):
    def test_operators_read_and_maintenance_reviews(self):
        self.add()
        operator = self.login("operator", "operator123")
        operator.post("/projects/open", json={"projectId": self.project["projectId"]})
        image = f"/annotation/images/{self.image}"
        for path in (f"{image}/review", f"{self.base}/review", f"{self.base}/audit.csv"):
            self.assertEqual(operator.get(path).status_code, 200)
            self.assertEqual(studio_tests.app.app.test_client().get(path).status_code, 401)
        self.send(f"{image}/comments", {"text": "Hi"}, 403, operator)
        self.send(f"{image}/correction", {"needed": True, "text": "Hi"}, 403, operator)
        body = {"confirm": True, "image_ids": [self.image], "seen": 99}
        self.send(f"{self.base}/review/accept", body, 403, operator)
        # One user at a time has a project open for changes.
        self.ok(self.client.post("/projects/close"))
        worker = self.login("maintenance", "maint123")
        self.send("/projects/open", {"projectId": self.project["projectId"]}, client=worker)
        self.assertEqual(self.send(f"{self.base}/review/accept", body, 200, worker)["accepted"], 1)

    def test_archived_datasets_do_not_change(self):
        self.add()
        self.ok(self.client.delete(self.base))
        for path, body in ((f"/annotation/images/{self.image}/comments", {"text": "Hi"}),
                           (f"/annotation/images/{self.image}/correction", {"needed": True, "text": "Hi"}),
                           (f"{self.base}/review/accept", {"confirm": True, "image_ids": [self.image], "seen": 99})):
            self.assertGreaterEqual(self.client.post(path, json=body).status_code, 400)
        self.assertEqual(self.review()["total"], 1)


class KeepingTests(ReviewCase):
    def test_the_audit_file_is_complete(self):
        row = self.act(self.add(), "return", comment="=1+1")
        self.act(row, "accept")
        self.ok(self.client.post(f"{self.base}/images/remove", json={"image_ids": [self.image]}))
        answer = self.client.get(f"{self.base}/audit.csv")
        found = list(csv.DictReader(io.StringIO(answer.get_data(as_text=True))))
        self.assertEqual({item["action"] for item in found}, {"created", "needs_correction", "commented", "accepted", "images_removed"})
        self.assertEqual({item["image"] for item in found if item["annotation_id"]}, {"frame-1.png"})
        self.assertIn("'=1+1", {item["detail"] for item in found})
        self.assertEqual({item["user"] for item in found}, {"admin"})

    def test_copies_and_restored_images_keep_the_review(self):
        self.act(self.add(), "return", comment="Too wide")
        self.send(f"/annotation/images/{self.image}/correction", {"needed": True, "text": "Clip missing"})
        before = self.review()
        self.ok(self.client.post(f"{self.base}/images/remove", json={"image_ids": [self.image]}))
        self.ok(self.client.post(f"{self.base}/images/restore", json={"image_ids": [self.image]}))
        self.assertEqual(self.review(), before)
        copy = self.ok(self.client.post(f"{self.base}/duplicate", json={"name": "Copy"}))["dataset"]["dataset_id"]
        for _attempt in range(200):
            found = next(item for item in self.ok(self.client.get("/annotation/datasets/summary"))["datasets"] if item["dataset_id"] == copy)
            if found["status"] == "active":
                break
            time.sleep(0.05)
        self.assertEqual(found["correction_images"], 1)
        image = self.ok(self.client.get(f"/annotation/datasets/{copy}/review?state=correction"))["images"][0]["image_id"]
        history = self.review(image)["history"]
        self.assertEqual({item["detail"] for item in history if item["action"] == "needs_correction"}, {"Too wide", "Clip missing"})
        own = {row["annotation_id"] for row in self.ok(self.client.get(f"/annotation/images/{image}/studio"))["annotations"]}
        self.assertEqual({item["annotation_id"] for item in history if item["annotation_id"]}, own)

    def test_a_phase_4_database_is_upgraded_with_a_backup(self):
        folder = self.folder / "old"
        (folder / "tools" / "tool_001").mkdir(parents=True)
        with patch("annotation.migrations.SCHEMA_VERSION", 2), patch("annotation.migrations._V3_COLUMNS", ()), \
                patch("annotation.migrations._V3_STATEMENTS", ()):
            store._connect(folder).close()
        connection = store._connect(folder)
        columns = [row[1] for row in connection.execute("PRAGMA table_info(annotations)")]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        connection.close()
        self.assertEqual((version, "needs_correction" in columns), (migrations.SCHEMA_VERSION, True))
        self.assertEqual(len(list((folder / "backups").iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
