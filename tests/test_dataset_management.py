"""Dataset management through the HTTP API: images, categories, splits, copies, archiving, and isolation."""

import io
import os
import sqlite3
import sys
import tempfile
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-sim-")

import app
from annotation import store
from annotation.datasets import copying
from annotation.datasets.splits import plan_split, source_key
from platform_jobs.runner import import_runner

RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}


def picture(seed, width=80, height=60):
    buffer = io.BytesIO()
    pixels = np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype="uint8")
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


class ManagementTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.login("admin")
        project = self.ok(self.client.post("/projects", json={"name": f"Man{uuid.uuid4().hex[:8]}"}))["project"]
        self.project_id = project["projectId"]
        self.ok(self.client.post("/projects/open", json={"projectId": self.project_id}))
        self.folder = Path(app.projects_root) / project["name"]
        self.dataset = store.create_dataset(self.folder, self.project_id, "Main", "RHS")["dataset_id"]
        self.url = f"/annotation/datasets/{self.dataset}"

    def tearDown(self):
        self.login("admin")
        self.client.post("/projects/close", json={"discard": True})

    def login(self, role):
        with self.client.session_transaction() as session:
            session["username"] = role
            session["role"] = role

    def ok(self, response, status=200):
        self.assertEqual(response.status_code, status, response.get_json())
        return response.get_json()

    def add(self, count, dataset=None, first=0, split="capture", names=None):
        return [store.register_image(self.folder, self.project_id, dataset or self.dataset,
                                     (names or {}).get(index, f"p{first + index:03}.png"), picture(first + index), split)["image_id"]
                for index in range(count)]

    def box(self, image, name="present", accept=False):
        row = store.create_annotation(self.folder, self.project_id, image, {
            "class_name": name, "bbox_cx": .5, "bbox_cy": .5, "bbox_width": .2, "bbox_height": .2})
        if accept:
            store.accept_annotation(self.folder, self.project_id, row["annotation_id"])
        return row["annotation_id"]

    def rows(self, query, *values):
        with closing(sqlite3.connect(self.folder / "tools/tool_001/annotations.db")) as connection:
            return connection.execute(query, values).fetchall()

    def summary(self, dataset=None):
        found = self.ok(self.client.get("/annotation/datasets/summary"))["datasets"]
        return next(item for item in found if item["dataset_id"] == (dataset or self.dataset))

    def test_details_change_and_names_stay_unique(self):
        other = store.create_dataset(self.folder, self.project_id, "Other", "TOP")["dataset_id"]
        changed = self.ok(self.client.patch(self.url, json={"name": " Front ", "description": "Bolts", "view": "general"}))["dataset"]
        self.assertEqual((changed["name"], changed["description"], changed["view"]), ("Front", "Bolts", "GENERAL"))
        for body in ({"name": "Other"},):
            self.ok(self.client.patch(self.url, json=body), 409)
        for body in ({"name": "a/b"}, {"name": ""}, {"name": 5}, {"view": "UP"}, {"view": None}, {"description": 7}):
            self.ok(self.client.patch(self.url, json=body), 400)
        self.assertEqual(self.summary()["name"], "Front")
        self.assertEqual(self.summary(other)["name"], "Other")
        history = self.ok(self.client.get(f"{self.url}/statistics"))["statistics"]["history"]
        self.assertEqual((history[0]["actor"], history[0]["action"]), ("admin", "updated"))

    def test_counts_and_filters_agree(self):
        images = self.add(5)
        store.create_dataset(self.folder, self.project_id, "Empty", "TOP")
        self.box(images[0]); self.box(images[0], accept=True)
        self.box(images[1], accept=True)
        store.reject_annotation(self.folder, self.project_id, self.box(images[2]))
        found = self.summary()
        self.assertEqual((found["images"], found["annotated"], found["unannotated"], found["pending_images"]), (5, 2, 3, 1))
        self.assertEqual((found["annotations"], found["pending_annotations"]), (4, 1))
        stats = self.ok(self.client.get(f"{self.url}/statistics"))["statistics"]
        self.assertEqual(stats["images"]["states"], {"unannotated": 2, "pending": 1, "reviewed": 1, "rejected": 1})
        self.assertEqual(stats["annotations"]["statuses"], {"draft": 1, "accepted": 2, "rejected": 1})
        self.assertEqual(stats["annotations"]["sizes"], {"small": 3, "medium": 0, "large": 0})  # 16 x 12 pixels, rejected left out
        self.assertEqual(stats["categories"][0]["total"], 4)
        for state, total in stats["images"]["states"].items():
            self.assertEqual(self.ok(self.client.get(f"{self.url}/browse?state={state}"))["total"], total, state)
        page = self.ok(self.client.get(f"{self.url}/browse?limit=2&offset=4"))
        self.assertEqual((page["total"], len(page["images"])), (5, 1))
        self.assertEqual(self.ok(self.client.get(f"{self.url}/browse?search=P003"))["total"], 1)
        self.assertEqual(self.ok(self.client.get(f"{self.url}/browse?search=%25"))["total"], 0)
        self.assertEqual(self.ok(self.client.get(f"{self.url}/browse?category=0"))["total"], 2)
        self.ok(self.client.get(f"{self.url}/browse?state=odd"), 400)

    def test_the_list_shows_a_few_photos_from_all_parts_of_a_dataset(self):
        self.assertEqual(self.summary()["covers"], [])
        images = self.add(2)
        self.assertEqual(self.summary()["covers"], images)
        images += self.add(18, first=2)
        covers = self.summary()["covers"]
        self.assertEqual((len(covers), len(set(covers)), covers[0]), (6, 6, images[0]))
        self.assertEqual(covers, [item for item in images if item in covers])
        self.assertGreaterEqual(images.index(covers[-1]), 15)
        self.ok(self.client.post(f"{self.url}/images/remove", json={"image_ids": [images[0]]}))
        self.assertNotIn(images[0], self.summary()["covers"])

    def test_removed_images_leave_every_reader_and_come_back_whole(self):
        images = self.add(3, split="train")
        self.box(images[0], accept=True); self.box(images[0])
        before = self.rows("SELECT * FROM images ORDER BY image_id"), self.rows("SELECT * FROM annotations ORDER BY annotation_id")
        label = self.folder / f"tools/tool_001/labels/{self.dataset}/p000.txt"
        self.assertTrue(label.read_text())
        result = self.ok(self.client.post(f"{self.url}/images/remove", json={"image_ids": [images[0]]}))
        self.assertEqual((result["removed"], result["annotations"]), (1, 2))
        self.assertEqual(label.read_text(), "")
        self.assertEqual(len(store.list_images(self.folder, self.project_id, self.dataset)), 2)
        self.ok(self.client.get(f"/annotation/images/{images[0]}"), 404)
        self.assertEqual(self.summary()["annotations"], 0)
        self.assertNotIn("p000.png", self.client.get(f"{self.url}/coco/preview").get_data(as_text=True))
        self.assertTrue((self.folder / f"tools/tool_001/images/{self.dataset}/p000.png").is_file())
        self.assertEqual(self.ok(self.client.get(f"{self.url}/images/removed"))["images"][0]["annotation_count"], 2)
        self.ok(self.client.post(f"{self.url}/images/restore", json={"image_ids": [images[0]]}))
        after = self.rows("SELECT * FROM images ORDER BY image_id"), self.rows("SELECT * FROM annotations ORDER BY annotation_id")
        self.assertEqual(before, after)
        self.assertTrue(label.read_text())

    def test_a_bad_id_removes_nothing_and_a_readded_image_is_not_doubled(self):
        images = self.add(2)
        self.ok(self.client.post(f"{self.url}/images/remove", json={"image_ids": [images[0], "nope"]}), 404)
        self.assertEqual(self.summary()["images"], 2)
        for bad in ([], "x", [1], None, [str(n) for n in range(501)]):
            self.ok(self.client.post(f"{self.url}/images/remove", json={"image_ids": bad}), 400)
        self.ok(self.client.post(f"{self.url}/images/remove", json={"image_ids": [images[0]]}))
        self.add(1)
        result = self.ok(self.client.post(f"{self.url}/images/restore", json={"image_ids": [images[0]]}))
        self.assertEqual((result["restored"], len(result["skipped"])), (0, 1))
        self.assertEqual(self.summary()["images"], 2)

    def test_categories_rename_and_close_the_gap(self):
        images = self.add(2)
        for name in ("Bolt", "Clip"):
            self.ok(self.client.post(f"{self.url}/categories", json={"name": name}))
        self.ok(self.client.post(f"{self.url}/categories", json={"name": "bolt"}), 409)
        self.box(images[0], "Clip", accept=True)
        self.box(images[1], "Clip")
        self.ok(self.client.post(f"{self.url}/images/remove", json={"image_ids": [images[1]]}))
        self.ok(self.client.delete(f"{self.url}/categories/2"), 409)
        self.ok(self.client.patch(f"{self.url}/categories/2", json={"name": "Clamp"}))
        after = self.ok(self.client.delete(f"{self.url}/categories/1"))["categories"]
        self.assertEqual([(item["class_id"], item["class_name"]) for item in after], [(0, "present"), (1, "Clamp")])
        self.ok(self.client.post(f"{self.url}/images/restore", json={"image_ids": [images[1]]}))
        self.assertEqual(set(self.rows("SELECT class_id, class_name FROM annotations")), {(1, "Clamp")})
        self.assertTrue((self.folder / f"tools/tool_001/labels/{self.dataset}/p000.txt").read_text().startswith("1 "))
        self.ok(self.client.delete(f"{self.url}/categories/0"))
        self.ok(self.client.delete(f"{self.url}/categories/9"), 404)

    def test_split_covers_every_image_once_and_repeats(self):
        self.add(20)
        body = {"confirm": True, "ratios": RATIOS, "seed": 7, "scope": "all"}
        first = self.ok(self.client.post(f"{self.url}/splits", json=body))["split"]
        self.assertEqual(first["counts"], {"train": 14, "valid": 4, "test": 2})
        placed = self.rows("SELECT image_id, split FROM images ORDER BY image_id")
        self.ok(self.client.post(f"{self.url}/splits", json=body))
        self.assertEqual(placed, self.rows("SELECT image_id, split FROM images ORDER BY image_id"))
        self.ok(self.client.post(f"{self.url}/splits", json={**body, "scope": "unassigned"}), 409)
        self.add(10, first=20)
        self.ok(self.client.post(f"{self.url}/splits", json={**body, "scope": "unassigned"}))
        after = dict(self.rows("SELECT image_id, split FROM images"))
        self.assertTrue(all(after[image] == split for image, split in placed))
        self.assertEqual(self.summary()["splits"], {"train": 21, "valid": 6, "test": 3, "capture": 0})
        for bad in ({"ratios": {"train": .5, "val": .2, "test": .1}}, {"seed": -1}, {"seed": "1"}, {"seed": 2**63}, {"scope": "x"},
                    {"ratios": None}, {"confirm": False}, {"ratios": {"train": 1, "val": 0, "test": 0}}):
            self.ok(self.client.post(f"{self.url}/splits", json={**body, **bad}), 400)

    def test_copies_of_one_photo_share_a_split(self):
        self.assertEqual(source_key("a_jpg.rf.0123abcd.jpg"), source_key("a_jpg.rf.ffff0000.jpg"))
        self.assertNotEqual(source_key("a.jpg"), source_key("b.jpg"))
        images = [(f"{photo}-{copy}", f"photo{photo}_jpg.rf.{photo:04x}{copy:04x}.jpg", "capture") for photo in range(30) for copy in range(3)]
        placed = plan_split(images, RATIOS, 3, "all")
        self.assertEqual(len(placed), 90)
        for photo in range(30):
            self.assertEqual(len({placed[f"{photo}-{copy}"] for copy in range(3)}), 1)
        counts = [list(placed.values()).count(name) for name in ("train", "valid", "test")]
        self.assertEqual(counts, [63, 18, 9])
        # A new copy of an assigned photo joins it.
        self.assertEqual(plan_split([("a", "x.rf.11.jpg", "test"), ("b", "x.rf.22.jpg", "capture"), ("c", "y.jpg", "train")],
                                    RATIOS, 1, "unassigned"), {"b": "test"})

    def test_chosen_images_change_split(self):
        images = self.add(3)
        self.assertEqual(self.ok(self.client.post(f"{self.url}/images/split", json={"image_ids": images[:2], "split": "test"}))["changed"], 2)
        self.assertEqual(self.summary()["splits"]["test"], 2)
        self.ok(self.client.post(f"{self.url}/images/split", json={"image_ids": images, "split": "val"}), 400)

    def test_a_copy_is_complete_and_independent(self):
        images = self.add(25, split="train")
        accepted = self.box(images[0], accept=True)
        self.box(images[1])
        copy = self.ok(self.client.post(f"{self.url}/duplicate", json={"name": "Copy"}))["dataset"]["dataset_id"]
        self.assertTrue(import_runner.wait(f"copy:{copy}", 30))
        found, origin = self.summary(copy), self.summary()
        self.assertEqual(found["status"], "active")
        for field in ("images", "annotated", "annotations", "pending_annotations", "splits"):
            self.assertEqual(found[field], origin[field], field)
        paths = [self.folder / row[0] for row in self.rows("SELECT relative_image_path FROM images ORDER BY checksum")]
        self.assertEqual(len({(path.stat().st_ino) for path in paths}), 50)
        url = f"/annotation/datasets/{copy}"
        self.ok(self.client.patch(f"{url}/categories/0", json={"name": "Renamed"}))
        theirs = [row["image_id"] for row in self.ok(self.client.get(f"{url}/browse"))["images"]]
        self.ok(self.client.post(f"{url}/images/remove", json={"image_ids": theirs}))
        self.assertEqual(self.summary(), origin)
        self.assertEqual(self.rows("SELECT class_name, status FROM annotations WHERE annotation_id = ?", accepted), [("present", "accepted")])
        self.ok(self.client.post(f"{self.url}/duplicate", json={"name": "Copy"}), 409)

    def test_an_interrupted_copy_is_hidden_and_continues(self):
        self.add(45)
        real, calls = copying._copy_file, []

        def fail_later(source, target):
            calls.append(target)
            if len(calls) == 30:
                raise OSError("disk")
            real(source, target)

        with patch.object(copying, "_copy_file", fail_later), self.assertLogs("aie", "ERROR"):
            copy = self.ok(self.client.post(f"{self.url}/duplicate", json={"name": "Copy"}))["dataset"]["dataset_id"]
            self.assertTrue(import_runner.wait(f"copy:{copy}", 30))
        found = self.summary(copy)
        self.assertEqual((found["status"], found["copy"]), ("copying", {"done": 20, "total": 45, "running": False}))
        self.assertNotIn(copy, [item["dataset_id"] for item in store.list_datasets(self.folder, self.project_id)])
        self.ok(self.client.patch(f"/annotation/datasets/{copy}", json={"name": "No"}), 409)
        self.ok(self.client.patch(f"{self.url}/categories/0", json={"name": "No"}), 409)
        self.ok(self.client.delete(f"/annotation/datasets/{copy}"))
        self.assertEqual(self.ok(self.client.post(f"/annotation/datasets/{copy}/restore"))["dataset"]["status"], "copying")
        self.ok(self.client.post(f"/annotation/datasets/{copy}/resume-copy"))
        self.assertTrue(import_runner.wait(f"copy:{copy}", 30))
        self.assertEqual((self.summary(copy)["status"], self.summary(copy)["images"]), ("active", 45))
        self.assertFalse(list(self.folder.rglob("*.tmp")))

    def test_archiving_hides_and_protects_but_keeps_everything(self):
        images = self.add(2)
        self.box(images[0])
        counts = self.rows("SELECT (SELECT COUNT(*) FROM images), (SELECT COUNT(*) FROM annotations)")
        self.ok(self.client.delete(self.url))
        self.assertEqual(self.ok(self.client.get("/annotation/datasets"))["datasets"], [])
        self.assertEqual(self.ok(self.client.get("/annotation/training-dataset/preview"))["preview"]["datasets"], [])
        self.assertNotIn(self.dataset, self.client.get("/annotation/training-readiness").get_data(as_text=True))
        self.ok(self.client.post(f"{self.url}/images/remove", json={"image_ids": images}), 409)
        self.ok(self.client.post(f"{self.url}/duplicate", json={"name": "x"}), 409)
        self.assertEqual(self.rows("SELECT (SELECT COUNT(*) FROM images), (SELECT COUNT(*) FROM annotations)"), counts)
        self.ok(self.client.post(f"{self.url}/restore"))
        self.assertEqual(self.summary()["images"], 2)
        self.ok(self.client.post(f"{self.url}/restore"), 409)

    def test_a_running_import_blocks_changes_it_would_not_see(self):
        self.add(1)
        with closing(sqlite3.connect(self.folder / "tools/tool_001/annotations.db")) as connection, connection:
            connection.execute(
                """INSERT INTO import_jobs (import_id, project_id, name, source_type, status, stage, dataset_id, created_by, created_at, updated_at)
                VALUES (?, ?, 'x', 'zip', 'interrupted', 'commit', ?, 'admin', '', '')""", (uuid.uuid4().hex, self.project_id, self.dataset))
        self.ok(self.client.post(f"{self.url}/categories", json={"name": "Bolt"}))
        self.ok(self.client.delete(f"{self.url}/categories/1"), 409)  # The stopped import still refers to category IDs.
        self.ok(self.client.post(f"{self.url}/duplicate", json={"name": "x"}), 409)

    def test_operators_read_and_only_admin_archives(self):
        images = self.add(3)
        self.login("operator")
        for path in ("/annotation/datasets/summary", f"{self.url}/statistics", f"{self.url}/browse", f"{self.url}/categories",
                     f"{self.url}/images/removed", f"/annotation/images/{images[0]}/thumbnail"):
            self.assertEqual(self.client.get(path).status_code, 200, path)
        writes = [("patch", "", {"name": "x"}), ("delete", "", {}), ("post", "/restore", {}), ("post", "/duplicate", {"name": "x"}),
                  ("post", "/resume-copy", {}), ("post", "/splits", {}), ("post", "/images/split", {}), ("post", "/images/remove", {"image_ids": images}),
                  ("post", "/images/restore", {}), ("post", "/categories", {"name": "x"}), ("patch", "/categories/0", {}), ("delete", "/categories/0", {})]
        for method, path, body in writes:
            self.ok(getattr(self.client, method)(self.url + path, json=body), 403)
        self.login("maintenance")
        self.ok(self.client.delete(self.url), 403)
        self.ok(self.client.patch(self.url, json={"name": "By maintenance"}))
        self.ok(self.client.get("/annotation/datasets/nope/statistics"), 404)
        self.assertEqual(self.summary()["images"], 3)

    def test_thumbnail_is_small_and_outside_the_project(self):
        image = store.register_image(self.folder, self.project_id, self.dataset, "big.png", picture(1, 1600, 1200))["image_id"]
        response = self.client.get(f"/annotation/images/{image}/thumbnail")
        with Image.open(io.BytesIO(response.data)) as opened:
            self.assertEqual((opened.format, opened.size), ("JPEG", (320, 240)))
        response.close()
        self.assertFalse([path for path in self.folder.rglob("*.jpg")])
        self.assertEqual(self.client.get("/annotation/images/nope/thumbnail").status_code, 404)


if __name__ == "__main__":
    unittest.main()
