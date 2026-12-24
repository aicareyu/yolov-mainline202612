"""Exports: what they hold, that other tools can load them, and what happens when something goes wrong."""

import contextlib
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import test_annotation_reviews as review_tests
import test_annotation_studio as studio_tests
from annotation import exporting
from annotation.coco_export import _rle
from platform_jobs.runner import export_runner, import_runner

HTTP, BOX, TRIANGLE, Image = "/annotation/exports", studio_tests.BOX, studio_tests.TRIANGLE, studio_tests.Image
SECOND = {"bbox_cx": 0.2, "bbox_cy": 0.3, "bbox_width": 0.1, "bbox_height": 0.2}


class ExportCase(review_tests.ReviewCase):
    def sql(self, statement, *values):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        with connection:
            connection.execute(statement, values)
        connection.close()

    def accepted(self, image, **shape):
        return self.act(self.on(image, **shape), "accept")

    def split(self, *names):
        for image, name in zip(self.images, names):
            self.send(f"{self.base}/images/split", {"image_ids": [image], "split": name})

    def ready(self):
        """One finished image in each split: a box, a polygon, and a box of another category."""
        self.split("train", "valid", "test")
        self.send(f"{self.base}/categories", {"name": "it's: \"odd\""})
        self.accepted(self.images[0])
        self.accepted(self.images[1], polygon=TRIANGLE)
        self.image = self.images[2]
        key = str(uuid.uuid4())
        self.act(self.change({"action": "save", "annotation_id": key, "class_name": "it's: \"odd\"", "box": SECOND})[key], "accept")

    def body(self, format="coco", version=None, **options):
        return {"dataset_id": self.dataset["dataset_id"], "format": format, "version_id": version, "options": options, "confirm": True}

    def preview(self, *args, **options):
        return self.send(f"{HTTP}/preview", self.body(*args, **options))["preview"]

    def settle(self, export_id):
        self.assertTrue(export_runner.wait(export_id, 60))
        return self.ok(self.client.get(f"{HTTP}/{export_id}"))["export"]

    def export(self, *args, status="completed", **options):
        job = self.settle(self.send(HTTP, self.body(*args, **options))["export"]["export_id"])
        self.assertEqual(job["status"], status, job)
        return job

    def data(self, job):
        answer = self.client.get(f"{HTTP}/{job['export_id']}/download")
        self.assertEqual(answer.status_code, 200)
        data = answer.data
        answer.close()
        return data

    def unzip(self, job):
        target = Path(tempfile.mkdtemp(prefix="export-"))
        self.addCleanup(shutil.rmtree, target, True)
        with zipfile.ZipFile(io.BytesIO(self.data(job))) as archive:
            self.assertIsNone(archive.testzip())
            archive.extractall(target)
        return target

    def names(self, root):
        return sorted(item.relative_to(root).as_posix() for item in root.rglob("*") if item.is_file())

    def version(self, name="v1"):
        self.send("/annotation/coco-master/publish", {"confirm": True, "dataset_id": self.dataset["dataset_id"],
                                                      "version_name": name, "split_mode": "preserve"})
        return self.ok(self.client.get("/annotation/coco-master/versions"))["versions"][0]["version_id"]


class CocoTests(ExportCase):
    def test_one_file_loads_with_pycocotools(self):
        from pycocotools.coco import COCO

        self.ready()
        root = self.unzip(self.export())
        self.assertEqual(self.names(root), ["annotations.json", "images/test/frame-2.png", "images/train/frame-0.png", "images/val/frame-1.png"])
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(str(root / "annotations.json"))
        self.assertEqual((coco.dataset["info"]["description"], coco.dataset["info"]["version"]), ("Set", "accepted"))
        self.assertEqual([item["name"] for item in coco.loadCats(coco.getCatIds())], ["present", "it's: \"odd\""])
        found = {}
        for image in coco.loadImgs(coco.getImgIds()):
            with Image.open(root / "images" / image["file_name"]) as picture:
                self.assertEqual(picture.size, (image["width"], image["height"]))
            (found[image["split"]],) = coco.loadAnns(coco.getAnnIds(image["id"]))
        self.assertEqual(found["train"]["bbox"], [30, 10, 20, 20])
        self.assertNotIn("segmentation", found["train"])
        self.assertEqual(found["val"]["segmentation"], [[20, 10, 60, 10, 40, 30]])
        self.assertEqual(int(coco.annToMask(found["val"]).any()), 1)
        self.assertEqual((found["test"]["bbox"], found["test"]["category_id"]), ([12, 8, 8, 8], 1))

    def test_one_file_per_split(self):
        self.ready()
        root = self.unzip(self.export(one_file=False))
        for name in ("train", "val", "test"):
            document = json.loads((root / f"annotations/instances_{name}.json").read_text())
            self.assertEqual((len(document["images"]), len(document["annotations"]), len(document["categories"])), (1, 1, 2))
            self.assertTrue((root / "images" / name / document["images"][0]["file_name"]).is_file())

    def test_a_mask_with_a_hole_stays_exact(self):
        from pycocotools import mask

        pixels = np.zeros((studio_tests.HEIGHT, studio_tests.WIDTH), dtype=np.uint8)
        pixels[0:30, 0:50] = 255
        pixels[10:15, 20:24] = 0
        folder = self.folder / "tools" / "tool_001"
        Image.fromarray(pixels).save(folder / "hole.png")
        found = _rle(self.folder, "tools/tool_001/hole.png", studio_tests.WIDTH, studio_tests.HEIGHT)
        self.assertEqual(found["counts"][0], 0)
        encoded = mask.frPyObjects(found, studio_tests.HEIGHT, studio_tests.WIDTH)
        self.assertTrue((mask.decode(encoded) == (pixels > 0)).all())
        # The same through a version and an export, for an annotation that has a mask and no polygon.
        self.ready()
        self.sql("UPDATE annotations SET polygon_json = NULL, mask_relative_path = 'tools/tool_001/hole.png' WHERE image_id = ?", self.images[0])
        for source in (None, self.version()):
            document = json.loads((self.unzip(self.export("coco", source)) / "annotations.json").read_text())
            stored = next(item["segmentation"] for item in document["annotations"] if isinstance(item.get("segmentation"), dict))
            self.assertEqual(stored, found)

    def test_importing_the_export_gives_the_same_dataset(self):
        self.ready()
        for format in ("coco", "yolo"):
            with self.subTest(format):
                data = self.data(self.export(format))
                job = self.send("/annotation/imports", {"name": format, "source_type": "zip"})["import"]["import_id"]
                self.ok(self.client.put(f"/annotation/imports/{job}/archive", data=data))
                self.send(f"/annotation/imports/{job}/scan", {})
                self.assertTrue(import_runner.wait(job, 60))
                checked = self.ok(self.client.get(f"/annotation/imports/{job}"))["import"]
                self.assertEqual((checked["status"], checked["issues"]), ("ready", {"error": 0, "warning": 0, "info": 0}))
                self.send(f"/annotation/imports/{job}/confirm", {"confirm": True, "name": format})
                self.assertTrue(import_runner.wait(job, 60))
                new = self.ok(self.client.get(f"/annotation/imports/{job}"))["import"]["dataset_id"]
                query = """SELECT images.checksum, images.split, class_name, ROUND(bbox_cx, 4), ROUND(bbox_cy, 4), ROUND(bbox_width, 4),
                    ROUND(bbox_height, 4), polygon_json IS NULL FROM annotations JOIN images USING (image_id) WHERE dataset_id = ? ORDER BY 1"""
                before, after = self.rows(query, self.dataset["dataset_id"]), self.rows(query, new)
                if format == "yolo":
                    before, after = [row[:-1] for row in before], [row[:-1] for row in after]
                self.assertEqual(after, before)


class YoloTests(ExportCase):
    def test_ultralytics_and_yolov5_load_it(self):
        self.ready()
        root = self.unzip(self.export("yolo"))
        self.assertEqual(self.names(root), ["data.yaml", "images/test/frame-2.png", "images/train/frame-0.png", "images/val/frame-1.png",
                                            "labels/test/frame-2.txt", "labels/train/frame-0.txt", "labels/val/frame-1.txt"])
        self.assertEqual((root / "labels/train/frame-0.txt").read_text(), "0 0.500000 0.500000 0.250000 0.500000\n")
        self.assertEqual((root / "labels/test/frame-2.txt").read_text(), "1 0.200000 0.300000 0.100000 0.200000\n")
        script = """
import json, sys
from training.backends.yolo_entry import stay_offline
stay_offline(sys.argv[1])  # Ultralytics downloads a font even with YOLO_OFFLINE.
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
root = sys.argv[1]
data = check_det_dataset(root + '/data.yaml', autodownload=False)
found = {}
for split in ('train', 'val', 'test'):
    rows = YOLODataset(img_path=data[split], data=data, augment=False, imgsz=64).labels
    found[split] = [[row['cls'].ravel().tolist(), row['bboxes'].tolist()] for row in rows]
from utils.dataloaders import LoadImagesAndLabels
for split in ('train', 'val', 'test'):
    found['v5' + split] = [row[:, 0].tolist() for row in LoadImagesAndLabels(data[split], img_size=64, batch_size=1).labels]
print('RESULT' + json.dumps([data['names'], found]))
"""
        done = subprocess.run([sys.executable, "-c", script, str(root)], cwd=ROOT, capture_output=True, text=True, timeout=120,
                              env={**os.environ, "YOLO_CONFIG_DIR": str(root), "YOLO_OFFLINE": "true", "CUDA_VISIBLE_DEVICES": ""})
        self.assertIn("RESULT", done.stdout, done.stderr[-3000:])
        names, found = json.loads(done.stdout.split("RESULT")[1])
        self.assertEqual(names, {"0": "present", "1": "it's: \"odd\""})
        self.assertEqual((found["v5train"], found["v5val"], found["v5test"]), ([[0.0]], [[0.0]], [[1.0]]))
        ((classes, boxes),) = found["test"]
        self.assertEqual(classes, [1.0])
        np.testing.assert_allclose(boxes, [[0.2, 0.3, 0.1, 0.2]], atol=1e-5)

    def test_outlines_and_missing_splits_are_announced(self):
        self.split("train", "train", "capture")
        self.accepted(self.images[0], polygon=TRIANGLE)
        self.accepted(self.images[2])
        found = self.preview("yolo")
        self.assertEqual((found["images"], found["left_out"]), (1, {"no_annotations": 1, "no_split": 1}))
        self.assertEqual({item["code"] for item in found["warnings"]}, {"no_val", "outlines_become_boxes"})
        self.assertEqual(self.preview("coco")["splits"]["no_split"], 1)
        self.assertIn("images/frame-2.png", self.names(self.unzip(self.export("coco"))))

    def test_equal_names_do_not_share_a_label_file(self):
        self.split("train", "train", "valid")
        for image in self.images:
            self.accepted(image)
        self.sql("UPDATE images SET filename = 'Same.JPG' WHERE image_id = ?", self.images[0])
        self.sql("UPDATE images SET filename = '../same.png' WHERE image_id = ?", self.images[1])
        names = self.names(self.unzip(self.export("yolo")))
        self.assertEqual(len([name for name in names if name.startswith("labels/train/")]), 2)
        self.assertEqual(len({Path(name).stem.lower() for name in names if name.startswith("images/train/")}), 2)
        self.assertFalse([name for name in names if ".." in name.split("/")])


class ChoiceTests(ExportCase):
    def test_only_finished_images_unless_chosen_otherwise(self):
        self.accepted(self.images[0])
        self.accepted(self.images[1])
        self.on(self.images[1], box=SECOND)
        found = self.preview()
        self.assertEqual((found["images"], found["annotations"], found["left_out"]), (1, 1, {"waiting": 1, "no_annotations": 1}))
        found = self.preview(complete_only=False, include_empty=True)
        self.assertEqual((found["images"], found["annotations"], found["warnings"]), (3, 2, [{"code": "partly_reviewed", "count": 1}]))
        job = self.export(complete_only=False, include_empty=True)
        self.assertEqual((job["summary"]["images"], job["summary"]["annotations"]), (3, 2))
        self.send(f"/annotation/images/{self.images[0]}/correction", {"needed": True, "text": "Clip missing"})
        self.assertEqual(self.preview()["images"], 0)
        self.send(HTTP, self.body(), 409)

    def test_a_version_is_exported_as_it_was_published(self):
        self.ready()
        version = self.version("Batch 1")
        (key, image, revision), = self.rows("SELECT annotation_id, image_id, MAX(revision_id) FROM annotation_revisions WHERE image_id = ?", self.images[0])
        self.change({"action": "delete", "annotation_id": key, "revision": revision}, image=image)
        for format in ("coco", "yolo"):
            job = self.export(format, version)
            self.assertEqual((job["title"], job["summary"]["images"], job["summary"]["annotations"]), ("Batch 1", 3, 3))
        self.assertEqual(self.preview()["annotations"], 2)
        folder = self.folder / "tools" / "tool_001" / "coco_masters" / version
        photo = next((folder / "images" / "train").iterdir())
        photo.write_bytes(photo.read_bytes() + b"x")
        self.assertIn("changed after", self.export("coco", version, status="failed")["error"])
        (folder / "coco" / "instances_train.json").write_text("{}")
        self.send(f"{HTTP}/preview", self.body("coco", version), 409)

    def test_bad_requests(self):
        self.accepted(self.images[0])
        good = self.body()
        for change, status in (({"format": "voc"}, 400), ({"options": {"other": True}}, 400), ({"options": {"one_file": "yes"}}, 400),
                               ({"options": [1]}, 400), ({"dataset_id": None}, 400),
                               ({"dataset_id": "unknown"}, 404), ({"version_id": "../x"}, 404), ({"confirm": False}, 400)):
            with self.subTest(str(change)):
                self.send(HTTP, {**good, **change}, status)
        self.assertEqual(self.ok(self.client.get(HTTP))["exports"], [])


class FileTests(ExportCase):
    def test_damaged_and_missing_photos_are_left_out_and_named(self):
        for image in self.images:
            self.accepted(image)
        paths = [self.folder / row[0] for row in self.rows("SELECT relative_image_path FROM images ORDER BY filename")]
        paths[0].unlink()
        paths[1].write_bytes(b"broken")
        done = self.export()["summary"]
        self.assertEqual((done["images"], done["annotations"], done["problems"]), (1, 1, {"image_missing": 1, "image_changed": 1}))
        self.assertEqual({item["file"] for item in done["problem_files"]}, {"frame-0.png", "frame-1.png"})
        paths[2].unlink()
        self.assertIn("No image", self.export(status="failed")["error"])

    def test_a_rotation_tag_does_not_turn_the_photo(self):
        self.accepted(self.images[0])
        path = self.folder / self.rows("SELECT relative_image_path FROM images ORDER BY filename")[0][0]
        for kind in ("JPEG", "PNG"):
            with self.subTest(kind):
                photo = Image.fromarray(np.random.default_rng(1).integers(0, 255, (40, 80, 3), dtype="uint8"))
                tag = Image.Exif()
                tag[0x0112] = 6
                photo.save(path, format=kind, exif=tag)
                self.sql("UPDATE images SET checksum = ? WHERE filename = 'frame-0.png'", hashlib.sha256(path.read_bytes()).hexdigest())
                with Image.open(self.unzip(self.export()) / "images/train/frame-0.png") as after, Image.open(path) as before:
                    self.assertEqual((after.size, after.getexif().get(0x0112, 1)), ((80, 40), 1))
                    self.assertTrue((np.asarray(after) == np.asarray(before)).all())

    def test_removing_the_file_keeps_the_record(self):
        self.accepted(self.images[0])
        job = self.export()
        self.assertTrue(job["available"] and job["size"] > 0)
        self.assertRegex(job["file_name"], r"^Set-accepted-coco-\d{4}-\d\d-\d\d\.zip$")
        self.assertEqual(self.ok(self.client.delete(f"{HTTP}/{job['export_id']}"))["export"]["status"], "removed")
        self.assertEqual(self.client.get(f"{HTTP}/{job['export_id']}/download").status_code, 404)
        self.ok(self.client.delete(f"{HTTP}/{job['export_id']}"), 409)
        self.assertEqual(list(exporting._root(self.project["projectId"]).iterdir()), [])
        self.assertIn(("exported",), self.rows("SELECT action FROM dataset_events"))


class JobTests(ExportCase):
    def paused(self):
        """Starts an export that waits before its first photo."""
        go, reached, real = threading.Event(), threading.Event(), exporting._image_bytes
        self.addCleanup(go.set)

        def wait(*args):
            reached.set()
            go.wait(20)
            return real(*args)

        patcher = patch.object(exporting, "_image_bytes", wait)
        patcher.start()
        self.addCleanup(patcher.stop)
        export_id = self.send(HTTP, self.body(complete_only=False))["export"]["export_id"]
        self.assertTrue(reached.wait(20))
        return export_id, go

    def test_work_goes_on_during_an_export_and_does_not_change_it(self):
        self.accepted(self.images[0])
        export_id, go = self.paused()
        self.accepted(self.images[1])
        self.assertEqual(self.ok(self.client.get(f"{HTTP}/{export_id}"))["export"]["status"], "running")
        go.set()
        self.assertEqual(self.settle(export_id)["summary"]["annotations"], 1)

    def test_cancelling_leaves_no_file(self):
        self.accepted(self.images[0])
        export_id, go = self.paused()
        self.assertEqual(self.send(f"{HTTP}/{export_id}/cancel", {})["export"]["status"], "cancelled")
        go.set()
        self.assertEqual(self.settle(export_id)["status"], "cancelled")
        self.assertEqual(list(exporting._root(self.project["projectId"]).iterdir()), [])
        self.send(f"{HTTP}/{export_id}/cancel", {}, 409)

    def test_a_stopped_application_leaves_an_interrupted_export(self):
        self.accepted(self.images[0])
        export_id = self.export()["export_id"]
        area = exporting._area(self.project["projectId"], export_id)
        area.mkdir()
        self.sql("UPDATE export_jobs SET status = 'running', owner = 'earlier', heartbeat_at = ?", time.time())
        self.assertEqual(self.ok(self.client.get(HTTP))["exports"][0]["status"], "running")
        self.sql("UPDATE export_jobs SET heartbeat_at = ?", time.time() - 300)
        self.assertEqual(self.ok(self.client.get(HTTP))["exports"][0]["status"], "interrupted")
        self.assertFalse(area.exists())

    def test_a_full_disk_stops_the_export(self):
        self.accepted(self.images[0])
        usage = shutil.disk_usage("/")._replace(free=1000)
        with patch.object(exporting.shutil, "disk_usage", return_value=usage):
            job = self.export(status="failed")
        self.assertIn("disk space", job["error"])
        self.assertEqual(list(exporting._root(self.project["projectId"]).iterdir()), [])

    def test_operators_see_exports_but_cannot_make_or_take_them(self):
        self.accepted(self.images[0])
        job = f"{HTTP}/{self.export()['export_id']}"
        operator = self.login("operator", "operator123")
        operator.post("/projects/open", json={"projectId": self.project["projectId"]})
        self.assertEqual(len(self.ok(operator.get(HTTP))["exports"]), 1)
        for answer in (operator.post(HTTP, json=self.body()), operator.get(f"{job}/download"), operator.delete(job), operator.post(f"{job}/cancel")):
            self.assertEqual(answer.status_code, 403)
        self.assertEqual(studio_tests.app.app.test_client().get(f"{job}/download").status_code, 401)

    def test_a_copied_project_does_not_offer_the_file_of_the_first(self):
        self.accepted(self.images[0])
        self.export()
        self.ok(self.client.post("/projects/save"))
        copy = self.send("/projects/duplicate", {"projectId": self.project["projectId"], "name": f"Copy{uuid.uuid4().hex[:8]}"})["project"]
        self.send("/projects/open", {"projectId": copy["projectId"]})
        (job,) = self.ok(self.client.get(HTTP))["exports"]
        self.assertEqual((job["status"], job["available"]), ("completed", False))


if __name__ == "__main__":
    unittest.main()
