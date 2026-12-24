"""RHS Roboflow import copies draft boxes and leaves the source dataset unchanged."""

import hashlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
import uuid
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
from annotation.roboflow_import import import_source, source_tree_sha256
from annotation.sam2_engine.lifecycle import engine
from annotation.store import save_mask_annotation
from app_config import sqlite_path

RHS = ROOT / "datasets" / "rhs"


def _tree_hash(root):
    return source_tree_sha256(root)


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


def _jpeg(width=640, height=640, color=(20, 40, 60)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _write_source(root, images, names=None, nc=1):
    root = Path(root)
    for split in ("train", "valid", "test"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
    name_lines = "\n".join(f"- {name}" for name in (names or ["present"]))
    (root / "data.yaml").write_text(
        f"names:\n{name_lines}\nnc: {nc}\ntrain: train/images\nval: valid/images\ntest: test/images\n",
        encoding="utf-8",
    )
    for item in images:
        split = item["split"]
        image_path = root / split / "images" / item["name"]
        image_path.write_bytes(item.get("bytes") if item.get("bytes") is not None else _jpeg())
        if "lines" in item:
            (root / split / "labels" / f"{Path(item['name']).stem}.txt").write_text(
                item["lines"], encoding="utf-8"
            )


def _label_keys(root):
    keys = set()
    for split in ("train", "valid", "test"):
        label_dir = root / split / "labels"
        if not label_dir.is_dir():
            continue
        for path in label_dir.glob("*.txt"):
            for raw in path.read_text(encoding="utf-8").splitlines():
                parts = raw.split()
                if len(parts) != 5:
                    continue
                try:
                    values = (int(parts[0]),) + tuple(round(float(part), 6) for part in parts[1:])
                except ValueError:
                    continue
                if values[0] != 0:
                    continue
                keys.add((split, path.stem, values))
    return keys


class RhsImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_hash = _tree_hash(RHS)
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if _tree_hash(RHS) != cls.source_hash:
            raise AssertionError("datasets/rhs changed during import tests")
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during import tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Imp{uuid.uuid4().hex[:8]}", "description": "import"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.project_bytes = (self.folder / "project.aieproj").read_bytes()
        self.dataset_bytes = (self.folder / "tools" / "tool_001" / "dataset.json").read_bytes()

    def tearDown(self):
        self.assertEqual((self.folder / "tools" / "tool_001" / "dataset.json").read_bytes(), self.dataset_bytes)
        self.assertEqual(_tree_hash(RHS), self.source_hash)

    def test_preview_detects_rhs_counts_without_copying(self):
        before = _tree_hash(RHS)
        page = self.client.get("/station")
        self.assertIn("Select RHS Roboflow", page.get_data(as_text=True))
        self.assertIn("annDrawBtn", page.get_data(as_text=True))
        self.assertIn("annSegment()", page.get_data(as_text=True))
        self.assertEqual(self.client.get("/annotation/datasets").get_json()["datasets"], [])
        preview = self.client.get("/annotation/imports/rhs")
        body = preview.get_json()["preview"]
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(body["source_dataset_name"], "RHS Roboflow")
        self.assertEqual(body["destination_dataset"], "RHS_Roboflow_Import")
        self.assertEqual(body["class_id"], 0)
        self.assertEqual(body["class_name"], "present")
        self.assertEqual(body["source_images"], 28)
        self.assertEqual(body["source_train_count"], 20)
        self.assertEqual(body["source_valid_count"], 4)
        self.assertEqual(body["source_test_count"], 4)
        self.assertEqual(body["source_boxes"], 209)
        self.assertEqual(body["invalid_labels"], [])
        self.assertFalse(body["already_imported"])
        self.assertFalse(body["imported"])
        self.assertEqual(self.client.get("/annotation/datasets").get_json()["datasets"], [])
        self.assertEqual(_tree_hash(RHS), before)
        refused = self.client.post("/annotation/imports/rhs", json={"confirm": False})
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(self.client.get("/annotation/datasets").get_json()["datasets"], [])

    def test_import_copies_draft_boxes_and_repeat_is_unchanged(self):
        manual = self._manual_and_sam()
        before_rows = self._rows(manual["image_id"])
        with patch.object(engine, "load", side_effect=AssertionError("SAM2 ran during import")), \
             patch.object(engine, "predict", side_effect=AssertionError("SAM2 ran during import")):
            response = self.client.post("/annotation/imports/rhs", json={"confirm": True, "path": "/etc"})
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        report = body["report"]
        self.assertEqual(report["imported_images"], 28)
        self.assertEqual(report["skipped_images"], 0)
        self.assertEqual(report["train_count"], 20)
        self.assertEqual(report["valid_count"], 4)
        self.assertEqual(report["test_count"], 4)
        self.assertEqual(report["source_boxes"], 209)
        self.assertEqual(report["imported_annotations"], 209)
        self.assertEqual(report["invalid_labels"], [])
        self.assertEqual(report["duplicate_records"], 0)
        self.assertTrue(report["source_unchanged"])
        self.assertTrue(report["checksums_match"])
        self.assertEqual(len(report["image_checksums"]), 28)
        self.assertTrue(all(item["match"] for item in report["image_checksums"]))
        self.assertEqual(self._rows(manual["image_id"]), before_rows)
        images = self.client.get(f"/annotation/datasets/{report['dataset_id']}/images").get_json()["images"]
        self.assertEqual(len(images), 28)
        self.assertEqual({item["split"] for item in images}, {"train", "valid", "test"})
        self.assertEqual(sum(item["split"] == "train" for item in images), 20)
        self.assertEqual(sum(item["split"] == "valid" for item in images), 4)
        self.assertEqual(sum(item["split"] == "test" for item in images), 4)
        sample = next(item for item in images if item["filename"].startswith("rhs1_"))
        self.assertEqual((sample["width"], sample["height"]), (640, 640))
        source_bytes = (RHS / "train" / "images" / sample["filename"]).read_bytes()
        copied = (self.folder / sample["relative_image_path"]).read_bytes()
        self.assertEqual(copied, source_bytes)
        self.assertEqual(hashlib.sha256(copied).hexdigest(), sample["checksum"])
        annotations = self.client.get(f"/annotation/images/{sample['image_id']}/annotations").get_json()["annotations"]
        self.assertTrue(annotations)
        self.assertTrue(all(item["status"] == "draft" and item["source"] == "manual" for item in annotations))
        self.assertTrue(all(item["class_id"] == 0 and item["class_name"] == "present" for item in annotations))
        self.assertTrue(all(item["polygon_json"] is None and item["mask_relative_path"] is None for item in annotations))
        stored = self._box_keys(report["dataset_id"])
        self.assertEqual(stored, _label_keys(RHS))
        label_dir = self.folder / "tools" / "tool_001" / "labels" / report["dataset_id"]
        if label_dir.exists():
            self.assertTrue(all(path.read_text(encoding="utf-8") == "" for path in label_dir.glob("*.txt")))
        self.assertEqual((self.folder / "project.aieproj").read_bytes(), self.project_bytes)
        again = self.client.post("/annotation/imports/rhs", json={"confirm": True})
        repeat = again.get_json()["report"]
        self.assertEqual(again.status_code, 200)
        self.assertEqual(repeat["status"], "already_imported")
        self.assertEqual(repeat["imported_images"], 0)
        self.assertEqual(repeat["imported_annotations"], 0)
        self.assertIn("left unchanged", repeat["message"])
        self.assertEqual(len(self.client.get(f"/annotation/datasets/{report['dataset_id']}/images").get_json()["images"]), 28)
        self.assertEqual(self._count_annotations(report["dataset_id"]), 209)
        self.assertEqual(self._rows(manual["image_id"]), before_rows)
        camera = self.client.get("/inspection/camera-map")
        self.assertEqual(camera.status_code, 200)
        self.assertTrue(camera.get_json()["success"])

    def test_invalid_records_are_reported_and_repeat_import_keeps_corrections(self):
        root = Path(tempfile.mkdtemp(prefix="rhs-fixture-"))
        good = "0 0.500000 0.500000 0.200000 0.200000\n"
        shared = _jpeg(color=(8, 8, 8))
        _write_source(root, [
            {"split": "train", "name": "good.jpg", "bytes": _jpeg(color=(1, 2, 3)), "lines": good + good + "0 1.4 0.5 0.2 0.2\n3 0.5 0.5 0.2 0.2\nnot a box\n"},
            {"split": "train", "name": "copy.jpg", "bytes": shared, "lines": good},
            {"split": "train", "name": "same.jpg", "bytes": shared, "lines": "0 0.250000 0.250000 0.100000 0.100000\n"},
            {"split": "valid", "name": "blank.jpg", "bytes": _jpeg(color=(4, 5, 6))},
            {"split": "test", "name": "broken.jpg", "bytes": b"not-an-image"},
        ])
        (root / "test" / "labels" / "orphan.txt").write_text(good, encoding="utf-8")
        before = _tree_hash(root)
        report = import_source(self.folder, self.project_id, "create", root)
        self.assertEqual(_tree_hash(root), before)
        self.assertEqual(report["imported_images"], 3)
        self.assertEqual(report["imported_annotations"], 2)
        self.assertEqual(report["train_count"], 2)
        self.assertEqual(report["valid_count"], 1)
        self.assertEqual(report["test_count"], 0)
        self.assertGreaterEqual(len(report["invalid_labels"]), 3)
        self.assertTrue(any("duplicate box" in item for item in report["duplicate_labels"]))
        self.assertEqual(len(report["duplicate_images"]), 1)
        self.assertIn("valid/blank.jpg", report["missing_labels"])
        self.assertIn("test/labels/orphan.txt", report["missing_images"])
        self.assertTrue(any("broken.jpg" in item for item in report["skipped_image_names"]))
        self.assertTrue(report["source_unchanged"])
        images = self._image_rows(report["dataset_id"])
        good_image = next(item for item in images if item["filename"] == "good.jpg")
        self.assertEqual(self._count_for_image(good_image["image_id"]), 1)
        blank = next(item for item in images if item["filename"] == "blank.jpg")
        self.assertEqual(self._count_for_image(blank["image_id"]), 0)
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        connection.execute("DELETE FROM annotations WHERE image_id = ?", (good_image["image_id"],))
        connection.commit()
        connection.close()
        kept = self._image_rows(report["dataset_id"])
        missing = import_source(self.folder, self.project_id, "add_missing", root)
        self.assertEqual(missing["imported_images"], 0)
        self.assertEqual(missing["imported_annotations"], 0)
        self.assertEqual(self._count_for_image(good_image["image_id"]), 0)
        self.assertEqual([item["image_id"] for item in self._image_rows(report["dataset_id"])], [item["image_id"] for item in kept])
        extra = _jpeg(color=(9, 9, 9))
        (root / "train" / "images" / "extra.jpg").write_bytes(extra)
        (root / "train" / "labels" / "extra.txt").write_text(good, encoding="utf-8")
        added = import_source(self.folder, self.project_id, "add_missing", root)
        self.assertEqual(added["imported_images"], 1)
        self.assertEqual(added["imported_annotations"], 1)
        self.assertEqual(self._count_for_image(good_image["image_id"]), 0)
        names = {item["filename"] for item in self._image_rows(report["dataset_id"])}
        self.assertIn("extra.jpg", names)
        self.assertNotIn("same.jpg", names)

    def test_cross_project_and_operator_cannot_import(self):
        first = self.client.post("/annotation/imports/rhs", json={"confirm": True}).get_json()["report"]
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Imp{uuid.uuid4().hex[:8]}", "description": "other"})
        project = created.get_json()["project"]
        self.assertEqual(other.post("/projects/open", json={"projectId": project["projectId"]}).status_code, 200)
        second = other.post("/annotation/imports/rhs", json={"confirm": True}).get_json()["report"]
        self.assertEqual(second["imported_images"], 28)
        self.assertNotEqual(first["dataset_id"], second["dataset_id"])
        missing = other.get(f"/annotation/datasets/{first['dataset_id']}")
        self.assertEqual(missing.status_code, 404)
        first_images = self.client.get(f"/annotation/datasets/{first['dataset_id']}/images").get_json()["images"]
        sample = first_images[0]["image_id"]
        self.assertEqual(other.get(f"/annotation/images/{sample}").status_code, 404)
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        denied = operator.post("/annotation/imports/rhs", json={"confirm": True})
        self.assertEqual(denied.status_code, 403)

    def test_bad_class_mapping_is_refused(self):
        root = Path(tempfile.mkdtemp(prefix="rhs-class-"))
        _write_source(root, [{"split": "train", "name": "one.jpg", "lines": "0 0.5 0.5 0.2 0.2\n"}], names=["bolt"], nc=1)
        with self.assertRaises(Exception) as caught:
            import_source(self.folder, self.project_id, "create", root)
        self.assertIn("present", str(caught.exception))
        self.assertFalse((self.folder / "tools" / "tool_001" / "annotations.db").exists() and self._named_dataset())

    def _manual_and_sam(self):
        dataset = self.client.post("/annotation/datasets", json={"name": "Kept boxes", "view": "RHS"}).get_json()["dataset"]
        image = self.client.post(
            f"/annotation/datasets/{dataset['dataset_id']}/images",
            data={"split": "capture", "file": (io.BytesIO(_jpeg(30, 16, (1, 2, 3))), "kept.jpg")},
            content_type="multipart/form-data",
        ).get_json()["image"]
        draft = self.client.post(
            f"/annotation/images/{image['image_id']}/annotations",
            json={"class_name": "present", "bbox_cx": 0.2, "bbox_cy": 0.3, "bbox_width": 0.1, "bbox_height": 0.1},
        ).get_json()["annotation"]
        accepted = self.client.post(
            f"/annotation/images/{image['image_id']}/annotations",
            json={"class_name": "present", "bbox_cx": 0.6, "bbox_cy": 0.6, "bbox_width": 0.2, "bbox_height": 0.2},
        ).get_json()["annotation"]
        self.client.post(f"/annotation/annotations/{accepted['annotation_id']}/accept")
        mask = np.zeros((16, 30), dtype=np.uint8)
        mask[2:10, 4:16] = 1
        save_mask_annotation(
            self.folder, self.project_id, image["image_id"], "present",
            [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6], [0.1, 0.6]],
            {"bbox_cx": 0.3, "bbox_cy": 0.35, "bbox_width": 0.4, "bbox_height": 0.5},
            "accepted", {"positive_points": [{"x": 8, "y": 6}]}, "sam2.1_hiera_base_plus", mask,
        )
        self.assertEqual(draft["source"], "manual")
        return image

    def _rows(self, image_id):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        connection.row_factory = sqlite3.Row
        rows = [tuple(row) for row in connection.execute(
            "SELECT * FROM annotations WHERE image_id = ? ORDER BY annotation_id", (image_id,)
        )]
        revisions = connection.execute(
            "SELECT COUNT(*) FROM annotation_revisions WHERE image_id = ?", (image_id,)
        ).fetchone()[0]
        connection.close()
        return rows, revisions

    def _box_keys(self, dataset_id):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        rows = connection.execute(
            """
            SELECT images.split, images.filename, annotations.class_id, annotations.bbox_cx,
                   annotations.bbox_cy, annotations.bbox_width, annotations.bbox_height,
                   annotations.status, annotations.source, annotations.polygon_json, annotations.mask_relative_path
            FROM annotations JOIN images ON images.image_id = annotations.image_id
            WHERE images.dataset_id = ?
            """,
            (dataset_id,),
        ).fetchall()
        connection.close()
        keys = set()
        for split, filename, class_id, cx, cy, width, height, status, source, polygon, mask in rows:
            self.assertEqual(status, "draft")
            self.assertEqual(source, "manual")
            self.assertIsNone(polygon)
            self.assertIsNone(mask)
            keys.add((
                split, Path(filename).stem,
                (class_id, round(cx, 6), round(cy, 6), round(width, 6), round(height, 6)),
            ))
        return keys

    def _image_rows(self, dataset_id):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute(
            "SELECT * FROM images WHERE dataset_id = ? ORDER BY filename", (dataset_id,)
        )]
        connection.close()
        return rows

    def _count_annotations(self, dataset_id):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        count = connection.execute(
            """
            SELECT COUNT(*) FROM annotations
            JOIN images ON images.image_id = annotations.image_id
            WHERE images.dataset_id = ?
            """,
            (dataset_id,),
        ).fetchone()[0]
        connection.close()
        return count

    def _count_for_image(self, image_id):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        count = connection.execute(
            "SELECT COUNT(*) FROM annotations WHERE image_id = ?", (image_id,)
        ).fetchone()[0]
        connection.close()
        return count

    def _named_dataset(self):
        if not (self.folder / "tools" / "tool_001" / "annotations.db").exists():
            return False
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        row = connection.execute(
            "SELECT 1 FROM datasets WHERE name = ?", ("RHS_Roboflow_Import",)
        ).fetchone()
        connection.close()
        return row is not None


if __name__ == "__main__":
    unittest.main()
