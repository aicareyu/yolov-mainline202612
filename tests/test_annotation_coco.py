"""COCO export reads accepted annotations and does not change stored geometry."""

import hashlib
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
from annotation.coco_export import _rle
from annotation.roboflow_import import source_tree_sha256
from annotation.store import save_mask_annotation
from app_config import sqlite_path

RHS = ROOT / "datasets" / "rhs"


def _jpeg(width, height, color=(20, 30, 40)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


class CocoExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_hash = source_tree_sha256(RHS)
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if source_tree_sha256(RHS) != cls.source_hash:
            raise AssertionError("datasets/rhs changed during COCO export tests")
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during COCO export tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Coco{uuid.uuid4().hex[:8]}", "description": "coco"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"

    def test_page_and_preview_do_not_write(self):
        page = self.client.get("/station").get_data(as_text=True)
        self.assertIn("Preview COCO export", page)
        self.assertIn("annDrawBtn", page)
        self.assertIn("annSegment()", page)
        dataset = self._dataset()
        self._image(dataset["dataset_id"], _jpeg(40, 20), "frame.jpg", "train")
        preview = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/coco/preview")
        body = preview.get_json()["preview"]
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(body["images"]["train"], 1)
        self.assertEqual(body["exported_annotations"], 0)
        self.assertIn("draft", body["message"])
        self.assertNotIn("/home", json.dumps(body))
        self.assertFalse((self.folder / "tools" / "tool_001" / "exports").exists())
        refused = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/coco", json={"confirm": False})
        self.assertEqual(refused.status_code, 400)
        self.assertFalse((self.folder / "tools" / "tool_001" / "exports").exists())
        guest = app.app.test_client()
        self.assertEqual(guest.get(f"/annotation/datasets/{dataset['dataset_id']}/coco/preview").status_code, 401)
        unsigned = app.app.test_client()
        unsigned.post("/auth/login", json={"username": "admin", "password": "admin123"})
        self.assertEqual(unsigned.get(f"/annotation/datasets/{dataset['dataset_id']}/coco/preview").status_code, 409)

    def test_accepted_boxes_polygons_masks_and_splits(self):
        dataset = self._dataset()
        train = self._image(dataset["dataset_id"], _jpeg(100, 50, (1, 2, 3)), "train.jpg", "train")
        valid = self._image(dataset["dataset_id"], _jpeg(80, 40, (4, 5, 6)), "valid.jpg", "valid")
        test = self._image(dataset["dataset_id"], _jpeg(60, 30, (7, 8, 9)), "test.jpg", "test")
        capture = self._image(dataset["dataset_id"], _jpeg(20, 20, (3, 3, 3)), "capture.jpg", "capture")
        manual = self._box(train["image_id"], 0.5, 0.4, 0.2, 0.1)
        self.client.post(f"/annotation/annotations/{manual['annotation_id']}/accept")
        draft = self._box(train["image_id"], 0.2, 0.2, 0.1, 0.1)
        rejected = self._box(valid["image_id"], 0.5, 0.5, 0.2, 0.2)
        self.client.post(f"/annotation/annotations/{rejected['annotation_id']}/reject")
        self._box(capture["image_id"], 0.5, 0.5, 0.2, 0.2)
        mask = np.zeros((40, 80), dtype=np.uint8)
        mask[4:20, 10:40] = 1
        polygon = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.7], [0.2, 0.7]]
        sam = save_mask_annotation(
            self.folder, self.project_id, valid["image_id"], "present", polygon,
            {"bbox_cx": 0.4, "bbox_cy": 0.45, "bbox_width": 0.4, "bbox_height": 0.5},
            "accepted", {"positive_points": [{"x": 20, "y": 10}]}, "sam2.1_hiera_base_plus", mask,
        )
        self._box(test["image_id"], 0.5, 0.5, 0.2, 0.2)
        accepted_test = self.client.get(f"/annotation/images/{test['image_id']}/annotations").get_json()["annotations"][0]
        self.client.post(f"/annotation/annotations/{accepted_test['annotation_id']}/accept")
        connection = sqlite3.connect(self.database)
        connection.execute(
            "INSERT INTO classes (dataset_id, class_id, class_name, created_at) VALUES (?, 2, 'bracket', '2026-12-16T00:00:00')"
            , (dataset["dataset_id"],),
        )
        bracket_id = str(uuid.uuid4())
        connection.execute(
            """
            INSERT INTO annotations (
                annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height,
                polygon_json, mask_relative_path, status, source, model_version, prompt_json, created_at, updated_at
            ) VALUES (?, ?, 2, 'bracket', 0.5, 0.5, 0.2, 0.2, NULL, NULL, 'accepted', 'manual', NULL, NULL, '2026-12-16T00:00:00', '2026-12-16T00:00:00')
            """,
            (bracket_id, test["image_id"]),
        )
        connection.commit()
        before_rows = self._annotation_dump()
        before_revisions = self._revision_dump()
        label = self.folder / "tools" / "tool_001" / "labels" / dataset["dataset_id"] / "train.txt"
        label_bytes = label.read_bytes() if label.is_file() else None
        preview = self.client.get(f"/annotation/datasets/{dataset['dataset_id']}/coco/preview").get_json()["preview"]
        self.assertEqual(preview["images"], {"train": 1, "valid": 1, "test": 1})
        self.assertEqual(preview["accepted"], {"train": 1, "valid": 1, "test": 2})
        self.assertEqual(preview["excluded_draft"], 2)
        self.assertEqual(preview["excluded_rejected"], 1)
        self.assertEqual(preview["capture_images"], ["capture.jpg"])
        self.assertEqual(preview["files"], ["instances_train.json", "instances_val.json", "instances_test.json", "export_report.json"])
        response = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/coco", json={"confirm": True})
        report = response.get_json()["report"]
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertNotIn("/home", json.dumps(report))
        export_dir = self.folder / report["relative_dir"]
        documents = {name: json.loads((export_dir / name).read_text(encoding="utf-8")) for name in preview["files"] if name != "export_report.json"}
        train_doc = documents["instances_train.json"]
        self.assertEqual(set(train_doc), {"info", "licenses", "images", "annotations", "categories"})
        self.assertEqual(train_doc["images"][0]["file_name"], "train.jpg")
        self.assertEqual((train_doc["images"][0]["width"], train_doc["images"][0]["height"]), (100, 50))
        box = train_doc["annotations"][0]
        self.assertEqual(box["bbox"], [40.0, 17.5, 20.0, 5.0])
        self.assertEqual(box["iscrowd"], 0)
        self.assertNotIn("segmentation", box)
        self.assertEqual(box["category_id"], 0)
        valid_doc = documents["instances_val.json"]
        segment = valid_doc["annotations"][0]["segmentation"]
        self.assertEqual(segment[0][0:4], [16.0, 8.0, 48.0, 8.0])
        self.assertGreater(valid_doc["annotations"][0]["area"], 0)
        test_doc = documents["instances_test.json"]
        self.assertEqual({item["id"]: item["name"] for item in test_doc["categories"]}, {0: "present", 2: "bracket"})
        self.assertIn(2, {item["category_id"] for item in test_doc["annotations"]})
        self.assertEqual(documents["instances_val.json"]["images"][0]["file_name"], "valid.jpg")
        self.assertEqual(len(documents["instances_train.json"]["images"]), 1)
        ids = [item["id"] for doc in documents.values() for item in doc["annotations"]]
        image_ids = [item["id"] for doc in documents.values() for item in doc["images"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(image_ids), len(set(image_ids)))
        self.assertNotIn("capture.jpg", json.dumps(documents))
        connection = sqlite3.connect(self.database)
        connection.execute("UPDATE annotations SET polygon_json = NULL WHERE annotation_id = ?", (sam["annotation_id"],))
        connection.commit()
        connection.close()
        second = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/coco", json={"confirm": True}).get_json()["report"]
        self.assertNotEqual(second["relative_dir"], report["relative_dir"])
        self.assertEqual((export_dir / "instances_val.json").read_bytes(), (export_dir / "instances_val.json").read_bytes())
        rle_doc = json.loads((self.folder / second["relative_dir"] / "instances_val.json").read_text(encoding="utf-8"))
        rle = rle_doc["annotations"][0]["segmentation"]
        self.assertEqual(rle["size"], [40, 80])
        self.assertEqual(sum(rle["counts"][1::2]), int(mask.sum()))
        self.assertEqual(json.loads((export_dir / "instances_val.json").read_text(encoding="utf-8"))["annotations"][0]["segmentation"], segment)
        connection = sqlite3.connect(self.database)
        stored_polygon = connection.execute(
            "SELECT polygon_json FROM annotations WHERE annotation_id = ?", (sam["annotation_id"],)
        ).fetchone()[0]
        connection.close()
        self.assertIsNone(stored_polygon)
        restored = [row for row in before_rows if row[0] != sam["annotation_id"]]
        current = [row for row in self._annotation_dump() if row[0] != sam["annotation_id"]]
        self.assertEqual(current, restored)
        self.assertEqual(self._revision_dump(), before_revisions)
        if label_bytes is not None:
            self.assertEqual(label.read_bytes(), label_bytes)
        self.assertEqual(draft["status"], "draft")

    def test_draft_only_dataset_exports_zero_annotations(self):
        dataset = self._dataset()
        image = self._image(dataset["dataset_id"], _jpeg(32, 32), "only.jpg", "train")
        connection = sqlite3.connect(self.database)
        for index in range(209):
            connection.execute(
                """
                INSERT INTO annotations (
                    annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height,
                    polygon_json, mask_relative_path, status, source, model_version, prompt_json, created_at, updated_at
                ) VALUES (?, ?, 0, 'present', 0.5, 0.5, 0.1, 0.1, NULL, NULL, 'draft', 'manual', NULL, NULL, '2026-12-16T00:00:00', '2026-12-16T00:00:00')
                """,
                (f"draft-{index}", image["image_id"]),
            )
        connection.commit()
        connection.close()
        before = self._annotation_dump()
        report = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/coco", json={"confirm": True}).get_json()["report"]
        self.assertEqual(report["exported_annotations"], 0)
        self.assertEqual(report["excluded_draft"], 209)
        self.assertIn("209 draft", report["message"])
        document = json.loads((self.folder / report["relative_dir"] / "instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual(document["annotations"], [])
        self.assertEqual(len(document["images"]), 1)
        self.assertEqual(self._annotation_dump(), before)

    def test_invalid_records_missing_images_and_isolation(self):
        dataset = self._dataset()
        kept = self._image(dataset["dataset_id"], _jpeg(40, 20), "kept.jpg", "train")
        missing = self._image(dataset["dataset_id"], _jpeg(40, 20, (9, 9, 9)), "gone.jpg", "train")
        bad = self._box(kept["image_id"], 0.5, 0.5, 0.2, 0.2)
        self.client.post(f"/annotation/annotations/{bad['annotation_id']}/accept")
        good = self._box(kept["image_id"], 0.25, 0.25, 0.1, 0.1)
        self.client.post(f"/annotation/annotations/{good['annotation_id']}/accept")
        self._box(missing["image_id"], 0.5, 0.5, 0.2, 0.2)
        missing_row = self.client.get(f"/annotation/images/{missing['image_id']}/annotations").get_json()["annotations"][0]
        self.client.post(f"/annotation/annotations/{missing_row['annotation_id']}/accept")
        connection = sqlite3.connect(self.database)
        connection.execute(
            "UPDATE annotations SET bbox_width = 1.5, polygon_json = '[[2, 2], [3, 2], [3, 3]]' WHERE annotation_id = ?",
            (bad["annotation_id"],),
        )
        connection.execute(
            "INSERT INTO annotations (annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height, polygon_json, mask_relative_path, status, source, model_version, prompt_json, created_at, updated_at) VALUES (?, ?, 9, 'missing', 0.5, 0.5, 0.1, 0.1, NULL, NULL, 'accepted', 'manual', NULL, NULL, '2026-12-16T00:00:00', '2026-12-16T00:00:00')",
            (str(uuid.uuid4()), kept["image_id"]),
        )
        connection.commit()
        connection.close()
        (self.folder / missing["relative_image_path"]).unlink()
        blocked = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/coco", json={"confirm": True})
        self.assertEqual(blocked.status_code, 400)
        self.assertIn("category", blocked.get_json()["error"])
        self.assertFalse((self.folder / "tools" / "tool_001" / "exports").exists())
        connection = sqlite3.connect(self.database)
        connection.execute("DELETE FROM annotations WHERE class_id = 9")
        connection.execute(
            """
            INSERT INTO annotations (
                annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height,
                polygon_json, mask_relative_path, status, source, model_version, prompt_json, created_at, updated_at
            ) VALUES (?, ?, 0, 'present', 0.3, 0.3, 0.2, 0.2, '[[2, 2], [3, 2], [2, 3]]', NULL, 'accepted', 'manual', NULL, NULL, '2026-12-16T00:00:00', '2026-12-16T00:00:00')
            """,
            (str(uuid.uuid4()), kept["image_id"]),
        )
        connection.commit()
        connection.close()
        report = self.client.post(f"/annotation/datasets/{dataset['dataset_id']}/coco", json={"confirm": True}).get_json()["report"]
        self.assertEqual(report["missing_images"], ["gone.jpg"])
        self.assertTrue(any("outside" in item or "bounding box" in item for item in report["excluded_invalid"]))
        document = json.loads((self.folder / report["relative_dir"] / "instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual([item["file_name"] for item in document["images"]], ["kept.jpg"])
        self.assertEqual(len(document["annotations"]), 2)
        self.assertTrue(all(item["category_id"] == 0 for item in document["annotations"]))
        self.assertTrue(all("segmentation" not in item for item in document["annotations"]))
        self.assertTrue(any("polygon" in note for note in report["segmentation"]["notes"]))
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Coco{uuid.uuid4().hex[:8]}", "description": "other"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/annotation/datasets/{dataset['dataset_id']}/coco/preview").status_code, 404)
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        self.assertEqual(operator.post(f"/annotation/datasets/{dataset['dataset_id']}/coco", json={"confirm": True}).status_code, 403)

    def test_uncompressed_rle_matches_mask_pixels(self):
        folder = tempfile.mkdtemp()
        path = Path(folder) / "mask.png"
        image = Image.new("L", (2, 2), 0)
        image.putpixel((0, 0), 255)
        image.save(path)
        encoded = _rle(folder, "mask.png", 2, 2)
        self.assertEqual(encoded["counts"], [0, 1, 3])
        self.assertEqual(encoded["size"], [2, 2])

    def _dataset(self):
        response = self.client.post("/annotation/datasets", json={"name": "COCO set", "view": "RHS"})
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["dataset"]

    def _image(self, dataset_id, data, filename, split):
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": split, "file": (io.BytesIO(data), filename)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["image"]

    def _box(self, image_id, cx, cy, width, height):
        response = self.client.post(
            f"/annotation/images/{image_id}/annotations",
            json={"class_name": "present", "bbox_cx": cx, "bbox_cy": cy, "bbox_width": width, "bbox_height": height},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["annotation"]

    def _annotation_dump(self):
        connection = sqlite3.connect(self.database)
        rows = connection.execute("SELECT * FROM annotations ORDER BY annotation_id").fetchall()
        connection.close()
        return rows

    def _revision_dump(self):
        connection = sqlite3.connect(self.database)
        rows = connection.execute("SELECT revision_id, annotation_id, action, payload_json FROM annotation_revisions ORDER BY revision_id").fetchall()
        connection.close()
        return rows


if __name__ == "__main__":
    unittest.main()
