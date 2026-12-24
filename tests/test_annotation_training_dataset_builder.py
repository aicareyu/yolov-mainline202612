"""Training dataset builds are explicit, versioned, and leave annotations unchanged."""

import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
import uuid
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-sim-")

import annotation.training_dataset_builder as builder
import app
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


class TrainingDatasetBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during dataset builder tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Build{uuid.uuid4().hex[:8]}", "description": "builder"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"
        self.versions = self.folder / "tools" / "tool_001" / "training_datasets"
        self.dataset_json = self.folder / "tools" / "tool_001" / "dataset.json"

    def _dataset(self, name="Builder set"):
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

    def _preview(self, dataset_id=None):
        url = "/annotation/training-dataset/preview"
        if dataset_id:
            url += f"?dataset_id={dataset_id}"
        response = self.client.get(url)
        return response

    def _build(self, dataset_id, confirm=True):
        return self.client.post(
            "/annotation/training-dataset/build",
            json={"dataset_id": dataset_id, "confirm": confirm},
        )

    def test_empty_project_and_missing_context(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        self.assertIn("Preview dataset", PAGE)
        self.assertNotIn("annPreviewDataset", screen)
        self.assertFalse(self.database.exists())
        preview = self._preview()
        body = preview.get_json()["preview"]
        self.assertEqual(preview.status_code, 200, preview.get_json())
        self.assertFalse(body["eligible"])
        self.assertEqual(body["datasets"], [])
        self.assertIn("No datasets", body["message"])
        self.assertFalse(self.database.exists())
        self.assertFalse(self.versions.exists())
        missing = self._build(None)
        self.assertEqual(missing.status_code, 400)
        self.assertIn("Select a source dataset", missing.get_json()["error"])
        self.assertFalse(self.database.exists())
        guest = app.app.test_client()
        self.assertEqual(guest.get("/annotation/training-dataset/preview").status_code, 401)
        signed_out = app.app.test_client()
        signed_out.post("/auth/login", json={"username": "admin", "password": "admin123"})
        self.assertEqual(signed_out.get("/annotation/training-dataset/preview").status_code, 409)
        self.assertIn("Station storage is not used", signed_out.get("/annotation/training-dataset/preview").get_json()["error"])

    def test_no_accepted_annotations_stay_unbuilt(self):
        dataset = self._dataset("Empty labels")
        self._image(dataset["dataset_id"], "train.jpg", "train", (10, 20, 30))
        self._image(dataset["dataset_id"], "valid.jpg", "valid", (20, 30, 40))
        none = self._preview(dataset["dataset_id"]).get_json()["preview"]
        self.assertEqual(none["accepted"], 0)
        self.assertFalse(none["eligible"])
        self.assertIn("No annotations are accepted", none["message"])
        refused = self._build(dataset["dataset_id"])
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(refused.get_json()["error"], "Dataset validation failed.")
        self._box(self._image(dataset["dataset_id"], "draft.jpg", "train", (30, 40, 50))["image_id"], accept=False)
        draft = self._preview(dataset["dataset_id"]).get_json()["preview"]
        self.assertEqual(draft["draft"], 1)
        self.assertEqual(draft["accepted"], 0)
        self.assertFalse(draft["eligible"])
        self.assertFalse(self.versions.exists())

    def test_invalid_records_block_generation(self):
        dataset = self._dataset("Invalid")
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (11, 21, 31))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (12, 22, 32))
        self._box(train["image_id"])
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        missing = self._image(dataset["dataset_id"], "gone.jpg", "train", (13, 23, 33))
        broken = self._image(dataset["dataset_id"], "broken.jpg", "train", (14, 24, 34))
        bad_box = self._image(dataset["dataset_id"], "bad-box.jpg", "train", (15, 25, 35))
        unknown = self._image(dataset["dataset_id"], "unknown.jpg", "train", (16, 26, 36))
        duplicate = self._image(dataset["dataset_id"], "dup-a.jpg", "train", (17, 27, 37))
        self._box(missing["image_id"], cx=0.3, cy=0.3, width=0.2, height=0.2)
        self._box(broken["image_id"], cx=0.35, cy=0.35, width=0.2, height=0.2)
        bad = self._box(bad_box["image_id"], cx=0.45, cy=0.45, width=0.2, height=0.2)
        self._box(unknown["image_id"], cx=0.55, cy=0.4, width=0.2, height=0.2)
        self._box(duplicate["image_id"], cx=0.42, cy=0.42, width=0.2, height=0.2)
        (self.folder / missing["relative_image_path"]).unlink()
        (self.folder / broken["relative_image_path"]).write_bytes(b"not-an-image")
        connection = sqlite3.connect(self.database)
        connection.execute("UPDATE annotations SET bbox_width = 0 WHERE annotation_id = ?", (bad["annotation_id"],))
        connection.execute(
            "UPDATE annotations SET class_id = 9, class_name = 'missing' WHERE image_id = ?",
            (unknown["image_id"],),
        )
        source = self.folder / duplicate["relative_image_path"]
        copy = source.with_name("dup-b.jpg")
        copy.write_bytes(source.read_bytes())
        connection.execute(
            """
            INSERT INTO images (
                image_id, dataset_id, filename, relative_image_path, width, height, split, checksum, created_at
            ) VALUES (?, ?, 'dup-a.jpg', ?, 40, 20, 'train', ?, '2026-12-16T00:00:00')
            """,
            (str(uuid.uuid4()), dataset["dataset_id"], copy.relative_to(self.folder).as_posix(), uuid.uuid4().hex),
        )
        connection.commit()
        connection.close()
        preview = self._preview(dataset["dataset_id"]).get_json()["preview"]
        codes = {item["code"] for item in preview["errors"]}
        self.assertIn("missing_image", codes)
        self.assertIn("invalid_image", codes)
        self.assertIn("invalid_box", codes)
        self.assertIn("unknown_class", codes)
        self.assertIn("duplicate_filename", codes)
        self.assertGreaterEqual(preview["invalid_annotations"], 2)
        self.assertGreaterEqual(preview["missing_images"], 1)
        self.assertFalse(preview["eligible"])
        self.assertEqual(self._build(dataset["dataset_id"]).status_code, 400)
        self.assertFalse(self.versions.exists())

    def test_build_writes_yolo_version_without_changing_sources(self):
        dataset = self._dataset("Ready")
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (21, 31, 41))
        blank = self._image(dataset["dataset_id"], "blank.jpg", "train", (22, 32, 42))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (23, 33, 43))
        test = self._image(dataset["dataset_id"], "test.jpg", "test", (24, 34, 44))
        capture = self._image(dataset["dataset_id"], "capture.jpg", "capture", (25, 35, 45))
        kept = self._box(train["image_id"])
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        self._box(test["image_id"], cx=0.45, cy=0.45, width=0.2, height=0.2)
        self._box(capture["image_id"], cx=0.3, cy=0.3, width=0.2, height=0.2)
        draft = self._box(train["image_id"], cx=0.62, cy=0.3, width=0.1, height=0.1, accept=False)
        rejected = self._box(train["image_id"], cx=0.7, cy=0.3, width=0.1, height=0.1)
        self.client.post(f"/annotation/annotations/{rejected['annotation_id']}/reject")
        removed = self._box(train["image_id"], cx=0.8, cy=0.3, width=0.1, height=0.1)
        self.client.delete(f"/annotation/annotations/{removed['annotation_id']}")
        source_bytes = (self.folder / train["relative_image_path"]).read_bytes()
        database_before = self.database.read_bytes()
        descriptor_before = self.dataset_json.read_bytes()
        label_dir = self.folder / "tools" / "tool_001" / "labels"
        label_before = {path.relative_to(self.folder).as_posix(): path.read_bytes() for path in label_dir.rglob("*") if path.is_file()}
        preview = self._preview(dataset["dataset_id"])
        body = preview.get_json()["preview"]
        self.assertEqual(preview.status_code, 200)
        self.assertTrue(body["eligible"])
        self.assertEqual(body["accepted"], 4)
        self.assertEqual(body["draft"], 1)
        self.assertEqual(body["rejected"], 1)
        self.assertEqual(body["deleted"], 1)
        self.assertEqual(body["capture_images"], 1)
        self.assertEqual(body["train_images"], 2)
        self.assertEqual(body["validation_images"], 1)
        self.assertEqual(body["test_images"], 1)
        self.assertEqual(body["classes"][0]["class_id"], 0)
        self.assertEqual(body["classes"][0]["class_name"], "present")
        self.assertFalse(self.versions.exists())
        self.assertEqual(self.database.read_bytes(), database_before)
        unconfirmed = self._build(dataset["dataset_id"], confirm=False)
        self.assertEqual(unconfirmed.status_code, 400)
        self.assertIn("Confirm the dataset build", unconfirmed.get_json()["error"])
        self.assertFalse(self.versions.exists())
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        self.assertEqual(operator.get(f"/annotation/training-dataset/preview?dataset_id={dataset['dataset_id']}").status_code, 200)
        denied = operator.post("/annotation/training-dataset/build", json={"dataset_id": dataset["dataset_id"], "confirm": True})
        self.assertEqual(denied.status_code, 403)
        built = self._build(dataset["dataset_id"])
        self.assertEqual(built.status_code, 200, built.get_json())
        report = built.get_json()["report"]
        version = self.folder / report["relative_dir"]
        self.assertTrue((version / "images" / "train" / "train.jpg").is_file())
        self.assertTrue((version / "images" / "val" / "valid.jpg").is_file())
        self.assertTrue((version / "images" / "test" / "test.jpg").is_file())
        self.assertFalse((version / "images" / "train" / "capture.jpg").exists())
        self.assertEqual((version / "images" / "train" / "train.jpg").read_bytes(), source_bytes)
        self.assertEqual((self.folder / train["relative_image_path"]).read_bytes(), source_bytes)
        label = (version / "labels" / "train" / "train.txt").read_text(encoding="utf-8")
        self.assertEqual(label, "0 0.500000 0.400000 0.200000 0.100000\n")
        self.assertNotIn("0.620000", label)
        self.assertNotIn("0.700000", label)
        self.assertNotIn("0.800000", label)
        self.assertEqual((version / "labels" / "train" / "blank.txt").read_text(encoding="utf-8"), "")
        yaml_text = (version / "dataset.yaml").read_text(encoding="utf-8")
        self.assertIn("val: images/val", yaml_text)
        self.assertIn("0: 'present'", yaml_text)
        self.assertNotIn(str(self.folder), yaml_text)
        manifest = json.loads((version / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["annotation_count"], 3)
        self.assertEqual(manifest["split_counts"], {"train": 2, "val": 1, "test": 1})
        self.assertEqual(manifest["created_by"], "admin")
        self.assertNotIn("capture.jpg", json.dumps(manifest["images"]))
        self.assertEqual(builder._checksum(manifest), manifest["manifest_sha256"])
        self.assertEqual(report["manifest_sha256"], manifest["manifest_sha256"])
        verification = self.client.get(f"/annotation/training-dataset/versions/{report['version_id']}/verify")
        self.assertTrue(verification.get_json()["verification"]["verified"])
        listed = self.client.get(f"/annotation/training-dataset/versions?dataset_id={dataset['dataset_id']}").get_json()["versions"]
        self.assertEqual(listed[0]["version_id"], report["version_id"])
        details = self.client.get(f"/annotation/training-dataset/versions/{report['version_id']}")
        self.assertEqual(details.get_json()["manifest"]["dataset_id"], dataset["dataset_id"])
        label_path = version / "labels" / "train" / "train.txt"
        label_path.write_text("changed\n", encoding="utf-8")
        failed = self.client.get(f"/annotation/training-dataset/versions/{report['version_id']}/verify").get_json()["verification"]
        self.assertFalse(failed["verified"])
        self.assertTrue(any("label" in item for item in failed["problems"]))
        label_path.write_text(label, encoding="utf-8")
        image_path = version / "images" / "train" / "train.jpg"
        original_image = image_path.read_bytes()
        image_path.write_bytes(original_image + b"x")
        tampered = self.client.get(f"/annotation/training-dataset/versions/{report['version_id']}/verify").get_json()["verification"]
        self.assertFalse(tampered["verified"])
        self.assertTrue(any("checksum" in item for item in tampered["problems"]))
        image_path.write_bytes(original_image)
        self.assertTrue(self.client.get(f"/annotation/training-dataset/versions/{report['version_id']}/verify").get_json()["verification"]["verified"])
        first_manifest = (version / "dataset_manifest.json").read_bytes()
        again = self._build(dataset["dataset_id"])
        self.assertEqual(again.status_code, 200, again.get_json())
        self.assertNotEqual(again.get_json()["report"]["version_id"], report["version_id"])
        self.assertEqual((version / "dataset_manifest.json").read_bytes(), first_manifest)
        token = report["version_id"]

        class Same:
            hex = token

        original = builder.uuid.uuid4
        builder.uuid.uuid4 = lambda: Same()
        try:
            conflict = self._build(dataset["dataset_id"])
        finally:
            builder.uuid.uuid4 = original
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual((version / "dataset_manifest.json").read_bytes(), first_manifest)
        self.assertEqual(self.database.read_bytes(), database_before)
        self.assertEqual(self.dataset_json.read_bytes(), descriptor_before)
        labels_after = {path.relative_to(self.folder).as_posix(): path.read_bytes() for path in label_dir.rglob("*") if path.is_file() and "training_datasets" not in path.parts}
        self.assertEqual(labels_after, label_before)
        stored = sqlite3.connect(self.database).execute(
            "SELECT status, source FROM annotations WHERE annotation_id = ?",
            (kept["annotation_id"],),
        ).fetchone()
        self.assertEqual(stored, ("accepted", "manual"))
        self.assertEqual(draft["status"], "draft")
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Hide{uuid.uuid4().hex[:6]}", "description": "hide"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/annotation/training-dataset/preview?dataset_id={dataset['dataset_id']}").status_code, 404)
        self.assertEqual(other.get(f"/annotation/training-dataset/versions/{report['version_id']}").status_code, 404)
        self.assertEqual(other.get("/annotation/training-dataset/versions").get_json()["versions"], [])

    def test_failed_build_removes_the_incomplete_version(self):
        dataset = self._dataset("Cleanup")
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (31, 41, 51))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (32, 42, 52))
        self._box(train["image_id"])
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        source = (self.folder / train["relative_image_path"]).read_bytes()
        database_before = self.database.read_bytes()

        def fail_copy(source_path, target_path):
            raise OSError("disk full")

        original = builder.shutil.copy2
        builder.shutil.copy2 = fail_copy
        try:
            failed = self._build(dataset["dataset_id"])
        finally:
            builder.shutil.copy2 = original
        self.assertEqual(failed.status_code, 500, failed.get_json())
        self.assertIn("incomplete version was removed", failed.get_json()["error"])
        self.assertFalse(self.versions.exists())
        self.assertEqual((self.folder / train["relative_image_path"]).read_bytes(), source)
        self.assertEqual(self.database.read_bytes(), database_before)
        self.assertEqual(hashlib.sha256(source).hexdigest(), hashlib.sha256((self.folder / train["relative_image_path"]).read_bytes()).hexdigest())

    def test_sparse_class_ids_are_not_renumbered(self):
        dataset = self._dataset("Sparse")
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (41, 51, 61))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (42, 52, 62))
        self._box(train["image_id"])
        connection = sqlite3.connect(self.database)
        connection.execute(
            """
            INSERT INTO classes (dataset_id, class_id, class_name, created_at)
            VALUES (?, 2, 'gap', '2026-12-16T00:00:00')
            """,
            (dataset["dataset_id"],),
        )
        connection.commit()
        connection.close()
        created = self.client.post(
            f"/annotation/images/{valid['image_id']}/annotations",
            json={"class_name": "gap", "bbox_cx": 0.4, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        self.assertEqual(created.status_code, 200, created.get_json())
        gap = created.get_json()["annotation"]
        accepted = self.client.post(f"/annotation/annotations/{gap['annotation_id']}/accept")
        self.assertEqual(accepted.status_code, 200, accepted.get_json())
        database_before = self.database.read_bytes()
        preview = self._preview(dataset["dataset_id"]).get_json()["preview"]
        codes = {item["code"] for item in preview["errors"]}
        self.assertIn("class_ids_not_contiguous", codes)
        self.assertIn("were not changed", " ".join(item["message"] for item in preview["errors"]))
        self.assertFalse(preview["eligible"])
        refused = self._build(dataset["dataset_id"])
        self.assertEqual(refused.status_code, 400)
        self.assertFalse(self.versions.exists())
        self.assertEqual(self.database.read_bytes(), database_before)
        stored = sqlite3.connect(self.database).execute(
            "SELECT class_id, class_name, status FROM annotations WHERE annotation_id = ?",
            (gap["annotation_id"],),
        ).fetchone()
        self.assertEqual(stored, (2, "gap", "accepted"))

    def test_invalid_test_images_cannot_enter_the_dataset(self):
        dataset = self._dataset("Test images")
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (51, 61, 71))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (52, 62, 72))
        missing = self._image(dataset["dataset_id"], "missing-test.jpg", "test", (53, 63, 73))
        broken = self._image(dataset["dataset_id"], "broken-test.jpg", "test", (54, 64, 74))
        resized = self._image(dataset["dataset_id"], "resized-test.jpg", "test", (55, 65, 75))
        capture = self._image(dataset["dataset_id"], "capture.jpg", "capture", (56, 66, 76))
        self._box(train["image_id"])
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        self._box(missing["image_id"], cx=0.3, cy=0.3, width=0.2, height=0.2)
        self._box(broken["image_id"], cx=0.35, cy=0.35, width=0.2, height=0.2)
        self._box(resized["image_id"], cx=0.45, cy=0.45, width=0.2, height=0.2)
        self._box(capture["image_id"], cx=0.42, cy=0.42, width=0.2, height=0.2)
        (self.folder / missing["relative_image_path"]).unlink()
        (self.folder / broken["relative_image_path"]).write_bytes(b"not-an-image")
        (self.folder / capture["relative_image_path"]).unlink()
        connection = sqlite3.connect(self.database)
        connection.execute("UPDATE images SET width = 99 WHERE image_id = ?", (resized["image_id"],))
        connection.commit()
        connection.close()
        preview = self._preview(dataset["dataset_id"]).get_json()["preview"]
        error_names = {item["filename"] for item in preview["errors"]}
        codes = {item["code"] for item in preview["errors"]}
        self.assertIn("missing-test.jpg", error_names)
        self.assertIn("broken-test.jpg", error_names)
        self.assertIn("resized-test.jpg", error_names)
        self.assertNotIn("capture.jpg", error_names)
        self.assertIn("missing_image", codes)
        self.assertIn("invalid_image", codes)
        self.assertIn("invalid_dimensions", codes)
        self.assertTrue(any(item["code"] == "capture_excluded" for item in preview["warnings"]))
        self.assertFalse(preview["eligible"])
        self.assertEqual(self._build(dataset["dataset_id"]).status_code, 400)
        self.assertFalse(self.versions.exists())

    def test_simultaneous_builds_keep_separate_versions(self):
        dataset = self._dataset("Parallel")
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (61, 71, 81))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (62, 72, 82))
        self._box(train["image_id"])
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        database_before = self.database.read_bytes()
        results = []
        lock = threading.Lock()

        def run():
            try:
                report = builder.build_dataset(
                    self.folder, self.project_id, self.project["name"], dataset["dataset_id"], "admin"
                )
            except Exception as exc:
                report = exc
            with lock:
                results.append(report)

        threads = [threading.Thread(target=run), threading.Thread(target=run)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertTrue(all(isinstance(item, dict) for item in results), results)
        version_ids = {item["version_id"] for item in results}
        self.assertEqual(len(version_ids), 2)
        for version_id in version_ids:
            verification = builder.verify_version(self.folder, self.project_id, version_id)
            self.assertTrue(verification["verified"], verification)
        self.assertEqual(self.database.read_bytes(), database_before)
