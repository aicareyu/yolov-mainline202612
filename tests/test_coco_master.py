"""Immutable COCO master versions. No training, inference, or ONNX session is started."""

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

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-sim-")

import app
from training.execution.process import DisabledProcessLauncher


def _jpeg(color):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buffer, format="JPEG")
    return buffer.getvalue()


class CocoMasterTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Master{uuid.uuid4().hex[:8]}", "description": "master"})
        self.project = created.get_json()["project"]
        self.folder = Path(app.projects_root) / self.project["name"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project["projectId"]}).get_json()["success"])

    def test_page_lists_immutable_master_controls(self):
        page = self.client.get("/station").get_data(as_text=True)
        self.assertIn("COCO master version", page)
        self.assertIn("A published version cannot be edited.", page)
        self.assertIn("annPublishMaster()", page)

    def test_preserve_publish_prepares_both_trainers_from_one_version(self):
        dataset_id = self._dataset()
        self._accepted(dataset_id, "train-a.jpg", "train", (1, 2, 3))
        self._accepted(dataset_id, "valid-a.jpg", "valid", (4, 5, 6))
        self._accepted(dataset_id, "test-a.jpg", "test", (7, 8, 9))
        draft = self._image(dataset_id, "train-b.jpg", "train", (2, 2, 2))
        self._box(draft["image_id"])
        validated = self._validate(dataset_id, "preserve")
        self.assertTrue(validated["eligible"], validated)
        self.assertTrue(any(item["code"] == "draft" for item in validated["excluded"]))
        published = self._publish(dataset_id, "preserve", "Pilot set")
        self.assertEqual(published["status"], "published")
        self.assertFalse(published["editable"])
        self.assertEqual(published["format"], "COCO")
        self.assertEqual(published["split_counts"], {"train": 1, "val": 1, "test": 1})
        root = self.folder / published["relative_dir"]
        train_doc = json.loads((root / "coco" / "instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual(train_doc["categories"][0]["id"], 0)
        self.assertEqual(train_doc["annotations"][0]["category_id"], 0)
        self.assertEqual(train_doc["images"][0]["file_name"], "train-a.jpg")
        self.assertTrue((root / "images" / "train" / "train-a.jpg").is_file())
        yolo = self.client.post(
            f"/annotation/coco-master/versions/{published['version_id']}/prepare",
            json={"trainer_id": "yolo_compatible"},
        ).get_json()["preparation"]
        dfine = self.client.post(
            f"/annotation/coco-master/versions/{published['version_id']}/prepare",
            json={"trainer_id": "dfine"},
        ).get_json()["preparation"]
        self.assertEqual(yolo["dataset_version_id"], published["version_id"])
        self.assertEqual(dfine["dataset_version_id"], published["version_id"])
        self.assertEqual(yolo["manifest_sha256"], dfine["manifest_sha256"])
        self.assertFalse(dfine["prepared"]["separate_ground_truth"])
        self.assertFalse(yolo["rewritten"])
        label = (root / "yolo" / "labels" / "train" / "train-a.txt").read_text(encoding="utf-8")
        self.assertTrue(label.startswith("0 "))
        before = (root / "master_manifest.json").read_bytes()
        refused = self.client.post(f"/annotation/coco-master/versions/{published['version_id']}/edit", json={})
        self.assertEqual(refused.status_code, 409)
        self.assertIn("cannot be edited", refused.get_json()["error"])
        self.assertEqual((root / "master_manifest.json").read_bytes(), before)
        verification = self.client.get(f"/annotation/coco-master/versions/{published['version_id']}/verify").get_json()["verification"]
        self.assertTrue(verification["verified"])
        label_path = root / "yolo" / "labels" / "train" / "train-a.txt"
        label_path.write_text("9 0.1 0.1 0.1 0.1\n", encoding="utf-8")
        broken = self.client.get(f"/annotation/coco-master/versions/{published['version_id']}/verify").get_json()["verification"]
        self.assertFalse(broken["verified"])
        self.assertFalse(DisabledProcessLauncher.available)

    def test_seeded_split_is_reproducible_and_disjoint(self):
        dataset_id = self._dataset("Seeded")
        for index in range(4):
            image = self._image(dataset_id, f"frame-{index}.jpg", "capture", (index * 40, 0, 255 - index))
            self._accept(self._box(image["image_id"]))
        first_report = self._validate(dataset_id, "seeded")
        second_report = self._validate(dataset_id, "seeded")
        self.assertTrue(first_report["eligible"], first_report)
        self.assertEqual(first_report["image_count"], 4)
        self.assertEqual(first_report["assignment"], second_report["assignment"])
        self.assertEqual(first_report["seed"], 17)
        published = self._publish(dataset_id, "seeded", "Seeded A", 17)
        self.assertEqual(published["split"]["assignments"], first_report["assignment"])
        groups = {}
        for image_id, split in published["split"]["assignments"].items():
            groups.setdefault(split, set()).add(image_id)
        self.assertEqual(set(groups), {"train", "val", "test"})
        self.assertFalse(groups["train"] & groups["val"] & groups["test"])
        self.assertEqual(len(groups["train"]) + len(groups["val"]) + len(groups["test"]), 4)
        self.assertFalse(groups["train"] & groups["val"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["val"] & groups["test"])

    def test_invalid_empty_and_other_project_are_rejected(self):
        empty_project = self.client.get("/annotation/coco-master/versions").get_json()
        self.assertEqual(empty_project["versions"], [])
        dataset_id = self._dataset("Empty")
        empty = self._validate(dataset_id, "preserve")
        self.assertFalse(empty["eligible"])
        self.assertIn("no images", empty["errors"][0]["message"])
        self.assertFalse((self.folder / "tools" / "tool_001" / "coco_masters").exists())
        image = self._image(dataset_id, "bad.jpg", "train", (9, 9, 9))
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        connection.execute(
            """
            INSERT INTO annotations (
                annotation_id, image_id, class_id, class_name, bbox_cx, bbox_cy, bbox_width, bbox_height,
                polygon_json, mask_relative_path, status, source, model_version, prompt_json, created_at, updated_at
            ) VALUES (?, ?, 0, 'present', 0.5, 0.5, 2, 0.2, NULL, NULL, 'accepted', 'manual', NULL, NULL, '2026-12-18T00:00:00', '2026-12-18T00:00:00')
            """,
            (uuid.uuid4().hex, image["image_id"]),
        )
        connection.commit()
        connection.close()
        invalid = self._validate(dataset_id, "preserve")
        self.assertFalse(invalid["eligible"])
        self.assertTrue(any(item["code"] in {"bbox", "annotation"} for item in invalid["errors"]))
        missing = self.client.post("/annotation/coco-master/validate", json={"dataset_id": "missing-dataset", "split_mode": "preserve"})
        self.assertEqual(missing.status_code, 200)
        self.assertFalse(missing.get_json()["report"]["eligible"])
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Other{uuid.uuid4().hex[:8]}", "description": "other"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        hidden = other.get("/annotation/coco-master/versions")
        self.assertEqual(hidden.get_json()["versions"], [])

    def test_training_job_snapshots_the_published_version_without_execution(self):
        dataset_id = self._dataset("Job")
        self._accepted(dataset_id, "train.jpg", "train", (1, 1, 1))
        self._accepted(dataset_id, "valid.jpg", "valid", (2, 2, 2))
        self._accepted(dataset_id, "test.jpg", "test", (3, 3, 3))
        published = self._publish(dataset_id, "preserve", "Job set")
        classes = published["classes"]
        for trainer_id, architecture, optimizer, scheduler in (
            ("yolo_compatible", "yolov5s", "sgd", "cosine"),
            ("dfine", "dfine_s", "adamw", "cosine"),
        ):
            created = self.client.post("/training/configurations", json=self._config(
                published["version_id"], classes, trainer_id, architecture, optimizer, scheduler, trainer_id,
            ))
            self.assertEqual(created.status_code, 200, created.get_json())
            configuration_id = created.get_json()["configuration"]["configuration_id"]
            validated = self.client.post(f"/training/configurations/{configuration_id}/validate", json={"confirm": True})
            self.assertEqual(validated.status_code, 200, validated.get_json())
            job = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": configuration_id})
            self.assertEqual(job.status_code, 200, job.get_json())
            snapshot = job.get_json()["job"]["snapshot"]["dataset_master"]
            self.assertEqual(snapshot["source"], "coco_master")
            self.assertEqual(snapshot["dataset_id"], dataset_id)
            self.assertEqual(snapshot["dataset_version_id"], published["version_id"])
            self.assertEqual(snapshot["manifest_sha256"], published["manifest_sha256"])
            self.assertEqual(snapshot["class_mapping"], classes)
            self.assertEqual(snapshot["prepared"]["source_version_id"], published["version_id"])
            self.assertFalse(job.get_json()["job"]["execution_available"])
        self.assertFalse(DisabledProcessLauncher.available)

    def test_missing_image_file_blocks_publication(self):
        dataset_id = self._dataset("Missing file")
        image = self._accepted(dataset_id, "gone.jpg", "train", (11, 12, 13))
        self._accepted(dataset_id, "kept-valid.jpg", "valid", (14, 15, 16))
        self._accepted(dataset_id, "kept-test.jpg", "test", (17, 18, 19))
        listed = self.client.get(f"/annotation/datasets/{dataset_id}/images").get_json()["images"]
        self.assertEqual({item["filename"] for item in listed}, {"gone.jpg", "kept-valid.jpg", "kept-test.jpg"})
        source = self.folder / image["relative_image_path"]
        self.assertTrue(source.is_file())
        source.unlink()
        report = self._validate(dataset_id, "preserve")
        self.assertFalse(report["eligible"])
        self.assertTrue(any(item["code"] == "image" and "missing" in item["message"] for item in report["errors"]))
        refused = self.client.post("/annotation/coco-master/publish", json={
            "confirm": True, "dataset_id": dataset_id, "version_name": "Missing", "split_mode": "preserve",
        })
        self.assertEqual(refused.status_code, 400)
        self.assertIn("missing", refused.get_json()["error"])
        self.assertFalse((self.folder / "tools" / "tool_001" / "coco_masters").exists())
        still_listed = self.client.get(f"/annotation/datasets/{dataset_id}/images").get_json()["images"]
        self.assertEqual(len(still_listed), 3)

    def test_invalid_class_id_blocks_publication(self):
        dataset_id = self._dataset("Bad class")
        image = self._accepted(dataset_id, "class-a.jpg", "train", (21, 22, 23))
        self._accepted(dataset_id, "class-b.jpg", "valid", (24, 25, 26))
        self._accepted(dataset_id, "class-c.jpg", "test", (27, 28, 29))
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        connection.execute(
            "UPDATE annotations SET class_id = 9 WHERE image_id = ?",
            (image["image_id"],),
        )
        connection.commit()
        connection.close()
        report = self._validate(dataset_id, "preserve")
        self.assertFalse(report["eligible"])
        self.assertTrue(any(
            item["code"] == "category" and "9" in item["message"] and "class mapping" in item["message"]
            for item in report["errors"]
        ))
        refused = self.client.post("/annotation/coco-master/publish", json={
            "confirm": True, "dataset_id": dataset_id, "version_name": "Bad class", "split_mode": "preserve",
        })
        self.assertEqual(refused.status_code, 400)
        self.assertFalse((self.folder / "tools" / "tool_001" / "coco_masters").exists())

    def test_published_manifest_checksum_mismatch_fails_verification(self):
        dataset_id = self._dataset("Checksum")
        self._accepted(dataset_id, "sum-train.jpg", "train", (31, 32, 33))
        self._accepted(dataset_id, "sum-valid.jpg", "valid", (34, 35, 36))
        self._accepted(dataset_id, "sum-test.jpg", "test", (37, 38, 39))
        database_before = (self.folder / "tools" / "tool_001" / "annotations.db").read_bytes()
        published = self._publish(dataset_id, "preserve", "Checksum set")
        manifest_path = self.folder / published["relative_dir"] / "master_manifest.json"
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        original = document["manifest_sha256"]
        document["manifest_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
        verification = self.client.get(
            f"/annotation/coco-master/versions/{published['version_id']}/verify"
        ).get_json()["verification"]
        self.assertFalse(verification["verified"])
        self.assertIn("The manifest checksum does not match its contents.", verification["problems"])
        for trainer_id in ("yolo_compatible", "dfine"):
            prepared = self.client.post(
                f"/annotation/coco-master/versions/{published['version_id']}/prepare",
                json={"trainer_id": trainer_id},
            )
            self.assertEqual(prepared.status_code, 400)
            self.assertIn("checksum", prepared.get_json()["error"])
        self.assertEqual((self.folder / "tools" / "tool_001" / "annotations.db").read_bytes(), database_before)
        self.assertNotEqual(original, "0" * 64)

    def test_published_version_cannot_be_modified(self):
        dataset_id = self._dataset("Immutable")
        self._accepted(dataset_id, "lock-train.jpg", "train", (41, 42, 43))
        self._accepted(dataset_id, "lock-valid.jpg", "valid", (44, 45, 46))
        self._accepted(dataset_id, "lock-test.jpg", "test", (47, 48, 49))
        database_before = (self.folder / "tools" / "tool_001" / "annotations.db").read_bytes()
        published = self._publish(dataset_id, "preserve", "Locked")
        root = self.folder / published["relative_dir"]
        before_files = self._tree_hashes(root)
        row_before = self._master_row(published["version_id"])
        refused = self.client.post(
            f"/annotation/coco-master/versions/{published['version_id']}/edit",
            json={"version_name": "Changed", "classes": [{"class_id": 1, "class_name": "other"}]},
        )
        self.assertEqual(refused.status_code, 409)
        self.assertIn("cannot be edited", refused.get_json()["error"])
        second = self._publish(dataset_id, "preserve", "Locked again")
        self.assertNotEqual(second["version_id"], published["version_id"])
        self.assertEqual(self._tree_hashes(root), before_files)
        self.assertEqual(self._master_row(published["version_id"]), row_before)
        stored = self.client.get(f"/annotation/coco-master/versions/{published['version_id']}").get_json()["version"]
        self.assertEqual(stored["version_name"], "Locked")
        self.assertFalse(stored["editable"])
        self.assertEqual(stored["manifest_sha256"], published["manifest_sha256"])
        self.assertEqual((self.folder / "tools" / "tool_001" / "annotations.db").read_bytes(), database_before)

    def test_split_assignments_are_reproducible_independent_of_image_list_order(self):
        dataset_id = self._dataset("Order")
        for index, name in enumerate(("zeta.jpg", "alpha.jpg", "mu.jpg", "beta.jpg")):
            image = self._image(dataset_id, name, "capture", (index * 40, 8, 250 - index))
            self._accept(self._box(image["image_id"]))
        listed = self.client.get(f"/annotation/datasets/{dataset_id}/images").get_json()["images"]
        created = [item["created_at"] for item in listed]
        self.assertEqual(created, sorted(created))
        self.assertEqual(len(listed), 4)
        first = self._validate(dataset_id, "seeded")
        second = self._validate(dataset_id, "seeded")
        self.assertTrue(first["eligible"], first)
        self.assertEqual(first["assignment"], second["assignment"])
        self.assertEqual(set(first["assignment"]), {item["image_id"] for item in listed})
        published = self._publish(dataset_id, "seeded", "Order A", 17)
        repeated = self._publish(dataset_id, "seeded", "Order B", 17)
        self.assertEqual(published["split"]["assignments"], first["assignment"])
        self.assertEqual(repeated["split"]["assignments"], first["assignment"])
        self.assertEqual(published["split"]["seed"], 17)
        self.assertEqual(len(set(published["split"]["assignments"].values())), 3)
        self._assert_same_master_preparations(published)

    def test_annotation_database_and_yolo_builder_stay_compatible(self):
        dataset_id = self._dataset("Compatible")
        self._accepted(dataset_id, "compat-train.jpg", "train", (51, 52, 53))
        self._accepted(dataset_id, "compat-valid.jpg", "valid", (54, 55, 56))
        self._accepted(dataset_id, "compat-test.jpg", "test", (57, 58, 59))
        database = self.folder / "tools" / "tool_001" / "annotations.db"
        before = database.read_bytes()
        opened = self.client.get("/annotation/datasets").get_json()["datasets"]
        self.assertEqual([item["dataset_id"] for item in opened if item["dataset_id"] == dataset_id], [dataset_id])
        published = self._publish(dataset_id, "preserve", "Compatible master")
        self.assertEqual(database.read_bytes(), before)
        self._assert_same_master_preparations(published)
        built = self.client.post("/annotation/training-dataset/build", json={"confirm": True, "dataset_id": dataset_id})
        self.assertEqual(built.status_code, 200, built.get_json())
        report = built.get_json()["report"]
        self.assertTrue(report["built"])
        self.assertNotEqual(report["version_id"], published["version_id"])
        self.assertEqual(database.read_bytes(), before)
        yaml_text = (self.folder / "tools" / "tool_001" / "training_datasets" / report["version_id"] / "dataset.yaml").read_text(encoding="utf-8")
        self.assertIn("  0: 'present'", yaml_text)
        master = self.client.get(f"/annotation/coco-master/versions/{published['version_id']}").get_json()["version"]
        self.assertEqual(master["manifest_sha256"], published["manifest_sha256"])
        self.assertEqual(master["split"]["assignments"], published["split"]["assignments"])
        self.assertFalse(DisabledProcessLauncher.available)

    def _assert_same_master_preparations(self, published):
        root = self.folder / published["relative_dir"]
        yolo = json.loads((root / "yolo" / "export_manifest.json").read_text(encoding="utf-8"))
        dfine = json.loads((root / "dfine" / "input_reference.json").read_text(encoding="utf-8"))
        self.assertEqual(yolo["dataset_version_id"], dfine["dataset_version_id"])
        self.assertEqual(yolo["dataset_version_id"], published["version_id"])
        self.assertEqual(yolo["manifest_sha256"], dfine["manifest_sha256"])
        self.assertEqual(yolo["manifest_sha256"], published["manifest_sha256"])
        self.assertEqual(yolo["class_mapping"], dfine["class_mapping"])
        self.assertEqual(yolo["class_mapping"], published["classes"])
        self.assertEqual(yolo["split"]["assignments"], dfine["split"]["assignments"])
        self.assertEqual(yolo["split"]["assignments"], published["split"]["assignments"])
        self.assertFalse(dfine["separate_ground_truth"])
        for trainer_id in ("yolo_compatible", "dfine"):
            prepared = self.client.post(
                f"/annotation/coco-master/versions/{published['version_id']}/prepare",
                json={"trainer_id": trainer_id},
            ).get_json()["preparation"]
            self.assertEqual(prepared["dataset_version_id"], published["version_id"])
            self.assertEqual(prepared["manifest_sha256"], published["manifest_sha256"])
            self.assertFalse(prepared["rewritten"])
            self.assertFalse(prepared["execution_available"])

    def _tree_hashes(self, root):
        return {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }

    def _master_row(self, version_id):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "training_dataset_management.db")
        connection.row_factory = sqlite3.Row
        try:
            row = connection.execute(
                "SELECT version_id, version_name, status, manifest_sha256, relative_dir, class_mapping_json, split_json FROM coco_master_versions WHERE version_id = ?",
                (version_id,),
            ).fetchone()
            return tuple(row)
        finally:
            connection.close()

    def _dataset(self, name="Master set"):
        response = self.client.post("/annotation/datasets", json={"name": name, "view": "RHS"})
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["dataset"]["dataset_id"]

    def _image(self, dataset_id, filename, split, color):
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": split, "file": (io.BytesIO(_jpeg(color)), filename)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["image"]

    def _box(self, image_id):
        response = self.client.post(
            f"/annotation/images/{image_id}/annotations",
            json={"class_name": "present", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["annotation"]

    def _accept(self, annotation):
        response = self.client.post(f"/annotation/annotations/{annotation['annotation_id']}/accept")
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["annotation"]

    def _accepted(self, dataset_id, filename, split, color):
        image = self._image(dataset_id, filename, split, color)
        self._accept(self._box(image["image_id"]))
        return image

    def _validate(self, dataset_id, mode):
        response = self.client.post("/annotation/coco-master/validate", json={
            "dataset_id": dataset_id,
            "split_mode": mode,
            "seed": 17,
            "ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["report"]

    def _publish(self, dataset_id, mode, version_name, seed=17):
        response = self.client.post("/annotation/coco-master/publish", json={
            "confirm": True,
            "dataset_id": dataset_id,
            "version_name": version_name,
            "split_mode": mode,
            "seed": seed,
            "ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["version"]

    def _config(self, version_id, classes, trainer_id, architecture, optimizer, scheduler, name):
        return {
            "confirm": True,
            "name": name,
            "trainer_id": trainer_id,
            "architecture": architecture,
            "dataset_version_id": version_id,
            "class_mapping": classes,
            "image_width": 640,
            "image_height": 640,
            "batch_size": 2,
            "epochs": 2,
            "learning_rate": 0.001,
            "optimizer": optimizer,
            "weight_decay": 0.0005,
            "scheduler": scheduler,
            "warmup_epochs": 0,
            "seed": 7,
            "mixed_precision": "off",
            "device": "cpu",
            "workers": 0,
            "checkpoint_interval": 1,
            "validation_interval": 1,
            "early_stopping": {"enabled": False, "patience": 1},
        }


if __name__ == "__main__":
    unittest.main()
