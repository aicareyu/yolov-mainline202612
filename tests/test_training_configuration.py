"""Training configuration is stored and checked without starting training."""

import io
import json
import os
import shutil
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
import annotation.training_dataset_versions as versions
import app
import training.preflight as preflight_module
from app_config import sqlite_path

PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")


def _jpeg(color):
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


def _ready_environment(**overrides):
    environment = {
        "readable": True,
        "python": "3.10.0",
        "operating_system": "test",
        "cpu": {"count": 8, "name": "test-cpu"},
        "memory": {"available_bytes": 8 * 1024 ** 3},
        "disk": {"available_bytes": 20 * 1024 ** 3},
        "pytorch": {"available": True, "version": "test"},
        "cuda": {"available": True, "version": "test"},
        "gpu": {"available": True, "count": 1, "devices": [{"index": 0, "name": "Test GPU", "memory_bytes": 1024}], "error": None},
        "frameworks": {"dfine": True, "yolo_trainer": True},
    }
    environment.update(overrides)
    return environment


class TrainingConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during training configuration tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Train{uuid.uuid4().hex[:8]}", "description": "training"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"
        self.configs = self.folder / "tools" / "tool_001" / "training_configurations.db"
        self.runs = self.folder / "tools" / "tool_001" / "training_runs"

    def _dataset(self):
        response = self.client.post("/annotation/datasets", json={"name": "Train set", "view": "RHS"})
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["dataset"]["dataset_id"]

    def _image(self, dataset_id, name, split, color):
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": split, "file": (io.BytesIO(_jpeg(color)), name)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["image"]

    def _box(self, image_id, cx=0.5):
        response = self.client.post(
            f"/annotation/images/{image_id}/annotations",
            json={"class_name": "present", "bbox_cx": cx, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.1},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        annotation = response.get_json()["annotation"]
        accepted = self.client.post(f"/annotation/annotations/{annotation['annotation_id']}/accept")
        self.assertEqual(accepted.status_code, 200, accepted.get_json())
        return accepted.get_json()["annotation"]

    def _verified(self, with_test=True):
        dataset_id = self._dataset()
        train = self._image(dataset_id, "train.jpg", "train", (10, 20, 30))
        valid = self._image(dataset_id, "valid.jpg", "valid", (20, 30, 40))
        self._box(train["image_id"], 0.5)
        self._box(valid["image_id"], 0.4)
        if with_test:
            test = self._image(dataset_id, "test.jpg", "test", (30, 40, 50))
            self._box(test["image_id"], 0.45)
        built = self.client.post("/annotation/training-dataset/build", json={"dataset_id": dataset_id, "confirm": True})
        self.assertEqual(built.status_code, 200, built.get_json())
        report = built.get_json()["report"]
        marked = self.client.post(
            f"/annotation/training-dataset/versions/{report['version_id']}/status",
            json={"confirm": True, "status": "verified"},
        )
        self.assertEqual(marked.status_code, 200, marked.get_json())
        classes = json.loads((self.folder / report["relative_dir"] / "dataset_manifest.json").read_text(encoding="utf-8"))["classes"]
        return report, classes

    def _payload(self, version_id, classes, **overrides):
        payload = {
            "confirm": True,
            "name": "Detector",
            "trainer_id": "dfine",
            "architecture": "dfine_s",
            "dataset_version_id": version_id,
            "class_mapping": classes,
            "image_width": 640,
            "image_height": 640,
            "batch_size": 4,
            "epochs": 20,
            "learning_rate": 0.001,
            "optimizer": "adamw",
            "weight_decay": 0.0005,
            "scheduler": "cosine",
            "warmup_epochs": 1,
            "seed": 7,
            "mixed_precision": "off",
            "device": "cpu",
            "workers": 2,
            "checkpoint_interval": 5,
            "validation_interval": 1,
            "early_stopping": {"enabled": False, "patience": 5},
        }
        payload.update(overrides)
        return payload

    def _files(self, relative_dir):
        root = self.folder / relative_dir
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def test_empty_project_and_access_control(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        self.assertIn("Training execution is not available in this development phase.", PAGE)
        self.assertNotIn("trainPreflight", screen)
        self.assertNotIn(">Start training<", PAGE.lower())
        self.assertFalse(self.configs.exists())
        listed = self.client.get("/training/configurations")
        self.assertEqual(listed.status_code, 200, listed.get_json())
        self.assertEqual(listed.get_json()["configurations"], [])
        overview = self.client.get("/training/overview")
        self.assertEqual(overview.status_code, 200, overview.get_json())
        self.assertEqual(overview.get_json()["dataset_versions"], [])
        self.assertIn("No dataset versions", overview.get_json()["dataset_message"])
        self.assertFalse(self.configs.exists())
        self.assertFalse(self.runs.exists())
        guest = app.app.test_client()
        self.assertEqual(guest.get("/training/configurations").status_code, 401)
        signed_out = app.app.test_client()
        signed_out.post("/auth/login", json={"username": "admin", "password": "admin123"})
        missing = signed_out.get("/training/configurations")
        self.assertEqual(missing.status_code, 409)
        self.assertIn("Station storage is not used", missing.get_json()["error"])
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        self.assertEqual(operator.get("/training/configurations").status_code, 200)
        denied = operator.post("/training/configurations", json={"confirm": True, "name": "Nope"})
        self.assertEqual(denied.status_code, 403)
        closed = self.client.post("/projects/close", json={"discard": True})
        self.assertEqual(closed.status_code, 200, closed.get_json())
        maintenance = app.app.test_client()
        signed = maintenance.post("/auth/login", json={"username": "maintenance", "password": "maint123"})
        self.assertEqual(signed.status_code, 200, signed.get_json())
        self.assertTrue(signed.get_json()["success"])
        opened = maintenance.post("/projects/open", json={"projectId": self.project_id})
        self.assertEqual(opened.status_code, 200, opened.get_json())
        allowed = maintenance.post("/training/configurations", json={"confirm": True, "name": ""})
        self.assertEqual(allowed.status_code, 400, allowed.get_json())
        self.assertNotIn("Only maintenance or admin", allowed.get_json()["error"])
        maintenance.post("/projects/close", json={"discard": True})

    def test_configuration_lifecycle_and_revisions(self):
        report, classes = self._verified()
        draft_only = self.client.post("/annotation/datasets", json={"name": "Draft set", "view": "RHS"})
        draft_id = draft_only.get_json()["dataset"]["dataset_id"]
        draft_train = self._image(draft_id, "draft-train.jpg", "train", (40, 50, 60))
        draft_valid = self._image(draft_id, "draft-valid.jpg", "valid", (50, 60, 70))
        self._box(draft_train["image_id"], 0.5)
        self._box(draft_valid["image_id"], 0.42)
        draft_build = self.client.post("/annotation/training-dataset/build", json={"dataset_id": draft_id, "confirm": True})
        refused = self.client.post("/training/configurations", json=self._payload(draft_build.get_json()["report"]["version_id"], classes, name="Too early"))
        self.assertEqual(refused.status_code, 400)
        self.assertIn("draft", refused.get_json()["error"])
        created = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes))
        self.assertEqual(created.status_code, 200, created.get_json())
        configuration = created.get_json()["configuration"]
        self.assertEqual(configuration["status"], "draft")
        self.assertEqual(configuration["revision"], 1)
        listed = self.client.get("/training/configurations").get_json()["configurations"]
        self.assertEqual(listed[0]["configuration_id"], configuration["configuration_id"])
        detail = self.client.get(f"/training/configurations/{configuration['configuration_id']}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.get_json()["configuration"]["document"]["evaluation_split"], "test")
        files = self._files(report["relative_dir"])
        database_before = self.database.read_bytes()
        updated = self.client.put(
            f"/training/configurations/{configuration['configuration_id']}",
            json=self._payload(report["version_id"], classes, learning_rate=0.002, revision=1),
        )
        self.assertEqual(updated.status_code, 200, updated.get_json())
        self.assertEqual(updated.get_json()["configuration"]["status"], "draft")
        self.assertEqual(updated.get_json()["configuration"]["revision"], 2)
        history = self.client.get(f"/training/configurations/{configuration['configuration_id']}/revisions").get_json()["revisions"]
        self.assertEqual(history[0]["document"]["learning_rate"], 0.001)
        self.assertEqual(history[1]["previous"]["learning_rate"], 0.001)
        self.assertEqual(history[1]["document"]["learning_rate"], 0.002)
        copied = self.client.post(
            f"/training/configurations/{configuration['configuration_id']}/revisions/1/draft",
            json={"confirm": True, "name": "From revision"},
        )
        self.assertEqual(copied.status_code, 200, copied.get_json())
        self.assertEqual(copied.get_json()["configuration"]["status"], "draft")
        self.assertEqual(copied.get_json()["configuration"]["document"]["learning_rate"], 0.001)
        self.assertEqual(self.client.get(f"/training/configurations/{configuration['configuration_id']}/revisions").get_json()["revisions"][0]["document"]["learning_rate"], 0.001)
        validated = self.client.post(
            f"/training/configurations/{configuration['configuration_id']}/validate",
            json={"confirm": True},
        )
        self.assertEqual(validated.status_code, 200, validated.get_json())
        self.assertEqual(validated.get_json()["configuration"]["status"], "validated")
        changed = self.client.put(
            f"/training/configurations/{configuration['configuration_id']}",
            json=self._payload(report["version_id"], classes, learning_rate=0.003, revision=validated.get_json()["configuration"]["revision"]),
        )
        self.assertEqual(changed.get_json()["configuration"]["status"], "draft")
        revalidated = self.client.post(
            f"/training/configurations/{configuration['configuration_id']}/validate",
            json={"confirm": True},
        )
        self.assertEqual(revalidated.status_code, 200, revalidated.get_json())
        archived = self.client.post(
            f"/training/configurations/{configuration['configuration_id']}/archive",
            json={"confirm": True, "reason": "Kept for review"},
        )
        self.assertEqual(archived.status_code, 200, archived.get_json())
        self.assertEqual(archived.get_json()["configuration"]["status"], "archived")
        blocked = self.client.post("/training/preflight", json={"configuration_id": configuration["configuration_id"]})
        self.assertEqual(blocked.status_code, 200, blocked.get_json())
        self.assertEqual(blocked.get_json()["preflight"]["level"], "blocked")
        self.assertIn("Archived", blocked.get_json()["preflight"]["errors"][0])
        rejected = self.client.post(f"/training/configurations/{configuration['configuration_id']}/validate", json={"confirm": True})
        self.assertEqual(rejected.status_code, 409)
        self.assertFalse(self.runs.exists())
        self.assertEqual(self._files(report["relative_dir"]), files)
        self.assertEqual(self.database.read_bytes(), database_before)

    def test_dataset_and_hyperparameter_rejections(self):
        report, classes = self._verified()
        bad_trainer = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Bad trainer", trainer_id="florence"))
        self.assertEqual(bad_trainer.status_code, 400)
        self.assertIn("not supported", bad_trainer.get_json()["error"])
        bad_architecture = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Bad architecture", architecture="yolov5s"))
        self.assertEqual(bad_architecture.status_code, 400)
        self.assertIn("Architecture", bad_architecture.get_json()["error"])
        bad_rate = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Bad rate", learning_rate=0))
        self.assertEqual(bad_rate.status_code, 400)
        self.assertIn("Learning rate", bad_rate.get_json()["error"])
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Other{uuid.uuid4().hex[:6]}", "description": "other"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        mismatch = other.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Wrong project"))
        self.assertEqual(mismatch.status_code, 404)
        self.client.post(f"/annotation/training-dataset/versions/{report['version_id']}/archive", json={"confirm": True, "reason": "Hold"})
        archived = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Archived dataset"))
        self.assertEqual(archived.status_code, 400)
        self.assertIn("archived", archived.get_json()["error"])
        self.client.post(f"/annotation/training-dataset/versions/{report['version_id']}/restore", json={"confirm": True})
        mapping = self.client.post("/training/configurations", json=self._payload(report["version_id"], [{"class_id": 0, "class_name": "other"}], name="Wrong class"))
        self.assertEqual(mapping.status_code, 400)
        self.assertIn("were not changed", mapping.get_json()["error"])
        reserved = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Uses test", training_splits=["train", "val", "test"]))
        self.assertEqual(reserved.status_code, 400)
        self.assertIn("reserved", reserved.get_json()["error"])
        saved = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Usable"))
        self.assertEqual(saved.status_code, 200, saved.get_json())
        configuration_id = saved.get_json()["configuration"]["configuration_id"]
        self.client.post(f"/training/configurations/{configuration_id}/validate", json={"confirm": True})
        label = self.folder / report["relative_dir"] / "labels" / "train" / "train.txt"
        original = label.read_bytes()
        files = self._files(report["relative_dir"])
        label.write_bytes(b"changed\n")
        failed = self.client.post(f"/training/configurations/{configuration_id}/validate", json={"confirm": True})
        self.assertEqual(failed.status_code, 400)
        self.assertIn("integrity", failed.get_json()["error"])
        self.assertEqual(self.client.get(f"/training/configurations/{configuration_id}").get_json()["configuration"]["status"], "draft")
        label.write_bytes(original)
        self.assertEqual(self._files(report["relative_dir"]), files)
        for split, message in (("train", "train split"), ("val", "validation split")):
            version_id = uuid.uuid4().hex
            self._retarget(report, version_id, split)
            response = self.client.post("/training/configurations", json=self._payload(version_id, classes, name=f"Missing {split}"))
            self.assertEqual(response.status_code, 400, response.get_json())
            self.assertIn(message, response.get_json()["error"])

    def _retarget(self, report, version_id, empty_split):
        destination = self.folder / "tools" / "tool_001" / "training_datasets" / version_id
        shutil.copytree(self.folder / report["relative_dir"], destination)
        manifest_path = destination / "dataset_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["images"] = [item for item in manifest["images"] if item.get("output_split") != empty_split]
        manifest["split_counts"][empty_split] = 0
        manifest["image_count"] = len(manifest["images"])
        manifest["manifest_sha256"] = builder._checksum(manifest)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        versions.register_generated_version(self.folder, self.project_id, version_id, "admin")
        versions.mark_verified(self.folder, self.project_id, version_id, "admin")

    def test_preflight_uses_the_reported_environment_without_writing(self):
        report, classes = self._verified(with_test=True)
        files = self._files(report["relative_dir"])
        created = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Ready", device="cuda"))
        self.assertEqual(created.status_code, 200, created.get_json())
        configuration_id = created.get_json()["configuration"]["configuration_id"]
        original = preflight_module.inspect_environment
        try:
            preflight_module.inspect_environment = lambda folder=None: _ready_environment()
            ready = self.client.post("/training/preflight", json={"configuration_id": configuration_id})
            self.assertEqual(ready.status_code, 200, ready.get_json())
            self.assertEqual(ready.get_json()["preflight"]["level"], "ready", ready.get_json())
            self.assertFalse(ready.get_json()["preflight"]["output_created"])
            self.assertFalse(ready.get_json()["preflight"]["execution_available"])
            preflight_module.inspect_environment = lambda folder=None: _ready_environment(
                cuda={"available": False, "version": None},
                gpu={"available": False, "count": 0, "devices": [], "error": None},
                frameworks={"dfine": True, "yolo_trainer": False},
            )
            warning = self.client.post("/training/preflight", json={"configuration_id": configuration_id})
            self.assertEqual(warning.get_json()["preflight"]["level"], "blocked")
            self.assertTrue(any("CUDA" in item for item in warning.get_json()["preflight"]["errors"]))
            cpu_config = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="CPU only", device="cpu"))
            cpu_id = cpu_config.get_json()["configuration"]["configuration_id"]
            warned = self.client.post("/training/preflight", json={"configuration_id": cpu_id})
            self.assertEqual(warned.get_json()["preflight"]["level"], "warning")
            self.assertTrue(any("CPU" in item for item in warned.get_json()["preflight"]["warnings"]))
            preflight_module.inspect_environment = lambda folder=None: _ready_environment(pytorch={"available": False, "version": None})
            missing_torch = self.client.post("/training/preflight", json={"configuration_id": cpu_id})
            self.assertEqual(missing_torch.get_json()["preflight"]["level"], "blocked")
            self.assertTrue(any("PyTorch" in item for item in missing_torch.get_json()["preflight"]["errors"]))
            preflight_module.inspect_environment = lambda folder=None: _ready_environment(
                gpu={"available": False, "count": 0, "devices": [], "error": "GPU information could not be read."}
            )
            gpu_failed = self.client.post("/training/preflight", json={"configuration_id": configuration_id})
            self.assertIn(gpu_failed.get_json()["preflight"]["level"], {"warning", "blocked"})
            self.assertTrue(any("GPU" in item for item in gpu_failed.get_json()["preflight"]["warnings"]))
        finally:
            preflight_module.inspect_environment = original
        live = self.client.get("/training/environment")
        self.assertEqual(live.status_code, 200, live.get_json())
        self.assertIn("pytorch", live.get_json()["environment"])
        self.assertFalse(self.runs.exists())
        self.assertEqual(self._files(report["relative_dir"]), files)
        try:
            import torch
            before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        except Exception:
            before = 0
        preflight_module.inspect_environment = lambda folder=None: _ready_environment()
        try:
            self.client.post("/training/preflight", json={"configuration_id": configuration_id})
        finally:
            preflight_module.inspect_environment = original
        try:
            import torch
            after = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        except Exception:
            after = 0
        self.assertEqual(before, after)

    def test_project_isolation_and_concurrent_updates(self):
        report, classes = self._verified()
        created = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Shared"))
        configuration = created.get_json()["configuration"]
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        project = other.post("/projects", json={"name": f"Hide{uuid.uuid4().hex[:6]}", "description": "hide"})
        other.post("/projects/open", json={"projectId": project.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/training/configurations/{configuration['configuration_id']}").status_code, 404)
        self.assertEqual(other.get("/training/configurations").get_json()["configurations"], [])
        files = self._files(report["relative_dir"])
        database_before = self.database.read_bytes()
        outcomes = []
        lock = threading.Lock()

        def update(rate):
            try:
                value = preflight_module
                from training.configuration import update_configuration
                value = update_configuration(
                    self.folder, self.project_id, configuration["configuration_id"], "admin",
                    self._payload(report["version_id"], classes, learning_rate=rate, revision=1),
                )
            except Exception as exc:
                value = exc
            with lock:
                outcomes.append(value)

        threads = [threading.Thread(target=update, args=(0.002,)), threading.Thread(target=update, args=(0.003,))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(outcomes), 2)
        self.assertEqual(sum(isinstance(item, dict) for item in outcomes), 1, outcomes)
        final = self.client.get(f"/training/configurations/{configuration['configuration_id']}").get_json()["configuration"]
        self.assertEqual(final["revision"], 2)
        history = self.client.get(f"/training/configurations/{configuration['configuration_id']}/revisions").get_json()["revisions"]
        self.assertEqual([item["revision"] for item in history], [1, 2])
        self.assertEqual(self._files(report["relative_dir"]), files)
        self.assertEqual(self.database.read_bytes(), database_before)
        self.assertFalse(self.runs.exists())
