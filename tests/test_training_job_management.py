"""Training jobs are planned and queued without starting training."""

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

import app
import training.jobs as jobs
from app_config import sqlite_path
from training.registry import get_trainer

PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")
NOTICE = "Training execution is not available in this development phase. Jobs are created for configuration validation and queue-management testing only."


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


def _ready_environment():
    return {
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


class TrainingJobManagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()
        cls.weights_before = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during training job tests")
        weights_after = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))
        if weights_after != cls.weights_before:
            raise AssertionError("model weights changed during training job tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Job{uuid.uuid4().hex[:8]}", "description": "jobs"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"
        self.jobs_db = self.folder / "tools" / "tool_001" / "training_jobs.db"
        self.runs = self.folder / "tools" / "tool_001" / "training_runs"

    def _dataset(self):
        response = self.client.post("/annotation/datasets", json={"name": "Job set", "view": "RHS"})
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

    def _verified(self):
        dataset_id = self._dataset()
        train = self._image(dataset_id, "train.jpg", "train", (10, 20, 30))
        valid = self._image(dataset_id, "valid.jpg", "valid", (20, 30, 40))
        test = self._image(dataset_id, "test.jpg", "test", (30, 40, 50))
        self._box(train["image_id"], 0.5)
        self._box(valid["image_id"], 0.4)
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

    def _configuration(self, report, classes, name="Detector"):
        created = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name=name))
        self.assertEqual(created.status_code, 200, created.get_json())
        configuration_id = created.get_json()["configuration"]["configuration_id"]
        validated = self.client.post(f"/training/configurations/{configuration_id}/validate", json={"confirm": True})
        self.assertEqual(validated.status_code, 200, validated.get_json())
        return validated.get_json()["configuration"]

    def _files(self, relative_dir):
        root = self.folder / relative_dir
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def _ready_job(self, configuration_id, priority="normal"):
        created = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": configuration_id, "priority": priority})
        self.assertEqual(created.status_code, 200, created.get_json())
        job_id = created.get_json()["job"]["job_id"]
        original = jobs.inspect_environment
        jobs.inspect_environment = lambda folder=None: _ready_environment()
        try:
            validated = self.client.post(f"/training/jobs/{job_id}/validate", json={"confirm": True})
        finally:
            jobs.inspect_environment = original
        self.assertEqual(validated.status_code, 200, validated.get_json())
        self.assertEqual(validated.get_json()["job"]["status"], "ready")
        self.assertFalse(validated.get_json()["job"]["execution_available"])
        self.assertFalse(validated.get_json()["job"]["validation"]["execution_available"])
        return validated.get_json()["job"]

    def test_access_empty_project_and_confirmation(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        jobs_page = PAGE[PAGE.index("<h3>Training jobs</h3>"):PAGE.index('<div id="annotateScreen"')]
        self.assertIn(NOTICE, PAGE)
        self.assertNotIn("jobShowDashboard", screen)
        self.assertNotIn("Start", jobs_page)
        self.assertNotIn("Execute", jobs_page)
        self.assertNotIn("Resume", jobs_page)
        self.assertFalse(self.jobs_db.exists())
        listed = self.client.get("/training/jobs")
        self.assertEqual(listed.status_code, 200, listed.get_json())
        self.assertEqual(listed.get_json()["jobs"], [])
        self.assertEqual(listed.get_json()["counts"]["total"], 0)
        self.assertIn("Running, Failed, and Completed", PAGE)
        self.assertEqual(self.client.get("/training/queue").status_code, 200)
        self.assertFalse(self.jobs_db.exists())
        self.assertFalse(self.runs.exists())
        guest = app.app.test_client()
        self.assertEqual(guest.get("/training/jobs").status_code, 401)
        signed_out = app.app.test_client()
        signed_out.post("/auth/login", json={"username": "admin", "password": "admin123"})
        missing = signed_out.get("/training/jobs")
        self.assertEqual(missing.status_code, 409)
        self.assertIn("Station storage is not used", missing.get_json()["error"])
        unconfirmed = self.client.post("/training/jobs", json={"configuration_id": "missing"})
        self.assertEqual(unconfirmed.status_code, 400)
        self.assertIn("Confirm", unconfirmed.get_json()["error"])
        self.assertFalse(self.jobs_db.exists())
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        self.assertEqual(operator.get("/training/jobs").status_code, 200)
        denied = operator.post("/training/jobs", json={"confirm": True, "configuration_id": "missing"})
        self.assertEqual(denied.status_code, 403)
        closed = self.client.post("/projects/close", json={"discard": True})
        self.assertEqual(closed.status_code, 200, closed.get_json())
        maintenance = app.app.test_client()
        signed = maintenance.post("/auth/login", json={"username": "maintenance", "password": "maint123"})
        self.assertTrue(signed.get_json()["success"])
        opened = maintenance.post("/projects/open", json={"projectId": self.project_id})
        self.assertEqual(opened.status_code, 200, opened.get_json())
        allowed = maintenance.post("/training/jobs", json={"confirm": True})
        self.assertEqual(allowed.status_code, 400, allowed.get_json())
        self.assertNotIn("Only maintenance or admin", allowed.get_json()["error"])
        maintenance.post("/projects/close", json={"discard": True})
        self.assertFalse(self.jobs_db.exists())

    def test_creation_rejections(self):
        report, classes = self._verified()
        files = self._files(report["relative_dir"])
        database_before = self.database.read_bytes()
        draft = self.client.post("/training/configurations", json=self._payload(report["version_id"], classes, name="Draft"))
        draft_id = draft.get_json()["configuration"]["configuration_id"]
        rejected = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": draft_id})
        self.assertEqual(rejected.status_code, 409)
        self.assertIn("Validate the configuration", rejected.get_json()["error"])
        self.assertFalse(self.jobs_db.exists())
        configuration = self._configuration(report, classes)
        self.client.post(
            f"/training/configurations/{configuration['configuration_id']}/archive",
            json={"confirm": True, "reason": "Hold"},
        )
        archived = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": configuration["configuration_id"]})
        self.assertEqual(archived.status_code, 409)
        self.assertIn("Archived", archived.get_json()["error"])
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        project = other.post("/projects", json={"name": f"Else{uuid.uuid4().hex[:6]}", "description": "else"})
        other.post("/projects/open", json={"projectId": project.get_json()["project"]["projectId"]})
        mismatch = other.post("/training/jobs", json={"confirm": True, "configuration_id": configuration["configuration_id"]})
        self.assertEqual(mismatch.status_code, 404)
        usable = self._configuration(report, classes, name="Usable")
        source = self.folder / report["relative_dir"]
        held = source.with_name(source.name + "-held")
        source.rename(held)
        try:
            missing = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": usable["configuration_id"]})
            self.assertEqual(missing.status_code, 404, missing.get_json())
        finally:
            held.rename(source)
        self.client.post(
            f"/annotation/training-dataset/versions/{report['version_id']}/archive",
            json={"confirm": True, "reason": "Hold dataset"},
        )
        dataset_archived = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": usable["configuration_id"]})
        self.assertEqual(dataset_archived.status_code, 400, dataset_archived.get_json())
        self.assertIn("archived", dataset_archived.get_json()["error"])
        self.client.post(f"/annotation/training-dataset/versions/{report['version_id']}/restore", json={"confirm": True})
        label = self.folder / report["relative_dir"] / "labels" / "train" / "train.txt"
        original = label.read_bytes()
        label.write_bytes(b"changed\n")
        try:
            failed = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": usable["configuration_id"]})
            self.assertEqual(failed.status_code, 400, failed.get_json())
            self.assertIn("integrity", failed.get_json()["error"])
        finally:
            label.write_bytes(original)
        trainer = get_trainer("dfine")
        architectures = trainer.architectures
        trainer.architectures = ()
        try:
            bad_architecture = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": usable["configuration_id"]})
        finally:
            trainer.architectures = architectures
        self.assertEqual(bad_architecture.status_code, 400, bad_architecture.get_json())
        self.assertIn("Architecture", bad_architecture.get_json()["error"])
        from training import registry
        saved = registry._TRAINERS.pop("dfine")
        try:
            bad_trainer = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": usable["configuration_id"]})
        finally:
            registry._TRAINERS["dfine"] = saved
        self.assertEqual(bad_trainer.status_code, 400, bad_trainer.get_json())
        self.assertIn("not supported", bad_trainer.get_json()["error"])
        self.assertFalse(self.jobs_db.exists())
        self.assertEqual(self._files(report["relative_dir"]), files)
        self.assertEqual(self.database.read_bytes(), database_before)
        self.assertFalse(self.runs.exists())

    def test_snapshot_validation_queue_and_cancel(self):
        report, classes = self._verified()
        files = self._files(report["relative_dir"])
        database_before = self.database.read_bytes()
        configuration = self._configuration(report, classes)
        created = self.client.post(
            "/training/jobs",
            json={"confirm": True, "configuration_id": configuration["configuration_id"], "priority": "normal"},
        )
        self.assertEqual(created.status_code, 200, created.get_json())
        job = created.get_json()["job"]
        self.assertEqual(job["status"], "created")
        self.assertEqual(job["snapshot"]["learning_rate"], 0.001)
        self.assertFalse(job["execution_available"])
        self.assertIn(NOTICE, job["message"])
        listed = self.client.get("/training/jobs").get_json()
        self.assertEqual(listed["counts"]["created"], 1)
        self.assertEqual(listed["counts"]["queued"], 0)
        updated = self.client.put(
            f"/training/configurations/{configuration['configuration_id']}",
            json=self._payload(report["version_id"], classes, learning_rate=0.002, revision=configuration["revision"]),
        )
        self.assertEqual(updated.status_code, 200, updated.get_json())
        after_edit = self.client.get(f"/training/jobs/{job['job_id']}").get_json()["job"]
        self.assertEqual(after_edit["snapshot"]["learning_rate"], 0.001)
        revalidated = self.client.post(f"/training/configurations/{configuration['configuration_id']}/validate", json={"confirm": True})
        self.assertEqual(revalidated.status_code, 200, revalidated.get_json())
        original = jobs.inspect_environment
        jobs.inspect_environment = lambda folder=None: _ready_environment()
        try:
            ready = self.client.post(f"/training/jobs/{job['job_id']}/validate", json={"confirm": True})
        finally:
            jobs.inspect_environment = original
        self.assertEqual(ready.status_code, 200, ready.get_json())
        self.assertEqual(ready.get_json()["job"]["status"], "ready")
        self.assertEqual(ready.get_json()["job"]["validation"]["result"], "ready")
        self.assertFalse(ready.get_json()["job"]["validation"]["execution_available"])
        self.assertEqual(ready.get_json()["job"]["snapshot"]["learning_rate"], 0.001)
        history = self.client.get(f"/training/jobs/{job['job_id']}/history").get_json()["history"]
        self.assertIn("validation_passed", [item["event_type"] for item in history])
        again = jobs.list_history(self.folder, self.project_id, job["job_id"])
        self.assertEqual([item["event_id"] for item in again], [item["event_id"] for item in history])
        queued = self.client.post(f"/training/jobs/{job['job_id']}/queue", json={"confirm": True})
        self.assertEqual(queued.status_code, 200, queued.get_json())
        self.assertEqual(queued.get_json()["job"]["status"], "queued")
        self.assertEqual(queued.get_json()["job"]["queue_position"], 1)
        duplicate = self.client.post(f"/training/jobs/{job['job_id']}/queue", json={"confirm": True})
        self.assertEqual(duplicate.status_code, 409)
        self.assertIn("already in the queue", duplicate.get_json()["error"])
        self.client.post(
            f"/training/configurations/{configuration['configuration_id']}/archive",
            json={"confirm": True, "reason": "Retired"},
        )
        archived_view = self.client.get(f"/training/jobs/{job['job_id']}").get_json()["job"]
        self.assertEqual(archived_view["snapshot"]["learning_rate"], 0.001)
        self.assertEqual(archived_view["status"], "queued")
        blocked_job = self.client.post(
            "/training/jobs",
            json={"confirm": True, "configuration_id": configuration["configuration_id"]},
        )
        self.assertEqual(blocked_job.status_code, 409)
        fresh = self._configuration(report, classes, name="Second")
        second = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": fresh["configuration_id"]})
        second_id = second.get_json()["job"]["job_id"]
        too_soon = self.client.post(f"/training/jobs/{second_id}/queue", json={"confirm": True})
        self.assertEqual(too_soon.status_code, 409)
        self.assertIn("ready", too_soon.get_json()["error"])
        label = self.folder / report["relative_dir"] / "labels" / "train" / "train.txt"
        original_label = label.read_bytes()
        label.write_bytes(b"changed\n")
        try:
            blocked = self.client.post(f"/training/jobs/{second_id}/validate", json={"confirm": True})
        finally:
            label.write_bytes(original_label)
        self.assertEqual(blocked.status_code, 200, blocked.get_json())
        self.assertEqual(blocked.get_json()["job"]["status"], "blocked")
        self.assertEqual(blocked.get_json()["job"]["validation"]["result"], "blocked")
        self.assertFalse(blocked.get_json()["job"]["execution_available"])
        self.assertTrue(blocked.get_json()["job"]["validation"]["blockers"])
        detail = self.client.get(f"/training/jobs/{second_id}").get_json()["job"]
        self.assertEqual(detail["validations"][0]["result"], "blocked")
        self.assertEqual(detail["snapshot"]["learning_rate"], 0.001)
        cancelled = self.client.post(f"/training/jobs/{job['job_id']}/cancel", json={"confirm": True, "reason": "Plan changed"})
        self.assertEqual(cancelled.status_code, 200, cancelled.get_json())
        self.assertEqual(cancelled.get_json()["job"]["status"], "cancelled")
        self.assertEqual(cancelled.get_json()["job"]["cancel_reason"], "Plan changed")
        self.assertIsNone(cancelled.get_json()["job"]["queue_position"])
        queue = self.client.get("/training/queue").get_json()["queue"]
        self.assertEqual(queue, [])
        requeue = self.client.post(f"/training/jobs/{job['job_id']}/queue", json={"confirm": True})
        self.assertEqual(requeue.status_code, 409)
        self.assertIn("Cancelled", requeue.get_json()["error"])
        events = self.client.get(f"/training/jobs/{job['job_id']}/history").get_json()["history"]
        self.assertIn("cancelled", [item["event_type"] for item in events])
        self.assertTrue(any(item["summary"] == "Plan changed" for item in events))
        connection = sqlite3.connect(f"file:{self.jobs_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            stored = connection.execute("SELECT COUNT(*) FROM training_job_events WHERE job_id = ?", (job["job_id"],)).fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(stored, len(events))
        self.assertEqual(self._files(report["relative_dir"]), files)
        self.assertEqual(self.database.read_bytes(), database_before)
        self.assertFalse(self.runs.exists())
        source = (ROOT / "training" / "jobs.py").read_text(encoding="utf-8")
        self.assertNotIn("import subprocess", source)
        self.assertNotIn("Popen", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("Thread(", source)

    def test_priority_order_and_concurrency(self):
        report, classes = self._verified()
        files = self._files(report["relative_dir"])
        first = self._configuration(report, classes, name="First")
        second = self._configuration(report, classes, name="Second")
        third = self._configuration(report, classes, name="Third")
        clock = {"tick": 0}
        original_now = jobs.now

        def fake_now():
            clock["tick"] += 1
            return f"2026-03-01T00:00:{clock['tick']:02d}+00:00"

        jobs.now = fake_now
        try:
            early = self._ready_job(second["configuration_id"], "normal")
            later = self._ready_job(first["configuration_id"], "normal")
            important = self._ready_job(third["configuration_id"], "critical")
        finally:
            jobs.now = original_now
        outcomes = []
        lock = threading.Lock()

        def enqueue(job_id):
            try:
                value = jobs.queue_job(self.folder, self.project_id, job_id, "admin")
            except Exception as exc:
                value = exc
            with lock:
                outcomes.append(value)

        threads = [
            threading.Thread(target=enqueue, args=(early["job_id"],)),
            threading.Thread(target=enqueue, args=(important["job_id"],)),
            threading.Thread(target=enqueue, args=(later["job_id"],)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(isinstance(item, dict) for item in outcomes), 3, outcomes)
        ordered = self.client.get("/training/queue").get_json()["queue"]
        self.assertEqual([item["job_id"] for item in ordered], [important["job_id"], early["job_id"], later["job_id"]])
        self.assertEqual([item["queue_position"] for item in ordered], [1, 2, 3])
        changed = self.client.post(f"/training/jobs/{early['job_id']}/priority", json={"confirm": True, "priority": "low"})
        self.assertEqual(changed.status_code, 200, changed.get_json())
        self.assertEqual(changed.get_json()["job"]["priority"], "low")
        priority_events = self.client.get(f"/training/jobs/{early['job_id']}/history").get_json()["history"]
        self.assertTrue(any(item["event_type"] == "priority_changed" for item in priority_events))
        self.assertTrue(any(item["metadata"].get("previous_priority") == "normal" and item["metadata"].get("priority") == "low" for item in priority_events))
        reordered = self.client.get("/training/queue").get_json()["queue"]
        self.assertEqual([item["job_id"] for item in reordered], [important["job_id"], later["job_id"], early["job_id"]])
        duplicate = []

        def enqueue_again():
            try:
                value = jobs.queue_job(self.folder, self.project_id, early["job_id"], "admin")
            except Exception as exc:
                value = exc
            with lock:
                duplicate.append(value)

        pair = [threading.Thread(target=enqueue_again), threading.Thread(target=enqueue_again)]
        for thread in pair:
            thread.start()
        for thread in pair:
            thread.join()
        self.assertEqual(sum(isinstance(item, jobs.TrainingError) for item in duplicate), 2)
        self.assertEqual(len(self.client.get("/training/queue").get_json()["queue"]), 3)
        created = []

        def create_another(name):
            try:
                value = jobs.create_job(
                    self.folder, self.project_id, "admin",
                    {"configuration_id": first["configuration_id"], "priority": "normal"},
                )
            except Exception as exc:
                value = exc
            with lock:
                created.append((name, value))

        makers = [threading.Thread(target=create_another, args=("a",)), threading.Thread(target=create_another, args=("b",))]
        for thread in makers:
            thread.start()
        for thread in makers:
            thread.join()
        self.assertEqual(sum(isinstance(item[1], dict) for item in created), 2, created)
        identifiers = {item[1]["job_id"] for item in created}
        self.assertEqual(len(identifiers), 2)
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        project = other.post("/projects", json={"name": f"Hide{uuid.uuid4().hex[:6]}", "description": "hide"})
        other.post("/projects/open", json={"projectId": project.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/training/jobs/{early['job_id']}").status_code, 404)
        self.assertEqual(other.get("/training/jobs").get_json()["jobs"], [])
        self.assertEqual(self._files(report["relative_dir"]), files)
        self.assertFalse(self.runs.exists())
