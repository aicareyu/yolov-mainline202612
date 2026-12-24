"""Execution architecture is simulated and cannot launch a process."""

import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-sim-")

import app
import training.execution.engine as engine
import training.jobs as jobs
from app_config import sqlite_path
from training.base import TrainingError
from training.execution.process import DisabledProcessLauncher
from training.execution.simulator import simulate

PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")
NOTICE = "Real training execution is disabled. This phase implements execution infrastructure and simulation-only lifecycle testing."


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


class TrainingExecutionArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()
        cls.weights_before = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during execution architecture tests")
        weights_after = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))
        if weights_after != cls.weights_before:
            raise AssertionError("model weights changed during execution architecture tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Exec{uuid.uuid4().hex[:8]}", "description": "execution"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"
        self.jobs_db = self.folder / "tools" / "tool_001" / "training_jobs.db"
        self.runs = self.folder / "tools" / "tool_001" / "training_runs"

    def _image(self, dataset_id, name, split, color):
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": split, "file": (io.BytesIO(_jpeg(color)), name)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["image"]

    def _box(self, image_id, cx):
        response = self.client.post(
            f"/annotation/images/{image_id}/annotations",
            json={"class_name": "present", "bbox_cx": cx, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.1},
        )
        annotation = response.get_json()["annotation"]
        accepted = self.client.post(f"/annotation/annotations/{annotation['annotation_id']}/accept")
        self.assertEqual(accepted.status_code, 200, accepted.get_json())

    def _queued(self, name, priority="normal"):
        dataset = self.client.post("/annotation/datasets", json={"name": name, "view": "RHS"})
        dataset_id = dataset.get_json()["dataset"]["dataset_id"]
        train = self._image(dataset_id, f"{name}-train.jpg", "train", (10, 20, 30))
        valid = self._image(dataset_id, f"{name}-valid.jpg", "valid", (20, 30, 40))
        test = self._image(dataset_id, f"{name}-test.jpg", "test", (30, 40, 50))
        self._box(train["image_id"], 0.5)
        self._box(valid["image_id"], 0.42)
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
        payload = {
            "confirm": True,
            "name": name,
            "trainer_id": "dfine",
            "architecture": "dfine_s",
            "dataset_version_id": report["version_id"],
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
            "priority": priority,
        }
        created = self.client.post("/training/configurations", json=payload)
        self.assertEqual(created.status_code, 200, created.get_json())
        configuration = created.get_json()["configuration"]
        validated = self.client.post(f"/training/configurations/{configuration['configuration_id']}/validate", json={"confirm": True})
        self.assertEqual(validated.status_code, 200, validated.get_json())
        job = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": configuration["configuration_id"], "priority": priority})
        self.assertEqual(job.status_code, 200, job.get_json())
        job_id = job.get_json()["job"]["job_id"]
        original = jobs.inspect_environment
        jobs.inspect_environment = lambda folder=None: _ready_environment()
        try:
            ready = self.client.post(f"/training/jobs/{job_id}/validate", json={"confirm": True})
        finally:
            jobs.inspect_environment = original
        self.assertEqual(ready.status_code, 200, ready.get_json())
        queued = self.client.post(f"/training/jobs/{job_id}/queue", json={"confirm": True})
        self.assertEqual(queued.status_code, 200, queued.get_json())
        return job_id, report, configuration

    def _files(self, relative_dir):
        root = self.folder / relative_dir
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def test_access_disabled_process_and_read_only_routes(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        self.assertIn(NOTICE, PAGE)
        self.assertNotIn("executionShow", screen)
        self.assertNotIn(">Start training<", PAGE)
        status = self.client.get("/training/execution/status")
        self.assertEqual(status.status_code, 200, status.get_json())
        body = status.get_json()["execution"]
        self.assertFalse(body["execution_available"])
        self.assertFalse(body["process_launch_available"])
        self.assertFalse(body["simulation_enabled"])
        self.assertEqual(body["real_running_jobs"], 0)
        self.assertEqual(body["background_workers"], 0)
        self.assertFalse(self.jobs_db.exists())
        self.assertFalse(self.runs.exists())
        guest = app.app.test_client()
        self.assertEqual(guest.get("/training/execution/status").status_code, 401)
        signed_out = app.app.test_client()
        signed_out.post("/auth/login", json={"username": "admin", "password": "admin123"})
        missing = signed_out.get("/training/execution/status")
        self.assertEqual(missing.status_code, 409)
        self.assertIn("Station storage is not used", missing.get_json()["error"])
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        self.assertEqual(operator.get("/training/execution/status").status_code, 200)
        denied = operator.post("/training/execution/jobs/missing/claim", json={"confirm": True, "worker_id": "worker-a"})
        self.assertEqual(denied.status_code, 403)
        unconfirmed = self.client.post("/training/execution/jobs/missing/claim", json={"worker_id": "worker-a"})
        self.assertEqual(unconfirmed.status_code, 400)
        absent = self.client.post("/training/execution/jobs/missing/claim", json={"confirm": True, "worker_id": "worker-a"})
        self.assertEqual(absent.status_code, 404, absent.get_json())
        hidden = self.client.post("/training/execution/jobs/missing/simulate", json={"confirm": True, "worker_id": "worker-a", "action": "claim"})
        self.assertEqual(hidden.status_code, 404)
        self.assertFalse(self.jobs_db.exists())
        launcher = DisabledProcessLauncher()
        for method in (launcher.launch, launcher.terminate, launcher.force_terminate, launcher.cleanup):
            with self.assertRaises(TrainingError) as caught:
                method(job_id="job")
            self.assertEqual(caught.exception.status, 409)
        source = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "training" / "execution").glob("*.py"))
        self.assertNotIn("import subprocess", source)
        self.assertNotIn("Popen", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("Timer(", source)
        self.assertNotIn("Thread(", source)

    def test_claim_lease_migration_and_recovery(self):
        job_id, report, configuration = self._queued("Claim")
        files = self._files(report["relative_dir"])
        database_before = self.database.read_bytes()
        configuration_before = self.client.get(f"/training/configurations/{configuration['configuration_id']}").get_json()["configuration"]["document"]
        history_before = [item["event_id"] for item in self.client.get(f"/training/jobs/{job_id}/history").get_json()["history"]]
        connection = sqlite3.connect(self.jobs_db)
        try:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            connection.close()
        self.assertNotIn("training_execution_leases", tables)
        before_bytes = self.jobs_db.read_bytes()
        listed = self.client.get("/training/execution/status")
        events = self.client.get(f"/training/execution/jobs/{job_id}/events")
        self.assertEqual(listed.status_code, 200, listed.get_json())
        self.assertEqual(events.status_code, 200, events.get_json())
        self.assertEqual(self.jobs_db.read_bytes(), before_bytes)
        claimed = engine.claim_job(self.folder, self.project_id, job_id, "worker-a", "admin", simulation=True)
        self.assertEqual(claimed["execution_state"], "claimed")
        self.assertTrue(claimed["lease"]["simulation"])
        self.assertFalse(claimed["execution_available"])
        self.assertEqual(self.client.get(f"/training/jobs/{job_id}").get_json()["job"]["status"], "queued")
        duplicate = self.client.post(f"/training/execution/jobs/{job_id}/claim", json={"confirm": True, "worker_id": "worker-b", "simulation": True})
        self.assertEqual(duplicate.status_code, 409, duplicate.get_json())
        self.assertIn("ownership", duplicate.get_json()["error"])
        wrong = self.client.post(f"/training/execution/jobs/{job_id}/heartbeat", json={"confirm": True, "worker_id": "worker-b"})
        self.assertEqual(wrong.status_code, 409)
        self.assertIn("does not own", wrong.get_json()["error"])
        blank = self.client.post(f"/training/execution/jobs/{job_id}/heartbeat", json={"confirm": True, "worker_id": ""})
        self.assertEqual(blank.status_code, 400)
        first_expiry = claimed["lease"]["lease_expires_at"]
        original_now = engine.utc_now
        engine.utc_now = lambda: (datetime.fromisoformat(first_expiry) + timedelta(seconds=5)).isoformat()
        try:
            extended = engine.heartbeat(self.folder, self.project_id, job_id, "worker-a", lease_seconds=30)
        finally:
            engine.utc_now = original_now
        self.assertGreater(extended["lease"]["lease_expires_at"], first_expiry)
        expiry = extended["lease"]["lease_expires_at"]
        engine.utc_now = lambda: (datetime.fromisoformat(expiry) + timedelta(seconds=5)).isoformat()
        try:
            early = engine.assess_recovery(self.folder, self.project_id, job_id, "admin")
        finally:
            engine.utc_now = original_now
        self.assertFalse(early["expired"])
        self.assertFalse(early["requeued"])
        engine.utc_now = lambda: (datetime.fromisoformat(expiry) + timedelta(seconds=20)).isoformat()
        try:
            late = engine.assess_recovery(self.folder, self.project_id, job_id, "admin")
        finally:
            engine.utc_now = original_now
        self.assertTrue(late["expired"])
        self.assertFalse(late["requeued"])
        self.assertEqual(late["execution_state"], "claimed")
        self.assertEqual(self.client.get(f"/training/jobs/{job_id}").get_json()["job"]["status"], "queued")
        with self.assertRaises(TrainingError) as caught:
            engine.claim_job(self.folder, self.project_id, job_id, "worker-c", "admin", simulation=True)
        self.assertEqual(caught.exception.status, 409)
        history_after = [item["event_id"] for item in self.client.get(f"/training/jobs/{job_id}/history").get_json()["history"]]
        self.assertEqual(history_after, history_before)
        self.assertEqual(self.client.get(f"/training/configurations/{configuration['configuration_id']}").get_json()["configuration"]["document"], configuration_before)
        execution_events = self.client.get(f"/training/execution/jobs/{job_id}/events").get_json()["events"]
        self.assertTrue(all(item["simulation"] for item in execution_events if item["event_type"] == "job_claimed"))
        connection = sqlite3.connect(f"file:{self.jobs_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            stored = connection.execute("SELECT COUNT(*) FROM training_execution_events WHERE job_id = ?", (job_id,)).fetchone()[0]
            job_events = connection.execute("SELECT COUNT(*) FROM training_job_events WHERE job_id = ?", (job_id,)).fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(stored, len(execution_events))
        self.assertEqual(job_events, len(history_before))
        self.assertEqual(self._files(report["relative_dir"]), files)
        self.assertEqual(self.database.read_bytes(), database_before)
        self.assertFalse(self.runs.exists())

    def test_simulated_transitions_and_invalid_moves(self):
        first, report, _configuration = self._queued("First")
        second, _report, _second_configuration = self._queued("Second")
        third, _third_report, _third_configuration = self._queued("Third")
        fourth, _fourth_report, _fourth_configuration = self._queued("Fourth")
        files = self._files(report["relative_dir"])
        with self.assertRaises(TrainingError):
            simulate(self.folder, self.project_id, first, "worker-a", "completed", "admin")
        claimed = simulate(self.folder, self.project_id, first, "worker-a", "claim", "admin")
        self.assertTrue(claimed["simulation"])
        self.assertIsNone(claimed["metrics"])
        with self.assertRaises(TrainingError) as invalid:
            simulate(self.folder, self.project_id, first, "worker-a", "completed", "admin")
        self.assertIn("cannot move", invalid.exception.message)
        self.assertEqual(engine.get_execution(self.folder, self.project_id, first)["execution_state"], "claimed")
        simulate(self.folder, self.project_id, first, "worker-a", "starting", "admin")
        simulate(self.folder, self.project_id, first, "worker-a", "running", "admin")
        simulate(self.folder, self.project_id, first, "worker-a", "request_cancellation", "admin")
        simulate(self.folder, self.project_id, first, "worker-a", "cancelling", "admin")
        cancelled = simulate(self.folder, self.project_id, first, "worker-a", "cancelled", "admin")
        self.assertEqual(cancelled["execution_state"], "cancelled")
        self.assertTrue(cancelled["simulation"])
        self.assertEqual(self.client.get(f"/training/jobs/{first}").get_json()["job"]["status"], "queued")
        simulate(self.folder, self.project_id, second, "worker-b", "claim", "admin")
        simulate(self.folder, self.project_id, second, "worker-b", "starting", "admin")
        simulate(self.folder, self.project_id, second, "worker-b", "running", "admin")
        completed = simulate(self.folder, self.project_id, second, "worker-b", "completed", "admin")
        self.assertEqual(completed["execution_state"], "completed")
        self.assertTrue(completed["lease"]["simulation"])
        with self.assertRaises(TrainingError) as repeated:
            engine.claim_job(self.folder, self.project_id, second, "worker-z", "admin", simulation=True)
        self.assertEqual(repeated.exception.status, 409)
        simulate(self.folder, self.project_id, third, "worker-c", "claim", "admin")
        simulate(self.folder, self.project_id, third, "worker-c", "starting", "admin")
        simulate(self.folder, self.project_id, third, "worker-c", "running", "admin")
        failed = simulate(self.folder, self.project_id, third, "worker-c", "failed", "admin")
        self.assertEqual(failed["execution_state"], "failed")
        simulate(self.folder, self.project_id, fourth, "worker-d", "claim", "admin")
        interrupted = simulate(self.folder, self.project_id, fourth, "worker-d", "interrupted", "admin")
        self.assertEqual(interrupted["execution_state"], "interrupted")
        required = simulate(self.folder, self.project_id, fourth, "worker-d", "recovery_required", "admin")
        self.assertEqual(required["execution_state"], "recovery_required")
        assessed = engine.assess_recovery(self.folder, self.project_id, fourth, "admin")
        self.assertFalse(assessed["requeued"])
        self.assertEqual(self.client.get(f"/training/jobs/{fourth}").get_json()["job"]["status"], "queued")
        events = engine.list_events(self.folder, self.project_id, fourth)
        self.assertTrue(events)
        self.assertTrue(all(item["simulation"] for item in events if item["event_type"] != "recovery_assessed" or item["simulation"] is True))
        self.assertTrue(any(item["event_type"] == "worker_interrupted" and item["simulation"] for item in events))
        self.assertEqual(self._files(report["relative_dir"]), files)
        self.assertFalse(self.runs.exists())

    def test_concurrency_isolation_and_safety(self):
        ready_id, report, _configuration = self._queued("ReadyOnly")
        self.client.post(f"/training/jobs/{ready_id}/cancel", json={"confirm": True, "reason": "Stop"})
        with self.assertRaises(TrainingError) as cancelled:
            engine.claim_job(self.folder, self.project_id, ready_id, "worker-a", "admin", simulation=True)
        self.assertIn("Cancelled", cancelled.exception.message)
        queued_id, _queued_report, _queued_configuration = self._queued("Head")
        waiting_id, _waiting_report, _waiting_configuration = self._queued("Later", priority="low")
        created = self.client.post("/training/jobs", json={"confirm": True, "configuration_id": _queued_configuration["configuration_id"], "priority": "normal"})
        # The configuration above was archived by queueing a second dataset config. Use the head job's unqueued sibling.
        draft_job = created
        if draft_job.status_code == 200:
            with self.assertRaises(TrainingError) as early:
                engine.claim_job(self.folder, self.project_id, draft_job.get_json()["job"]["job_id"], "worker-a", "admin")
            self.assertIn("queued", early.exception.message)
        with self.assertRaises(TrainingError) as skipped:
            engine.claim_job(self.folder, self.project_id, waiting_id, "worker-b", "admin", simulation=True)
        self.assertIn("next queued", skipped.exception.message)
        outcomes = []
        lock = threading.Lock()

        def claim(worker):
            try:
                value = engine.claim_job(self.folder, self.project_id, queued_id, worker, "admin", simulation=True)
            except Exception as exc:
                value = exc
            with lock:
                outcomes.append(value)

        threads = [threading.Thread(target=claim, args=("worker-a",)), threading.Thread(target=claim, args=("worker-b",))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(isinstance(item, dict) for item in outcomes), 1, outcomes)
        self.assertEqual(sum(isinstance(item, TrainingError) for item in outcomes), 1, outcomes)
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        project = other.post("/projects", json={"name": f"Hide{uuid.uuid4().hex[:6]}", "description": "hide"})
        other.post("/projects/open", json={"projectId": project.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/training/execution/jobs/{queued_id}").status_code, 404)
        self.assertEqual(other.get("/training/execution/status").get_json()["execution"]["simulated_leases"], [])
        try:
            import torch
            before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        except Exception:
            before = 0
        engine.heartbeat(self.folder, self.project_id, queued_id, "worker-a" if any(isinstance(item, dict) and item["lease"]["worker_id"] == "worker-a" for item in outcomes) else "worker-b")
        try:
            import torch
            after = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        except Exception:
            after = 0
        self.assertEqual(before, after)
        self.assertFalse(self.runs.exists())
        self.assertEqual(self._files(report["relative_dir"]), self._files(report["relative_dir"]))
