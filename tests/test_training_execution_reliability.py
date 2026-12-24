"""Lease release, recovery, and requeue stay explicit and simulated."""

import io
import json
import os
import platform
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import uuid
from datetime import datetime, timedelta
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
from training.execution.simulator import simulate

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


class TrainingExecutionReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()
        cls.weights_before = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))
        cls.threads_before = threading.active_count()

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during reliability tests")
        weights_after = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))
        if weights_after != cls.weights_before:
            raise AssertionError("model weights changed during reliability tests")
        if threading.active_count() > cls.threads_before:
            raise AssertionError("reliability tests left a background thread running")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Rel{uuid.uuid4().hex[:8]}", "description": "reliability"})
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
        seed = sum(ord(character) for character in name)
        dataset = self.client.post("/annotation/datasets", json={"name": name, "view": "RHS"})
        dataset_id = dataset.get_json()["dataset"]["dataset_id"]
        train = self._image(dataset_id, f"{name}-train.jpg", "train", (seed % 200, 20, 30))
        valid = self._image(dataset_id, f"{name}-valid.jpg", "valid", (20, seed % 180, 50))
        test = self._image(dataset_id, f"{name}-test.jpg", "test", (30, 40, seed % 160))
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
            "confirm": True, "name": name, "trainer_id": "dfine", "architecture": "dfine_s",
            "dataset_version_id": report["version_id"], "class_mapping": classes,
            "image_width": 640, "image_height": 640, "batch_size": 4, "epochs": 20,
            "learning_rate": 0.001, "optimizer": "adamw", "weight_decay": 0.0005,
            "scheduler": "cosine", "warmup_epochs": 1, "seed": 7, "mixed_precision": "off",
            "device": "cpu", "workers": 2, "checkpoint_interval": 5, "validation_interval": 1,
            "early_stopping": {"enabled": False, "patience": 5}, "priority": priority,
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
        return job_id

    def _job(self, job_id):
        return self.client.get(f"/training/jobs/{job_id}").get_json()["job"]

    def _queue_row(self, job_id):
        connection = sqlite3.connect(self.jobs_db)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute(
                "SELECT priority, job_created_at, active FROM training_job_queue WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        finally:
            connection.close()

    def _history_ids(self, job_id):
        connection = sqlite3.connect(self.jobs_db)
        try:
            rows = connection.execute(
                "SELECT history_id FROM training_execution_lease_history WHERE job_id = ? ORDER BY rowid",
                (job_id,),
            ).fetchall()
        finally:
            connection.close()
        return [row[0] for row in rows]

    def test_worker_identity_release_and_requeue(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        self.assertNotIn("executionShow", screen)
        job_id = self._queued("Release")
        before_jobs = self.client.get("/training/jobs").get_json()["jobs"]
        snapshot = self._job(job_id)["snapshot"]
        queue_before = tuple(self._queue_row(job_id))
        threads = threading.active_count()
        registered = self.client.post("/training/execution/workers", json={"confirm": True, "metadata": {"slot": "a"}})
        self.assertEqual(registered.status_code, 200, registered.get_json())
        worker = registered.get_json()["worker"]
        self.assertNotEqual(worker["host_label"], "worker")
        if platform.node():
            self.assertNotEqual(worker["host_label"], platform.node())
        self.assertEqual(worker["process_id"], os.getpid())
        self.assertEqual(worker["state"], "registered")
        self.assertEqual(threading.active_count(), threads)
        again = self.client.post("/training/execution/workers", json={"confirm": True})
        self.assertNotEqual(again.get_json()["worker"]["worker_id"], worker["worker_id"])
        claimed = engine.claim_job(self.folder, self.project_id, job_id, "worker-a", "admin", simulation=True)
        self.assertEqual(claimed["lease"]["lease_state"], "active")
        self.assertNotEqual(claimed["lease"]["worker_id"], worker["worker_id"])
        status = self.client.get("/training/execution/status").get_json()["execution"]
        self.assertNotIn("process_id", json.dumps(status["workers"]))
        if platform.node():
            self.assertNotIn(platform.node(), json.dumps(status))
        self.assertTrue(status["leases"])
        missing = self.client.post(f"/training/execution/jobs/{job_id}/release", json={"confirm": True, "worker_id": "worker-a"})
        self.assertEqual(missing.status_code, 400)
        with self.assertRaises(TrainingError) as wrong:
            engine.release_job(self.folder, self.project_id, job_id, "worker-b", "admin", "Other worker")
        self.assertIn("does not own", wrong.exception.message)

    def test_release_requeue_and_blocked_paths(self):
        job_id = self._queued("Requeue")
        snapshot = json.dumps(self._job(job_id)["snapshot"])
        queue_before = tuple(self._queue_row(job_id))
        job_count = len(self.client.get("/training/jobs").get_json()["jobs"])
        engine.claim_job(self.folder, self.project_id, job_id, "worker-a", "admin", simulation=True)
        with self.assertRaises(TrainingError):
            engine.release_job(self.folder, self.project_id, job_id, "worker-b", "admin", "Wrong owner")
        released = simulate(self.folder, self.project_id, job_id, "worker-a", "release", "admin")
        self.assertTrue(released["simulation"])
        self.assertIsNone(released["metrics"])
        self.assertFalse(released["requeued"])
        self.assertEqual(released["execution_state"], "interrupted")
        self.assertEqual(released["lease"]["lease_state"], "released")
        self.assertFalse(released["lease"]["active"])
        self.assertEqual(self._job(job_id)["status"], "queued")
        with self.assertRaises(TrainingError):
            engine.heartbeat(self.folder, self.project_id, job_id, "worker-a")
        with self.assertRaises(TrainingError) as second_release:
            engine.release_job(self.folder, self.project_id, job_id, "worker-a", "admin", "Again")
        self.assertEqual(second_release.exception.status, 409)
        with self.assertRaises(TrainingError) as early_claim:
            engine.claim_job(self.folder, self.project_id, job_id, "worker-b", "admin", simulation=True)
        self.assertIn("ownership", early_claim.exception.message)
        assessed = engine.assess_recovery(self.folder, self.project_id, job_id, "admin")
        self.assertFalse(assessed["applied"])
        self.assertFalse(assessed["requeued"])
        self.assertEqual(assessed["execution_state"], "interrupted")
        self.assertEqual(assessed["decision"], "eligible_for_explicit_requeue")
        with self.assertRaises(TrainingError) as early_requeue:
            engine.requeue_execution(self.folder, self.project_id, job_id, "admin", "Too soon")
        self.assertIn("recovery decision", early_requeue.exception.message)
        decided = engine.decide_recovery(
            self.folder, self.project_id, job_id, "admin", "eligible_for_explicit_requeue", "Owner released the lease."
        )
        self.assertTrue(decided["applied"])
        self.assertFalse(decided["requeued"])
        self.assertFalse(decided["requeue_eligible"])
        with self.assertRaises(TrainingError):
            engine.decide_recovery(
                self.folder, self.project_id, job_id, "admin", "eligible_for_explicit_requeue", "Repeat"
            )
        unconfirmed = self.client.post(
            f"/training/execution/jobs/{job_id}/requeue",
            json={"reason": "Return it to the queue."},
        )
        self.assertEqual(unconfirmed.status_code, 400)
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        denied = operator.post(
            f"/training/execution/jobs/{job_id}/requeue",
            json={"confirm": True, "reason": "Operator attempt"},
        )
        self.assertEqual(denied.status_code, 403)
        requeued = self.client.post(
            f"/training/execution/jobs/{job_id}/requeue",
            json={"confirm": True, "reason": "Return the released job to claim eligibility."},
        )
        self.assertEqual(requeued.status_code, 200, requeued.get_json())
        self.assertTrue(requeued.get_json()["execution"]["requeue_eligible"])
        self.assertFalse(requeued.get_json()["execution"]["execution_available"])
        with self.assertRaises(TrainingError) as repeated:
            engine.requeue_execution(self.folder, self.project_id, job_id, "admin", "Again")
        self.assertIn("already eligible", repeated.exception.message)
        self.assertEqual(tuple(self._queue_row(job_id)), queue_before)
        self.assertEqual(json.dumps(self._job(job_id)["snapshot"]), snapshot)
        self.assertEqual(self._job(job_id)["status"], "queued")
        self.assertEqual(len(self.client.get("/training/jobs").get_json()["jobs"]), job_count)
        with self.assertRaises(TrainingError) as stale:
            engine.claim_job(self.folder, self.project_id, job_id, "worker-a", "admin", simulation=True)
        self.assertIn("no longer claim", stale.exception.message)
        replacement = engine.claim_job(self.folder, self.project_id, job_id, "worker-b", "admin", simulation=True)
        self.assertEqual(replacement["lease"]["worker_id"], "worker-b")
        self.assertEqual(replacement["lease"]["lease_state"], "active")
        self.assertTrue(replacement["lease"]["simulation"])
        with self.assertRaises(TrainingError):
            engine.heartbeat(self.folder, self.project_id, job_id, "worker-a")
        history = self._history_ids(job_id)
        self.assertGreaterEqual(len(history), 2)
        self.assertEqual(self._history_ids(job_id)[0], history[0])
        self.assertFalse(self.runs.exists())

    def test_expiry_recovery_cancellation_and_concurrency(self):
        job_id = self._queued("Expire")
        other_id = self._queued("Later", priority="low")
        claimed = engine.claim_job(self.folder, self.project_id, job_id, "worker-a", "admin", simulation=True)
        expiry = claimed["lease"]["lease_expires_at"]
        original = engine.utc_now
        engine.utc_now = lambda: (datetime.fromisoformat(expiry) + timedelta(seconds=5)).isoformat()
        try:
            extended = engine.heartbeat(self.folder, self.project_id, job_id, "worker-a")
        finally:
            engine.utc_now = original
        self.assertGreater(extended["lease"]["lease_expires_at"], expiry)
        held = extended["lease"]["lease_expires_at"]
        engine.utc_now = lambda: (datetime.fromisoformat(held) + timedelta(seconds=20)).isoformat()
        try:
            assessed = engine.assess_recovery(self.folder, self.project_id, job_id, "admin")
            self.assertTrue(assessed["expired"])
            self.assertFalse(assessed["applied"])
            self.assertEqual(assessed["decision"], "mark_recovery_pending")
            self.assertEqual(assessed["lease"]["lease_state"], "active")
            self.assertEqual(self._job(job_id)["status"], "queued")
            with self.assertRaises(TrainingError):
                engine.heartbeat(self.folder, self.project_id, job_id, "worker-a")
            self.assertEqual(engine.get_execution(self.folder, self.project_id, job_id)["lease"]["lease_expires_at"], held)
            with self.assertRaises(TrainingError):
                engine.claim_job(self.folder, self.project_id, job_id, "worker-c", "admin", simulation=True)
            pending = engine.decide_recovery(
                self.folder, self.project_id, job_id, "admin", "mark_recovery_pending", "Grace elapsed."
            )
            self.assertEqual(pending["lease"]["lease_state"], "recovery_pending")
            self.assertFalse(pending["lease"]["active"])
            self.assertEqual(pending["execution_state"], "claimed")
            with self.assertRaises(TrainingError):
                engine.heartbeat(self.folder, self.project_id, job_id, "worker-a")
            interrupted = engine.decide_recovery(
                self.folder, self.project_id, job_id, "admin", "mark_worker_interrupted", "Worker did not return."
            )
            self.assertEqual(interrupted["execution_state"], "interrupted")
            self.assertEqual(interrupted["lease"]["lease_state"], "revoked")
            event = engine.list_events(self.folder, self.project_id, job_id)[-1]
            self.assertEqual(event["metadata"]["previous_worker"], "worker-a")
            self.assertEqual(event["metadata"]["recovery_decision"], "mark_worker_interrupted")
            self.assertFalse(event["metadata"]["requeued"])
            self.assertTrue(event["simulation"])
        finally:
            engine.utc_now = original
        self.client.post(f"/training/jobs/{job_id}/cancel", json={"confirm": True, "reason": "Stop during recovery"})
        with self.assertRaises(TrainingError) as cancelled:
            engine.requeue_execution(self.folder, self.project_id, job_id, "admin", "Try after cancel")
        self.assertIn("Cancelled", cancelled.exception.message)
        self.assertEqual(self._job(job_id)["status"], "cancelled")

        done = self._queued("Done")
        simulate(self.folder, self.project_id, done, "worker-d", "claim", "admin")
        simulate(self.folder, self.project_id, done, "worker-d", "starting", "admin")
        simulate(self.folder, self.project_id, done, "worker-d", "running", "admin")
        simulate(self.folder, self.project_id, done, "worker-d", "completed", "admin")
        with self.assertRaises(TrainingError) as finished:
            engine.decide_recovery(self.folder, self.project_id, done, "admin", "eligible_for_explicit_requeue", "No")
        self.assertIn("cannot be requeued", finished.exception.message)

        outcomes = []
        lock = threading.Lock()

        def claim(worker):
            try:
                value = engine.claim_job(self.folder, self.project_id, other_id, worker, "admin", simulation=True)
            except Exception as exc:
                value = exc
            with lock:
                outcomes.append(value)

        threads = [threading.Thread(target=claim, args=("worker-e",)), threading.Thread(target=claim, args=("worker-f",))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(isinstance(item, dict) for item in outcomes), 1)
        self.assertEqual(sum(isinstance(item, TrainingError) for item in outcomes), 1)
        owner = next(item["lease"]["worker_id"] for item in outcomes if isinstance(item, dict))
        beats = []

        def beat():
            try:
                beats.append(engine.heartbeat(self.folder, self.project_id, other_id, owner))
            except Exception as exc:
                beats.append(exc)

        pair = [threading.Thread(target=beat), threading.Thread(target=beat)]
        for thread in pair:
            thread.start()
        for thread in pair:
            thread.join()
        self.assertTrue(all(isinstance(item, dict) for item in beats), beats)

        released = []
        claimed_during = []

        def do_release():
            try:
                released.append(engine.release_job(self.folder, self.project_id, other_id, owner, "admin", "Leave"))
            except Exception as exc:
                released.append(exc)

        def do_claim():
            try:
                claimed_during.append(engine.claim_job(self.folder, self.project_id, other_id, "worker-g", "admin", simulation=True))
            except Exception as exc:
                claimed_during.append(exc)

        racers = [threading.Thread(target=do_release), threading.Thread(target=do_claim)]
        for thread in racers:
            thread.start()
        for thread in racers:
            thread.join()
        self.assertTrue(any(isinstance(item, dict) and item["lease"]["lease_state"] == "released" for item in released))
        self.assertTrue(all(isinstance(item, TrainingError) for item in claimed_during))
        self.assertNotEqual(engine.get_execution(self.folder, self.project_id, other_id)["lease"]["worker_id"], "worker-g")

        live = self._queued("Live")
        engine.claim_job(self.folder, self.project_id, live, "worker-h", "admin", simulation=True)
        notes = []

        def beat_live():
            try:
                notes.append(engine.heartbeat(self.folder, self.project_id, live, "worker-h"))
            except Exception as exc:
                notes.append(exc)

        def assess_live():
            try:
                notes.append(engine.assess_recovery(self.folder, self.project_id, live, "admin"))
            except Exception as exc:
                notes.append(exc)

        mixed = [threading.Thread(target=beat_live), threading.Thread(target=assess_live)]
        for thread in mixed:
            thread.start()
        for thread in mixed:
            thread.join()
        self.assertTrue(all(isinstance(item, dict) for item in notes), notes)
        self.assertEqual(engine.get_execution(self.folder, self.project_id, live)["execution_state"], "claimed")
        self.assertFalse(any(item.get("requeued") for item in notes if isinstance(item, dict)))

        stale = self._queued("Stale")
        stale_claim = engine.claim_job(self.folder, self.project_id, stale, "worker-i", "admin", simulation=True)
        stale_expiry = stale_claim["lease"]["lease_expires_at"]
        engine.utc_now = lambda: (datetime.fromisoformat(stale_expiry) + timedelta(seconds=20)).isoformat()
        raced = []
        try:
            def decide_stale():
                try:
                    raced.append(engine.decide_recovery(
                        self.folder, self.project_id, stale, "admin", "mark_recovery_pending", "Grace elapsed."
                    ))
                except Exception as exc:
                    raced.append(exc)

            def claim_stale():
                try:
                    raced.append(engine.claim_job(self.folder, self.project_id, stale, "worker-j", "admin", simulation=True))
                except Exception as exc:
                    raced.append(exc)

            actors = [threading.Thread(target=decide_stale), threading.Thread(target=claim_stale)]
            for thread in actors:
                thread.start()
            for thread in actors:
                thread.join()
        finally:
            engine.utc_now = original
        final = engine.get_execution(self.folder, self.project_id, stale)
        self.assertNotEqual(final["lease"]["worker_id"], "worker-j")
        self.assertFalse(final["requeue_eligible"])
        self.assertTrue(any(isinstance(item, TrainingError) for item in raced))

        holder = sqlite3.connect(self.jobs_db, timeout=1, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        blocked = []

        def blocked_claim():
            try:
                blocked.append(engine.heartbeat(self.folder, self.project_id, other_id, owner))
            except Exception as exc:
                blocked.append(exc)

        waiter = threading.Thread(target=blocked_claim)
        waiter.start()
        time.sleep(0.3)
        self.assertTrue(waiter.is_alive())
        holder.execute("ROLLBACK")
        holder.close()
        waiter.join(3)
        self.assertFalse(waiter.is_alive())
        self.assertTrue(blocked)
        self.assertFalse(self.runs.exists())
        self.assertEqual(self.database.read_bytes(), self.database.read_bytes())

    def test_restart_permissions_and_audit(self):
        job_id = self._queued("Restart")
        files = self.database.read_bytes()
        claimed = engine.claim_job(self.folder, self.project_id, job_id, "worker-a", "admin", simulation=True)
        before = self.jobs_db.read_bytes()
        listed = self.client.get("/training/execution/status")
        viewed = self.client.get(f"/training/execution/jobs/{job_id}")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(viewed.status_code, 200)
        self.assertEqual(self.jobs_db.read_bytes(), before)
        connection = sqlite3.connect(f"file:{self.jobs_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            row = connection.execute(
                "SELECT worker_id, active, lease_state FROM training_execution_leases WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row[0], "worker-a")
        self.assertEqual(row[1], 1)
        self.assertEqual(row[2], "active")
        self.assertEqual(engine.execution_status(self.folder, self.project_id)["simulated_leases"][0]["worker_id"], "worker-a")
        source = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "training" / "execution").glob("*.py"))
        self.assertIn("BEGIN IMMEDIATE", source)
        self.assertNotIn("import subprocess", source)
        self.assertNotIn("Popen", source)
        self.assertNotIn("os.system", source)
        self.assertNotIn("Timer(", source)
        self.assertNotIn("Thread(", source)
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        project = other.post("/projects", json={"name": f"Sep{uuid.uuid4().hex[:6]}", "description": "sep"})
        other.post("/projects/open", json={"projectId": project.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/training/execution/jobs/{job_id}").status_code, 404)
        hidden = other.post(
            f"/training/execution/jobs/{job_id}/requeue",
            json={"confirm": True, "reason": "Wrong project"},
        )
        self.assertEqual(hidden.status_code, 404)
        self.assertEqual(self.database.read_bytes(), files)
        self.assertEqual(claimed["lease"]["simulation"], True)
        self.assertFalse(self.runs.exists())
