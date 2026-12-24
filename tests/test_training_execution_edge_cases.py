"""Requeue, recovery, and concurrency edge cases stay explicit and simulated."""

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
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")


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


class TrainingExecutionEdgeCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()
        cls.weights_before = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during edge-case tests")
        weights_after = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))
        if weights_after != cls.weights_before:
            raise AssertionError("model weights changed during edge-case tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Edge{uuid.uuid4().hex[:8]}", "description": "edge"})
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
        seed = sum(ord(character) for character in name) + len(name) * 17
        dataset = self.client.post("/annotation/datasets", json={"name": name, "view": "RHS"})
        dataset_id = dataset.get_json()["dataset"]["dataset_id"]
        train = self._image(dataset_id, f"{name}-train.jpg", "train", (seed % 200, 15, 25))
        valid = self._image(dataset_id, f"{name}-valid.jpg", "valid", (15, seed % 170, 45))
        test = self._image(dataset_id, f"{name}-test.jpg", "test", (25, 35, seed % 150))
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

    def _register(self):
        response = self.client.post("/training/execution/workers", json={"confirm": True})
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["worker"]["worker_id"]

    def _queue_count(self, job_id):
        connection = sqlite3.connect(self.jobs_db)
        try:
            return connection.execute(
                "SELECT COUNT(*), priority, job_created_at FROM training_job_queue WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        finally:
            connection.close()

    def _management_ids(self, job_id):
        history = self.client.get(f"/training/jobs/{job_id}/history").get_json()["history"]
        return [item["event_id"] for item in history]

    def test_requeue_claim_and_failed_recovery(self):
        job_id = self._queued("Cycle", priority="high")
        snapshot = json.dumps(self._job(job_id)["snapshot"])
        queue_before = self._queue_count(job_id)
        management_before = self._management_ids(job_id)
        job_count = len(self.client.get("/training/jobs").get_json()["jobs"])
        worker_a = self._register()
        leases_before = self.client.get("/training/execution/status").get_json()["execution"]["leases"]
        self.assertEqual(leases_before, [])
        claimed = engine.claim_job(self.folder, self.project_id, job_id, worker_a, "admin", simulation=True)
        self.assertEqual(claimed["lease"]["worker_id"], worker_a)
        self.assertEqual(claimed["execution_state"], "claimed")
        released = engine.release_job(self.folder, self.project_id, job_id, worker_a, "admin", "Worker stopped.")
        self.assertEqual(released["lease"]["lease_state"], "released")
        self.assertEqual(released["execution_state"], "interrupted")
        self.assertFalse(released["requeued"])
        with self.assertRaises(TrainingError):
            engine.release_job(self.folder, self.project_id, job_id, worker_a, "admin", "Again")
        with self.assertRaises(TrainingError):
            engine.heartbeat(self.folder, self.project_id, job_id, worker_a)
        assessed = engine.assess_recovery(self.folder, self.project_id, job_id, "admin")
        again = engine.assess_recovery(self.folder, self.project_id, job_id, "admin")
        self.assertFalse(assessed["applied"])
        self.assertFalse(again["applied"])
        self.assertEqual(again["execution_state"], "interrupted")
        self.assertIn("ownership_inactive", again["findings"])
        self.assertEqual(self._job(job_id)["status"], "queued")
        with self.assertRaises(TrainingError) as early:
            engine.requeue_execution(self.folder, self.project_id, job_id, "admin", "Too early")
        self.assertIn("recovery decision", early.exception.message)
        engine.decide_recovery(
            self.folder, self.project_id, job_id, "admin", "eligible_for_explicit_requeue", "Release was reviewed."
        )
        with self.assertRaises(TrainingError):
            engine.decide_recovery(
                self.folder, self.project_id, job_id, "admin", "eligible_for_explicit_requeue", "Repeat"
            )
        connection = sqlite3.connect(self.jobs_db)
        try:
            sample = connection.execute(
                "SELECT * FROM training_job_validations WHERE job_id = ? ORDER BY rowid DESC LIMIT 1",
                (job_id,),
            ).fetchone()
            columns = [item[1] for item in connection.execute("PRAGMA table_info(training_job_validations)")]
            copied = dict(zip(columns, sample))
            copied["validation_id"] = uuid.uuid4().hex
            copied["result"] = "blocked"
            connection.execute(
                f"INSERT INTO training_job_validations ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
                [copied[name] for name in columns],
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaises(TrainingError) as blocked:
            engine.requeue_execution(self.folder, self.project_id, job_id, "admin", "Validation must still pass.")
        self.assertIn("validation", blocked.exception.message)
        connection = sqlite3.connect(self.jobs_db)
        try:
            sample = connection.execute(
                "SELECT * FROM training_job_validations WHERE job_id = ? AND result = 'ready' ORDER BY rowid DESC LIMIT 1",
                (job_id,),
            ).fetchone()
            columns = [item[1] for item in connection.execute("PRAGMA table_info(training_job_validations)")]
            copied = dict(zip(columns, sample))
            copied["validation_id"] = uuid.uuid4().hex
            connection.execute(
                f"INSERT INTO training_job_validations ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
                [copied[name] for name in columns],
            )
            connection.commit()
        finally:
            connection.close()
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        denied = operator.post(
            f"/training/execution/jobs/{job_id}/requeue",
            json={"confirm": True, "reason": "Operator attempt"},
        )
        self.assertEqual(denied.status_code, 403)
        self.assertNotIn(platform.node() or "hostname", denied.get_json()["error"])
        unconfirmed = self.client.post(f"/training/execution/jobs/{job_id}/requeue", json={"reason": "Missing confirm"})
        self.assertEqual(unconfirmed.status_code, 400)
        missing_reason = self.client.post(f"/training/execution/jobs/{job_id}/requeue", json={"confirm": True, "reason": " "})
        self.assertEqual(missing_reason.status_code, 400)
        requeued = self.client.post(
            f"/training/execution/jobs/{job_id}/requeue",
            json={"confirm": True, "reason": "Return the released job for another claim."},
        )
        self.assertEqual(requeued.status_code, 200, requeued.get_json())
        with self.assertRaises(TrainingError) as repeated:
            engine.requeue_execution(self.folder, self.project_id, job_id, "admin", "Again")
        self.assertIn("already eligible", repeated.exception.message)
        self.assertEqual(self._queue_count(job_id), queue_before)
        self.assertEqual(json.dumps(self._job(job_id)["snapshot"]), snapshot)
        self.assertEqual(self._job(job_id)["status"], "queued")
        self.assertEqual(len(self.client.get("/training/jobs").get_json()["jobs"]), job_count)
        self.assertEqual(self._management_ids(job_id), management_before)
        worker_b = self._register()
        self.assertNotEqual(worker_a, worker_b)
        with self.assertRaises(TrainingError) as stale:
            engine.claim_job(self.folder, self.project_id, job_id, worker_a, "admin", simulation=True)
        self.assertIn("no longer claim", stale.exception.message)
        second = engine.claim_job(self.folder, self.project_id, job_id, worker_b, "admin", simulation=True)
        self.assertEqual(second["lease"]["worker_id"], worker_b)
        self.assertEqual(second["execution_state"], "claimed")
        self.assertTrue(second["lease"]["simulation"])
        self.assertIsNone(second.get("metrics"))
        with self.assertRaises(TrainingError):
            engine.heartbeat(self.folder, self.project_id, job_id, worker_a)
        started = simulate(self.folder, self.project_id, job_id, worker_b, "starting", "admin")
        running = simulate(self.folder, self.project_id, job_id, worker_b, "running", "admin")
        self.assertEqual(started["execution_state"], "starting")
        self.assertEqual(running["execution_state"], "running")
        self.assertTrue(running["simulation"])
        self.assertIsNone(running["metrics"])
        self.assertFalse(self.runs.exists())

    def test_mark_failed_closure_and_rollback(self):
        interrupted = self._queued("Interrupted")
        worker = self._register()
        engine.claim_job(self.folder, self.project_id, interrupted, worker, "admin", simulation=True)
        management_before = self._management_ids(interrupted)
        engine.release_job(self.folder, self.project_id, interrupted, worker, "admin", "Stop and fail.")
        failed = engine.decide_recovery(
            self.folder, self.project_id, interrupted, "admin", "mark_failed", "The interrupted lease will not resume."
        )
        self.assertEqual(failed["execution_state"], "failed")
        self.assertEqual(failed["lease"]["lease_state"], "closed")
        self.assertFalse(failed["lease"]["active"])
        self.assertFalse(failed["requeue_eligible"])
        self.assertEqual(self._job(interrupted)["status"], "queued")
        self.assertEqual(self._management_ids(interrupted), management_before)
        with self.assertRaises(TrainingError) as repeat_fail:
            engine.decide_recovery(self.folder, self.project_id, interrupted, "admin", "mark_failed", "Again")
        self.assertEqual(repeat_fail.exception.status, 409)
        with self.assertRaises(TrainingError) as reclaim:
            engine.claim_job(self.folder, self.project_id, interrupted, self._register(), "admin", simulation=True)
        self.assertEqual(reclaim.exception.status, 409)
        with self.assertRaises(TrainingError) as requeue_failed:
            engine.requeue_execution(self.folder, self.project_id, interrupted, "admin", "Should stay failed")
        self.assertIn("cannot be requeued", requeue_failed.exception.message)
        with self.assertRaises(TrainingError):
            simulate(self.folder, self.project_id, interrupted, worker, "running", "admin")

        stale = self._queued("StaleFail")
        stale_worker = self._register()
        claimed = engine.claim_job(self.folder, self.project_id, stale, stale_worker, "admin", simulation=True)
        expiry = claimed["lease"]["lease_expires_at"]
        original = engine.utc_now
        engine.utc_now = lambda: (datetime.fromisoformat(expiry) + timedelta(seconds=20)).isoformat()
        try:
            marked = engine.decide_recovery(
                self.folder, self.project_id, stale, "admin", "mark_failed", "Grace elapsed and the worker did not return."
            )
        finally:
            engine.utc_now = original
        self.assertEqual(marked["execution_state"], "failed")
        self.assertEqual(marked["lease"]["lease_state"], "closed")
        with self.assertRaises(TrainingError):
            engine.heartbeat(self.folder, self.project_id, stale, stale_worker)
        with self.assertRaises(TrainingError):
            engine.requeue_execution(self.folder, self.project_id, stale, "admin", "No")

        closed = self._queued("Closed")
        closed_worker = self._register()
        engine.claim_job(self.folder, self.project_id, closed, closed_worker, "admin", simulation=True)
        engine.release_job(self.folder, self.project_id, closed, closed_worker, "admin", "Close it.")
        engine.decide_recovery(self.folder, self.project_id, closed, "admin", "close_stale_lease", "Close without requeue.")
        with self.assertRaises(TrainingError) as still_closed:
            engine.claim_job(self.folder, self.project_id, closed, self._register(), "admin", simulation=True)
        self.assertIn("ownership", still_closed.exception.message)

        cancelling = self._queued("CancelPath")
        cancel_worker = self._register()
        simulate(self.folder, self.project_id, cancelling, cancel_worker, "claim", "admin")
        simulate(self.folder, self.project_id, cancelling, cancel_worker, "starting", "admin")
        simulate(self.folder, self.project_id, cancelling, cancel_worker, "running", "admin")
        simulate(self.folder, self.project_id, cancelling, cancel_worker, "request_cancellation", "admin")
        with self.assertRaises(TrainingError) as during_cancel:
            engine.decide_recovery(self.folder, self.project_id, cancelling, "admin", "mark_failed", "Not during cancellation")
        self.assertIn("Cancellation is in progress", during_cancel.exception.message)
        self.assertEqual(engine.get_execution(self.folder, self.project_id, cancelling)["execution_state"], "cancellation_requested")

        completed = self._queued("Complete")
        complete_worker = self._register()
        simulate(self.folder, self.project_id, completed, complete_worker, "claim", "admin")
        simulate(self.folder, self.project_id, completed, complete_worker, "starting", "admin")
        simulate(self.folder, self.project_id, completed, complete_worker, "running", "admin")
        simulate(self.folder, self.project_id, completed, complete_worker, "completed", "admin")
        with self.assertRaises(TrainingError) as done:
            engine.requeue_execution(self.folder, self.project_id, completed, "admin", "Completed work")
        self.assertIn("cannot be requeued", done.exception.message)

        rollback = self._queued("Rollback")
        rollback_worker = self._register()
        engine.claim_job(self.folder, self.project_id, rollback, rollback_worker, "admin", simulation=True)
        before_events = len(engine.list_events(self.folder, self.project_id, rollback))
        original_event = engine._event

        def explode(*_args, **_kwargs):
            raise RuntimeError("injected write failure")

        engine._event = explode
        try:
            with self.assertRaises(RuntimeError):
                engine.release_job(self.folder, self.project_id, rollback, rollback_worker, "admin", "This must roll back.")
        finally:
            engine._event = original_event
        restored = engine.get_execution(self.folder, self.project_id, rollback)
        self.assertEqual(restored["execution_state"], "claimed")
        self.assertEqual(restored["lease"]["lease_state"], "active")
        self.assertTrue(restored["lease"]["active"])
        self.assertEqual(len(engine.list_events(self.folder, self.project_id, rollback)), before_events)
        self.assertFalse(self.runs.exists())

    def test_concurrency_restart_and_read_only_routes(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        self.assertNotIn("executionShow", screen)
        self.assertIn("lease_state", PAGE)
        self.assertIn("recovery_decision", PAGE)
        self.assertIn("requeue_eligible", PAGE)
        self.assertIn("WERKZEUG_RUN_MAIN", APP_SOURCE)
        execution_source = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "training" / "execution").glob("*.py"))
        self.assertNotIn("Thread(", execution_source)
        self.assertNotIn("import subprocess", execution_source)
        self.assertIn("BEGIN IMMEDIATE", execution_source)

        job_id = self._queued("Race")
        worker = self._register()
        claimed = engine.claim_job(self.folder, self.project_id, job_id, worker, "admin", simulation=True)
        expiry = claimed["lease"]["lease_expires_at"]
        notes = []

        def beat():
            try:
                notes.append(("beat", engine.heartbeat(self.folder, self.project_id, job_id, worker)))
            except Exception as exc:
                notes.append(("beat", exc))

        def assess():
            try:
                notes.append(("assess", engine.assess_recovery(self.folder, self.project_id, job_id, "admin")))
            except Exception as exc:
                notes.append(("assess", exc))

        pair = [threading.Thread(target=beat), threading.Thread(target=assess)]
        for thread in pair:
            thread.start()
        for thread in pair:
            thread.join()
        self.assertTrue(all(isinstance(item[1], dict) for item in notes), notes)
        self.assertEqual(engine.get_execution(self.folder, self.project_id, job_id)["lease"]["lease_state"], "active")

        original = engine.utc_now
        engine.utc_now = lambda: (datetime.fromisoformat(expiry) + timedelta(seconds=5)).isoformat()
        decision_race = []
        try:
            def beat_inside_grace():
                try:
                    decision_race.append(("beat", engine.heartbeat(self.folder, self.project_id, job_id, worker)))
                except Exception as exc:
                    decision_race.append(("beat", exc))

            def premature():
                try:
                    decision_race.append(("decide", engine.decide_recovery(
                        self.folder, self.project_id, job_id, "admin", "mark_recovery_pending", "Too soon"
                    )))
                except Exception as exc:
                    decision_race.append(("decide", exc))

            racers = [threading.Thread(target=beat_inside_grace), threading.Thread(target=premature)]
            for thread in racers:
                thread.start()
            for thread in racers:
                thread.join()
        finally:
            engine.utc_now = original
        self.assertTrue(any(kind == "beat" and isinstance(value, dict) for kind, value in decision_race), decision_race)
        self.assertTrue(any(kind == "decide" and isinstance(value, TrainingError) for kind, value in decision_race), decision_race)
        self.assertEqual(engine.get_execution(self.folder, self.project_id, job_id)["lease"]["lease_state"], "active")

        release_results = []

        def do_release():
            try:
                release_results.append(engine.release_job(self.folder, self.project_id, job_id, worker, "admin", "Concurrent release"))
            except Exception as exc:
                release_results.append(exc)

        def do_beat():
            try:
                release_results.append(engine.heartbeat(self.folder, self.project_id, job_id, worker))
            except Exception as exc:
                release_results.append(exc)

        mixed = [threading.Thread(target=do_release), threading.Thread(target=do_beat)]
        for thread in mixed:
            thread.start()
        for thread in mixed:
            thread.join()
        final = engine.get_execution(self.folder, self.project_id, job_id)
        self.assertEqual(final["lease"]["lease_state"], "released")
        with self.assertRaises(TrainingError):
            engine.heartbeat(self.folder, self.project_id, job_id, worker)

        other = self._queued("OtherClaim", priority="low")
        outcomes = []
        lock = threading.Lock()

        def claim(worker_id):
            try:
                value = engine.claim_job(self.folder, self.project_id, other, worker_id, "admin", simulation=True)
            except Exception as exc:
                value = exc
            with lock:
                outcomes.append(value)

        claims = [threading.Thread(target=claim, args=(self._register(),)), threading.Thread(target=claim, args=(self._register(),))]
        for thread in claims:
            thread.start()
        for thread in claims:
            thread.join()
        self.assertEqual(sum(isinstance(item, dict) for item in outcomes), 1, outcomes)
        self.assertEqual(sum(isinstance(item, TrainingError) for item in outcomes), 1, outcomes)

        pending = self._queued("Pending")
        pending_worker = self._register()
        pending_claim = engine.claim_job(self.folder, self.project_id, pending, pending_worker, "admin", simulation=True)
        pending_expiry = pending_claim["lease"]["lease_expires_at"]
        engine.utc_now = lambda: (datetime.fromisoformat(pending_expiry) + timedelta(seconds=20)).isoformat()
        decisions = []
        try:
            def decide_once():
                try:
                    decisions.append(engine.decide_recovery(
                        self.folder, self.project_id, pending, "admin", "mark_recovery_pending", "Grace elapsed."
                    ))
                except Exception as exc:
                    decisions.append(exc)

            both = [threading.Thread(target=decide_once), threading.Thread(target=decide_once)]
            for thread in both:
                thread.start()
            for thread in both:
                thread.join()
        finally:
            engine.utc_now = original
        self.assertEqual(sum(isinstance(item, dict) for item in decisions), 1, decisions)
        self.assertEqual(engine.get_execution(self.folder, self.project_id, pending)["lease"]["lease_state"], "recovery_pending")

        alive = self._queued("Alive")
        alive_worker = self._register()
        alive_claim = engine.claim_job(self.folder, self.project_id, alive, alive_worker, "admin", simulation=True)
        alive_expiry = alive_claim["lease"]["lease_expires_at"]
        holder = sqlite3.connect(self.jobs_db, timeout=1, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        blocked = []

        def blocked_beat():
            try:
                blocked.append(engine.heartbeat(self.folder, self.project_id, alive, alive_worker))
            except Exception as exc:
                blocked.append(exc)

        waiter = threading.Thread(target=blocked_beat)
        waiter.start()
        time.sleep(0.3)
        self.assertTrue(waiter.is_alive())
        holder.execute(
            "UPDATE training_execution_leases SET active = 0, lease_state = 'revoked' WHERE job_id = ?",
            (alive,),
        )
        holder.execute("COMMIT")
        holder.close()
        waiter.join(3)
        self.assertFalse(waiter.is_alive())
        self.assertTrue(isinstance(blocked[0], TrainingError))
        self.assertEqual(engine.get_execution(self.folder, self.project_id, alive)["lease"]["lease_expires_at"], alive_expiry)

        active_view = engine.get_execution(self.folder, self.project_id, other)
        released_view = engine.get_execution(self.folder, self.project_id, job_id)
        pending_view = engine.get_execution(self.folder, self.project_id, pending)
        connection = sqlite3.connect(f"file:{self.jobs_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            rows = {
                row[0]: (row[1], row[2])
                for row in connection.execute("SELECT job_id, lease_state, active FROM training_execution_leases")
            }
        finally:
            connection.close()
        self.assertEqual(rows[other][0], active_view["lease"]["lease_state"])
        self.assertEqual(rows[job_id], ("released", 0))
        self.assertEqual(rows[pending], ("recovery_pending", 0))
        self.assertEqual(released_view["lease"]["lease_state"], "released")
        self.assertEqual(pending_view["lease"]["lease_state"], "recovery_pending")
        before = self.jobs_db.read_bytes()
        self.assertEqual(self.client.get("/training/execution/status").status_code, 200)
        self.assertEqual(self.client.get(f"/training/execution/jobs/{job_id}").status_code, 200)
        self.assertEqual(self.jobs_db.read_bytes(), before)
        self.assertFalse(self.runs.exists())
