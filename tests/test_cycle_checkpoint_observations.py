"""Checkpoint observations for R1 and R2. Filtering and fusion stay off."""

import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="obs-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="obs-sim-")

os.environ.setdefault("AIE_CAMERA_HUB_TOKEN", "obs-hub-token")

import app
from app_config import APP_ROOT, projects_root, upload_dir
from camera_simulator.checkpoint_store import list_checkpoint_observations
from camera_simulator.driver import write_demo_frame
from camera_simulator.store import load_cycle

RHS_IDS = list(range(20, 30))
INSPECTION_COLUMNS = {
    "inspection_id", "project_id", "project_name", "created", "image_name", "image_path",
    "camera_view", "model_name", "model_version", "model_ref", "checkpoint_ids",
    "detection_details", "confidence_scores", "present_count", "missing_count", "verdict",
    "processing_ms", "error", "client_request_id", "source",
}
STATION_COLUMNS = {
    "id", "image_name", "image_path", "detection_timestamp", "total_detections",
    "present_count", "missing_count", "image_resolution", "yolo_image_size",
    "confidence_scores", "detection_details", "created_at", "updated_at",
}
OBSERVATION_KEYS = {
    "cycle_id", "camera_id", "checkpoint_id", "checkpoint_name", "category",
    "current_status", "confidence", "bbox", "reason", "observed_at", "inspection_id",
}


def _fake_inspection(path):
    name = Path(path).name
    camera = "R1" if name.startswith("R1") else "R2"
    status = "Present" if camera == "R1" else "Missing"
    verdict = "OK" if camera == "R1" else "NG"
    results = []
    for checkpoint_id in RHS_IDS:
        part_na = checkpoint_id in (26, 27)
        results.append({
            "id": checkpoint_id,
            "name": f"checkpoint {checkpoint_id}",
            "status": "Part NA" if part_na else "Common",
            "current_status": "Part NA" if part_na else status,
            "confidence": 0.2,
            "bbox": [0.1, 0.2, 0.05, 0.05],
            "reason": "recorded from the RHS inspection",
        })
    return {
        "verdict": verdict,
        "checkpoint_ids": list(RHS_IDS),
        "checkpoint_results": results,
        "detections": [],
        "counts": {"Present": 1, "Missing": 0 if camera == "R1" else 1},
        "processing_ms": 1,
        "model": {"model_name": "rhs_best.pt", "model_ref": "ws/rhs_best.pt"},
    }


def _rows(database, cycle_id):
    return list_checkpoint_observations(database, cycle_id)


def _database_with_cycle(cycle_id):
    for database in Path(projects_root).rglob("results.db"):
        if load_cycle(database, cycle_id):
            return database
    return None


def _station_max():
    connection = app.get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results")
        return int(cursor.fetchone()[0])
    finally:
        app.return_db_connection(connection)


def _columns(database, table):
    connection = sqlite3.connect(database)
    try:
        rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    finally:
        connection.close()
    return {row[1] for row in rows}


class CheckpointObservationTests(unittest.TestCase):
    def setUp(self):
        Path(projects_root).mkdir(parents=True, exist_ok=True)
        self.sim = Path(tempfile.mkdtemp(prefix="obs-sim-"))
        self.prior_sim = os.environ.get("AIE_CAMERA_SIM_ROOT")
        os.environ["AIE_CAMERA_SIM_ROOT"] = str(self.sim)
        self.station_before = _station_max()
        self.station_columns = _columns(app.sqlite_db_path, "detection_results")
        self.client = app.app.test_client()
        login = self.client.post("/auth/login", json={"username": "admin", "password": "admin123"})
        self.assertTrue(login.get_json()["success"])
        created = self.client.post("/projects", json={
            "name": f"Obs{uuid.uuid4().hex[:8]}",
            "description": "observations",
        })
        body = created.get_json()
        self.assertTrue(body["success"], body)
        self.project_id = body["project"]["projectId"]
        opened = self.client.post("/projects/open", json={"projectId": self.project_id})
        self.assertTrue(opened.get_json()["success"])
        self.cycles = []

    def tearDown(self):
        self._cleanup_station()
        if self.prior_sim is None:
            os.environ.pop("AIE_CAMERA_SIM_ROOT", None)
        else:
            os.environ["AIE_CAMERA_SIM_ROOT"] = self.prior_sim
        shutil.rmtree(self.sim, ignore_errors=True)

    def _cleanup_station(self):
        connection = app.get_db_connection()
        try:
            cursor = connection.cursor()
            cursor.execute("DELETE FROM detection_results WHERE id > ?", (self.station_before,))
            cursor.execute("DELETE FROM station_request_ids WHERE record_id > ?", (self.station_before,))
            connection.commit()
        finally:
            app.return_db_connection(connection)
        station_db = Path(APP_ROOT) / "simulator_station.db"
        if station_db.is_file() and self.cycles:
            connection = sqlite3.connect(station_db)
            try:
                for cycle_id in self.cycles:
                    connection.execute("DELETE FROM simulator_cycles WHERE cycle_id = ?", (cycle_id,))
                    connection.execute("DELETE FROM simulator_observations WHERE cycle_id = ?", (cycle_id,))
                    exists = connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='cycle_checkpoint_observations'"
                    ).fetchone()
                    if exists:
                        connection.execute(
                            "DELETE FROM cycle_checkpoint_observations WHERE cycle_id = ?",
                            (cycle_id,),
                        )
                connection.commit()
            finally:
                connection.close()
        for cycle_id in self.cycles:
            for folder in Path(upload_dir).glob(f"simulator/*/{cycle_id}"):
                shutil.rmtree(folder, ignore_errors=True)

    def _trigger(self, request_id=None):
        with patch("camera_simulator.service.inspect_rhs", side_effect=_fake_inspection):
            response = self.client.post("/camera-simulator/trigger", json={
                "mode": "manual",
                "clientRequestId": request_id,
            })
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        self.cycles.append(body["cycle"]["cycle_id"])
        return body

    def test_cameras_store_the_same_checkpoint_independently(self):
        body = self._trigger("obs-independent")
        cycle = body["cycle"]
        self.assertNotIn("verdict", cycle)
        by_camera = {item["camera_id"]: item for item in cycle["observations"]}
        self.assertEqual(by_camera["R1"]["verdict"], "OK")
        self.assertEqual(by_camera["R2"]["verdict"], "NG")
        self.assertEqual(by_camera["R1"]["checkpoint_ids"], RHS_IDS)
        self.assertEqual(by_camera["R2"]["checkpoint_ids"], RHS_IDS)
        database = _database_with_cycle(cycle["cycle_id"])
        rows = _rows(database, cycle["cycle_id"])
        r1 = [row for row in rows if row["camera_id"] == "R1"]
        r2 = [row for row in rows if row["camera_id"] == "R2"]
        self.assertEqual([row["checkpoint_id"] for row in r1], RHS_IDS)
        self.assertEqual([row["checkpoint_id"] for row in r2], RHS_IDS)
        self.assertEqual({row["current_status"] for row in r1 if row["checkpoint_id"] == 20}, {"Present"})
        self.assertEqual({row["current_status"] for row in r2 if row["checkpoint_id"] == 20}, {"Missing"})
        self.assertTrue(all(row["category"] == "Part NA" for row in r1 if row["checkpoint_id"] in (26, 27)))
        self.assertEqual(set(rows[0]), OBSERVATION_KEYS)
        text = json.dumps(rows)
        self.assertNotIn(str(ROOT), text)
        self.assertNotIn(str(database), text)

    def test_duplicate_request_does_not_duplicate_rows(self):
        first = self._trigger("obs-duplicate")
        second = self._trigger("obs-duplicate")
        self.assertEqual(first["cycle"]["cycle_id"], second["cycle"]["cycle_id"])
        self.assertTrue(second["cycle"]["duplicate"])
        database = _database_with_cycle(first["cycle"]["cycle_id"])
        rows = _rows(database, first["cycle"]["cycle_id"])
        self.assertEqual(len(rows), 20)

    def test_failed_capture_creates_no_checkpoint_rows(self):
        (self.sim / "config.json").write_text(json.dumps({"seedDemo": False}), encoding="utf-8")
        write_demo_frame(self.sim / "R1" / "cycle_001" / "r1.jpg", "R1")
        response = self.client.post("/camera-simulator/trigger", json={"mode": "manual"})
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        cycle_id = body["cycle"]["cycle_id"]
        self.cycles.append(cycle_id)
        self.assertEqual(body["cycle"]["status"], "incomplete")
        self.assertEqual(_rows(_database_with_cycle(cycle_id), cycle_id), [])
        read = self.client.get(f"/inspection/cycles/{cycle_id}/observations")
        payload = read.get_json()
        self.assertIsNone(payload["verdict"])
        self.assertEqual(payload["cameras"]["R1"]["observations"], [])
        self.assertEqual(payload["cameras"]["R2"]["observations"], [])
        self.assertNotEqual(payload["cameras"]["R2"]["capture_status"], "captured")

    def test_invalid_image_creates_no_checkpoint_rows(self):
        (self.sim / "config.json").write_text(json.dumps({"seedDemo": False}), encoding="utf-8")
        invalid = self.sim / "R1" / "cycle_001" / "r1.jpg"
        invalid.parent.mkdir(parents=True, exist_ok=True)
        invalid.write_text("not an image", encoding="utf-8")
        write_demo_frame(self.sim / "R2" / "cycle_002" / "r2.jpg", "R2")
        write_demo_frame(self.sim / "R2" / "cycle_001" / "r2.jpg", "R2")
        response = self.client.post("/camera-simulator/trigger", json={"mode": "manual"})
        body = response.get_json()
        cycle_id = body["cycle"]["cycle_id"]
        self.cycles.append(cycle_id)
        self.assertEqual(_rows(_database_with_cycle(cycle_id), cycle_id), [])
        statuses = {item["camera_id"]: item["capture_status"] for item in body["cycle"]["observations"]}
        self.assertEqual(statuses["R1"], "invalid")

    def test_project_isolation_and_read_api(self):
        body = self._trigger("obs-project")
        cycle_id = body["cycle"]["cycle_id"]
        read = self.client.get(f"/inspection/cycles/{cycle_id}/observations")
        payload = read.get_json()
        self.assertEqual(read.status_code, 200, payload)
        self.assertIsNone(payload["verdict"])
        self.assertEqual(payload["cameras"]["R1"]["verdict"], "OK")
        self.assertEqual(payload["cameras"]["R2"]["verdict"], "NG")
        self.assertEqual(len(payload["cameras"]["R1"]["observations"]), 10)
        self.assertNotIn(str(ROOT), json.dumps(payload))
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Other{uuid.uuid4().hex[:6]}", "description": "other"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        hidden = other.get(f"/inspection/cycles/{cycle_id}/observations")
        self.assertEqual(hidden.status_code, 404)
        anonymous = app.app.test_client()
        self.assertEqual(anonymous.get(f"/inspection/cycles/{cycle_id}/observations").status_code, 401)

    def test_station_mode_stores_observations_without_schema_changes(self):
        station = app.app.test_client()
        station.post("/auth/login", json={"username": "admin", "password": "admin123"})
        with patch("camera_simulator.service.inspect_rhs", side_effect=_fake_inspection):
            response = station.post("/camera-simulator/trigger", json={"mode": "manual", "clientRequestId": "obs-station"})
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        cycle_id = body["cycle"]["cycle_id"]
        self.cycles.append(cycle_id)
        self.assertEqual(body["cycle"]["storage"], "station")
        self.assertEqual(body["cycle"]["observations"][0]["verdict"] in ("OK", "NG"), True)
        station_db = Path(APP_ROOT) / "simulator_station.db"
        rows = _rows(station_db, cycle_id)
        self.assertEqual(len(rows), 20)
        self.assertEqual({row["camera_id"] for row in rows}, {"R1", "R2"})
        read = station.get(f"/inspection/cycles/{cycle_id}/observations")
        self.assertEqual(read.status_code, 200)
        self.assertIsNone(read.get_json()["verdict"])
        hidden = self.client.get(f"/inspection/cycles/{cycle_id}/observations")
        self.assertEqual(hidden.status_code, 404)
        self.assertEqual(_columns(app.sqlite_db_path, "detection_results"), self.station_columns)
        self.assertEqual(self.station_columns, STATION_COLUMNS)

    def test_hub_upload_matches_simulator_observation_shape(self):
        simulated = self._trigger("obs-shape")
        database = _database_with_cycle(simulated["cycle"]["cycle_id"])
        simulator_rows = _rows(database, simulated["cycle"]["cycle_id"])
        self.client.post("/camera-hub/arm", json={})
        cycle_id = "cycle-hub-" + uuid.uuid4().hex[:8]
        self.cycles.append(cycle_id)
        with patch("camera_hub.routes.inspect_rhs", side_effect=_fake_inspection):
            uploaded = self.client.post(
                "/camera-hub/cycles",
                data={
                    "metadata": json.dumps({
                        "cycleId": cycle_id,
                        "clientRequestId": cycle_id,
                        "status": "complete",
                        "observations": [
                            {"cameraId": "R1", "cameraName": "CAM-03", "captureStatus": "captured", "frameCounter": 1},
                            {"cameraId": "R2", "cameraName": "CAM-04", "captureStatus": "captured", "frameCounter": 1},
                        ],
                    }),
                    "R1": (io.BytesIO(b"\x89PNG\r\n\x1a\nR1"), "R1.png"),
                    "R2": (io.BytesIO(b"\x89PNG\r\n\x1a\nR2"), "R2.png"),
                },
                headers={"X-Camera-Hub-Token": "obs-hub-token"},
            )
        uploaded_body = uploaded.get_json()
        self.assertEqual(uploaded.status_code, 200, uploaded_body)
        self.assertIsNone(uploaded_body["verdict"])
        self.assertEqual(uploaded_body["inspection"], "separate")
        hub_rows = _rows(database, cycle_id)
        self.assertEqual(set(hub_rows[0]), set(simulator_rows[0]))
        self.assertEqual(len(hub_rows), 20)
        self.assertEqual(
            [row["current_status"] for row in hub_rows if row["camera_id"] == "R1" and row["checkpoint_id"] == 20],
            ["Present"],
        )
        self.assertEqual(
            [row["current_status"] for row in hub_rows if row["camera_id"] == "R2" and row["checkpoint_id"] == 20],
            ["Missing"],
        )
        again = self.client.post(
            "/camera-hub/cycles",
            data={"metadata": json.dumps({"cycleId": "cycle-again", "clientRequestId": cycle_id, "status": "complete"})},
            headers={"X-Camera-Hub-Token": "obs-hub-token"},
        )
        self.assertTrue(again.get_json()["duplicate"])
        self.assertEqual(len(_rows(database, cycle_id)), 20)
        self.assertEqual(_columns(database, "inspection_results"), INSPECTION_COLUMNS)


if __name__ == "__main__":
    unittest.main()
