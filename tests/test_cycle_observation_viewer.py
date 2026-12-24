"""Operator viewer uses the read-only cycle observation API."""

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
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="view-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="view-sim-")

import app
from app_config import APP_ROOT, projects_root, upload_dir
from camera_simulator.driver import write_demo_frame

PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")
RHS_IDS = list(range(20, 30))


def _fake_inspection(path):
    camera = "R2" if "R2" in Path(path).name.upper() else "R1"
    results = []
    for checkpoint_id in RHS_IDS:
        if camera == "R2" and checkpoint_id == 21:
            continue
        status = "Missing" if camera == "R2" and checkpoint_id == 20 else "Present"
        if checkpoint_id in (26, 27):
            status = "Part NA"
        results.append({
            "id": checkpoint_id,
            "name": f"checkpoint {checkpoint_id}",
            "status": "Part NA" if checkpoint_id in (26, 27) else "Common",
            "current_status": status,
            "confidence": 0.25 if camera == "R1" else 0.8,
            "reason": "viewer test",
        })
    return {
        "verdict": "NG" if camera == "R2" else "OK",
        "checkpoint_ids": [item["id"] for item in results],
        "checkpoint_results": results,
        "detections": [],
        "counts": {"Present": 1, "Missing": 1 if camera == "R2" else 0},
        "processing_ms": 1,
        "model": {"model_name": "rhs_best.pt", "model_ref": "ws/rhs_best.pt"},
    }


def _station_max():
    connection = app.get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results")
        return int(cursor.fetchone()[0])
    finally:
        app.return_db_connection(connection)


class ObservationViewerTests(unittest.TestCase):
    def setUp(self):
        Path(projects_root).mkdir(parents=True, exist_ok=True)
        self.sim = Path(tempfile.mkdtemp(prefix="view-sim-"))
        self.prior_sim = os.environ.get("AIE_CAMERA_SIM_ROOT")
        os.environ["AIE_CAMERA_SIM_ROOT"] = str(self.sim)
        self.station_before = _station_max()
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"View{uuid.uuid4().hex[:8]}", "description": "viewer"})
        self.project_id = created.get_json()["project"]["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.cycles = []

    def tearDown(self):
        connection = app.get_db_connection()
        try:
            cursor = connection.cursor()
            cursor.execute("DELETE FROM detection_results WHERE id > ?", (self.station_before,))
            cursor.execute("DELETE FROM station_request_ids WHERE record_id > ?", (self.station_before,))
            connection.commit()
        finally:
            app.return_db_connection(connection)
        station_db = Path(APP_ROOT) / "simulator_station.db"
        if station_db.is_file():
            connection = sqlite3.connect(station_db)
            try:
                for cycle_id in self.cycles:
                    connection.execute("DELETE FROM simulator_cycles WHERE cycle_id = ?", (cycle_id,))
                    connection.execute("DELETE FROM simulator_observations WHERE cycle_id = ?", (cycle_id,))
                    exists = connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cycle_checkpoint_observations'"
                    ).fetchone()
                    if exists:
                        connection.execute("DELETE FROM cycle_checkpoint_observations WHERE cycle_id = ?", (cycle_id,))
                connection.commit()
            finally:
                connection.close()
        for cycle_id in self.cycles:
            for folder in Path(upload_dir).glob(f"simulator/*/{cycle_id}"):
                shutil.rmtree(folder, ignore_errors=True)
        if self.prior_sim is None:
            os.environ.pop("AIE_CAMERA_SIM_ROOT", None)
        else:
            os.environ["AIE_CAMERA_SIM_ROOT"] = self.prior_sim
        shutil.rmtree(self.sim, ignore_errors=True)

    def test_operator_page_keeps_controls_and_adds_viewer(self):
        self.assertIn('id="cycleViewer"', PAGE)
        self.assertIn("No observation", PAGE)
        self.assertIn("Cycle verdict: Not available", PAGE)
        self.assertIn("diff-row", PAGE)
        self.assertIn("camSimTrigger('manual')", PAGE)
        self.assertIn("camSimTrigger('playback')", PAGE)
        self.assertIn("hubArm(false)", PAGE)
        self.assertIn('id="cameraMapDetail"', PAGE)
        page = self.client.get("/station").get_data(as_text=True)
        self.assertIn("Cycle observations", page)
        self.assertIn("Manual Trigger", page)

    def test_viewer_payload_keeps_separate_statuses_and_null_cycle_verdict(self):
        with patch("camera_simulator.service.inspect_rhs", side_effect=_fake_inspection):
            triggered = self.client.post("/camera-simulator/trigger", json={"mode": "manual"})
        body = triggered.get_json()
        cycle_id = body["cycle"]["cycle_id"]
        self.cycles.append(cycle_id)
        by_camera = {item["camera_id"]: item for item in body["cycle"]["observations"]}
        self.assertEqual(by_camera["R1"]["verdict"], "OK")
        self.assertEqual(by_camera["R2"]["verdict"], "NG")
        self.assertNotIn("verdict", body["cycle"])
        read = self.client.get(f"/inspection/cycles/{cycle_id}/observations")
        payload = read.get_json()
        self.assertEqual(read.status_code, 200, payload)
        self.assertIsNone(payload["verdict"])
        r1_ids = [row["checkpoint_id"] for row in payload["cameras"]["R1"]["observations"]]
        r2_ids = [row["checkpoint_id"] for row in payload["cameras"]["R2"]["observations"]]
        self.assertIn(21, r1_ids)
        self.assertNotIn(21, r2_ids)
        r1_20 = next(row for row in payload["cameras"]["R1"]["observations"] if row["checkpoint_id"] == 20)
        r2_20 = next(row for row in payload["cameras"]["R2"]["observations"] if row["checkpoint_id"] == 20)
        self.assertEqual(r1_20["current_status"], "Present")
        self.assertEqual(r2_20["current_status"], "Missing")
        self.assertNotEqual(r1_20["confidence"], r2_20["confidence"])
        text = json.dumps(payload)
        self.assertNotIn(str(ROOT), text)

    def test_incomplete_capture_and_unknown_cycle(self):
        (self.sim / "config.json").write_text(json.dumps({"seedDemo": False}), encoding="utf-8")
        write_demo_frame(self.sim / "R1" / "cycle_001" / "r1.jpg", "R1")
        triggered = self.client.post("/camera-simulator/trigger", json={"mode": "manual"})
        cycle_id = triggered.get_json()["cycle"]["cycle_id"]
        self.cycles.append(cycle_id)
        payload = self.client.get(f"/inspection/cycles/{cycle_id}/observations").get_json()
        self.assertIsNone(payload["verdict"])
        self.assertEqual(payload["cameras"]["R1"]["observations"], [])
        self.assertEqual(payload["cameras"]["R2"]["observations"], [])
        self.assertNotEqual(payload["cameras"]["R2"]["capture_status"], "captured")
        missing = self.client.get("/inspection/cycles/missing-cycle/observations")
        self.assertEqual(missing.status_code, 404)
        self.assertFalse(missing.get_json()["success"])
        guest = app.app.test_client()
        self.assertEqual(guest.get(f"/inspection/cycles/{cycle_id}/observations").status_code, 401)

    def test_project_isolation_and_station_mode(self):
        with patch("camera_simulator.service.inspect_rhs", side_effect=_fake_inspection):
            triggered = self.client.post("/camera-simulator/trigger", json={"mode": "manual"})
        cycle_id = triggered.get_json()["cycle"]["cycle_id"]
        self.cycles.append(cycle_id)
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Hide{uuid.uuid4().hex[:6]}", "description": "hide"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/inspection/cycles/{cycle_id}/observations").status_code, 404)
        station = app.app.test_client()
        station.post("/auth/login", json={"username": "admin", "password": "admin123"})
        with patch("camera_simulator.service.inspect_rhs", side_effect=_fake_inspection):
            station_trigger = station.post("/camera-simulator/trigger", json={"mode": "manual"})
        station_body = station_trigger.get_json()
        station_id = station_body["cycle"]["cycle_id"]
        self.cycles.append(station_id)
        self.assertEqual(station_body["cycle"]["storage"], "station")
        read = station.get(f"/inspection/cycles/{station_id}/observations")
        self.assertEqual(read.status_code, 200)
        self.assertIsNone(read.get_json()["verdict"])
        self.assertEqual(self.client.get(f"/inspection/cycles/{station_id}/observations").status_code, 404)


if __name__ == "__main__":
    unittest.main()
