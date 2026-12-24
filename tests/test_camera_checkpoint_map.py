"""Phase 4.1 camera map. Inspection behavior is not changed."""

import json
import os
import sqlite3
import time
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROJECTS = tempfile.mkdtemp(prefix="map-projects-")
SIM = tempfile.mkdtemp(prefix="map-sim-")
os.environ["AIE_PROJECTS_ROOT"] = PROJECTS
os.environ["AIE_CAMERA_SIM_ROOT"] = SIM

from inspection_map.service import catalog_from_definitions, load_camera_map, validate_document
import app
from camera_simulator import inspection as camera_inspection

MAP_FILE = ROOT / "config" / "camera_checkpoint_map.json"
RHS_IDS = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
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


def _catalog():
    return catalog_from_definitions(app.BASE_CHASSIS_CHECKPOINTS)


def _view_ids():
    return {
        view: [item["id"] for item in app.BASE_CHASSIS_CHECKPOINTS[view]]
        for view in ("LHS", "TOP", "RHS")
    }


def _columns(database, table):
    connection = sqlite3.connect(database)
    try:
        rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    finally:
        connection.close()
    return {row[1] for row in rows}


def _station_columns():
    if app.use_sqlite:
        return _columns(app.sqlite_db_path, "detection_results")
    connection = app.get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'detection_results'"
        )
        return {row[0] for row in cursor.fetchall()}
    finally:
        app.return_db_connection(connection)


def _station_max():
    connection = app.get_db_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results")
        return int(cursor.fetchone()[0])
    finally:
        app.return_db_connection(connection)


def _fake_inspection(_path):
    return {
        "verdict": "OK",
        "checkpoint_ids": list(RHS_IDS),
        "checkpoint_results": [
            {"id": 20, "name": "Handle bar RHS bolt presence", "status": "Common", "current_status": "Present", "confidence": 0.4}
        ],
        "detections": [],
        "counts": {"Present": 1, "Missing": 0},
        "processing_ms": 1,
        "model": {"model_name": "rhs_best.pt", "model_ref": "ws/rhs_best.pt"},
    }


class CameraMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids_before = _view_ids()
        cls.station_before = _station_max()
        cls.station_columns_before = _station_columns()
        cls.client = app.app.test_client()
        login = cls.client.post("/auth/login", json={"username": "admin", "password": "admin123"})
        assert login.status_code == 200 and login.get_json()["success"]
        created = cls.client.post("/projects", json={"name": f"MapPhase{uuid.uuid4().hex[:6]}", "description": "map"})
        body = created.get_json()
        assert created.status_code == 200 and body["success"], body
        opened = cls.client.post("/projects/open", json={"projectId": body["project"]["projectId"]})
        assert opened.status_code == 200 and opened.get_json()["success"]

    @classmethod
    def tearDownClass(cls):
        cls.client.post("/camera-simulator/auto/stop")
        import shutil
        if Path(app.app.config["PROJECTS_ROOT"]).resolve() == Path(PROJECTS).resolve():
            shutil.rmtree(PROJECTS, ignore_errors=True)
        shutil.rmtree(SIM, ignore_errors=True)

    def test_valid_draft_loads(self):
        loaded = load_camera_map(MAP_FILE, _catalog())
        self.assertEqual(loaded["schemaVersion"], "1.0")
        self.assertEqual(loaded["status"], "draft")
        self.assertFalse(loaded["fusionEnabled"])
        self.assertEqual(loaded["mappingState"], "draft")
        self.assertEqual(loaded["cameras"]["R1"]["checkpointIds"], [])
        self.assertEqual(loaded["cameras"]["R2"]["checkpointIds"], [])
        self.assertTrue(loaded["fullRhsCheckpointSet"])
        self.assertFalse(loaded["applied"])

    def test_missing_file_uses_defaults(self):
        loaded = load_camera_map(ROOT / "config" / "missing-camera-map.json", _catalog())
        self.assertEqual(loaded["mappingState"], "defaults")
        self.assertEqual(loaded["status"], "draft")
        self.assertFalse(loaded["fusionEnabled"])
        self.assertEqual(loaded["cameras"]["R1"]["deviceUserId"], "CAM-03_R1")
        self.assertTrue(loaded["fullRhsCheckpointSet"])

    def test_invalid_json_uses_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "camera_checkpoint_map.json"
            path.write_text("{", encoding="utf-8")
            loaded = load_camera_map(path, _catalog())
        self.assertEqual(loaded["mappingState"], "defaults")
        self.assertEqual(loaded["cameras"]["R2"]["view"], "RHS")
        self.assertTrue(loaded["fullRhsCheckpointSet"])

    def test_unknown_checkpoint_is_rejected(self):
        document = json.loads(MAP_FILE.read_text(encoding="utf-8"))
        document["cameras"]["R1"]["checkpointIds"] = [99]
        _normalized, error = validate_document(document, _catalog())
        self.assertEqual(error, "unknown_checkpoint")
        document["cameras"]["R1"]["checkpointIds"] = [1]
        _normalized, error = validate_document(document, _catalog())
        self.assertEqual(error, "unknown_checkpoint")

    def test_duplicate_checkpoint_is_rejected(self):
        document = json.loads(MAP_FILE.read_text(encoding="utf-8"))
        document["cameras"]["R2"]["checkpointIds"] = [20, 20]
        _normalized, error = validate_document(document, _catalog())
        self.assertEqual(error, "duplicate_checkpoint")

    def test_api_returns_draft_map(self):
        response = self.client.get("/inspection/camera-map")
        body = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(body["success"])
        self.assertEqual(body["schemaVersion"], "1.0")
        self.assertEqual(body["status"], "draft")
        self.assertFalse(body["fusionEnabled"])
        self.assertEqual(body["mappingState"], "draft")
        self.assertEqual(body["checkpointMapping"], "not_confirmed")
        self.assertTrue(body["fullRhsCheckpointSet"])
        self.assertEqual(body["cameras"]["R1"]["deviceUserId"], "CAM-03_R1")
        self.assertEqual(body["cameras"]["R1"]["view"], "RHS")
        self.assertEqual(body["cameras"]["R2"]["deviceUserId"], "CAM-04_R2")
        self.assertEqual(body["cameras"]["R2"]["view"], "RHS")
        self.assertEqual(body["cameras"]["R1"]["checkpointIds"], [])
        self.assertEqual(body["cameras"]["R2"]["checkpointIds"], [])
        denied = self.client.post("/inspection/camera-map")
        self.assertEqual(denied.status_code, 405)

    def test_api_hides_filesystem_paths(self):
        body = self.client.get("/inspection/camera-map").get_json()
        text = json.dumps(body)
        self.assertNotIn(str(ROOT), text)
        self.assertNotIn("camera_checkpoint_map", text)
        self.assertNotIn("/home/", text)
        self.assertNotIn("\\", text)

    def test_both_cameras_keep_the_full_rhs_set(self):
        import inspect
        self.assertNotIn("inspection_map", inspect.getsource(camera_inspection))
        self.assertNotIn("inspection_map", inspect.getsource(app.inspect_frame_yolo))
        seen = {}

        def fake_frame(_frame, _model, camera_view, conf=0.01, imgsz=640, single_scale=False):
            seen["view"] = camera_view
            seen["conf"] = conf
            checkpoints = [{"id": item_id, "current_status": "Not Detected", "status": "Common"} for item_id in RHS_IDS]
            counts = {"Present": 0, "Missing": 0, "Not Detected": 8, "Part NA": 2}
            return None, checkpoints, [], counts, "OK", [], []

        app._VIEW_RUNTIME_FACTORY.close_all()
        try:
            with patch("cv2.imread", return_value=object()), \
                 patch("app.load_detection_model", return_value=object()), \
                 patch("app.inspect_frame_yolo", side_effect=fake_frame):
                first = camera_inspection.inspect_rhs("R1.png")
                second = camera_inspection.inspect_rhs("R2.png")
        finally:
            app._VIEW_RUNTIME_FACTORY.close_all()
        self.assertEqual(seen["view"], "RHS")
        self.assertEqual(first["checkpoint_ids"], RHS_IDS)
        self.assertEqual(second["checkpoint_ids"], RHS_IDS)
        self.assertEqual(first["verdict"], "OK")

    def test_existing_view_definitions_stay(self):
        self.assertEqual(_view_ids(), self.ids_before)
        self.assertEqual(self.ids_before["LHS"], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
        self.assertEqual(self.ids_before["TOP"], [15, 16, 17, 18, 19])
        self.assertEqual(self.ids_before["RHS"], RHS_IDS)
        analyze = self.client.post("/analyze", json={})
        detect = self.client.post("/detect", json={})
        self.assertEqual(analyze.get_json()["error"], "No image detected.")
        self.assertEqual(detect.get_json()["error"], "No filename provided")
        self.assertEqual(_view_ids(), self.ids_before)

    def test_simulator_triggers_still_pair_both_cameras(self):
        from camera_simulator.driver import write_demo_frame
        with patch("camera_simulator.service.inspect_rhs", side_effect=_fake_inspection):
            manual = self.client.post("/camera-simulator/trigger", json={"mode": "manual"})
            write_demo_frame(Path(SIM) / "R1" / "cycle_002" / "r1.jpg", "R1")
            write_demo_frame(Path(SIM) / "R2" / "cycle_002" / "r2.jpg", "R2")
            started = self.client.post("/camera-simulator/auto/start", json={"intervalMs": 60000})
            manual_id = manual.get_json()["cycle"]["cycle_id"]
            for _ in range(40):
                current = self.client.get("/camera-simulator/status").get_json()
                cycle = (current or {}).get("cycle") or {}
                if cycle.get("cycle_id") != manual_id and cycle.get("status") == "complete":
                    break
                time.sleep(0.05)
            stopped = self.client.post("/camera-simulator/auto/stop")
        manual_body = manual.get_json()
        self.assertEqual(manual.status_code, 200, manual_body)
        self.assertTrue(manual_body["success"])
        cycle = manual_body["cycle"]
        self.assertNotIn("verdict", cycle)
        self.assertTrue(cycle["simulation"])
        self.assertEqual(cycle["status"], "complete")
        by_camera = {item["camera_id"]: item for item in cycle["observations"]}
        self.assertEqual(set(by_camera), {"R1", "R2"})
        self.assertEqual(by_camera["R1"]["verdict"], "OK")
        self.assertEqual(by_camera["R2"]["verdict"], "OK")
        self.assertEqual(by_camera["R1"]["checkpoint_ids"], RHS_IDS)
        self.assertEqual(by_camera["R2"]["checkpoint_ids"], RHS_IDS)
        self.assertTrue(started.get_json()["success"])
        stopped_body = stopped.get_json()
        self.assertTrue(stopped_body["success"])
        self.assertFalse(stopped_body.get("automatic"))
        auto_cycle = stopped_body.get("cycle") or {}
        self.assertEqual(auto_cycle.get("status"), "complete")
        self.assertNotIn("verdict", auto_cycle)
        auto_cameras = {item["camera_id"]: item for item in auto_cycle.get("observations") or []}
        self.assertEqual(auto_cameras["R1"]["checkpoint_ids"], RHS_IDS)
        self.assertEqual(auto_cameras["R2"]["checkpoint_ids"], RHS_IDS)

    def test_storage_schemas_stay(self):
        self.assertEqual(_station_columns(), self.station_columns_before)
        if app.use_sqlite:
            self.assertEqual(self.station_columns_before, STATION_COLUMNS)
        self.assertEqual(_station_max(), self.station_before)
        databases = list(Path(app.app.config["PROJECTS_ROOT"]).rglob("results.db"))
        self.assertTrue(databases)
        self.assertEqual(_columns(databases[0], "inspection_results"), INSPECTION_COLUMNS)


if __name__ == "__main__":
    unittest.main()
