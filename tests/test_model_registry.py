"""Model packages record metadata and capabilities without training or inference."""

import hashlib
import os
import sqlite3
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-sim-")

import app
from app_config import sqlite_path
from training.base import TrainingError
from training.models.registry import inspect_manifest, output_contract, validate_manifest

PAGE = (ROOT / "templates" / "operator.html").read_text(encoding="utf-8")


def _station_max():
    connection = sqlite3.connect(sqlite_path)
    try:
        return int(connection.execute("SELECT COALESCE(MAX(id), 0) FROM detection_results").fetchone()[0])
    finally:
        connection.close()


def _manifest(model_id="pkg-box-1", family="dfine", task="detection", capabilities=None, **extra):
    document = {
        "schema_version": "1.0",
        "model_id": model_id,
        "model_name": extra.pop("model_name", "Edge check"),
        "model_version": extra.pop("model_version", "1"),
        "model_family": family,
        "model_task": task,
        "capabilities": capabilities or ["classification", "bounding_boxes"],
        "classes": [{"class_id": 0, "class_name": "present"}, {"class_id": 1, "class_name": "missing"}],
        "input": {"width": 640, "height": 640, "channels": 3, "formats": ["jpeg", "png"], "layout": "NCHW", "color": "rgb"},
        "created_at": "2026-12-17T00:00:00+00:00",
    }
    document.update(extra)
    return document


class ModelRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()
        cls.weights_before = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during model registry tests")
        weights_after = sorted(path.name for path in (ROOT / "ws").glob("*.pt"))
        if weights_after != cls.weights_before:
            raise AssertionError("model weights changed during model registry tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Model{uuid.uuid4().hex[:8]}", "description": "models"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.registry = self.folder / "tools" / "tool_001" / "model_registry.db"
        self.placeholder = self.folder / "tools" / "tool_001" / "models" / "v1"
        self.runs = self.folder / "tools" / "tool_001" / "training_runs"

    def _register(self, manifest):
        response = self.client.post("/training/models/register", json={"confirm": True, "manifest": manifest})
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["model"]

    def _bytes(self, model_id, payload=b"integrity-fixture"):
        path = self.folder / "tools" / "tool_001" / "model_packages" / model_id / "model.onnx"
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    def test_manifest_rules_and_read_only_routes(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        self.assertNotIn("modelShow", screen)
        self.assertIn("Its implementation licence is not approved", PAGE)
        self.assertNotIn(">Start training<", PAGE)
        listed = self.client.get("/training/models")
        self.assertEqual(listed.status_code, 200, listed.get_json())
        self.assertEqual(listed.get_json()["models"], [])
        self.assertFalse(listed.get_json()["inference_available"])
        self.assertFalse(self.registry.exists())
        families = self.client.get("/training/models/families")
        self.assertEqual(families.status_code, 200, families.get_json())
        notes = {item["family_id"]: item for item in families.get_json()["families"]}
        self.assertEqual(notes["yolo_style"]["licence_status"], "verification_required")
        self.assertEqual(notes["dfine"]["allowed_capabilities"], ["classification", "bounding_boxes"])
        contract = self.client.get("/training/models/contract/dfine")
        self.assertEqual(contract.status_code, 200, contract.get_json())
        self.assertFalse(contract.get_json()["contract"]["produces_package"])
        self.assertFalse(contract.get_json()["contract"]["execution_available"])
        self.assertEqual(output_contract("yolo_compatible")["licence_status"], "verification_required")
        valid = validate_manifest(_manifest())
        self.assertEqual(valid["model_family"], "dfine")
        self.assertFalse(self.registry.exists())
        cases = [
            (_manifest(schema_version="9.0"), "schema"),
            (_manifest(model_family="rcnn"), "not supported"),
            (_manifest(capabilities=["classification", "bounding_boxes", "mystery"]), "not supported"),
            (_manifest(capabilities=["classification", "bounding_boxes", "segmentation_masks"]), "not valid for D-FINE"),
            (_manifest(capabilities=["bounding_boxes"]), "requires classification"),
            (_manifest(family="yolo_style", capabilities=["classification", "bounding_boxes", "anomaly_scores"]), "not valid for YOLO-style"),
            (_manifest(classes=[{"class_id": 0, "class_name": "present"}, {"class_id": 2, "class_name": "missing"}]), "not contiguous"),
            (_manifest(unknown=True), "not supported"),
        ]
        for document, phrase in cases:
            with self.assertRaises(TrainingError) as caught:
                validate_manifest(document)
            self.assertIn(phrase, caught.exception.message)
        masks = inspect_manifest(self.folder, _manifest(), ["segmentation_masks"])
        angles = inspect_manifest(self.folder, _manifest(), ["angles"])
        points = inspect_manifest(self.folder, _manifest(), ["keypoints"])
        boxes = inspect_manifest(self.folder, _manifest(), ["bounding_boxes"])
        self.assertIn("segmentation_masks", masks["errors"][0])
        self.assertIn("angles", angles["errors"][0])
        self.assertIn("keypoints", points["errors"][0])
        self.assertEqual(boxes["compatibility"], "passed")
        self.assertFalse(boxes["trained"])
        self.assertFalse(boxes["executable"])
        self.assertFalse(self.registry.exists())
        guest = app.app.test_client()
        self.assertEqual(guest.get("/training/models").status_code, 401)
        self.assertFalse(self.runs.exists())

    def test_registration_versions_integrity_and_activation(self):
        placeholder_before = sorted(path.name for path in self.placeholder.glob("*"))
        first = self._register(_manifest())
        self.assertEqual(first["package_status"], "manifest_only")
        self.assertFalse(first["trained"])
        self.assertFalse(first["executable"])
        self.assertEqual(first["active_for"], [])
        duplicate = self.client.post("/training/models/register", json={"confirm": True, "manifest": _manifest()})
        self.assertEqual(duplicate.status_code, 409, duplicate.get_json())
        self.assertIn("already registered", duplicate.get_json()["error"])
        second = self._register(_manifest(model_id="pkg-box-2", model_version="2"))
        versions = self.client.get("/training/models/versions?name=Edge%20check")
        self.assertEqual(versions.status_code, 200, versions.get_json())
        self.assertEqual([item["model_version"] for item in versions.get_json()["versions"]], ["1", "2"])
        self.assertEqual(self.client.get("/training/models/pkg-box-1").get_json()["model"]["model_version"], "1")
        capabilities = self.client.get("/training/models/pkg-box-1/capabilities")
        self.assertEqual(capabilities.get_json()["capabilities"], ["classification", "bounding_boxes"])
        blocked = self.client.post(
            "/training/models/pkg-box-1/activate",
            json={"confirm": True, "tool_id": "edge_check", "reason": "Select the first package."},
        )
        self.assertEqual(blocked.status_code, 409, blocked.get_json())
        self.assertIn("manifest-only", blocked.get_json()["error"])
        digest = self._bytes("pkg-checked")
        checked = self._register(_manifest(
            model_id="pkg-checked", model_version="3", artifact={"filename": "model.onnx", "sha256": digest}
        ))
        self.assertEqual(checked["package_status"], "integrity_checked")
        self.assertFalse(checked["trained"])
        self.assertFalse(checked["inference_available"])
        missing = inspect_manifest(self.folder, _manifest(
            model_id="pkg-missing", artifact={"filename": "model.onnx", "sha256": digest}
        ))
        self.assertIn("missing", missing["errors"][0])
        self.assertEqual(self.client.post("/training/models/register", json={
            "confirm": True,
            "manifest": _manifest(model_id="pkg-missing", model_version="4", artifact={"filename": "model.onnx", "sha256": digest}),
        }).status_code, 400)
        wrong = self._bytes("pkg-wrong", b"different-bytes")
        mismatched = inspect_manifest(self.folder, _manifest(
            model_id="pkg-wrong", artifact={"filename": "model.onnx", "sha256": "a" * 64}
        ))
        self.assertIn("checksum", mismatched["errors"][0])
        self.assertNotEqual(wrong, "a" * 64)
        self.assertEqual(self.client.post("/training/models/register", json={
            "confirm": True,
            "manifest": _manifest(model_id="pkg-wrong", model_version="5", artifact={"filename": "model.onnx", "sha256": "a" * 64}),
        }).status_code, 400)
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        denied = operator.post(
            "/training/models/pkg-checked/activate",
            json={"confirm": True, "tool_id": "edge_check", "reason": "Operator attempt"},
        )
        self.assertEqual(denied.status_code, 403)
        unconfirmed = self.client.post(
            "/training/models/pkg-checked/activate",
            json={"tool_id": "edge_check", "reason": "Missing confirm"},
        )
        self.assertEqual(unconfirmed.status_code, 400)
        activated = self.client.post(
            "/training/models/pkg-checked/activate",
            json={"confirm": True, "tool_id": "edge_check", "reason": "Select the checked package."},
        )
        self.assertEqual(activated.status_code, 200, activated.get_json())
        self.assertEqual(activated.get_json()["model"]["active_for"], ["edge_check"])
        self.assertFalse(activated.get_json()["inference_available"])
        replacement_digest = self._bytes("pkg-checked-2")
        replacement = self._register(_manifest(
            model_id="pkg-checked-2", model_version="6", artifact={"filename": "model.onnx", "sha256": replacement_digest}
        ))
        self.assertFalse(replacement["trained"])
        switched = self.client.post(
            "/training/models/pkg-checked-2/activate",
            json={"confirm": True, "tool_id": "edge_check", "reason": "Roll forward to the next checked package."},
        )
        self.assertEqual(switched.status_code, 200, switched.get_json())
        preserved = self.client.get("/training/models/pkg-checked").get_json()["model"]
        self.assertEqual(preserved["package_status"], "integrity_checked")
        self.assertEqual(preserved["active_for"], [])
        self.assertEqual(self.client.get("/training/models/pkg-box-1").get_json()["model"]["model_version"], "1")
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        project = other.post("/projects", json={"name": f"Hide{uuid.uuid4().hex[:6]}", "description": "hide"})
        other.post("/projects/open", json={"projectId": project.get_json()["project"]["projectId"]})
        self.assertEqual(other.get("/training/models").get_json()["models"], [])
        self.assertEqual(other.get("/training/models/pkg-checked").status_code, 404)
        self.assertEqual(sorted(path.name for path in self.placeholder.glob("*")), placeholder_before)
        self.assertFalse(self.runs.exists())
        source = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "training" / "models").glob("*.py"))
        self.assertNotIn("import subprocess", source)
        self.assertNotIn("onnxruntime", source)
        self.assertNotIn("torch", source)
