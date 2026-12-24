"""Registry authorization. Synthetic packages only. No checkpoint or ONNX session is opened."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.dfine_onnx import DFineOnnxRuntime
from runtime.factory import RuntimeFactory
from runtime.guard import authorize, authorize_registered
from runtime.types import ResultContractError
from training.models.families import get_family
from training.models.registry import get_model, register_model
from training.registry import get_trainer


def _passing(**overrides):
    subject = {
        "model_id": "pkg-pass-1",
        "requested_model_id": "pkg-pass-1",
        "project_id": "proj-pass",
        "requested_project_id": "proj-pass",
        "model_family": "dfine",
        "model_task": "detection",
        "capabilities": ["classification", "bounding_boxes"],
        "licence_status": "approved",
        "family_licence_status": "approved",
        "package_status": "integrity_checked",
        "trained": True,
        "contract_trained": True,
        "produces_package": True,
        "execution_available": True,
        "trainer_execution_available": True,
        "family_execution_available": True,
        "package_execution_available": True,
    }
    subject.update(overrides)
    return subject


def _manifest(model_id="pkgbox1", family="dfine", task="detection", capabilities=None, **extra):
    document = {
        "schema_version": "1.0",
        "model_id": model_id,
        "model_name": "Edge check",
        "model_version": "1",
        "model_family": family,
        "model_task": task,
        "capabilities": capabilities or ["classification", "bounding_boxes"],
        "classes": [{"class_id": 0, "class_name": "present"}, {"class_id": 1, "class_name": "missing"}],
        "input": {
            "width": 640,
            "height": 640,
            "channels": 3,
            "formats": ["jpeg"],
            "layout": "NCHW",
            "color": "rgb",
        },
        "created_at": "2026-12-17T00:00:00+00:00",
    }
    document.update(extra)
    return document


def _assert_closed(test, outcome):
    test.assertFalse(outcome.authorized)
    failure = outcome.inference_result()
    test.assertNotEqual(failure.status, "ok")
    test.assertFalse(failure.empty_success)
    test.assertNotIn("detections", failure.as_dict())
    with test.assertRaises(ResultContractError):
        failure.detections


class RegistryGuardTests(unittest.TestCase):
    def test_each_gate_fails_on_its_own(self):
        cases = {
            "licence": _passing(licence_status="not_reviewed", family_licence_status="not_reviewed"),
            "integrity": _passing(package_status="manifest_only"),
            "compatibility": _passing(model_task="segmentation"),
            "training": _passing(trained=False, contract_trained=False, produces_package=False),
            "execution": _passing(
                execution_available=False,
                trainer_execution_available=False,
                family_execution_available=False,
                package_execution_available=False,
            ),
        }
        for name, subject in cases.items():
            outcome = authorize(subject)
            self.assertFalse(outcome.gates[name]["passed"], name)
            self.assertTrue(all(outcome.gates[other]["passed"] for other in outcome.gates if other != name), name)
            _assert_closed(self, outcome)
            self.assertEqual(outcome.status, "load_failed")

    def test_current_family_contracts_fail_licence_training_and_execution(self):
        dfine = get_family("dfine").describe()
        yolo = get_family("yolo_style").describe()
        self.assertEqual(dfine["licence_status"], "not_reviewed")
        self.assertEqual(yolo["licence_status"], "verification_required")
        self.assertFalse(dfine["execution_available"])
        self.assertFalse(get_trainer("dfine").describe()["execution_available"])
        self.assertFalse(DFineOnnxRuntime.execution_available)
        self.assertFalse(DFineOnnxRuntime.inference_available)
        for status in ("not_reviewed", "verification_required"):
            outcome = authorize(_passing(licence_status=status, family_licence_status=status))
            self.assertFalse(outcome.gates["licence"]["passed"])
            _assert_closed(self, outcome)

    def test_manifest_checksum_and_capability_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            payload = b"synthetic-onnx"
            digest = hashlib.sha256(payload).hexdigest()
            model_id = "pkg-pass-1"
            missing = authorize(_passing(
                manifest=_manifest(model_id=model_id, artifact={"filename": "model.onnx", "sha256": digest}),
                folder=str(folder),
            ))
            self.assertFalse(missing.gates["integrity"]["passed"])
            self.assertIn("missing", missing.gates["integrity"]["detail"].lower())
            _assert_closed(self, missing)
            artifact = folder / "tools" / "tool_001" / "model_packages" / model_id / "model.onnx"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(payload)
            mismatch = authorize(_passing(
                manifest=_manifest(model_id=model_id, artifact={"filename": "model.onnx", "sha256": "a" * 64}),
                folder=str(folder),
            ))
            self.assertIn("checksum", mismatch.gates["integrity"]["detail"].lower())
            _assert_closed(self, mismatch)
            manifest_only = authorize(_passing(package_status="manifest_only", manifest=_manifest()))
            self.assertFalse(manifest_only.gates["integrity"]["passed"])
            _assert_closed(self, manifest_only)
            malformed = authorize(_passing(manifest=_manifest(schema_version="9.0")))
            self.assertFalse(malformed.gates["integrity"]["passed"])
            self.assertEqual(malformed.status, "load_failed")
            _assert_closed(self, malformed)
        unknown = authorize(_passing(model_family="rcnn"))
        self.assertEqual(unknown.status, "unsupported_family")
        self.assertFalse(unknown.gates["compatibility"]["passed"])
        _assert_closed(self, unknown)
        for extra in ("segmentation_masks", "rotated_boxes", "angles", "keypoints"):
            refused = authorize(_passing(capabilities=["classification", "bounding_boxes", extra]))
            self.assertFalse(refused.gates["compatibility"]["passed"])
            self.assertIn(extra, refused.error)
            self.assertEqual(refused.status, "load_failed")
            _assert_closed(self, refused)
        task = authorize(_passing(model_task="pose"))
        self.assertFalse(task.gates["compatibility"]["passed"])
        self.assertEqual(task.status, "load_failed")

    def test_multiple_failures_are_one_closed_result(self):
        outcome = authorize(_passing(
            licence_status="not_reviewed",
            family_licence_status="not_reviewed",
            package_status="manifest_only",
            trained=False,
            execution_available=False,
        ))
        failed = [name for name, gate in outcome.gates.items() if not gate["passed"]]
        self.assertGreaterEqual(len(failed), 2)
        self.assertEqual(outcome.status, "load_failed")
        _assert_closed(self, outcome)

    def test_all_five_gates_authorize_without_inference(self):
        before = "onnxruntime" in sys.modules
        outcome = authorize(_passing())
        self.assertTrue(outcome.authorized)
        self.assertIsNone(outcome.inference_result())
        self.assertTrue(all(gate["passed"] for gate in outcome.gates.values()))
        self.assertEqual(before, "onnxruntime" in sys.modules)
        self.assertFalse(DFineOnnxRuntime("dfine", "model.onnx").load().status == "ok")
        runtime = DFineOnnxRuntime("dfine", "model.onnx", task="detection", capabilities=("classification", "bounding_boxes"))
        inferred = runtime.infer(object(), {})
        self.assertNotEqual(inferred.status, "ok")
        self.assertFalse(inferred.empty_success)

    def test_execution_is_not_inferred_from_other_flags(self):
        inferred = authorize(_passing(
            execution_available=False,
            trainer_execution_available=False,
            family_execution_available=False,
            package_execution_available=False,
            inference_available=True,
            executable=True,
        ))
        self.assertFalse(inferred.gates["execution"]["passed"])
        self.assertTrue(inferred.gates["integrity"]["passed"])
        self.assertTrue(inferred.gates["licence"]["passed"])
        inconsistent = authorize(_passing(trainer_execution_available=False))
        self.assertFalse(inconsistent.gates["execution"]["passed"])
        self.assertIn("inconsistent", inconsistent.gates["execution"]["detail"].lower())

    def test_project_identity_and_path_limits(self):
        mismatch = authorize(_passing(requested_model_id="pkg-other"))
        self.assertFalse(mismatch.authorized)
        self.assertIn("identity", mismatch.error)
        _assert_closed(self, mismatch)
        escaped = authorize(_passing(artifact="/tmp/model.onnx"))
        self.assertFalse(escaped.gates["integrity"]["passed"])
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "proj-a"
            (folder / "tools" / "tool_001").mkdir(parents=True)
            payload = b"project-local"
            model_id = "pkgbox1"
            artifact = folder / "tools" / "tool_001" / "model_packages" / model_id / "model.onnx"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(payload)
            manifest = _manifest(
                model_id=model_id,
                artifact={"filename": "model.onnx", "sha256": hashlib.sha256(payload).hexdigest()},
            )
            register_model(str(folder), "proj-a", "tester", manifest)
            stored = get_model(str(folder), "proj-a", model_id)
            relative = stored["model"]["artifact"]
            resolved = (folder / relative).resolve()
            self.assertTrue(relative.startswith(f"tools/tool_001/model_packages/{model_id}/"))
            self.assertTrue(resolved.is_relative_to(folder.resolve()))
            self.assertEqual(resolved.name, "model.onnx")
            found = authorize_registered(str(folder), "proj-a", model_id, "dfine")
            self.assertFalse(found.authorized)
            self.assertFalse(found.gates["licence"]["passed"])
            self.assertTrue(found.gates["integrity"]["passed"])
            self.assertEqual(found.gates["integrity"]["detail"] != "", True)
            other = authorize_registered(str(folder), "proj-b", model_id, "dfine")
            self.assertFalse(other.authorized)
            self.assertEqual(other.status, "load_failed")
            _assert_closed(self, other)
            calls = []

            def _forbidden(*args, **kwargs):
                calls.append(args)
                raise AssertionError("registry read")

            with patch("training.models.registry.get_model", side_effect=_forbidden):
                traversed = authorize_registered(str(folder), "proj-a", "../pkgbox1", "dfine")
            self.assertEqual(calls, [])
            self.assertFalse(traversed.authorized)
            self.assertIn("not valid", traversed.error.lower())

    def test_factory_registry_does_not_execute_or_touch_station_weights(self):
        factory = RuntimeFactory()
        source = (ROOT / "runtime" / "factory.py").read_text(encoding="utf-8")
        for banned in ("licence_status", "model_registry", "onnxruntime", "import app", "ultralytics"):
            self.assertNotIn(banned, source)
        for relative in (
            "app.py",
            "production_detector.py",
            "camera_simulator/inspection.py",
            "barcode_software_trigger.py",
        ):
            station_source = (ROOT / relative).read_text(encoding="utf-8")
            self.assertNotIn("runtime.guard", station_source)
            self.assertNotIn("authorize_registered", station_source)
        with patch("runtime.yolo_compat._station_loader") as loader, \
                patch("runtime.factory.authorize_registered", side_effect=AssertionError("registry read")):
            view_runtime, view_failure = factory.resolve("dfine", "ws/lhs_best.pt", purpose="view")
            analyze_runtime, analyze_failure = factory.resolve("dfine", "ws/lhs_best.pt", purpose="analyze")
        loader.assert_not_called()
        self.assertIsNone(view_runtime)
        self.assertIsNone(analyze_runtime)
        self.assertEqual(view_failure.status, "unsupported_family")
        self.assertEqual(analyze_failure.status, "unsupported_family")
        for failure in (view_failure, analyze_failure):
            self.assertFalse(failure.empty_success)
            self.assertNotIn("detections", failure.as_dict())
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "proj-a"
            (folder / "tools" / "tool_001").mkdir(parents=True)
            model_id = "pkgbox1"
            payload = b"factory-onnx"
            artifact = folder / "tools" / "tool_001" / "model_packages" / model_id / "model.onnx"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(payload)
            register_model(
                str(folder),
                "proj-a",
                "tester",
                _manifest(model_id=model_id, artifact={
                    "filename": "model.onnx",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }),
            )
            with patch("runtime.yolo_compat._station_loader") as loader, \
                    patch("runtime.dfine_onnx.DFineOnnxRuntime", side_effect=AssertionError("adapter constructed")):
                runtime, failure = factory.resolve(
                    "dfine",
                    model_id,
                    purpose="registry",
                    project_folder=str(folder),
                    project_id="proj-a",
                )
                station, station_failure = factory.resolve(
                    "dfine",
                    "ws/lhs_best.pt",
                    purpose="registry",
                    project_folder=str(folder),
                    project_id="proj-a",
                )
            loader.assert_not_called()
            self.assertIsNone(runtime)
            self.assertIsNone(station)
            self.assertEqual(failure.status, "load_failed")
            self.assertIn("not approved", failure.error.lower())
            self.assertFalse(failure.empty_success)
            self.assertNotIn("detections", failure.as_dict())
            self.assertIn("not available", station_failure.error)
            with self.assertRaises(ResultContractError):
                station_failure.detections
        passed = authorize(_passing())
        self.assertTrue(passed.authorized)
        with patch("runtime.factory.authorize_registered", return_value=passed), \
                patch("runtime.dfine_onnx.DFineOnnxRuntime", side_effect=AssertionError("adapter constructed")), \
                patch("runtime.yolo_compat._station_loader") as loader:
            authorized_runtime, authorized_failure = factory.resolve(
                "dfine",
                "pkg-pass-1",
                purpose="registry",
                project_folder="/tmp/guard-project",
                project_id="proj-pass",
            )
        loader.assert_not_called()
        self.assertIsNone(authorized_runtime)
        self.assertEqual(authorized_failure.status, "load_failed")
        self.assertNotEqual(authorized_failure.status, "ok")
        self.assertFalse(authorized_failure.empty_success)
        self.assertNotIn("detections", authorized_failure.as_dict())


if __name__ == "__main__":
    unittest.main()
