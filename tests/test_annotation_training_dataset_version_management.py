"""Dataset version management changes lifecycle metadata only."""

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

import annotation.training_dataset_versions as versions
import app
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


class TrainingDatasetVersionManagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = _station_max()

    @classmethod
    def tearDownClass(cls):
        if _station_max() != cls.station_before:
            raise AssertionError("station detection history changed during version management tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.assertTrue(self.client.post("/auth/login", json={"username": "admin", "password": "admin123"}).get_json()["success"])
        created = self.client.post("/projects", json={"name": f"Manage{uuid.uuid4().hex[:8]}", "description": "versions"})
        self.project = created.get_json()["project"]
        self.project_id = self.project["projectId"]
        self.assertTrue(self.client.post("/projects/open", json={"projectId": self.project_id}).get_json()["success"])
        self.folder = Path(app.projects_root) / self.project["name"]
        self.database = self.folder / "tools" / "tool_001" / "annotations.db"
        self.management = self.folder / "tools" / "tool_001" / "training_dataset_management.db"

    def _dataset(self):
        response = self.client.post("/annotation/datasets", json={"name": "Managed set", "view": "RHS"})
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["dataset"]

    def _image(self, dataset_id, name, split, color):
        response = self.client.post(
            f"/annotation/datasets/{dataset_id}/images",
            data={"split": split, "file": (io.BytesIO(_jpeg(color)), name)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["image"]

    def _box(self, image_id, cx=0.5, cy=0.4, width=0.2, height=0.1, accept=True):
        response = self.client.post(
            f"/annotation/images/{image_id}/annotations",
            json={"class_name": "present", "bbox_cx": cx, "bbox_cy": cy, "bbox_width": width, "bbox_height": height},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        annotation = response.get_json()["annotation"]
        if accept:
            accepted = self.client.post(f"/annotation/annotations/{annotation['annotation_id']}/accept")
            self.assertEqual(accepted.status_code, 200, accepted.get_json())
            annotation = accepted.get_json()["annotation"]
        return annotation

    def _build(self, dataset_id):
        response = self.client.post(
            "/annotation/training-dataset/build",
            json={"dataset_id": dataset_id, "confirm": True},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["report"]

    def _files(self, version_id):
        root = self.folder / "tools" / "tool_001" / "training_datasets" / version_id
        return {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
        }

    def test_empty_project_lists_nothing_and_writes_nothing(self):
        screen = PAGE[PAGE.index("function showScreen"):PAGE.index("function openNewPartUpload")]
        self.assertIn("Show versions", PAGE)
        self.assertNotIn("annLoadVersions", screen)
        self.assertFalse(self.management.exists())
        listed = self.client.get("/annotation/training-dataset/versions")
        body = listed.get_json()
        self.assertEqual(listed.status_code, 200, body)
        self.assertEqual(body["versions"], [])
        self.assertIn("No dataset versions", body["message"])
        self.assertIsNone(body["selected_version_id"])
        self.assertFalse(self.management.exists())
        self.assertFalse(self.database.exists())
        guest = app.app.test_client()
        self.assertEqual(guest.get("/annotation/training-dataset/versions").status_code, 401)
        signed_out = app.app.test_client()
        signed_out.post("/auth/login", json={"username": "admin", "password": "admin123"})
        missing = signed_out.get("/annotation/training-dataset/versions")
        self.assertEqual(missing.status_code, 409)
        self.assertIn("Station storage is not used", missing.get_json()["error"])

    def test_version_details_stay_inside_the_project(self):
        dataset = self._dataset()
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (10, 20, 30))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (20, 30, 40))
        self._box(train["image_id"])
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        report = self._build(dataset["dataset_id"])
        listed = self.client.get("/annotation/training-dataset/versions").get_json()
        self.assertEqual(listed["versions"][0]["version_id"], report["version_id"])
        self.assertEqual(listed["versions"][0]["lifecycle"], "draft")
        self.assertFalse(listed["versions"][0]["selected"])
        details = self.client.get(f"/annotation/training-dataset/versions/{report['version_id']}")
        body = details.get_json()
        self.assertEqual(details.status_code, 200, body)
        self.assertEqual(body["details"]["lifecycle"], "draft")
        self.assertEqual(body["details"]["format"], "YOLO detection")
        self.assertEqual(body["details"]["dataset_id"], dataset["dataset_id"])
        self.assertEqual(body["details"]["annotation_count"], 2)
        self.assertTrue(body["details"]["source_annotations"])
        self.assertNotIn(str(self.folder), json.dumps(body["details"]))
        other = app.app.test_client()
        other.post("/auth/login", json={"username": "admin", "password": "admin123"})
        created = other.post("/projects", json={"name": f"Other{uuid.uuid4().hex[:6]}", "description": "other"})
        other.post("/projects/open", json={"projectId": created.get_json()["project"]["projectId"]})
        self.assertEqual(other.get(f"/annotation/training-dataset/versions/{report['version_id']}").status_code, 404)
        self.assertEqual(other.get("/annotation/training-dataset/versions").get_json()["versions"], [])
        compared = other.get(
            f"/annotation/training-dataset/versions/compare?version_a={report['version_id']}&version_b={uuid.uuid4().hex}"
        )
        self.assertEqual(compared.status_code, 404)

    def test_comparison_reports_real_changes_and_leaves_files_untouched(self):
        dataset = self._dataset()
        dataset_id = dataset["dataset_id"]
        train = self._image(dataset_id, "train.jpg", "train", (11, 21, 31))
        valid = self._image(dataset_id, "valid.jpg", "valid", (12, 22, 32))
        extra = self._image(dataset_id, "extra.jpg", "train", (13, 23, 33))
        mover = self._image(dataset_id, "mover.jpg", "train", (14, 24, 34))
        kept = self._box(train["image_id"])
        removed = self._box(train["image_id"], cx=0.62, cy=0.3, width=0.1, height=0.1)
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        self._box(extra["image_id"], cx=0.3, cy=0.3, width=0.2, height=0.2)
        self._box(mover["image_id"], cx=0.45, cy=0.45, width=0.2, height=0.2)
        first = self._build(dataset_id)
        before = self._files(first["version_id"])
        self.client.post(f"/annotation/annotations/{removed['annotation_id']}/reject")
        edited = self.client.put(
            f"/annotation/annotations/{kept['annotation_id']}",
            json={"class_name": "present", "bbox_cx": 0.55, "bbox_cy": 0.4, "bbox_width": 0.2, "bbox_height": 0.1},
        )
        self.assertEqual(edited.status_code, 200, edited.get_json())
        self.assertEqual(self.client.post(f"/annotation/annotations/{kept['annotation_id']}/accept").status_code, 200)
        added = self._image(dataset_id, "added.jpg", "train", (15, 25, 35))
        self._box(added["image_id"], cx=0.42, cy=0.42, width=0.2, height=0.2)
        connection = sqlite3.connect(self.database)
        connection.execute("DELETE FROM annotations WHERE image_id = ?", (extra["image_id"],))
        connection.execute("DELETE FROM images WHERE image_id = ?", (extra["image_id"],))
        connection.execute("UPDATE images SET split = 'test' WHERE image_id = ?", (mover["image_id"],))
        connection.execute("UPDATE classes SET class_name = 'component' WHERE dataset_id = ? AND class_id = 0", (dataset_id,))
        connection.commit()
        connection.close()
        second = self._build(dataset_id)
        database_after_build = self.database.read_bytes()
        self.assertEqual(self._files(first["version_id"]), before)
        same = self.client.get(
            f"/annotation/training-dataset/versions/compare?version_a={first['version_id']}&version_b={first['version_id']}"
        )
        self.assertEqual(same.status_code, 400)
        self.assertIn("two different", same.get_json()["error"])
        compared = self.client.get(
            f"/annotation/training-dataset/versions/compare?version_a={first['version_id']}&version_b={second['version_id']}"
        )
        body = compared.get_json()["comparison"]
        self.assertEqual(compared.status_code, 200, compared.get_json())
        self.assertEqual(self._files(first["version_id"]), before)
        self.assertIn("added.jpg", {item["filename"] for item in body["images"]["added"]})
        self.assertIn("extra.jpg", {item["filename"] for item in body["images"]["removed"]})
        self.assertTrue(any(item["annotation_id"] == removed["annotation_id"] for item in body["annotations"]["removed"]))
        self.assertTrue(body["annotations"]["added"])
        self.assertTrue(any(item["annotation_id"] == kept["annotation_id"] for item in body["annotations"]["geometry_changes"]))
        self.assertEqual(body["class_mapping"]["changed"], [{"class_id": 0, "a": "present", "b": "component"}])
        self.assertTrue(any(item["filename"] == "mover.jpg" for item in body["images"]["split_changes"]))
        self.assertNotEqual(body["manifest_sha256"]["a"], body["manifest_sha256"]["b"])
        self.assertTrue(body["preparation"]["available"])
        self.assertNotIn(str(self.folder), json.dumps(body))
        reverse = self.client.get(
            f"/annotation/training-dataset/versions/compare?version_a={second['version_id']}&version_b={first['version_id']}"
        ).get_json()["comparison"]
        self.assertIn("extra.jpg", {item["filename"] for item in reverse["images"]["added"]})
        self.assertIn("added.jpg", {item["filename"] for item in reverse["images"]["removed"]})
        copied = self.folder / "tools" / "tool_001" / "training_datasets" / "noid"
        shutil.copytree(self.folder / first["relative_dir"], copied)
        manifest = json.loads((copied / "dataset_manifest.json").read_text(encoding="utf-8"))
        manifest["images"][0]["image_id"] = ""
        manifest["images"][0]["annotations"][0]["annotation_id"] = ""
        (copied / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        unavailable = self.client.get(
            f"/annotation/training-dataset/versions/compare?version_a={first['version_id']}&version_b=noid"
        ).get_json()["comparison"]
        self.assertFalse(unavailable["images"]["available"])
        self.assertFalse(unavailable["annotations"]["available"])
        self.assertNotIn("added", unavailable["images"])
        self.assertEqual(self._files(first["version_id"]), before)
        self.assertEqual(self.database.read_bytes(), database_after_build)

    def test_lifecycle_history_archive_and_restore(self):
        dataset = self._dataset()
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (21, 31, 41))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (22, 32, 42))
        self._box(train["image_id"])
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        report = self._build(dataset["dataset_id"])
        version_id = report["version_id"]
        files = self._files(version_id)
        manifest = (self.folder / report["relative_dir"] / "dataset_manifest.json").read_bytes()
        for action, body in (
            ("verify", {"confirm": False}),
            ("status", {"confirm": False, "status": "verified"}),
            ("select", {"confirm": False}),
            ("archive", {"confirm": False, "reason": "Not confirmed"}),
            ("restore", {"confirm": False}),
        ):
            quiet = self.client.post(f"/annotation/training-dataset/versions/{version_id}/{action}", json=body)
            self.assertEqual(quiet.status_code, 400, quiet.get_json())
            self.assertIn("Confirm", quiet.get_json()["error"])
        self.assertEqual(self.client.get(f"/annotation/training-dataset/versions/{version_id}/verification-history").get_json()["history"], [])
        dry = self.client.get(f"/annotation/training-dataset/versions/{version_id}/verify")
        self.assertTrue(dry.get_json()["verification"]["verified"])
        self.assertEqual(self.client.get(f"/annotation/training-dataset/versions/{version_id}/verification-history").get_json()["history"], [])
        recorded = self.client.post(f"/annotation/training-dataset/versions/{version_id}/verify", json={"confirm": True})
        self.assertEqual(recorded.status_code, 200, recorded.get_json())
        self.assertEqual(recorded.get_json()["verification"]["result"], "passed")
        self.assertTrue(recorded.get_json()["verification"]["manifest_ok"])
        self.assertTrue(recorded.get_json()["verification"]["image_ok"])
        self.assertTrue(recorded.get_json()["verification"]["label_ok"])
        self.assertTrue(recorded.get_json()["verification"]["yaml_ok"])
        history = self.client.get(f"/annotation/training-dataset/versions/{version_id}/verification-history").get_json()["history"]
        self.assertEqual(len(history), 1)
        connection = sqlite3.connect(f"file:{self.management.resolve().as_posix()}?mode=ro", uri=True)
        stored = connection.execute("SELECT result FROM training_dataset_verifications").fetchall()
        connection.close()
        self.assertEqual(stored, [("passed",)])
        marked = self.client.post(
            f"/annotation/training-dataset/versions/{version_id}/status",
            json={"confirm": True, "status": "verified"},
        )
        self.assertEqual(marked.status_code, 200, marked.get_json())
        self.assertEqual(marked.get_json()["version"]["lifecycle"], "verified")
        label = self.folder / report["relative_dir"] / "labels" / "train" / "train.txt"
        original = label.read_bytes()
        label.write_bytes(b"changed\n")
        failed = self.client.post(
            f"/annotation/training-dataset/versions/{version_id}/status",
            json={"confirm": True, "status": "verified"},
        )
        self.assertEqual(failed.status_code, 400)
        self.assertEqual(
            self.client.get(f"/annotation/training-dataset/versions/{version_id}").get_json()["details"]["lifecycle"],
            "draft",
        )
        failed_history = self.client.get(f"/annotation/training-dataset/versions/{version_id}/verification-history").get_json()["history"]
        self.assertEqual(failed_history[-1]["result"], "failed")
        self.assertFalse(failed_history[-1]["label_ok"])
        label.write_bytes(original)
        restored_mark = self.client.post(
            f"/annotation/training-dataset/versions/{version_id}/status",
            json={"confirm": True, "status": "verified"},
        )
        self.assertEqual(restored_mark.status_code, 200, restored_mark.get_json())
        archived = self.client.post(
            f"/annotation/training-dataset/versions/{version_id}/archive",
            json={"confirm": True, "reason": "Kept for traceability"},
        )
        self.assertEqual(archived.status_code, 200, archived.get_json())
        self.assertEqual(archived.get_json()["version"]["lifecycle"], "archived")
        self.assertEqual(archived.get_json()["version"]["archive_reason"], "Kept for traceability")
        label.write_bytes(b"changed\n")
        blocked = self.client.post(f"/annotation/training-dataset/versions/{version_id}/restore", json={"confirm": True})
        self.assertEqual(blocked.status_code, 400)
        self.assertEqual(
            self.client.get(f"/annotation/training-dataset/versions/{version_id}").get_json()["details"]["lifecycle"],
            "archived",
        )
        label.write_bytes(original)
        restored = self.client.post(f"/annotation/training-dataset/versions/{version_id}/restore", json={"confirm": True})
        self.assertEqual(restored.status_code, 200, restored.get_json())
        self.assertEqual(restored.get_json()["version"]["lifecycle"], "verified")
        self.assertFalse(restored.get_json()["version"]["archived"])
        self.assertEqual(self._files(version_id), files)
        self.assertEqual((self.folder / report["relative_dir"] / "dataset_manifest.json").read_bytes(), manifest)
        events = self.client.get(f"/annotation/training-dataset/versions/{version_id}/audit").get_json()["events"]
        actions = {item["action"] for item in events}
        self.assertIn("generated", actions)
        self.assertIn("verified", actions)
        self.assertIn("verification_failed", actions)
        self.assertIn("archived", actions)
        self.assertIn("restored", actions)
        again = sqlite3.connect(f"file:{self.management.resolve().as_posix()}?mode=ro", uri=True)
        self.assertGreaterEqual(again.execute("SELECT COUNT(*) FROM training_dataset_audit_events").fetchone()[0], 5)
        again.close()

    def test_selection_permissions_and_concurrent_updates(self):
        dataset = self._dataset()
        train = self._image(dataset["dataset_id"], "train.jpg", "train", (31, 41, 51))
        valid = self._image(dataset["dataset_id"], "valid.jpg", "valid", (32, 42, 52))
        self._box(train["image_id"])
        self._box(valid["image_id"], cx=0.4, cy=0.4, width=0.2, height=0.2)
        first = self._build(dataset["dataset_id"])
        second_image = self._image(dataset["dataset_id"], "second.jpg", "train", (33, 43, 53))
        self._box(second_image["image_id"], cx=0.42, cy=0.42, width=0.2, height=0.2)
        second = self._build(dataset["dataset_id"])
        draft = self.client.post(
            f"/annotation/training-dataset/versions/{second['version_id']}/select",
            json={"confirm": True},
        )
        self.assertEqual(draft.status_code, 400)
        self.assertIn("Draft", draft.get_json()["error"])
        self.assertIsNone(self.client.get("/annotation/training-dataset/versions").get_json()["selected_version_id"])
        for version_id in (first["version_id"], second["version_id"]):
            marked = self.client.post(
                f"/annotation/training-dataset/versions/{version_id}/status",
                json={"confirm": True, "status": "verified"},
            )
            self.assertEqual(marked.status_code, 200, marked.get_json())
        chosen = self.client.post(
            f"/annotation/training-dataset/versions/{first['version_id']}/select",
            json={"confirm": True},
        )
        self.assertEqual(chosen.status_code, 200, chosen.get_json())
        self.assertTrue(chosen.get_json()["version"]["selected"])
        replacement = self.client.post(
            f"/annotation/training-dataset/versions/{second['version_id']}/select",
            json={"confirm": True},
        )
        self.assertEqual(replacement.status_code, 200, replacement.get_json())
        listed = self.client.get("/annotation/training-dataset/versions").get_json()
        self.assertEqual(listed["selected_version_id"], second["version_id"])
        self.assertEqual(sum(item["selected"] for item in listed["versions"]), 1)
        unconfirmed = self.client.post(
            f"/annotation/training-dataset/versions/{first['version_id']}/select",
            json={"confirm": False},
        )
        self.assertEqual(unconfirmed.status_code, 400)
        self.assertEqual(self.client.get("/annotation/training-dataset/versions").get_json()["selected_version_id"], second["version_id"])
        operator = app.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project_id})
        self.assertEqual(operator.get("/annotation/training-dataset/versions").status_code, 200)
        denied = operator.post(
            f"/annotation/training-dataset/versions/{second['version_id']}/select",
            json={"confirm": True},
        )
        self.assertEqual(denied.status_code, 403)
        self.assertIn("manage training dataset versions", denied.get_json()["error"])
        files = self._files(second["version_id"])
        manifest = (self.folder / second["relative_dir"] / "dataset_manifest.json").read_bytes()
        label = self.folder / second["relative_dir"] / "labels" / "train" / "train.txt"
        original = label.read_text(encoding="utf-8")
        label.write_text("changed\n", encoding="utf-8")
        failed = self.client.post(
            f"/annotation/training-dataset/versions/{second['version_id']}/verify",
            json={"confirm": True},
        )
        self.assertEqual(failed.status_code, 200, failed.get_json())
        self.assertEqual(failed.get_json()["verification"]["result"], "failed")
        after = self.client.get("/annotation/training-dataset/versions").get_json()
        self.assertIsNone(after["selected_version_id"])
        self.assertEqual(
            next(item["lifecycle"] for item in after["versions"] if item["version_id"] == second["version_id"]),
            "draft",
        )
        rejected = self.client.post(
            f"/annotation/training-dataset/versions/{second['version_id']}/select",
            json={"confirm": True},
        )
        self.assertEqual(rejected.status_code, 400)
        label.write_text(original, encoding="utf-8")
        self.assertEqual(
            self.client.post(
                f"/annotation/training-dataset/versions/{first['version_id']}/archive",
                json={"confirm": True, "reason": "Superseded"},
            ).status_code,
            200,
        )
        archived = self.client.post(
            f"/annotation/training-dataset/versions/{first['version_id']}/select",
            json={"confirm": True},
        )
        self.assertEqual(archived.status_code, 400)
        self.assertIn("Archived", archived.get_json()["error"])
        self.assertEqual(self._files(second["version_id"]), files)
        self.assertEqual((self.folder / second["relative_dir"] / "dataset_manifest.json").read_bytes(), manifest)
        outcomes = []
        lock = threading.Lock()

        def remember(name, call):
            try:
                value = call()
            except Exception as exc:
                value = exc
            with lock:
                outcomes.append((name, value))

        threads = [
            threading.Thread(
                target=remember,
                args=("mark", lambda: versions.mark_verified(self.folder, self.project_id, second["version_id"], "admin")),
            ),
            threading.Thread(
                target=remember,
                args=("archive", lambda: versions.archive_version(self.folder, self.project_id, second["version_id"], "admin", "Concurrent archive")),
            ),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(outcomes), 2, outcomes)
        final = versions.version_details(self.folder, self.project_id, second["version_id"])
        self.assertIn(final["lifecycle"], {"verified", "archived"})
        self.assertEqual((self.folder / second["relative_dir"] / "dataset_manifest.json").read_bytes(), manifest)
        self.assertTrue(all(not isinstance(item[1], sqlite3.OperationalError) for item in outcomes), outcomes)
        for version_id in (first["version_id"], second["version_id"]):
            current = versions.version_details(self.folder, self.project_id, version_id)
            if current["lifecycle"] == "archived":
                current = versions.restore_version(self.folder, self.project_id, version_id, "admin")
            if current["lifecycle"] != "verified":
                versions.mark_verified(self.folder, self.project_id, version_id, "admin")
        choices = []

        def choose(version_id):
            try:
                value = versions.select_version(self.folder, self.project_id, version_id, "admin")
            except Exception as exc:
                value = exc
            with lock:
                choices.append(value)

        pair = [
            threading.Thread(target=choose, args=(first["version_id"],)),
            threading.Thread(target=choose, args=(second["version_id"],)),
        ]
        for thread in pair:
            thread.start()
        for thread in pair:
            thread.join()
        self.assertTrue(all(isinstance(item, dict) for item in choices), choices)
        selected = versions.list_managed_versions(self.folder, self.project_id)["selected_version_id"]
        self.assertIn(selected, {first["version_id"], second["version_id"]})
        self.assertEqual(
            sum(item["selected"] for item in versions.list_managed_versions(self.folder, self.project_id)["versions"]),
            1,
        )
