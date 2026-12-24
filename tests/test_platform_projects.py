"""Project copies, settings and full backups, and the station-wide dashboard index."""

import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import uuid
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "app" not in sys.modules:
    os.environ["AIE_PROJECTS_ROOT"] = tempfile.mkdtemp(prefix="ann-projects-")
    os.environ["AIE_CAMERA_SIM_ROOT"] = tempfile.mkdtemp(prefix="ann-sim-")

import app
from annotation import store
from annotation.coco_master import list_masters, publish_master, verify_master
from annotation.training_dataset_builder import build_dataset, list_versions, verify_version
from platform_index.index import PlatformIndex
from platform_jobs.runner import import_runner
from project_mgmt import service


def picture(seed):
    buffer = io.BytesIO()
    pixels = np.random.default_rng(seed).integers(0, 255, (60, 80, 3), dtype="uint8")
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


class ProjectCase(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.login("admin")
        self.name = f"Prj{uuid.uuid4().hex[:8]}"
        self.project_id = self.ok(self.client.post("/projects", json={"name": self.name}))["project"]["projectId"]
        self.ok(self.client.post("/projects/open", json={"projectId": self.project_id}))
        self.folder = Path(app.projects_root) / self.name
        self.dataset = store.create_dataset(self.folder, self.project_id, "Main", "RHS")["dataset_id"]
        self.images = []
        for index, split in enumerate(("train", "valid", "test")):
            image = store.register_image(self.folder, self.project_id, self.dataset, f"p{index}.png", picture(index), split)["image_id"]
            row = store.create_annotation(self.folder, self.project_id, image, {
                "class_name": "present", "bbox_cx": .5, "bbox_cy": .5, "bbox_width": .2, "bbox_height": .2})
            store.accept_annotation(self.folder, self.project_id, row["annotation_id"])
            self.images.append(image)

    def tearDown(self):
        self.login("admin")
        self.client.post("/projects/close", json={"discard": True})

    def login(self, role):
        with self.client.session_transaction() as session:
            session["username"], session["role"] = role, role

    def ok(self, response, status=200):
        self.assertEqual(response.status_code, status, response.get_json())
        return response.get_json()

    def path(self, project_id):
        return service._project_folder(project_id)


class CopyTests(ProjectCase):
    def check_copy(self, project_id):
        """The copy lists its datasets, and its published versions still pass the integrity check."""
        folder = self.path(project_id)
        datasets = store.list_datasets(folder, project_id)
        self.assertEqual([item["name"] for item in datasets], ["Main"])
        self.assertEqual(len(store.list_images(folder, project_id, self.dataset)), 3)
        master = list_masters(folder, project_id)["versions"][0]
        self.assertEqual(verify_master(folder, project_id, master["version_id"])["problems"], [])
        self.assertEqual(verify_version(folder, project_id, list_versions(folder, project_id)[0]["version_id"])["problems"], [])
        return master

    def test_copied_project_keeps_datasets_and_valid_versions(self):
        version = publish_master(self.folder, self.project_id, self.dataset, "admin", "v1")
        build_dataset(self.folder, self.project_id, self.name, self.dataset, "admin")
        before = {path.relative_to(self.folder): path.read_bytes() for path in self.folder.rglob("*") if path.is_file()}
        copy = self.ok(self.client.post("/projects/duplicate", json={"projectId": self.project_id, "name": f"{self.name}-copy"}))["project"]
        copied = self.check_copy(copy["projectId"])
        self.assertNotEqual(copied["manifest_sha256"], version["manifest_sha256"])
        self.assertEqual({path.relative_to(self.folder): path.read_bytes() for path in self.folder.rglob("*") if path.is_file()}, before)
        folder = self.path(copy["projectId"])
        leftovers = [path.name for path in (folder / "tools").rglob("*") if path.is_file() and self.project_id.encode() in path.read_bytes()
                     and path.suffix != ".db"]
        self.assertEqual(leftovers, [])

    def test_a_damaged_version_is_still_reported_in_the_copy(self):
        version = publish_master(self.folder, self.project_id, self.dataset, "admin", "v1")
        manifest = self.folder / version["relative_dir"] / "master_manifest.json"
        document = json.loads(manifest.read_text())
        document["image_count"] = 99
        manifest.write_text(json.dumps(document))
        copy = self.ok(self.client.post("/projects/duplicate", json={"projectId": self.project_id, "name": f"{self.name}-copy"}))["project"]
        self.assertFalse(verify_master(self.path(copy["projectId"]), copy["projectId"], version["version_id"])["verified"])

    def test_a_package_imported_under_a_new_name_keeps_its_datasets(self):
        publish_master(self.folder, self.project_id, self.dataset, "admin", "v1")
        build_dataset(self.folder, self.project_id, self.name, self.dataset, "admin")
        response = self.client.post("/projects/export", json={"projectId": self.project_id, "include": {"images": True, "labels": True, "models": True}})
        self.assertEqual(response.status_code, 200)
        imported = self.ok(self.client.post("/projects/import", data={"file": (io.BytesIO(response.data), "a.aiepkg"), "name": f"{self.name}-new"}))
        self.check_copy(imported["project"]["projectId"])

    def test_waiting_imports_stay_with_the_original(self):
        started = self.ok(self.client.post("/annotation/imports", json={"name": "x", "source_type": "zip"}))["import"]["import_id"]
        copy = self.ok(self.client.post("/projects/duplicate", json={"projectId": self.project_id, "name": f"{self.name}-copy"}))["project"]
        with closing(sqlite3.connect(self.path(copy["projectId"]) / "tools/tool_001/annotations.db")) as connection:
            self.assertEqual(connection.execute("SELECT status FROM import_jobs").fetchall(), [("cancelled",)])
        self.assertEqual(self.ok(self.client.get(f"/annotation/imports/{started}"))["import"]["status"], "uploading")


class BackupTests(ProjectCase):
    def names(self, path):
        with zipfile.ZipFile(path) as archive:
            self.assertIsNone(archive.testzip())
            return set(archive.namelist())

    def full(self):
        self.ok(self.client.post("/projects/backups", json={"projectId": self.project_id}))
        self.assertTrue(import_runner.wait(f"backup:{self.project_id}", 30))
        return next(path for path in service._backups(self.folder) if path.stem.endswith("_full"))

    def close(self):
        self.ok(self.client.post("/projects/close", json={"discard": True}))

    def accepted(self):
        return sum(item["accepted_count"] for item in store.list_images(self.folder, self.project_id, self.dataset))

    def test_a_save_backs_up_records_and_a_full_backup_everything(self):
        publish_master(self.folder, self.project_id, self.dataset, "admin", "v1")
        self.ok(self.client.post("/projects/save"))
        saved = self.names(service._backups(self.folder)[0])
        self.assertLessEqual({"project.aieproj", "tools/tool_001/annotations.db", "results/results.db",
                              f"tools/tool_001/labels/{self.dataset}/p0.txt"}, saved)
        self.assertFalse([name for name in saved if "/images/" in name or "coco_masters" in name])
        everything = {path.relative_to(self.folder).as_posix() for path in self.folder.rglob("*")
                      if path.is_file() and path.relative_to(self.folder).parts[0] not in ("backups", ".lock")}
        self.assertEqual(self.names(self.full()), everything)
        self.assertFalse(list((self.folder / "backups").glob("*.tmp")))

    def test_only_automatic_backups_are_trimmed(self):
        full = self.full()
        old = self.folder / "backups" / f"{self.name}_2026-01-01_000000.zip"  # Made before this version.
        shutil.copy(full, old)
        os.utime(old, (1, 1)); os.utime(full, (2, 2))
        for index in range(14):
            extra = self.folder / "backups" / f"{self.name}_2026-01-02_0000{index:02}_settings.zip"
            extra.write_bytes(b"x")
            os.utime(extra, (10 + index, 10 + index))
        self.ok(self.client.post("/projects/save"))
        self.assertTrue(old.is_file() and full.is_file())
        self.assertEqual(sum(path.stem.endswith("_settings") for path in service._backups(self.folder)), 10)

    def test_restore_returns_records_and_fills_missing_images(self):
        full = self.full()
        self.ok(self.client.post("/projects/save"))
        os.utime(full, (2, 2))
        store.delete_annotation(self.folder, self.project_id, store.list_annotations(self.folder, self.project_id, self.images[0])[0]["annotation_id"])
        image = store.image_file(self.folder, self.project_id, self.images[1])
        original = image.read_bytes()
        image.unlink()
        self.assertEqual(self.accepted(), 2)
        self.ok(self.client.post("/projects/recover", json={"projectId": self.project_id}), 409)
        self.close()
        self.ok(self.client.post("/projects/recover", json={"projectId": self.project_id}))
        self.assertEqual(self.accepted(), 3)
        self.assertEqual(image.read_bytes(), original)
        # The state before the restore was saved, and restoring it brings the deletion back.
        listed = self.ok(self.client.get(f"/projects/backups?projectId={self.project_id}"))["backups"]
        before = next(item["name"] for item in listed if item["kind"] == "before-restore")
        self.ok(self.client.post("/projects/recover", json={"projectId": self.project_id, "backup": before}))
        self.assertEqual(self.accepted(), 2)

    def test_backup_names_and_roles_are_checked(self):
        self.full()
        self.close()
        for name in ("../../project.aieproj", "nope.zip", "", 5):
            self.ok(self.client.post("/projects/recover", json={"projectId": self.project_id, "backup": name}), 404)
        self.login("operator")
        self.ok(self.client.get(f"/projects/backups?projectId={self.project_id}"), 403)
        self.ok(self.client.post("/projects/backups", json={"projectId": self.project_id}), 403)
        self.login("admin")
        self.ok(self.client.get("/projects/backups?projectId=nope"), 404)


class IndexTests(ProjectCase):
    def overview(self):
        return self.ok(self.client.get("/platform/overview"))

    def mine(self, overview):
        return next(item for item in overview["projects"] if item["project_id"] == self.project_id)

    def test_counts_follow_the_project(self):
        first = self.overview()
        self.assertEqual(self.mine(first)["counts"], {"datasets": 1, "images": 3, "annotated_images": 3, "pending_annotations": 0, "correction_images": 0,
                                                      "training_jobs": 0, "active_training_jobs": 0, "models": 0})
        store.create_annotation(self.folder, self.project_id, self.images[0], {
            "class_name": "present", "bbox_cx": .5, "bbox_cy": .5, "bbox_width": .1, "bbox_height": .1})
        self.ok(self.client.post(f"/annotation/datasets/{self.dataset}/images/remove", json={"image_ids": [self.images[2]]}))
        second = self.overview()
        self.assertEqual((self.mine(second)["counts"]["images"], self.mine(second)["counts"]["pending_annotations"]), (2, 1))
        self.assertEqual(second["totals"]["images"], sum(item["counts"]["images"] for item in second["projects"]))
        recent = [item for item in second["activity"] if item["project"] == self.name]
        self.assertIn(("images_removed", "admin"), [(item["action"], item["actor"]) for item in recent])
        self.ok(self.client.delete(f"/annotation/datasets/{self.dataset}"))
        self.assertEqual(self.mine(self.overview())["counts"]["datasets"], 0)

    def test_reading_needs_a_login_and_never_upgrades_a_project(self):
        path = self.folder / "tools/tool_001/annotations.db"
        path.unlink()
        with closing(sqlite3.connect(path)) as connection:
            connection.row_factory = sqlite3.Row
            store._ensure_schema(connection)
            connection.execute("INSERT INTO datasets VALUES ('d', ?, 'old', 'RHS', 't', 't')", (self.project_id,))
            connection.commit()
        content = path.read_bytes()
        self.assertEqual(self.mine(self.overview())["counts"]["datasets"], 1)
        path.write_bytes(b"not a database" * 100)
        broken = self.mine(self.overview())
        self.assertFalse(broken["available"])
        path.write_bytes(content)
        self.assertTrue(self.mine(self.overview())["available"])
        self.assertEqual(path.read_bytes(), content)
        self.assertEqual(app.app.test_client().get("/platform/overview").status_code, 401)

    def test_overview_works_when_the_store_fails(self):
        def broken():
            raise RuntimeError("no server")

        overview = PlatformIndex(broken, lambda _connection: None, lambda: True).overview()
        self.assertEqual(self.mine(overview)["counts"]["images"], 3)

    def test_index_in_postgresql(self):
        tools = sorted(Path("/usr/lib/postgresql").glob("*/bin/initdb"))
        if not tools:
            self.skipTest("PostgreSQL server programs are not installed.")
        import psycopg2

        programs = tools[-1].parent
        area = Path(tempfile.mkdtemp(prefix="pg-", dir="/tmp"))  # A socket path must be short.
        subprocess.run([programs / "initdb", "-D", area / "data", "-A", "trust", "-U", "test", "--no-sync"], check=True, capture_output=True)
        subprocess.run([programs / "pg_ctl", "-D", area / "data", "-w", "-l", area / "log", "-o", f"-c listen_addresses='' -k {area}", "start"],
                       check=True, capture_output=True)
        try:
            opened, returned = [], []

            def connect():
                opened.append(psycopg2.connect(host=str(area), user="test", dbname="postgres"))
                return opened[-1]

            index = PlatformIndex(connect, lambda connection: (returned.append(connection), connection.close()), lambda: True)
            first = index.overview()
            self.assertEqual(first, index.overview())
            store.create_annotation(self.folder, self.project_id, self.images[0], {
                "class_name": "present", "bbox_cx": .5, "bbox_cy": .5, "bbox_width": .1, "bbox_height": .1})
            self.assertEqual(self.mine(index.overview())["counts"]["pending_annotations"], 1)
            self.assertEqual(opened, returned)
            with closing(connect()) as connection, connection.cursor() as cursor:
                cursor.execute("SELECT summary_json FROM platform_project_index WHERE project_id = %s", (self.project_id,))
                self.assertEqual(json.loads(cursor.fetchone()[0])["counts"]["pending_annotations"], 1)
        finally:
            subprocess.run([programs / "pg_ctl", "-D", area / "data", "-w", "-m", "immediate", "stop"], check=True, capture_output=True)
            shutil.rmtree(area)


if __name__ == "__main__":
    unittest.main()
