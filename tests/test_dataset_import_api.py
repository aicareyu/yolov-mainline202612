"""Import jobs through the HTTP API, including recovery, permissions, and database upgrades."""

import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
import uuid
import zipfile
from pathlib import Path
from unittest.mock import patch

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
from annotation.importing import jobs
from annotation.migrations import SCHEMA_VERSION
from app_config import sqlite_path
from platform_jobs.runner import import_runner

HTTP = "/annotation/imports"


def picture(seed, width=40, height=20):
    buffer = io.BytesIO()
    pixels = np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype="uint8")
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def dataset_files(count=5, first=0):
    """A COCO set: one image per split folder position, one box, polygon, or mask each."""
    shapes = [{}, {"segmentation": [[4, 2, 14, 2, 14, 12]]}, {"segmentation": [[4, 2, 8, 2, 8, 12], [10, 2, 14, 2, 14, 12]]}]
    files = {f"train/{index}.png": picture(first + index) for index in range(count)}
    files["train/_annotations.coco.json"] = json.dumps({
        "images": [{"id": 100 + index, "file_name": f"{index}.png", "width": 40, "height": 20} for index in range(count)],
        "annotations": [
            {"id": 500 + index, "image_id": 100 + index, "category_id": 1 + index % 2, "bbox": [4, 2, 10, 10], **shapes[index % 3]}
            for index in range(count)
        ],
        "categories": [{"id": 0, "name": "SET", "supercategory": "none"}, {"id": 1, "name": "ABSENT", "supercategory": "SET"},
                       {"id": 2, "name": "PRESENT", "supercategory": "SET"}],
    }).encode()
    return files


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def station_rows():
    connection = sqlite3.connect(sqlite_path)
    try:
        return connection.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM detection_results").fetchone()
    finally:
        connection.close()


class ImportApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station_before = station_rows()

    @classmethod
    def tearDownClass(cls):
        if station_rows() != cls.station_before:
            raise AssertionError("station detection history changed during import tests")

    def setUp(self):
        self.client = app.app.test_client()
        self.login("admin")
        project = self.ok(self.client.post("/projects", json={"name": f"Imp{uuid.uuid4().hex[:8]}"}))["project"]
        self.project_id = project["projectId"]
        self.ok(self.client.post("/projects/open", json={"projectId": self.project_id}))
        self.folder = Path(app.projects_root) / project["name"]

    def login(self, role):
        with self.client.session_transaction() as session:
            session["username"], session["role"] = role, role

    def ok(self, response):
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()

    def refused(self, response, status):
        self.assertEqual(response.status_code, status, response.get_json())
        self.assertFalse(response.get_json()["success"])
        return response.get_json()["error"]

    def start(self, kind="zip"):
        return self.ok(self.client.post(HTTP, json={"name": "set", "source_type": kind}))["import"]["import_id"]

    def settle(self, import_id):
        self.assertTrue(import_runner.wait(import_id, 60))
        return self.ok(self.client.get(f"{HTTP}/{import_id}"))["import"]

    def checked(self, files):
        import_id = self.start()
        self.ok(self.client.put(f"{HTTP}/{import_id}/archive", data=zipped(files)))
        self.ok(self.client.post(f"{HTTP}/{import_id}/scan"))
        return self.settle(import_id)

    def confirm(self, import_id, **body):
        return self.client.post(f"{HTTP}/{import_id}/confirm", json={"confirm": True, "name": "Parts", **body})

    def query(self, sql, *values):
        connection = sqlite3.connect(self.folder / "tools" / "tool_001" / "annotations.db")
        try:
            return connection.execute(sql, values).fetchall()
        finally:
            connection.close()

    def assert_files_match_rows(self):
        paths = {row[0] for row in self.query("SELECT relative_image_path FROM images")}
        self.assertEqual({item.relative_to(self.folder).as_posix() for item in (self.folder / "tools/tool_001/images").rglob("*") if item.is_file()}, paths)
        masks = {row[0] for row in self.query("SELECT mask_relative_path FROM annotations WHERE mask_relative_path IS NOT NULL")}
        self.assertEqual({item.relative_to(self.folder).as_posix() for item in (self.folder / "tools/tool_001/masks").rglob("*") if item.is_file()}, masks)

    def test_zip_import_waits_for_confirmation_and_saves_drafts(self):
        job = self.checked(dataset_files())
        self.assertEqual((job["status"], job["issues"]), ("ready", {"error": 0, "warning": 0, "info": 0}))
        self.assertEqual(self.ok(self.client.get("/annotation/datasets"))["datasets"], [])
        self.refused(self.client.post(f"{HTTP}/{job['import_id']}/confirm", json={"name": "Parts"}), 400)
        self.ok(self.confirm(job["import_id"], description="First set"))
        done = self.settle(job["import_id"])
        self.assertEqual((done["status"], done["saved"]), ("completed", {"images": 5, "annotations": 5}))
        self.assertFalse(jobs.staging(job["import_id"]).exists())
        dataset = self.ok(self.client.get("/annotation/datasets"))["datasets"][0]
        self.assertEqual((dataset["name"], dataset["view"], dataset["status"], dataset["description"]), ("Parts", "GENERAL", "active", "First set"))
        self.assertEqual([item["class_name"] for item in dataset["classes"]], ["ABSENT", "PRESENT"])
        self.assertEqual(self.query("SELECT class_id, source_category_id FROM classes ORDER BY 1"), [(0, "1"), (1, "2")])
        self.assertEqual(self.query("SELECT DISTINCT status, source, created_by FROM annotations"), [("draft", "import", "admin")])
        self.assertEqual(self.query("SELECT DISTINCT action, actor FROM annotation_revisions"), [("imported", "admin")])
        self.assertEqual(sorted(self.query("SELECT source_annotation_id FROM annotations")), [(str(500 + i),) for i in range(5)])
        self.assertEqual(self.query("SELECT geometry_type, COUNT(*) FROM annotations GROUP BY 1"), [("box", 2), ("mask", 1), ("polygon", 2)])
        self.assertEqual(self.query("SELECT DISTINCT split FROM images"), [("train",)])
        self.assert_files_match_rows()
        self.refused(self.confirm(job["import_id"]), 409)

    def test_imported_shapes_survive_review_and_the_existing_coco_export(self):
        job = self.checked(dataset_files(3))
        self.ok(self.confirm(job["import_id"]))
        dataset_id = self.settle(job["import_id"])["dataset_id"]
        for (annotation_id,) in self.query("SELECT annotation_id FROM annotations"):
            self.ok(self.client.post(f"/annotation/annotations/{annotation_id}/accept"))
        preview = self.ok(self.client.get(f"/annotation/datasets/{dataset_id}/coco/preview"))["preview"]
        self.assertEqual(preview["exported_annotations"], 3)
        self.assertEqual({key: preview["segmentation"][key] for key in ("polygon", "rle", "bbox_only")}, {"polygon": 1, "rle": 1, "bbox_only": 1})
        self.ok(self.client.get(f"/annotation/datasets/{dataset_id}/quality"))

    def test_folder_upload_in_batches(self):
        import_id = self.start("files")
        items = list(dataset_files(3).items())
        for batch in (items[:2], items[2:], items[2:]):  # The last batch is a retry.
            job = self.ok(self.client.post(f"{HTTP}/{import_id}/files", data={
                "files": [(io.BytesIO(data), Path(name).name) for name, data in batch],
                "paths": json.dumps([f"My set/{name}" for name, _data in batch]),
            }, content_type="multipart/form-data"))["import"]
        self.assertEqual((job["uploaded_files"], job["uploaded_bytes"]), (4, sum(len(data) for _name, data in items)))
        self.ok(self.client.post(f"{HTTP}/{import_id}/scan"))
        self.assertEqual(self.settle(import_id)["summary"]["annotations"], {"found": 3, "importable": 3, "skipped": 0})

    def test_unsafe_names_and_archives_are_refused(self):
        import_id = self.start("files")
        for name in ("../../evil.png", "/evil.png", "C:\\evil.png"):
            self.refused(self.client.post(f"{HTTP}/{import_id}/files", data={
                "files": [(io.BytesIO(b"x"), "a.png")], "paths": json.dumps([name])}, content_type="multipart/form-data"), 400)
        self.refused(self.client.post(f"{HTTP}/{import_id}/scan"), 409)
        job = self.checked({"../../evil.png": picture(1)})
        self.assertEqual(job["status"], "failed")
        self.assertIn("outside the dataset", job["error"])
        self.assertEqual(list(Path(app.projects_root).rglob("evil*")), [])
        self.refused(self.confirm(job["import_id"]), 409)

    def test_image_only_import_gets_the_chosen_categories(self):
        job = self.checked({"a.png": picture(1), "b.png": picture(2)})
        self.refused(self.confirm(job["import_id"], categories=[]), 400)
        self.refused(self.confirm(job["import_id"], categories=["x" * 81]), 400)
        self.assertEqual(self.ok(self.client.get("/annotation/datasets"))["datasets"], [])
        self.ok(self.confirm(job["import_id"], categories=["clip", "bolt"], view="RHS"))
        self.settle(job["import_id"])
        dataset = self.ok(self.client.get("/annotation/datasets"))["datasets"][0]
        self.assertEqual(([c["class_name"] for c in dataset["classes"]], dataset["view"]), (["clip", "bolt"], "RHS"))
        image = self.query("SELECT image_id FROM images")[0][0]
        self.ok(self.client.post(f"/annotation/images/{image}/annotations", json={
            "class_name": "bolt", "bbox_cx": 0.5, "bbox_cy": 0.5, "bbox_width": 0.2, "bbox_height": 0.2}))

    def test_categories_can_be_renamed_combined_and_left_out(self):
        job = self.checked(dataset_files(4))
        keys = [item["category"] for item in job["summary"]["categories"]]
        self.refused(self.confirm(job["import_id"], categories=[{"category": keys[0], "include": True}]), 400)
        self.ok(self.confirm(job["import_id"], categories=[
            {"category": keys[0], "include": False}, {"category": keys[1], "include": False},
            {"category": keys[2], "include": True, "name": "OK part"}]))
        done = self.settle(job["import_id"])
        self.assertEqual(done["saved"], {"images": 4, "annotations": 2})
        issues = self.ok(self.client.get(f"{HTTP}/{job['import_id']}/issues"))["issues"]
        self.assertEqual([(i["code"], i["file"], i["affected_annotations"]) for i in issues], [("category_excluded", "ABSENT", 2)])
        self.assertEqual(self.query("SELECT DISTINCT class_name FROM annotations"), [("OK part",)])

    def test_adding_to_a_dataset_leaves_existing_images_alone(self):
        first = self.checked(dataset_files(3))
        self.ok(self.confirm(first["import_id"]))
        dataset_id = self.settle(first["import_id"])["dataset_id"]
        annotation = self.query("SELECT annotation_id FROM annotations")[0][0]
        self.ok(self.client.post(f"/annotation/annotations/{annotation}/accept"))
        before = self.query("SELECT * FROM annotations ORDER BY annotation_id")
        second = self.checked(dataset_files(5))
        self.ok(self.confirm(second["import_id"], dataset_id=dataset_id))
        done = self.settle(second["import_id"])
        self.assertEqual(done["saved"], {"images": 2, "annotations": 2})
        self.assertEqual([(c["code"], c["count"], c["affected_annotations"]) for c in done["issue_codes"]], [("already_in_dataset", 3, 3)])
        self.assertEqual(self.query("SELECT * FROM annotations WHERE import_id = ? ORDER BY annotation_id", first["import_id"]), before)
        self.assertEqual(self.query("SELECT COUNT(*) FROM classes")[0][0], 2)
        third = self.checked({"train/0.png": picture(77), "train/0.jpg": picture(78)})
        self.ok(self.confirm(third["import_id"], dataset_id=dataset_id, categories=[]))
        self.settle(third["import_id"])
        stems = [Path(row[0]).stem for row in self.query("SELECT filename FROM images")]
        self.assertEqual(len(stems), len(set(stems)))
        self.assert_files_match_rows()

    def test_a_failed_save_resumes_without_losing_or_repeating_rows(self):
        job = self.checked(dataset_files(7))
        real, calls = jobs._insert_annotation, []

        def fails_once(*args):
            calls.append(1)
            if len(calls) == 6:
                raise RuntimeError("disk trouble")
            return real(*args)

        with patch.object(jobs, "BATCH_IMAGES", 2), patch.object(jobs, "_insert_annotation", fails_once):
            self.ok(self.confirm(job["import_id"]))
            stopped = self.settle(job["import_id"])
            self.assertEqual((stopped["status"], stopped["saved"]), ("interrupted", {"images": 4, "annotations": 4}))
            self.assertNotIn("disk trouble", stopped["error"])
            self.assert_files_match_rows()
            self.refused(self.client.post(f"{HTTP}/{job['import_id']}/cancel"), 409)
            # A crash can also leave a copied image without its row.
            dataset_id = stopped["dataset_id"]
            shutil.copy(jobs.staging(job["import_id"]) / "files/train/6.png", self.folder / f"tools/tool_001/images/{dataset_id}/6.png")
            self.ok(self.client.post(f"{HTTP}/{job['import_id']}/resume"))
            done = self.settle(job["import_id"])
        self.assertEqual((done["status"], done["saved"], done["error"]), ("completed", {"images": 7, "annotations": 7}, None))
        self.assertEqual(done["issues"], {"error": 0, "warning": 0, "info": 0})
        self.assertEqual(self.query("SELECT COUNT(*) FROM annotation_revisions")[0][0], 7)
        self.assert_files_match_rows()

    def test_a_batch_ends_when_its_time_is_up(self):
        """Others can write between two batches, also when single photos take long."""
        real, batches = jobs._commit_batch, []
        with patch.object(jobs, "BATCH_SECONDS", -1), patch.object(jobs, "_commit_batch", lambda *args: batches.append(real(*args)) or batches[-1]):
            job = self.checked(dataset_files(5))
            self.ok(self.confirm(job["import_id"]))
            done = self.settle(job["import_id"])
        self.assertEqual((batches, done["status"], done["saved"]), ([1] * 5, "completed", {"images": 5, "annotations": 5}))
        self.assertEqual(done["progress"], {"done": 5, "total": 5})
        self.assert_files_match_rows()

    def test_work_left_by_a_stopped_application_can_be_resumed(self):
        job = self.checked(dataset_files(2))
        path = self.folder / "tools" / "tool_001" / "annotations.db"
        for beat, expected in ((time.time(), "scanning"), (time.time() - 1000, "interrupted")):
            connection = sqlite3.connect(path)
            connection.execute("UPDATE import_jobs SET status = 'scanning', stage = 'scan', owner = 'old', heartbeat_at = ?", (beat,))
            connection.commit()
            connection.close()
            self.assertEqual(self.ok(self.client.get(HTTP))["imports"][0]["status"], expected)
        self.ok(self.client.post(f"{HTTP}/{job['import_id']}/resume"))
        self.assertEqual(self.settle(job["import_id"])["status"], "ready")

    def test_a_moved_project_is_not_recreated(self):
        job = self.checked(dataset_files(2))
        worker = jobs._Worker(self.folder, self.project_id, job["import_id"], "importing", "commit")
        moved = self.folder.with_name("Moved" + uuid.uuid4().hex[:6])
        self.folder.rename(moved)
        try:
            with self.assertRaises(jobs._Stopped):
                worker.flush()
            self.assertFalse(self.folder.exists())
        finally:
            moved.rename(self.folder)

    def test_cancel_removes_only_the_upload(self):
        job = self.checked(dataset_files(2))
        self.assertTrue(jobs.staging(job["import_id"]).is_dir())
        self.assertEqual(self.ok(self.client.post(f"{HTTP}/{job['import_id']}/cancel"))["import"]["status"], "cancelled")
        self.assertFalse(jobs.staging(job["import_id"]).exists())
        self.refused(self.confirm(job["import_id"]), 409)

    def test_permissions_and_project_isolation(self):
        job = self.checked(dataset_files(2))
        self.login("operator")
        self.ok(self.client.get(f"{HTTP}/{job['import_id']}"))
        self.refused(self.client.post(HTTP, json={"source_type": "zip"}), 403)
        self.refused(self.client.put(f"{HTTP}/{job['import_id']}/archive", data=b"x"), 403)
        for action in ("scan", "confirm", "cancel", "resume"):
            self.refused(self.client.post(f"{HTTP}/{job['import_id']}/{action}", json={}), 403)
        self.login("admin")
        other = self.ok(self.client.post("/projects", json={"name": f"Oth{uuid.uuid4().hex[:8]}"}))["project"]
        self.ok(self.client.post("/projects/open", json={"projectId": other["projectId"]}))
        self.refused(self.client.get(f"{HTTP}/{job['import_id']}"), 404)
        self.refused(self.client.get(f"{HTTP}/{job['import_id']}/issues.csv"), 404)
        self.assertEqual(app.app.test_client().get(HTTP).status_code, 401)

    def test_upload_limit_and_report_download(self):
        import_id = self.start()
        with patch.dict(os.environ, {"AIE_IMPORT_MAX_UPLOAD_MB": "1"}):
            self.refused(self.client.put(f"{HTTP}/{import_id}/archive", data=b"x" * (1024 * 1024 + 1)), 413)
        job = self.checked({"a.png": picture(1), "=cmd().gif": b"x"})
        report = self.client.get(f"{HTTP}/{job['import_id']}/issues.csv")
        self.assertIn("text/csv", report.content_type)
        self.assertIn("'=cmd().gif", report.get_data(as_text=True))

    def test_the_platform_page_and_station_page_load(self):
        self.assertEqual(self.client.get("/platform").status_code, 200)
        self.assertIn(b"/platform", self.client.get("/station").data)


class MigrationTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="migrate-")
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name) / "project"
        self.path = self.folder / "tools" / "tool_001" / "annotations.db"
        self.path.parent.mkdir(parents=True)

    def contents(self, columns=None):
        connection = sqlite3.connect(self.path)
        try:
            found = {}
            for (table,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall():
                names = [row[1] for row in connection.execute(f"PRAGMA table_info({table})")] if columns is None else columns.get(table)
                if names:
                    found[table] = (names, connection.execute(f"SELECT {', '.join(names)} FROM {table}").fetchall())
            return found
        finally:
            connection.close()

    def upgrade(self):
        before = self.contents()
        store._connect(self.folder).close()
        self.assertEqual(self.contents({table: names for table, (names, _rows) in before.items()}), before)
        connection = sqlite3.connect(self.path)
        self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
        self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        connection.close()
        return before

    def test_copies_of_the_pilot_databases_keep_every_row(self):
        sources = [item for item in (ROOT / "projects").glob("*/tools/tool_001/annotations.db")]
        if not sources:
            self.skipTest("No local project databases are present.")
        for source in sources:
            with self.subTest(source.parents[2].name):
                shutil.rmtree(self.folder / "backups", ignore_errors=True)
                origin = sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)
                self.path.unlink(missing_ok=True)
                copy = sqlite3.connect(self.path)
                origin.backup(copy)
                started_at = copy.execute("PRAGMA user_version").fetchone()[0]
                copy.close()
                origin.close()
                before = self.upgrade()
                self.assertTrue(before["images"][1])
                backups = list((self.folder / "backups").glob("*.db"))
                self.assertEqual(len(backups), 1 if started_at < SCHEMA_VERSION else 0)

    def old_database(self):
        connection = sqlite3.connect(self.path)
        store._ensure_schema(connection)
        connection.execute("INSERT INTO datasets VALUES ('d', 'p', 'old', 'RHS', 't', 't')")
        connection.commit()
        connection.close()

    def test_backup_is_made_once_and_holds_the_old_schema(self):
        self.old_database()
        before = self.upgrade()
        store._connect(self.folder).close()
        backups = list((self.folder / "backups").iterdir())
        self.assertEqual(len(backups), 1)
        self.path = backups[0]
        self.assertEqual(self.contents(), before)

    def test_a_failed_upgrade_changes_nothing(self):
        self.old_database()
        before = self.contents()
        with patch("annotation.migrations._V1_STATEMENTS", ("CREATE TABLE broken (",)), self.assertRaises(sqlite3.OperationalError):
            store._connect(self.folder)
        self.assertEqual(self.contents(), before)

    def test_new_databases_need_no_backup_and_newer_ones_are_refused(self):
        store._connect(self.folder).close()
        self.assertFalse((self.folder / "backups").exists())
        connection = sqlite3.connect(self.path)
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        connection.close()
        with self.assertRaises(store.AnnotationError) as caught:
            store._connect(self.folder)
        self.assertEqual(caught.exception.status, 409)


if __name__ == "__main__":
    unittest.main()
