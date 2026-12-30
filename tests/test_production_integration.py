"""The active project model at the station, the new-part routes, and the whole way from import to inspection."""

import csv
import io
import shutil
import sqlite3
import sys
import tempfile
import unittest
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import app as station
import new_part_workflow
import test_model_evaluation as model_tests
import test_training_runs as run_tests
from runtime import dfine_torch, project_model
from training import packages
from training.models import expected
from training.backends import dfine
from training.process import evaluate

PHOTOS = model_tests.PHOTOS
MODELS = model_tests.MODELS
READY = dfine_torch.weights_ready() and PHOTOS.is_dir()


class NewPartRouteTests(unittest.TestCase):
    BODY = {"camera_view": "LHS", "part_id": "new_part_001", "image": "a.jpg", "boxes": [], "name": "bolt", "status": "approved"}
    ROUTES = (("GET", "status"), ("POST", "upload"), ("POST", "train"), ("POST", "update_model"), ("GET", "session"), ("GET", "media/lhs/new_part_001/a.jpg"),
              ("POST", "class"), ("POST", "approve_all"), ("GET", "boxes"), ("POST", "boxes"), ("POST", "verify"))

    def setUp(self):
        self.place = Path(tempfile.mkdtemp(prefix="newpart-"))
        self.addCleanup(shutil.rmtree, self.place, True)
        for name, folder in (("NEW_PART_ROOT", "parts"), ("WS_DIR", "ws"), ("ARCHIVE_DIR", "archive"), ("WORKSPACE", "."), ("REGISTRY_FILE", "registry.json"),
                             ("STATE_FILE", "state.json")):
            item = patch.object(new_part_workflow, name, str(self.place / folder))
            item.start()
            self.addCleanup(item.stop)
        self.client = station.app.test_client()
        self.client.post("/auth/login", json={"username": "operator", "password": "operator123"})

    def files(self):
        return sorted(str(path.relative_to(self.place)) for path in self.place.rglob("*"))

    def test_every_route_needs_a_login(self):
        known = {(method, rule.rule) for rule in station.app.url_map.iter_rules() if rule.rule.startswith("/new_part/") for method in rule.methods & {"GET", "POST"}}
        self.assertEqual(len(known), len(self.ROUTES))  # A new route belongs in this list.
        guest = station.app.test_client()
        for method, route in (*self.ROUTES, ("POST", "../models/rollback")):
            path = "/models/rollback" if "rollback" in route else f"/new_part/{route}"
            answer = guest.open(path, method=method, json=self.BODY if method == "POST" else None)
            self.assertEqual(answer.status_code, 401, path)
        self.assertEqual(self.files(), [])

    def test_names_cannot_lead_to_another_folder(self):
        for wrong in ({"part_id": "../../out"}, {"part_id": ".."}, {"part_id": "/tmp/out"}, {"part_id": "a\\b"}, {"part_id": "a\0b"}, {"camera_view": "../lhs"},
                      {"camera_view": "GENERAL"}):
            for method, route in self.ROUTES:
                if route in ("train", "upload", "update_model") or route.startswith("media"):
                    continue
                values = {**self.BODY, **wrong}
                answer = self.client.open(f"/new_part/{route}", method=method, **({"json": values} if method == "POST" else {"query_string": {
                    key: values[key] for key in ("camera_view", "part_id", "image")}}))
                self.assertFalse(answer.get_json()["success"], (route, wrong))
        for image in ("../../out.jpg", "/tmp/out.jpg", "..", "a\\b.jpg"):
            self.assertFalse(self.client.post("/new_part/boxes", json={**self.BODY, "image": image}).get_json()["success"], image)
            self.assertFalse(self.client.get("/new_part/boxes", query_string={**self.BODY, "image": image, "boxes": ""}).get_json()["success"], image)
        for route in ("/new_part/update_model", "/models/rollback"):
            self.assertFalse(self.client.post(route, json={"camera_view": "../lhs"}).get_json()["success"])
        self.assertIn(self.client.get("/new_part/media/lhs/%2e%2e/a.jpg").status_code, (400, 404))
        self.assertFalse(self.client.post("/new_part/upload", data={"camera_view": "LHS", "part_id": "../../out", "file": (io.BytesIO(b"x"), "a.jpg")}).get_json()["success"])
        self.assertEqual([name for name in self.files() if "out" in name or "GENERAL".lower() in name], [])

    def test_ordinary_parts_work_as_before(self):
        for part in ("new_part_001", "Bolt M8 (left)", "Teil-ü"):
            values = {"camera_view": "LHS", "part_id": part}
            photos = Path(new_part_workflow.staging_dir("LHS", part)) / "images"
            (photos / "a.jpg").write_bytes(b"photo")
            box = {"class_id": 0, "cx": .5, "cy": .5, "w": .1, "h": .1}
            self.assertTrue(self.client.post("/new_part/class", json={**values, "name": "bolt"}).get_json()["success"])
            self.assertTrue(self.client.post("/new_part/boxes", json={**values, "image": "a.jpg", "boxes": [box]}).get_json()["success"])
            self.assertEqual(self.client.get("/new_part/boxes", query_string={**values, "image": "a.jpg"}).get_json()["boxes"], [box])
            self.assertTrue(self.client.post("/new_part/verify", json={**values, "image": "a.jpg", "status": "approved"}).get_json()["success"])
            self.assertEqual(self.client.get("/new_part/session", query_string=values).get_json()["approved"], 1)
            self.assertEqual(self.client.get("/new_part/status", query_string=values).get_json()["staged_images"], 1)
            self.assertEqual(self.client.get(f"/new_part/media/LHS/{part}/a.jpg").data, b"photo")


class OlderRouteTests(unittest.TestCase):
    def test_the_history_can_be_read_from_sqlite(self):
        place = Path(tempfile.mkdtemp(prefix="history-"))
        self.addCleanup(shutil.rmtree, place, True)
        database = str(place / "history.db")
        with sqlite3.connect(database) as conn:
            conn.execute("""CREATE TABLE detection_results (id INTEGER PRIMARY KEY, image_name TEXT, image_path TEXT,
                detection_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP, total_detections INTEGER, present_count INTEGER,
                missing_count INTEGER, image_resolution TEXT, yolo_image_size INTEGER, confidence_scores TEXT, detection_details TEXT)""")
            conn.executemany("INSERT INTO detection_results VALUES (?, ?, 'uploads/x.jpg', ?, 7, 6, 1, '1280', 1280, '[0.9]', NULL)",
                             [(1, "old.jpg", "2020-01-02 23:30:00"), (2, "new.jpg", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))])
        local = datetime(2020, 1, 2, 23, 30, tzinfo=timezone.utc).astimezone()
        client = station.app.test_client()
        client.post("/auth/login", json={"username": "operator", "password": "operator123"})
        with patch.object(station, "use_sqlite", True), patch.object(station, "sqlite_db_path", database):
            history = client.get("/get_detection_history").get_json()
            self.assertEqual([row["image_name"] for row in history["history"]], ["new.jpg", "old.jpg"], history)
            self.assertEqual(history["history"][1]["timestamp"], local.strftime("%Y-%m-%dT%H:%M:%S"))
            answer = client.get("/download_history_csv")
            self.assertEqual(answer.mimetype, "text/csv", answer.data)
            rows = list(csv.reader(io.StringIO(answer.get_data(as_text=True))))
            self.assertEqual(rows[2], ["1", "old.jpg", local.strftime("%Y-%m-%dT%H:%M:%S"), "7", "6", "1", "1280", local.strftime("%Y-%m-%d"), local.strftime("%H:%M:%S")])
            details = client.get("/get_detection_details/1").get_json()["details"]
            self.assertEqual((details["confidence_scores"], details["detection_details"]), ([.9], []))
            stats = client.get("/get_detection_stats").get_json()
            self.assertEqual((stats["stats"]["total_images"], stats["recent_activity"][0]["images_processed"], len(stats["recent_activity"])), (2, 1, 1), stats)

    def test_clearing_and_training_uploads_need_a_login(self):
        place = Path(tempfile.mkdtemp(prefix="older-"))
        self.addCleanup(shutil.rmtree, place, True)
        result = place / "results" / "exp" / "a.jpg"
        result.parent.mkdir(parents=True)
        result.write_bytes(b"x")
        database, imported = MagicMock(), MagicMock(return_value={"success": False, "error": "Not a dataset"})
        user = station.app.test_client()
        user.post("/auth/login", json={"username": "operator", "password": "operator123"})

        def upload():
            return {"data": {"camera_view": "LHS", "file": (io.BytesIO(b"x"), "a.zip")}}

        with patch.dict(station.app.config, {"RESULTS_FOLDER": str(place / "results"), "INCOMING_FOLDER": str(place / "incoming")}), \
                patch.object(station, "get_db_connection", database), patch.object(station, "return_db_connection"), \
                patch.object(station, "import_roboflow_zip", imported):
            guest = station.app.test_client()
            for path, body in (("/clear_detection_history", {}), ("/clear_results", {}), ("/upload_training_zip", upload())):
                answer = guest.post(path, **body)
                self.assertEqual((answer.status_code, answer.get_json()["success"]), (401, False), path)
            self.assertTrue(result.exists())
            self.assertFalse(database.called or imported.called or (place / "incoming").exists())
            database.return_value.cursor.return_value.rowcount = 2
            self.assertIn("Cleared 2", user.post("/clear_detection_history").get_json()["message"])
            self.assertTrue(user.post("/clear_results").get_json()["success"])
            self.assertFalse(result.exists())
            self.assertEqual(user.post("/upload_training_zip", **upload()).get_json()["error"], "Not a dataset")


    def test_annotated_images_need_a_login_and_a_known_view(self):
        import dataset_importer

        place = Path(tempfile.mkdtemp(prefix="annotated-"))
        self.addCleanup(shutil.rmtree, place, True)
        user = station.app.test_client()
        user.post("/auth/login", json={"username": "operator", "password": "operator123"})

        def send(client, view):
            return client.post("/upload_annotated_image", data={"camera_view": view, "image": (io.BytesIO(b"photo"), "a.jpg"), "label": (io.BytesIO(b"0 .5 .5 .1 .1"), "a.txt")})

        def files():
            return sorted(path.relative_to(place).as_posix() for path in place.rglob("*") if path.is_file())

        with patch.dict(station.app.config, {"INCOMING_FOLDER": str(place / "work" / "incoming")}), \
                patch.object(dataset_importer, "DATASETS_DIR", str(place / "work" / "datasets")):
            self.assertEqual(send(station.app.test_client(), "LHS").status_code, 401)
            for view in ("../../out", str(place / "out"), "GENERAL", ""):
                self.assertFalse(send(user, view).get_json()["success"], view)
            self.assertEqual(files(), [])
            self.assertTrue(send(user, "lhs").get_json()["success"])
        added = [name for name in files() if name.startswith("work/datasets/lhs/train/")]
        self.assertEqual([Path(name).suffix for name in added], [".jpg", ".txt"])


@unittest.skipUnless(READY, "No station model or photos")
class StationModelTests(model_tests.ModelCase):
    def setUp(self):
        super().setUp()
        project_model._engines.clear()
        self.photo = f"integration-{uuid.uuid4().hex}.jpg"
        path = Path(station.app.config["UPLOAD_FOLDER"]) / self.photo
        shutil.copyfile(next(iter(sorted(PHOTOS.rglob("*.jpg")))), path)
        self.addCleanup(path.unlink, True)

    def inspect(self, client=None, route="/detect_dfine", **more):
        return (client or self.client).post(route, json={"filename": self.photo, "camera_view": "LHS", **more}).get_json()

    def package(self, name, classes=("ABSENT", "PRESENT"), path=None, family=dfine.TRAINER, architecture="dfine_s", size=(640, 640)):
        return packages._add(self.folder, self.project["projectId"], "admin", path or dfine_torch.DFINE_WEIGHTS, name, {
            "classes": [{"class_id": index, "class_name": label} for index, label in enumerate(classes)], "size": size, "trainer_id": family,
            "created_at": "2026-12-24T00:00:00+00:00", "source": {"kind": "station", "architecture": architecture}})["model"]

    def parts(self, answer):
        self.assertTrue(answer["success"], answer)
        return [(item["class"], round(item["confidence"], 3), [round(place, 3) for place in item["bbox"]]) for item in answer["detections"]]

    def test_the_active_model_inspects(self):
        before = self.inspect()
        self.assertEqual((before["model_source"], before["model_name"], before["model_id"]), ("station", "best_stg1.pth", None))
        own = self.parts(before)
        self.assertTrue(own)
        same, turned = self.package("Same"), self.package("Turned", ("present", "Absent"))
        self.assertEqual(self.inspect()["model_source"], "station")  # Registered is not active.
        self.choose(same)
        for route in ("/detect_dfine", "/analyze_dfine"):
            now = self.inspect(route=route)
            self.assertEqual((now["model_source"], now["model_name"], now["model_id"], now["model_path"]), ("project", "Same, version 1", same["model_id"], same["artifact"]))
            self.assertEqual((self.parts(now), now["verdict"], now["storage"]), (own, before["verdict"], "none"))
        # The categories of the model count, in its own order.
        self.choose(turned)
        now = self.inspect()
        self.assertEqual([part[0] for part in self.parts(now)], ["Missing" if part[0] == "Present" else "Present" for part in own])
        self.assertEqual(now["verdict"], "NG" if any(part[0] == "Present" for part in own) else "OK")
        self.choose(same, "rollback")
        self.assertEqual(self.inspect()["model_id"], same["model_id"])
        self.choose(same, "deactivate")
        again = self.inspect()
        self.assertEqual((again["model_source"], self.parts(again)), ("station", own))

    def expect(self, view, places, reach=0.05, frame="R1"):
        """Sets what `view` must show. The photos of the import have other parts than the station photo."""
        found = {"image_id": "x", "photo": "a.jpg", "width": 640, "height": 640, "places": places}
        with patch.object(expected, "places_of", return_value=found):
            self.send(f"/training/expected-parts/{view}/{frame}", {"confirm": True, "image_id": "x", "reach": reach})

    def test_a_part_that_is_not_found_makes_the_photo_ng(self):
        own = self.inspect()
        self.assertIsNone(own["expected_parts"])
        model = self.package("Same")
        self.choose(model)
        engine = next(iter(project_model._engines.values()))
        seen = [{"class_id": 1, "class_name": "PRESENT", "class": "Present", "confidence": .9, "bbox": [x, .5, .05, .05]} for x in (.2, .6)]
        places = [{"name": "PRESENT", "box": [x, .5, .05, .05]} for x in (.21, .6, .9)]
        with patch.object(engine, "predict", side_effect=lambda *_args, **_more: [dict(item) for item in seen]):
            free = self.inspect()
            self.assertEqual((free["verdict"], free["expected_parts"]), ("OK", {"checked": False, "frame": None, "not_found": []}))
            self.expect("LHS", places)
            for route in ("/detect_dfine", "/analyze_dfine"):
                bad = self.inspect(route=route)
                self.assertEqual((bad["verdict"], bad["expected_parts"]), ("NG", {"checked": True, "frame": "R1", "not_found": [[.9, .5, .05, .05]]}))
                self.assertEqual((bad["counts"]["Missing"], bad["counts"]["Present"], bad["total_detections"]), (1, 2, 2))
                self.assertEqual(([item["name"] for item in bad["missing_parts"]], bad["identified_parts"][-1]["status"]), (["Expected part not found"], "Missing"))
                self.assertNotEqual(bad["detected_image"], free["detected_image"])
            self.assertEqual(self.inspect(camera_view="TOP")["verdict"], "OK")  # Each camera has its own setting.
            self.expect("LHS", places[:2])
            good = self.inspect()
            self.assertEqual((good["verdict"], good["expected_parts"], good["missing_parts"]), ("OK", {"checked": True, "frame": "R1", "not_found": []}, []))
            # The other frame has its parts elsewhere. The found parts say which one it is.
            self.expect("LHS", [{"name": "PRESENT", "box": [x, .2, .05, .05]} for x in (.2, .6)], frame="R2")
            self.assertEqual(self.inspect()["expected_parts"]["frame"], "R1")
            for item in seen:
                item["bbox"][1] = .2
            other = self.inspect()
            self.assertEqual((other["verdict"], other["expected_parts"]["frame"]), ("OK", "R2"))
            seen[0]["bbox"][1] = .8
            half = self.inspect()
            self.assertEqual((half["verdict"], half["expected_parts"]["frame"], len(half["expected_parts"]["not_found"])), ("NG", "R2", 1))
            seen[1]["bbox"][1] = .8
            none = self.inspect()
            self.assertEqual((none["verdict"], none["expected_parts"], none["counts"]["Missing"]), ("NG", {"checked": True, "frame": None, "not_found": []}, 0))
            # A photo of another camera view gets no result.
            self.expect("LHS", places[:2])
            self.expect("TOP", [{"name": "PRESENT", "box": [x, .8, .05, .05]} for x in (.2, .6)])
            for route in ("/detect_dfine", "/analyze_dfine"):
                wrong = self.inspect(route=route)
                self.assertEqual((wrong["success"], wrong["camera_view"], wrong["shown_view"]), (False, "LHS", "TOP"))
                self.assertIn("looks like a TOP photo", wrong["error"])
                self.assertFalse({"verdict", "detections", "detected_image"} & wrong.keys())
            self.assertEqual(self.inspect(camera_view="TOP")["verdict"], "OK")
        # The station's own model never uses the setting.
        self.expect("LHS", places)
        self.choose(model, "deactivate")
        again = self.inspect()
        self.assertEqual((again["verdict"], again["counts"], self.parts(again), again["expected_parts"]), (own["verdict"], own["counts"], self.parts(own), None))

    def test_a_model_for_whole_camera_photos(self):
        import torch
        import yaml

        # The weights of the station, with the places for the larger photos.
        folder = Path(tempfile.mkdtemp(prefix="whole-"))
        (folder / "settings.yml").write_text(yaml.safe_dump(dfine.inference_settings("dfine_s", 2, [2048, 2464])))
        state = torch.load(dfine_torch.DFINE_WEIGHTS, map_location="cpu", weights_only=True)
        state = state["ema"]["module"] if "ema" in state else state["model"]
        fresh = dfine_torch._config(folder / "settings.yml").model.state_dict()
        state.update({key: fresh[key] for key in ("decoder.anchors", "decoder.valid_mask")})
        torch.save({"model": state}, folder / "model.pth")
        self.assertIn("cannot be loaded", self.choose(self.package("Small", size=(2448, 2048)), status=409)["error"])
        self.choose(self.package("Whole", path=folder / "model.pth", size=(2448, 2048)))
        self.assertEqual(self.inspect()["model_source"], "project")
        (engine,) = project_model._engines.values()
        self.assertEqual(engine.shape, (2048, 2464))
        sizes = []
        engine.model.register_forward_pre_hook(lambda _model, given: sizes.append(tuple(given[0].shape)))
        self.inspect()
        self.assertEqual(sizes, [(1, 3, 2048, 2464)])

    def test_only_where_the_project_is_open(self):
        model = self.package("Mine")
        self.choose(model)
        line = station.app.test_client()

        def refused():
            for route in ("/detect_dfine", "/analyze_dfine"):
                answer = self.inspect(line, route)
                self.assertEqual((answer["success"], answer["error"].split(".")[0]), (False, "Open a project first"))
                self.assertNotIn("detections", answer)
            status = line.get("/dfine/status").get_json()
            self.assertFalse(status["project_open"])
            self.assertNotIn("project_model", status)

        refused()  # Without a project or a login.
        line.post("/auth/login", json={"username": "operator", "password": "operator123"})
        refused()
        line.post("/projects/open", json={"projectId": self.project["projectId"]})
        self.assertTrue(line.get("/dfine/status").get_json()["project_open"])
        self.assertEqual(self.inspect(line)["model_id"], model["model_id"])
        self.assertEqual(line.get("/dfine/status").get_json()["project_model"], {"name": "Mine, version 1", "problem": None})

    def test_models_that_cannot_inspect(self):
        """They can be active, but the station keeps its own model and says why."""
        self.choose(self.model("Other categories"))  # Its categories are "present" and another one.
        self.assertEqual(self.inspect()["model_source"], "station")
        self.assertIn("no category ABSENT", self.client.get("/dfine/status").get_json()["project_model"]["problem"])
        shown = next(item for item in self.overview()["models"] if item["active"])["inspection"]
        self.assertEqual((shown["usable"], "ABSENT" in shown["reason"]), (False, True))
        yolo = self.package("Yolo", family="yolo_compatible", architecture="yolo11n")
        self.choose(yolo)
        self.assertEqual(self.inspect()["model_source"], "station")
        self.assertFalse(self.overview()["models"][0]["inspection"]["usable"])

    def test_a_damaged_model_stops_the_inspection(self):
        broken = Path(tempfile.mkdtemp(prefix="broken-")) / "model.pth"
        broken.write_bytes(b"not a model")
        model, bad = self.package("Good"), self.package("Broken", path=broken)
        self.choose(model)
        self.assertIn("cannot be loaded", self.choose(bad, status=409)["error"])
        self.assertEqual(self.active(), [model["model_id"]])
        project_model._engines.clear()  # As after a restart
        weights = self.folder / model["artifact"]
        kept = weights.read_bytes()
        for change in (lambda: weights.write_bytes(kept + b"x"), weights.unlink):
            change()
            answer = self.inspect()
            self.assertFalse(answer["success"])
            self.assertIn("active model cannot inspect", answer["error"])
        self.choose(model, "deactivate")
        self.assertEqual(self.inspect()["model_source"], "station")

    def test_a_checkpoint_cannot_run_code(self):
        import torch

        class Harm:
            def __reduce__(self):
                return Path.mkdir, (self_place,)

        self_place = Path(tempfile.mkdtemp(prefix="harm-")) / "ran"
        path = self_place.with_name("model.pth")
        torch.save({"model": Harm()}, path)
        self.assertIn("cannot be loaded", self.choose(self.package("Harm", path=path), status=409)["error"])
        self.assertFalse(self_place.exists())

    def test_two_loaded_models_do_not_disturb_the_station(self):
        own = self.parts(self.inspect())
        models = [self.package(f"M{index}", names) for index, names in enumerate((("ABSENT", "PRESENT"), ("ABSENT", "x"), ("y", "ABSENT")))]
        for model in models:
            self.choose(model)
            self.inspect()
        self.assertEqual(len(project_model._engines), project_model.KEPT)
        self.choose(models[2], "deactivate")
        self.assertEqual(self.parts(self.inspect()), own)


@unittest.skipUnless(READY and run_tests.READY, "D-FINE, its weights, or the photos are missing")
class WholeWayTests(StationModelTests):
    """Only one test here. The others of the parent class are not repeated."""

    test_a_model_for_whole_camera_photos = test_the_active_model_inspects = test_only_where_the_project_is_open = test_models_that_cannot_inspect = None
    test_a_damaged_model_stops_the_inspection = test_a_checkpoint_cannot_run_code = test_two_loaded_models_do_not_disturb_the_station = test_a_part_that_is_not_found_makes_the_photo_ng = None

    def test_real_import_to_inspection(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("No GPU")
        import time

        def until_done(import_id):
            while (state := self.ok(self.client.get(f"/annotation/imports/{import_id}"))["import"])["status"] in ("scanning", "importing"):
                time.sleep(.1)
            return state

        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            for path in PHOTOS.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(PHOTOS))
        import_id = self.send("/annotation/imports", {"name": "Line", "source_type": "zip"})["import"]["import_id"]
        self.ok(self.client.put(f"/annotation/imports/{import_id}/archive", data=packed.getvalue(), content_type="application/zip"))
        self.send(f"/annotation/imports/{import_id}/scan", {})
        until_done(import_id)
        self.send(f"/annotation/imports/{import_id}/confirm", {"confirm": True, "name": "Line"})
        dataset = f"/annotation/datasets/{until_done(import_id)['dataset_id']}"
        for offset in (0, 60):
            queue = self.ok(self.client.get(f"{dataset}/review?limit=60&offset={offset}"))
            self.send(f"{dataset}/review/accept", {"confirm": True, "image_ids": [item["image_id"] for item in queue["images"]], "seen": queue["seen"]})
        self.send("/annotation/coco-master/publish", {"confirm": True, "dataset_id": dataset.rsplit("/", 1)[1], "version_name": "v1", "split_mode": "preserve"})
        self.version_id = next(item for item in self.ok(self.client.get("/training/runs/options"))["versions"] if item["dataset"] == "Line")["version_id"]
        with patch.object(dfine, "prepare", run_tests.real_prepare), \
                patch.object(evaluate, "COMMAND", [sys.executable, "-m", "training.backends.evaluate_entry"]), \
                patch.dict("os.environ", {"AIE_TRAINING_GPU_RESERVE_MB": "2048"}):
            model = self.send(f"{MODELS}/from-run", {"confirm": True, "job_id": self.trained(epochs=2, batch_size=4)})["model"]
            result = self.evaluated(model, version_id=self.version_id, split="test")
        self.choose(model)
        answer = self.inspect(confidence=.05)
        self.assertEqual((answer["success"], answer["model_id"]), (True, model["model_id"]))
        self.assertEqual({item["class_name"] for item in answer["detections"]} - {"ABSENT", "PRESENT"}, set())
        self.assertIsNotNone(result["map"])


if __name__ == "__main__":
    unittest.main()
