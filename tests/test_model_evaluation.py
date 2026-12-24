"""Registered models: from a training to the registry, evaluation, comparison, activation, and going back."""

import io
import json
import random
import shutil
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import app as station
import test_training_runs as run_tests
from runtime import dfine_torch, project_model
from training import detection, evaluation, packages, runs
from training.backends import dfine, evaluate_entry, yolo
from training.models import registry
from training.process import evaluate

MODELS, HTTP = "/training/models", "/training/evaluations"
FAKE = [sys.executable, str(ROOT / "tests" / "fake_evaluate.py")]
PHOTOS = ROOT / "MAINLINE R1-R2.v2i.coco"


def tree(folder):
    return {str(path.relative_to(folder)): path.read_bytes() for path in Path(folder).rglob("*") if path.is_file()}


class DetectionTests(unittest.TestCase):
    A, B = [0, .1, .1, .3, .3], [1, .6, .6, .8, .8]

    def states(self, truth, found, confidence=0.4):
        return sorted(item["state"] for item in detection.judge(truth, found, confidence))

    def test_every_part_is_judged_once(self):
        near = [.11, .11, .31, .31]
        self.assertEqual(self.states([self.A, self.B], [[0, *near, .9], [1, *self.B[1:], .8]]), ["right", "right"])
        self.assertEqual(self.states([self.A], [[1, *near, .9]]), ["wrong"])
        self.assertEqual(self.states([self.A], [[0, .5, .5, .7, .7, .9]]), ["extra", "missed"])
        self.assertEqual(self.states([self.A], [[0, *near, .39]]), ["missed"])
        self.assertEqual(self.states([self.A], [[0, *near, .39]], .3), ["right"])
        # Two boxes on one part count once, and the surer one counts, as in an inspection.
        self.assertEqual(self.states([self.A], [[0, *near, .7], [1, *self.A[1:], .9]]), ["wrong"])
        self.assertEqual(self.states([], []), [])

    def test_counts(self):
        judged = [detection.judge([self.A, self.B], [[0, *self.A[1:], .9], [0, *self.B[1:], .9], [1, .4, .1, .5, .2, .9]], .4), detection.judge([self.B], [], .4), []]
        counts = detection.summary(judged, 2)
        self.assertEqual(counts["matrix"], [[1, 0, 0], [1, 0, 1], [0, 1, 0]])
        self.assertEqual([counts[name] for name in ("annotated", "found", "right", "wrong", "extra", "missed", "photos_without_mistake")], [3, 3, 1, 1, 1, 1, 1])
        self.assertEqual((counts["categories"][0]["precision"], counts["categories"][0]["recall"], counts["categories"][1]["precision"]), (.5, 1, 0))

    def test_map_equals_a_second_calculation(self):
        chance, photos = random.Random(3), []
        for _ in range(25):
            photo = {"width": 640, "height": 480, "truth": [], "found": []}
            for _ in range(chance.randint(0, 6)):
                x, y, w, h = chance.uniform(0, .7), chance.uniform(0, .7), chance.uniform(.02, .3), chance.uniform(.02, .3)
                category, shift = chance.randrange(3), lambda: chance.gauss(0, .012)
                photo["truth"].append([category, x, y, x + w, y + h])
                if chance.random() < .85:
                    photo["found"].append([category if chance.random() < .9 else chance.randrange(3), x + shift(), y + shift(), x + w + shift(), y + h + shift(), chance.random()])
            photos.append(photo)
        first = detection.scores(photos, 4)
        self.assertTrue(0.1 < first["map"] < first["map50"] < 1, first)
        self.assertIsNone(first["categories"][3]["map"])
        from faster_coco_eval import COCO, COCOeval_faster

        with patch.object(detection, "_calculation", lambda: (COCO, COCOeval_faster)):
            second = detection.scores(photos, 4)
        for name in ("map", "map50", "map75"):
            self.assertAlmostEqual(first[name], second[name], places=6)
        for one, two in zip(first["categories"][:3], second["categories"][:3]):
            self.assertAlmostEqual(one["map"], two["map"], places=6)

    def test_photos_are_shrunk_as_in_training(self):
        for photo, expected in (((2448, 2048), (640, 536)), ((2048, 2448), (536, 640)), ((640, 480), (640, 480)), ((320, 240), (640, 480))):
            self.assertEqual(evaluate_entry.training_size(photo, 640), expected)

    def test_nothing_annotated_or_found(self):
        photo = {"width": 10, "height": 10, "truth": [], "found": [[*self.A, .9]]}
        self.assertIsNone(detection.scores([photo], 2)["map"])
        nothing = detection.scores([{**photo, "truth": [self.A], "found": []}], 2)
        self.assertEqual((nothing["map"], nothing["categories"]), (0.0, [{"map": 0.0, "map50": 0.0}, {"map": None, "map50": None}]))
        perfect = detection.scores([{**photo, "truth": [self.A], "found": [[*self.A, .9]]}], 2)  # The first annotation counts too.
        self.assertAlmostEqual(perfect["map"], 1)


class ModelCase(run_tests.RunCase):
    def setUp(self):
        super().setUp()
        item = patch.object(evaluate, "COMMAND", FAKE)
        item.start()
        self.addCleanup(item.stop)

    def trained(self, **settings):
        job = self.begin(**settings)
        run_tests.drain()
        self.assertEqual(self.run_(job)["status"], "completed")
        return job

    def model(self, name=None):
        return self.send(f"{MODELS}/from-run", {"confirm": True, "job_id": self.trained(), "name": name})["model"]

    def start(self, model, status=200, **body):
        answer = self.send(HTTP, {"confirm": True, "model_id": model["model_id"], **(body or {"version_id": self.version_id})}, status)
        return answer["evaluation"]["evaluation_id"] if status == 200 else answer

    def result(self, evaluation_id, status=200, **query):
        answer = self.ok(self.client.get(f"{HTTP}/{evaluation_id}", query_string=query), status)
        return answer["evaluation"] if status == 200 else answer

    def evaluated(self, model, **body):
        evaluation_id = self.start(model, **body)
        run_tests.drain()
        result = self.result(evaluation_id)
        self.assertEqual((result["status"], result["error"]), ("completed", None))
        return result

    def overview(self):
        return self.ok(self.client.get(f"{MODELS}/overview"))

    def choose(self, model, action="activate", status=200, **more):
        path = f"{MODELS}/{model['model_id']}/activate" if action == "activate" else f"{MODELS}/{action}"
        return self.send(path, {"confirm": True, "tool_id": "tool_001", "reason": "Test", **more}, status)

    def active(self):
        return [item["model_id"] for item in self.overview()["models"] if item["active"]]


class RegistryTests(ModelCase):
    def test_a_training_becomes_a_model(self):
        self.plan(maps=[0.1, 0.4, 0.3, 0.2])
        job = self.trained()
        self.assertIsNone(self.ok(self.client.get(f"{run_tests.HTTP}/{job}"))["model"])
        model = self.send(f"{MODELS}/from-run", {"confirm": True, "job_id": job})["model"]
        self.assertEqual((model["model_name"], model["model_version"], model["trained"], model["weights_present"]), ("Set D-FINE Small", "1", True, True))
        self.assertEqual({key: model["source"][key] for key in ("kind", "job_id", "epoch", "map")}, {"kind": "run", "job_id": job, "epoch": 2, "map": 0.4})
        self.assertEqual((model["dataset"]["version_id"], [item["class_name"] for item in model["classes"]]), (self.version_id, ["present", "it's: \"odd\""]))
        self.assertEqual((self.folder / model["artifact"]).read_bytes(), b"model 1")
        self.assertEqual(self.ok(self.client.get(f"{run_tests.HTTP}/{job}"))["model"]["model_id"], model["model_id"])
        again = self.send(f"{MODELS}/from-run", {"confirm": True, "job_id": job}, 409)
        self.assertIn("already registered", again["error"])
        self.assertEqual(self.model("Set D-FINE Small")["model_version"], "2")
        page = self.ok(self.client.get(f"{MODELS}/{model['model_id']}/page"))
        self.assertEqual((page["model"]["trained_on"], page["model"]["model"], page["evaluations"]), ({"dataset": "Set", "version": "v1"}, "D-FINE Small", []))
        answer = self.client.get(f"{MODELS}/{model['model_id']}/weights")
        self.assertEqual((answer.data, answer.headers["Content-Disposition"]), (b"model 1", "attachment; filename=Set-D-FINE-Small-v1.pth"))
        answer.close()
        # The model stays when the files of its training are gone.
        shutil.rmtree(self.folder_of(job))
        self.assertTrue(self.overview()["models"][1]["weights_present"])

    def test_a_model_that_never_saw_a_missing_part_cannot_become_active(self):
        project_id = self.project["projectId"]
        path = self.folder / runs._version(self.folder, project_id, self.version_id)["relative_dir"] / "coco" / "instances_train.json"
        document = json.loads(path.read_text())

        def annotated(names, count):
            """The training photos of the version get these categories, and `count` annotations of the last one."""
            document["categories"] = [{"id": index, "name": name} for index, name in enumerate(names)]
            document["annotations"] = [{"id": 1, "category_id": 0}] + [{"id": 2 + index, "category_id": 1} for index in range(count)]
            path.write_text(json.dumps(document))
            project_model._absent_examples.cache_clear()

        def package(name, dataset=True, family=dfine.TRAINER, architecture="dfine_s"):
            weights = Path(tempfile.mkdtemp(prefix="weights-")) / "model.pth"
            self.addCleanup(shutil.rmtree, weights.parent, True)
            weights.write_bytes(name.encode())
            return packages._add(self.folder, project_id, "admin", weights, name, {
                "classes": [{"class_id": 0, "class_name": "PRESENT"}, {"class_id": 1, "class_name": "Absent"}], "size": (640, 640), "trainer_id": family,
                "created_at": "2026-12-24T00:00:00+00:00", "source": {"kind": "station", "architecture": architecture},
                **({"dataset": {"version_id": self.version_id, "checksum": "0" * 64}} if dataset else {})})["model"]

        refused = lambda model: next(item for item in self.overview()["models"] if item["model_id"] == model["model_id"])["inspection"]["refused"]
        with patch.object(project_model, "_load") as load:
            blind, other = package("Blind"), package("Unknown", dataset=False)
            annotated(("PRESENT", "Absent"), 0)
            answer = self.choose(blind, status=409)
            self.assertIn("no ABSENT annotation", answer["error"])
            self.assertIn("version v1", refused(blind))
            self.assertFalse(load.called)
            self.assertEqual(self.active(), [])
            # Only D-FINE models inspect, and without the version nothing is known.
            for model in (package("Yolo", family="yolo_compatible", architecture="yolo11n"), other):
                self.assertIsNone(refused(model))
                self.choose(model)
            # One example is enough. Later the way back is closed too.
            annotated(("PRESENT", "Absent"), 1)
            self.assertIsNone(refused(blind))
            self.choose(blind)
            self.choose(other)
            annotated(("PRESENT", "Absent"), 0)
            self.assertIn("no ABSENT annotation", self.choose(blind, "rollback", status=409)["error"])
            self.assertEqual(self.active(), [other["model_id"]])
            path.unlink()
            self.assertIsNone(refused(blind))

    def test_what_cannot_be_registered(self):
        for job in ("0" * 32, "../x", None, 5):
            self.send(f"{MODELS}/from-run", {"confirm": True, "job_id": job}, 404)
        job = self.trained()
        for name in ("a/b", " " * 3, "x" * 81, 5):
            self.send(f"{MODELS}/from-run", {"confirm": True, "job_id": job, "name": name}, 400)
        self.send(f"{MODELS}/from-run", {"job_id": job}, 400)
        self.assertEqual(list((self.folder / packages.FOLDER).glob("*")), [])
        self.plan(seconds=.3)
        job = self.begin()
        thread = self.working()
        self.until(job, lambda run: run["has_model"])
        self.assertIn("has not ended", self.send(f"{MODELS}/from-run", {"confirm": True, "job_id": job}, 409)["error"])
        self.act(job, "stop")
        thread.join(20)

    def test_a_described_package_cannot_pass_as_a_trained_model(self):
        """Loading a checkpoint can run code, so only files of this application may become one."""
        document = {"schema_version": "1.0", "model_id": "mine", "model_name": "Mine", "model_version": "1", "model_family": "dfine", "model_task": "detection",
                    "capabilities": ["classification", "bounding_boxes"], "classes": [{"class_id": 0, "class_name": "a"}],
                    "input": {"width": 640, "height": 640, "channels": 3, "formats": ["png"]}, "created_at": "2026-12-24T00:00:00+00:00"}
        place = self.folder / packages.FOLDER / "mine"
        place.mkdir(parents=True)
        (place / "model.pth").write_bytes(b"x")
        artifact = {"filename": "model.pth", "sha256": registry.file_sha256(place / "model.pth")}
        for extra in ({"source": {"kind": "station", "architecture": "dfine_s"}}, {"artifact": artifact}):
            self.send(f"{MODELS}/register", {"confirm": True, "manifest": {**document, **extra}}, 400)
        plain = self.send(f"{MODELS}/register", {"confirm": True, "manifest": document})["model"]
        self.assertEqual((plain["trained"], plain["weights_present"]), (False, False))
        self.start(plain, 404, version_id=self.version_id)

    def test_activate_go_back_and_deactivate(self):
        a, b, c = (self.model(name) for name in "ABC")
        self.assertIsNone(self.overview()["earlier"])
        self.choose(a, "deactivate", 409)
        self.choose(a, "rollback", 409)
        for model in (a, b, c):
            self.choose(model)
        self.choose(c, status=409)
        self.assertEqual((self.active(), self.overview()["earlier"]["model_id"]), ([c["model_id"]], b["model_id"]))
        self.choose(a, "rollback", 409, model_id=a["model_id"])  # The user saw an older list.
        self.choose(b, "rollback", model_id=b["model_id"])
        self.assertEqual(self.active(), [b["model_id"]])
        self.choose(a, "rollback")
        self.assertEqual((self.active(), self.overview()["earlier"]), ([a["model_id"]], None))
        self.choose(a, "rollback", 409)
        self.choose(a, "deactivate")
        self.assertEqual((self.active(), self.overview()["earlier"]["model_id"]), ([], a["model_id"]))
        self.choose(a, "rollback")
        self.choose(b)
        self.assertEqual(self.overview()["earlier"]["model_id"], a["model_id"])
        (self.folder / a["artifact"]).write_bytes(b"other")
        self.assertIn("checksum", self.choose(a, "rollback", 409)["error"])
        self.assertIn("checksum", self.choose(a, status=409)["error"])
        self.assertEqual(self.client.get(f"{MODELS}/{a['model_id']}/weights").status_code, 409)
        self.assertEqual(self.active(), [b["model_id"]])

    def test_the_stations_model_is_copied(self):
        weights = Path(tempfile.mkdtemp(prefix="station-")) / "best_stg1.pth"
        weights.write_bytes(b"station")
        with patch.object(dfine_torch, "DFINE_WEIGHTS", weights):
            self.assertTrue(self.overview()["station_model"])
            model = self.send(f"{MODELS}/from-station", {"confirm": True})["model"]
            self.assertFalse(self.overview()["station_model"])
            self.send(f"{MODELS}/from-station", {"confirm": True}, 409)
        self.assertEqual((model["source"], [item["class_name"] for item in model["classes"]]), ({"kind": "station", "architecture": "dfine_s"}, ["ABSENT", "PRESENT"]))
        self.assertEqual((weights.read_bytes(), (self.folder / model["artifact"]).read_bytes()), (b"station", b"station"))
        self.assertIn("same categories", self.start(model, 409, version_id=self.version_id)["error"])

    def test_operators_can_only_look(self):
        model = self.model()
        result = self.evaluated(model)
        operator = station.app.test_client()
        operator.post("/auth/login", json={"username": "operator", "password": "operator123"})
        operator.post("/projects/open", json={"projectId": self.project["projectId"]})
        for path in (f"{MODELS}/overview", f"{MODELS}/{model['model_id']}/page", f"{HTTP}/{result['evaluation_id']}", f"{HTTP}/{result['evaluation_id']}/photos/0"):
            self.assertEqual(operator.get(path).status_code, 200, path)
            self.assertEqual(station.app.test_client().get(path).status_code, 401, path)
        self.assertEqual(operator.get(f"{MODELS}/{model['model_id']}/weights").status_code, 403)
        for path in (f"{MODELS}/from-run", f"{MODELS}/from-station", f"{MODELS}/deactivate", f"{MODELS}/rollback", HTTP, f"{HTTP}/{result['evaluation_id']}/stop"):
            self.assertEqual(operator.post(path, json={"confirm": True}).status_code, 403, path)

    def test_copies_and_packages_of_a_project(self):
        model = self.model()
        self.choose(model)
        result = self.evaluated(model)
        copy = self.ok(self.client.post("/projects/duplicate", json={"projectId": self.project["projectId"], "name": f"Copy{time.time_ns()}"}))["project"]
        packed = {}
        for models in (True, False):
            answer = self.client.post("/projects/export", json={"projectId": self.project["projectId"], "include": {"images": True, "labels": True, "models": models}})
            self.assertEqual(answer.status_code, 200, answer.data[:300])
            with zipfile.ZipFile(io.BytesIO(answer.data)) as archive:
                packed[models] = [name for name in archive.namelist() if name.endswith((".pt", ".pth"))]
        self.assertIn(model["artifact"], packed[True])
        self.assertEqual(packed[False], [])
        self.ok(self.client.post("/projects/open", json={"projectId": copy["projectId"]}))
        self.assertEqual(self.active(), [model["model_id"]])
        self.assertEqual(self.result(result["evaluation_id"])["map"], result["map"])
        self.assertEqual(self.client.get(f"{HTTP}/{result['evaluation_id']}/photos/0").status_code, 200)


class EvaluationTests(ModelCase):
    def test_measure_a_model(self):
        model, before = self.model(), tree(self.folder / "tools" / "tool_001" / "coco_masters")
        result = self.evaluated(model)
        self.assertEqual((result["split"], result["images"], result["dataset"], result["version"], result["seen_in_training"]), ("test", 1, "Set", "v1", 0))
        self.assertAlmostEqual(result["map"], 1)
        self.assertEqual((result["counts"]["matrix"], result["summary"]["recall"]), ([[0, 0, 0], [0, 1, 0], [0, 0, 0]], 1))
        box = result["photos"][0]["boxes"][0]
        self.assertEqual((box["state"], box["truth"], box["found"], box["score"]), ("right", 1, 1, 0.9))
        for place, value in zip(box["box"], (.15, .2, .25, .4)):
            self.assertAlmostEqual(place, value, places=2)
        self.assertEqual(self.evaluated(model, version_id=self.version_id, split="train")["seen_in_training"], 1)
        self.assertEqual(self.result(result["evaluation_id"], confidence=.95)["counts"]["missed"], 1)
        self.assertEqual(self.result(result["evaluation_id"], mistakes=1)["photos"], [])
        self.assertEqual(self.result(result["evaluation_id"], mistakes=1, confidence=.95)["total"], 1)
        for query in ({"confidence": "x"}, {"confidence": 0}, {"confidence": "nan"}, {"offset": -1}):
            self.result(result["evaluation_id"], 400, **query)
        self.assertEqual(tree(self.folder / "tools" / "tool_001" / "coco_masters"), before)
        folder = self.folder / evaluation.FOLDER / result["evaluation_id"]
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["evaluate.log", "result.json"])
        self.assertNotIn(str(self.folder), (folder / "result.json").read_text())
        (folder / "result.json").unlink()
        self.assertIn("missing", self.result(result["evaluation_id"])["problem"])

    def test_photos_keep_their_stored_pixels(self):
        result = self.evaluated(self.model())
        answer = self.client.get(f"{HTTP}/{result['evaluation_id']}/photos/0")
        with Image.open(io.BytesIO(answer.data)) as picture:
            self.assertEqual((picture.format, picture.size), ("JPEG", (result["photos"][0]["width"], result["photos"][0]["height"])))
        self.assertEqual(self.client.get(f"{HTTP}/{result['evaluation_id']}/photos/9").status_code, 404)
        self.assertEqual(self.client.get(f"{HTTP}/{'0' * 32}/photos/0").status_code, 404)

    def test_models_are_compared_on_the_same_photos(self):
        good, bad = self.model("Good"), self.model("Bad")
        first = self.evaluated(good)
        name = first["photos"][0]["name"]
        self.plan(found={name: [[0, .15, .2, .25, .4, .9], [1, .7, .7, .9, .9, .8]]})
        second = self.evaluated(bad)
        self.assertEqual((second["summary"]["wrong"], second["summary"]["extra"], second["map"]), (1, 1, 0))
        self.evaluated(bad, version_id=self.version_id, split="val")
        found = self.ok(self.client.get(f"{MODELS}/compare", query_string={"version_id": self.version_id, "split": "test"}))["evaluations"]
        self.assertEqual([item["model_name"] for item in found], ["Good", "Bad"])
        both = self.result(first["evaluation_id"], beside=second["evaluation_id"], mistakes=1)
        self.assertEqual(([box["state"] for box in both["photos"][0]["boxes"]], sorted(box["state"] for box in both["photos"][0]["beside"])), (["right"], ["extra", "wrong"]))
        other = self.evaluated(bad, version_id=self.version_id, split="train")
        self.result(first["evaluation_id"], 409, beside=other["evaluation_id"])

    def test_another_order_of_categories(self):
        model = self.model()
        with patch.object(evaluation, "published_details", self._turned), patch.object(runs, "published_details", self._turned):
            result = self.evaluated(model, version_id=self.version_id)
        self.assertEqual((result["categories"][0], result["photos"][0]["boxes"][0]["state"], result["photos"][0]["boxes"][0]["found"]), ("it's: \"odd\"", "right", 0))

    def _turned(self, *args):
        from annotation.coco_master import published_details

        details = published_details(*args)
        return details and {**details, "classes": details["classes"][::-1]}

    def test_try_on_chosen_images(self):
        model = self.model()
        self.plan(found={"frame-0.png": [[0, .1, .1, .3, .3, .9], [0, .5, .5, .6, .6, .2]]})
        chosen = {"dataset_id": self.dataset["dataset_id"], "image_ids": self.images[:2]}
        result = self.evaluated(model, **chosen)
        self.assertEqual((result["kind"], result["map"], result["counts"], len(result["photos"])), ("try", None, None, 2))
        self.assertEqual([len(photo["boxes"]) for photo in result["photos"]], [1, 0])
        self.assertEqual(len(self.result(result["evaluation_id"], confidence=.1)["photos"][0]["boxes"]), 2)
        for wrong in ([], ["nope"], "x", [5], self.images * 30 + [str(i) for i in range(61)]):
            answer = self.send(HTTP, {"confirm": True, "model_id": model["model_id"], **chosen, "image_ids": wrong}, 409 if wrong == ["nope"] else 400)
            self.assertTrue(answer["error"])
        self.start(model, 400, dataset_id=None, image_ids=self.images)

    def test_problems_are_explained(self):
        model = self.model()
        for body, status in (({"version_id": "x"}, 400), ({"version_id": self.version_id, "split": "all"}, 409), ({"version_id": self.version_id, "epochs": 1}, 400)):
            self.start(model, status, **body)
        self.start({"model_id": "x"}, 404, version_id=self.version_id)
        self.start({"model_id": 5}, 400, version_id=self.version_id)
        self.plan(fail_evaluation="CUDA out of memory")
        evaluation_id = self.start(model)
        run_tests.drain()
        self.assertIn("not enough GPU memory", self.result(evaluation_id)["error"])
        self.plan()
        photo = next((self.folder / "tools" / "tool_001" / "coco_masters").glob("*/images/test/*"))
        photo.write_bytes(photo.read_bytes() + b"x")
        evaluation_id = self.start(model)
        run_tests.drain()
        self.assertIn("was changed", self.result(evaluation_id)["error"])
        (self.folder / model["artifact"]).write_bytes(b"other")
        evaluation_id = self.start(model)
        run_tests.drain()
        self.assertIn("weights of this model were changed", self.result(evaluation_id)["error"])

    def test_queue_stop_and_a_lost_worker(self):
        model = self.model()
        job, first, second = self.begin(), self.start(model), self.start(model)
        self.assertEqual(self.send(f"{HTTP}/{second}/stop", {"confirm": True})["evaluation"]["status"], "cancelled")
        self.send(f"{HTTP}/{second}/stop", {"confirm": True}, 409)
        self.plan(seconds=2)
        thread = self.working()
        end = time.time() + 20
        while self.result(first)["status"] != "running" and time.time() < end:
            time.sleep(.05)
        self.assertEqual((self.result(first)["status"], self.run_(job)["status"]), ("running", "queued"))  # An evaluation goes first.
        self.assertEqual(self.client.post("/projects/delete", json={"projectId": self.project["projectId"], "name": self.project["name"]}).status_code, 409)
        self.assertTrue(evaluation.in_progress(self.folder, self.project["projectId"]))
        self.send(f"{HTTP}/{first}/stop", {"confirm": True})
        while self.result(first)["status"] == "running" and time.time() < end:
            time.sleep(.05)
        self.plan()
        thread.join(40)
        self.assertEqual((self.result(first)["status"], self.run_(job)["status"]), ("cancelled", "completed"))
        lost = self.start(model)
        self.assertTrue(evaluation.claim(self.folder, lost))
        self.assertEqual((self.result(lost)["status"], self.result(lost)["error"]), ("failed", evaluation.LOST))
        self.assertFalse(evaluation.claim(self.folder, lost))

    def test_settings_backups_leave_the_boxes_out(self):
        from project_mgmt import service

        self.evaluated(self.model())
        with zipfile.ZipFile(service.backup_project(self.folder, "x")) as archive:
            names = archive.namelist()
        self.assertTrue(any(name.endswith("model_registry.db") for name in names))
        self.assertFalse(any("evaluations/" in name or "model_packages/" in name for name in names))


class RealTests(ModelCase):
    def setUp(self):
        super().setUp()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("No GPU")
        for item in (patch.object(evaluate, "COMMAND", [sys.executable, "-m", "training.backends.evaluate_entry"]),
                     patch.dict("os.environ", {"AIE_TRAINING_GPU_RESERVE_MB": "2048"})):
            item.start()
            self.addCleanup(item.stop)

    def check(self, module, prepare, **settings):
        with patch.object(module, "prepare", prepare):
            job = self.trained(**settings)
        model = self.send(f"{MODELS}/from-run", {"confirm": True, "job_id": job})["model"]
        size = settings.get("image_size", 640)
        self.assertEqual((model["image_size"], model["image_height"]), (size, 2048 if size == 2448 else size))
        before = (self.folder / model["artifact"]).read_bytes()
        result = self.evaluated(model, version_id=self.version_id, split="val")
        self.assertAlmostEqual(result["map"], self.run_(job)["best_map"], delta=.05)
        self.assertEqual((self.folder / model["artifact"]).read_bytes(), before)

    def test_real_evaluation_with_whole_camera_photos(self):
        self.check(dfine, run_tests.real_prepare, epochs=2, image_size=2448)
        if yolo.missing() is None and yolo.weights("yolo11n"):
            self.check(yolo, yolo.prepare, epochs=2, architecture="yolo11n", image_size=2448)

    def test_real_dfine_evaluation(self):
        self.check(dfine, run_tests.real_prepare, epochs=2)

    @unittest.skipUnless(yolo.missing() is None and yolo.weights("yolo11n"), "YOLO is not installed")
    def test_real_yolo_evaluation(self):
        self.check(yolo, yolo.prepare, epochs=30, architecture="yolo11n")

    @unittest.skipUnless(PHOTOS.is_dir() and dfine_torch.weights_ready(), "No station model or photos")
    def test_the_stations_model_finds_the_same_as_in_an_inspection(self):
        import cv2
        import torch

        with patch("sys.path", list(sys.path)), tempfile.TemporaryDirectory() as folder:
            find = evaluate_entry.dfine_model({"architecture": "dfine_s", "model_categories": 2, "image_size": 640, "image_height": 640, "weights": str(dfine_torch.DFINE_WEIGHTS)},
                                              torch, "cuda:0", Path(folder))
            engine, parts = dfine_torch.load_engine(), 0
            for path in sorted(PHOTOS.rglob("*.jpg"))[:8]:
                with Image.open(path) as image:
                    mine = detection.usable(find(image.convert("RGB")), .4)
                theirs = engine.predict(cv2.imread(str(path)), .4)
                self.assertEqual([box[0] for box in mine], [item["class_id"] for item in theirs], path.name)
                for box, item in zip(mine, theirs):
                    self.assertAlmostEqual(box[5], item["confidence"], places=3)
                    self.assertAlmostEqual((box[1] + box[3]) / 2, item["bbox"][0], places=3)
                parts += len(mine)
        self.assertGreater(parts, 0)


if __name__ == "__main__":
    unittest.main()
