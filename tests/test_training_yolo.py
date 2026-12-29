"""YOLO training runs, and the GPU lock shared with the retrain functions of the station pages."""

import hashlib
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import app as station
import test_training_runs as run_tests
from training import runs
from training.backends import common, rtdetr, yolo, yolo_entry
from training.base import TrainingError
from training.process import gpu

HTTP, FAKE = run_tests.HTTP, run_tests.FAKE
real_prepare = yolo.prepare
READY = yolo.missing() is None and yolo.weights("yolo11n") is not None


def fake_prepare(*args, **options):
    return [sys.executable, str(FAKE), *real_prepare(*args, **options)[3:]]


def contents(folder):
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest() for path in Path(folder).rglob("*") if path.is_file()}


@unittest.skipUnless(READY, "YOLO is not installed")
class YoloCase(run_tests.RunCase):
    def setUp(self):
        super().setUp()
        item = patch.object(yolo, "prepare", fake_prepare)
        item.start()
        self.addCleanup(item.stop)
        self.details = runs._version(self.folder, self.project["projectId"], self.version_id)
        self.source = self.folder / self.details["relative_dir"]

    def begin(self, status=200, **settings):
        return super().begin(status, **{"architecture": "yolo11n", **settings})

    def document(self, **settings):
        return runs._document({"architecture": "yolo11n", "epochs": 50, "batch_size": 1, **settings}, self.details)


class YoloRunTests(YoloCase):
    def test_a_run_from_start_to_model(self):
        before = contents(self.source)
        self.plan(maps=[0.1, 0.4, 0.3, 0.2])
        job = self.begin()
        run_tests.drain()
        run = self.run_(job)
        self.assertEqual((run["status"], run["epochs_done"], run["best_epoch"], run["best_map"], run["error"]), ("completed", 4, 2, 0.4, None))
        self.assertEqual((run["model"], run["metrics"][1]["map50"], run["metrics"][0]["loss"], run["settings"]["scheduler"]), ("YOLO11 Nano", 0.5, 6, "linear"))
        self.assertTrue(run["name"].startswith("YOLO11 Nano "))
        answer = self.client.get(f"{HTTP}/{job}/model")
        self.assertEqual((answer.status_code, answer.data), (200, b"model 1"))
        self.assertIn("-best.pt", answer.headers["Content-Disposition"])
        self.assertNotIn(".pth", answer.headers["Content-Disposition"])
        answer.close()
        self.assertEqual([(self.folder_of(job) / name).exists() for name in ("last.pt", "work")], [False, False])
        self.assertEqual(contents(self.source), before)

    def test_the_last_epoch_can_be_the_best(self):
        self.plan(maps=[0.1, 0.2, 0.3, 0.4], late=1.5)
        job = self.begin()
        run_tests.drain()
        run = self.run_(job)
        self.assertEqual((run["best_epoch"], run["best_map"]), (4, 0.4))

    def test_pause_and_go_on(self):
        self.plan(seconds=0.4)
        job = self.begin(epochs=6)
        thread = self.working()
        self.until(job, lambda run: run["epochs_done"] >= 2)
        self.act(job, "pause")
        thread.join(20)
        self.assertEqual(self.run_(job)["status"], "paused")
        self.assertEqual([(self.folder_of(job) / name).exists() for name in ("last.pt", "work")], [True, False])
        self.plan()
        self.act(job, "resume")
        run_tests.drain()
        run = self.run_(job)
        self.assertEqual((run["status"], run["epochs_done"], len(run["metrics"])), ("completed", 6, 6))
        self.assertNotIn("starts from None", self.ok(self.client.get(f"{HTTP}/{job}/log"))["log"].split("---")[-1])

    def test_both_kinds_wait_in_one_queue(self):
        jobs = [self.begin(), self.begin(architecture="dfine_s"), self.begin()]
        run_tests.drain()
        found = [self.run_(job) for job in jobs]
        self.assertEqual([run["status"] for run in found], ["completed"] * 3)
        self.assertEqual([run["model"] for run in found], ["YOLO11 Nano", "D-FINE Small", "YOLO11 Nano"])

    def test_settings_that_cannot_work_are_refused(self):
        for settings, status, text in (({"architecture": "yolo11s"}, 409, "not installed"), ({"architecture": "yolov5s"}, 400, "model size"), ({"architecture": ["x"]}, 400, "model size"),
                                       ({"scheduler": "step"}, 400, "Scheduler"), ({"batch_size": 2}, 409, "larger than"), ({"image_size": 650}, 409, "image sizes")):
            with self.subTest(str(settings)):
                self.assertIn(text, self.begin(status, **settings)["error"])

    def test_the_form_gets_both_models(self):
        found = self.ok(self.client.get(f"{HTTP}/options"))
        self.assertEqual([item["family"] for item in found["families"]], ["dfine", "yolo11", "yolov8", "rtdetr"])
        self.assertEqual({item["architecture"]: item["installed"] for item in found["sizes"] if item["architecture"] in ("yolo11n", "yolo11s")}, {"yolo11n": True, "yolo11s": False})
        self.assertAlmostEqual(found["versions"][0]["yolo_rate"], 0.01 / 6, 5)
        with patch.object(yolo, "missing", lambda: "Not here."):
            found = self.ok(self.client.get(f"{HTTP}/options"))
            self.assertIsNone(found["problem"])
            self.assertFalse(any(item["installed"] for item in found["sizes"] if item["family"].startswith("yolo")))


class YoloFileTests(YoloCase):
    def test_settings_and_dataset(self):
        target = Path(tempfile.mkdtemp(prefix="run [1] "))
        command = real_prepare(target, self.document(image_size=960, learning_rate=0.004, scheduler="cosine"), self.source, resume=True)
        self.assertNotIn("--resume", command)
        settings = yaml.safe_load((target / "settings.yml").read_text())
        self.assertEqual([settings[key] for key in ("epochs", "batch", "imgsz", "lr0", "cos_lr", "optimizer", "warmup_epochs", "warmup_bias_lr", "close_mosaic", "patience")],
                         [50, 1, 960, 0.004, True, "AdamW", 3, 0.0, 5, 0])
        whole = Path(tempfile.mkdtemp(prefix="run-"))
        real_prepare(whole, self.document(image_size=2448), self.source, resume=False)
        self.assertEqual(yaml.safe_load((whole / "settings.yml").read_text())["imgsz"], 2464)  # A multiple of 32.
        data = yaml.safe_load(Path(settings["data"]).read_text())
        self.assertEqual(data["names"], {0: "present", 1: "it's: \"odd\""})
        (photo,) = (target / "work" / "train.txt").read_text().splitlines()
        self.assertTrue(Path(photo).samefile(next((self.source / "images" / "train").iterdir())))
        label = Path(photo.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")).with_suffix(".txt").read_text().split()
        self.assertEqual((label[0], len(label)), ("0", 5))
        (target / "last.pt").write_bytes(b"x")
        self.assertIn("--resume", real_prepare(target, self.document(), self.source, resume=True))

    def test_weights_for_inspection_are_out_of_reach(self):
        live = Path(tempfile.mkdtemp(prefix="ws-"))
        with patch.object(yolo, "model_dir", str(live)):
            for place in (live, live / "run"):
                with self.assertRaises(TrainingError):
                    real_prepare(place, self.document(), self.source, resume=False)
        self.assertEqual(list(live.iterdir()), [])

    def test_photos_that_would_be_changed_are_copied(self):
        folder = Path(tempfile.mkdtemp(prefix="photos-"))

        def photo(name, kind="JPEG", tag=1, cut=0):
            exif, data = Image.Exif(), io.BytesIO()
            exif[0x0112] = tag
            Image.effect_noise((40, 20), 50).convert("RGB").save(data, kind, exif=exif)
            (folder / name).write_bytes(data.getvalue()[:len(data.getvalue()) - cut])
            yolo._place(folder / name, folder / f"new-{name}")
            return folder / name, folder / f"new-{name}"

        for old, new in (photo("good.jpg"), photo("good.png", "PNG")):
            self.assertTrue(new.samefile(old))
        old, new = photo("cut.jpg", cut=2)
        self.assertEqual((new.is_symlink(), new.read_bytes()), (False, old.read_bytes()))
        for name, kind in (("turned.jpg", "JPEG"), ("turned.png", "PNG")):
            old, new = photo(name, kind, tag=6)
            with Image.open(new) as image:
                self.assertEqual((new.is_symlink(), image.size, image.getexif().get(0x0112, 1)), (False, (40, 20), 1))
        with self.assertRaises(TrainingError) as refused:
            photo("turned.webp", "WEBP", tag=6)
        self.assertIn("rotation tag", refused.exception.message)

    def test_results_that_are_being_written(self):
        folder = Path(tempfile.mkdtemp(prefix="csv-"))
        self.assertEqual(yolo.read_metrics(folder), {})
        losses = [f"{part}/{name}_loss" for part in ("train", "val") for name in ("box", "cls", "dfl")]
        head = "epoch,time," + ",".join((*losses, *yolo.METRICS.values())) + "\n"
        (folder / "results.csv").write_text(head + "1,1,1,1,1,1,1,1,0.1,0.2,0.3,0.4,0.001\n2,1,nan,1,1,1,1,1,0.5,0.6,0.3,0.4,0.001\n1,1,2,2,2,3,3,3,0.3,0.4,0.3,0.4,0.001\n3,1,1,1,1,1,1,1,0.")
        found = yolo.read_metrics(folder)
        self.assertEqual((sorted(found), found[0]["map"], found[0]["loss"], found[0]["val_loss"], "loss" in found[1]), ([0, 1], 0.3, 6, 9, False))

    def test_the_network_is_closed(self):
        code = ("import sys, socket, urllib.request\nfrom training.backends import yolo_entry\nyolo_entry.stay_offline(sys.argv[1])\n"
                "for work in (lambda: socket.create_connection(('127.0.0.1', 9)), lambda: socket.socket().connect(('127.0.0.1', 9)), lambda: urllib.request.urlopen('http://example.com')):\n"
                "    try:\n        work()\n        print('open')\n    except OSError as error:\n        print('no network access' in str(error))\n"
                "from ultralytics.utils import ONLINE, SETTINGS_FILE\nfrom ultralytics.utils.checks import AUTOINSTALL\nprint(ONLINE, AUTOINSTALL, str(SETTINGS_FILE).startswith(sys.argv[1]))")
        folder = tempfile.mkdtemp(prefix="config-")
        answer = subprocess.run([sys.executable, "-c", code, folder], cwd=ROOT, env=common.environment(), capture_output=True, text=True, timeout=60)
        words = answer.stdout.split()
        self.assertEqual(words[:3] + words[-3:], ["True"] * 3 + ["False", "False", "True"], answer.stderr[-1500:])

    def test_too_little_memory_ends_the_run(self):
        trainer = yolo_entry.trainer_class(None, None)
        half_done = object.__new__(trainer)
        half_done._oom_retries = 1
        with self.assertRaises(SystemExit) as ended:
            half_done._build_train_pipeline()
        self.assertIn("smaller batch", yolo.explain(str(ended.exception)))


@unittest.skipUnless(rtdetr.weights("rtdetr-l"), "The RT-DETR start weights are not installed")
class RTDetrTests(YoloCase):
    def test_a_run_from_start_to_model(self):
        before = contents(self.source)
        self.plan(maps=[0.1, 0.4, 0.3, 0.2])
        job = self.begin(architecture="rtdetr-l")
        run_tests.drain()
        run = self.run_(job)
        self.assertEqual((run["status"], run["model"], run["best_epoch"], run["best_map"], run["error"]), ("completed", "RT-DETR Large", 2, 0.4, None))
        self.assertEqual(contents(self.source), before)
        model = self.send("/training/models/from-run", {"confirm": True, "job_id": job})["model"]
        self.assertEqual((model["model_family"], model["licence_status"]), ("rtdetr", "verification_required"))

    def test_settings(self):
        target = Path(tempfile.mkdtemp(prefix="run-"))
        document = self.document(architecture="rtdetr-l", batch_size=4)
        self.assertEqual((document["trainer_id"], document["learning_rate"]), ("rtdetr", 0.0001))
        rtdetr.prepare(target, document, self.source, resume=False)
        settings = yaml.safe_load((target / "settings.yml").read_text())
        self.assertEqual([Path(settings["model"]).name] + [settings[key] for key in ("nbs", "batch", "deterministic", "lr0")], ["rtdetr-l.pt", 4, 4, False, 0.0001])
        self.assertIn("not installed", self.begin(409, architecture="rtdetr-x")["error"])
        found = self.ok(self.client.get(f"{HTTP}/options"))
        self.assertEqual([item["learning_rate"] for item in found["sizes"] if item["family"] == "rtdetr"], [0.0001, 0.0001])

    def test_losses_with_other_names(self):
        folder = Path(tempfile.mkdtemp(prefix="csv-"))
        names = [f"{part}/{name}_loss" for part in ("train", "val") for name in ("giou", "cls", "l1")]
        (folder / "results.csv").write_text("epoch," + ",".join((*names, *yolo.METRICS.values())) + "\n1,1,2,3,4,5,6,0.1,0.2,0.3,0.4,0.001\n")
        self.assertEqual([rtdetr.read_metrics(folder)[0][name] for name in ("loss", "val_loss", "map")], [6, 15, 0.1])

    def test_real_training_and_evaluation(self):
        """The accuracy of a separate evaluation is the accuracy that training measured."""
        import torch

        if not torch.cuda.is_available():
            self.skipTest("No GPU")
        from training import evaluation
        from training.process import evaluate

        with patch.dict(os.environ, {"AIE_TRAINING_GPU_RESERVE_MB": "2048"}), \
                patch.object(evaluate, "COMMAND", [sys.executable, "-m", "training.backends.evaluate_entry"]):
            with patch.object(yolo, "prepare", real_prepare):
                job = self.begin(architecture="rtdetr-l", epochs=2)
                run_tests.drain()
            run, log = self.run_(job), self.ok(self.client.get(f"{HTTP}/{job}/log"))["log"]
            self.assertEqual((run["status"], run["epochs_done"], run["error"]), ("completed", 2, None), log[-3000:])
            self.assertNotIn("Downloading", log)
            model = self.send("/training/models/from-run", {"confirm": True, "job_id": job})["model"]
            started = self.send("/training/evaluations", {"confirm": True, "model_id": model["model_id"], "version_id": self.version_id, "split": "val"})
            run_tests.drain()
            result = evaluation.get(self.folder, self.project["projectId"], started["evaluation"]["evaluation_id"])
        self.assertEqual((result["status"], result["error"]), ("completed", None))
        self.assertAlmostEqual(result["map"], run["best_map"], delta=.05)


# Windows cannot pass the lock on, so the real scripts take it themselves.
HARMLESS = ("from training.process.gpu import keep_gpu; lock = keep_gpu(); " if os.name == "nt" else "") + "import sys; sys.stdin.read()"


class SharedGpuTests(YoloCase):
    """The retrain functions of the station pages start a harmless process here instead of a training."""

    def setUp(self):
        super().setUp()
        self.started, self.real_popen = [], subprocess.Popen

        def popen(command, **options):
            if command[1] != "-c":  # `station.subprocess` is the same module that the worker uses.
                return self.real_popen(command, **options)
            self.started.append(self.real_popen([sys.executable, "-c", HARMLESS], stdin=subprocess.PIPE, **options))
            return self.started[-1]

        self.exports = []
        done = lambda *args: self.exports.append(args) or {"success": True, "exported": 0}
        # The routes write their logs and look for the datasets below the current folder.
        place = Path(tempfile.mkdtemp(prefix="station-"))
        (place / "datasets" / "lhs").mkdir(parents=True)
        (place / "datasets" / "lhs" / "data.yaml").write_text("names: [a]\n")
        old = os.getcwd()
        os.chdir(place)
        self.addCleanup(os.chdir, old)
        import new_part_workflow

        for item in (patch.object(station.subprocess, "Popen", popen), patch.object(station, "export_feedback_to_dataset", done),
                     patch.object(new_part_workflow, "export_verified_to_dataset", done), patch.object(new_part_workflow, "save_state", lambda state: None),
                     patch.object(new_part_workflow, "verification_summary", lambda man: {"all_verified": True, "approved": 25}),
                     patch.object(new_part_workflow, "load_manifest", lambda *args: {})):
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(lambda: [self.finish(process) for process in self.started])

    def finish(self, process):
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
        process.wait(10)

    def retrain(self, path):
        return self.client.post(path, json={"camera_view": "LHS", "epochs": 1}).get_json()

    def test_one_retrain_at_a_time(self):
        for path in ("/trigger_retrain", "/new_part/train"):
            with self.subTest(path):
                self.exports.clear()
                answer = self.retrain(path)
                self.assertTrue(answer["success"], answer)
                self.assertEqual(answer["pid"], self.started[-1].pid)
                self.assertTrue(gpu.other_training(gpu.area()))
                self.assertTrue(self.ok(self.client.get(HTTP))["other"])
                for other in ("/trigger_retrain", "/new_part/train"):
                    refused = self.retrain(other)
                    self.assertFalse(refused["success"])
                    self.assertIn("Another training", refused["error"])
                self.assertEqual(len(self.exports), 1)  # A refused start changes nothing.
                self.finish(self.started[-1])
                self.assertFalse(gpu.other_training(gpu.area()))

    def test_retraining_needs_a_login_and_a_known_view(self):
        guest, code = station.app.test_client(), "lhs'; import os; os.mkdir('taken'); x = '"
        for path in ("/trigger_retrain", "/new_part/train"):
            with self.subTest(path):
                self.assertEqual(guest.post(path, json={"camera_view": "LHS", "epochs": 1}).status_code, 401)
                for view in (code, "../lhs", "GENERAL", ["lhs"], 5):
                    answer = self.client.post(path, json={"camera_view": view, "epochs": 1}).get_json()
                    self.assertFalse(answer["success"], view)
        self.assertEqual((self.started, self.exports), ([], []))
        self.assertIsNotNone(gpu.take_gpu())

    def test_a_failed_start_gives_the_gpu_back(self):
        with patch.object(station.subprocess, "Popen", side_effect=OSError("no")):
            for path in ("/trigger_retrain", "/new_part/train"):
                self.assertFalse(self.retrain(path)["success"])
        self.assertIsNotNone(gpu.take_gpu())

    def test_the_worker_waits_for_a_retrain(self):
        self.assertTrue(self.retrain("/trigger_retrain")["success"])
        job = self.begin()
        thread = threading.Thread(target=run_tests.drain)
        thread.start()
        time.sleep(0.7)
        self.assertEqual((self.run_(job)["status"], thread.is_alive(), gpu.current_job(gpu.area())), ("queued", True, None))
        self.finish(self.started[0])
        self.until(job, lambda run: run["status"] == "completed")
        thread.join(10)

    def test_a_retrain_is_refused_during_a_run(self):
        self.plan(seconds=0.4)
        job = self.begin()
        thread = self.working()
        self.until(job, lambda run: run["status"] == "running")
        self.assertIn("Another training", self.retrain("/trigger_retrain")["error"])
        self.assertFalse(self.ok(self.client.get(HTTP))["other"])
        self.assertEqual(self.exports, [])
        self.act(job, "stop")
        thread.join(20)


class YoloRealTests(YoloCase):
    def test_real_yolo_training_with_a_pause(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("No GPU")
        before, weights = contents(self.source), contents(yolo.ROOT)
        config = Path.home() / ".config" / "Ultralytics" / "settings.json"
        settings = config.read_bytes() if config.is_file() else None
        with patch.object(yolo, "prepare", real_prepare), patch.dict(os.environ, {"AIE_TRAINING_GPU_RESERVE_MB": "2048"}):
            job = self.begin(epochs=30)
            thread = self.working()
            run = self.until(job, lambda run: run["epochs_done"] >= 2 or run["status"] == "failed", 120)
            log = lambda: self.ok(self.client.get(f"{HTTP}/{job}/log"))["log"]
            self.assertIsNone(run["error"], log()[-3000:])
            if run["status"] == "running":
                self.act(job, "pause")
            thread.join(60)
            paused = self.run_(job)
            if paused["status"] == "paused":
                self.assertTrue((self.folder_of(job) / "last.pt").is_file())
                self.act(job, "resume")
                run_tests.drain()
        run = self.run_(job)
        self.assertEqual((run["status"], run["epochs_done"], run["error"], len(run["metrics"])), ("completed", 30, None, 30), log()[-3000:])
        self.assertEqual(paused["status"], "paused")
        self.assertIn("Resuming training", log())
        self.assertIn("GPU memory limit for training", log())
        self.assertNotIn("Downloading", log())
        self.assertEqual((contents(self.source), contents(yolo.ROOT)), (before, weights))
        self.assertEqual(config.read_bytes() if config.is_file() else None, settings)
        path, _name = runs.best_file(self.folder, self.project["projectId"], job)
        code = "import sys\nfrom ultralytics import YOLO\nmodel = YOLO(sys.argv[1])\nprint(list(model.names.values()), len(model.predict(sys.argv[2], verbose=False, device='cpu')))"
        photo = next((self.source / "images" / "train").iterdir())
        answer = subprocess.run([sys.executable, "-c", code, str(path), str(photo)], capture_output=True, text=True, cwd=tempfile.mkdtemp(), timeout=90,
                                env={**os.environ, "YOLO_OFFLINE": "true", "YOLO_CONFIG_DIR": tempfile.mkdtemp()})
        self.assertIn("['present', 'it\\'s: \"odd\"'] 1", answer.stdout, answer.stderr[-1500:])
        self.assertLess(path.stat().st_size, 7e6)  # Without its training state.


if __name__ == "__main__":
    unittest.main()
