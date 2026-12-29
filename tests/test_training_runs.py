"""Training runs: queue, worker, pause, crash, GPU guard, and one real D-FINE training."""

import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import test_dataset_export as export_tests
from training import dataset_adapter, runs
from training.backends import common, dfine, dfine_entry
from training.base import TrainingError
from training.process import gpu, launcher, worker

HTTP, FAKE, SECOND = "/training/runs", ROOT / "tests" / "fake_dfine.py", export_tests.SECOND
real_prepare = dfine.prepare
READY = dfine.missing() is None and dfine.weights("dfine_s") is not None


def fake_prepare(*args, **options):
    command = real_prepare(*args, **options)
    return [sys.executable, str(FAKE), *command[3:]]


def drain():
    """The work of worker.main() without its process settings."""
    area, lock = gpu.area(), gpu.WorkerLock(gpu.area())
    if lock.acquire():
        try:
            worker.work(area, set())
        finally:
            lock.release()


@unittest.skipUnless(READY, "D-FINE is not installed")
class RunCase(export_tests.ExportCase):
    def setUp(self):
        super().setUp()
        self.ready()
        self.version_id = self.version()
        self.launches = []
        for item in (patch.object(runs, "_launch", lambda asked=False: self.launches.append(1)), patch.object(dfine, "prepare", fake_prepare)):
            item.start()
            self.addCleanup(item.stop)
        gpu.area().mkdir(exist_ok=True)
        self.plan()

    def plan(self, **values):
        gpu.write_json(gpu.area() / "fake.json", values)

    def begin(self, status=200, **settings):
        body = {"confirm": True, "version_id": self.version_id, "epochs": 4, "batch_size": 1, **settings}
        answer = self.send(HTTP, body, status)
        return answer["run"]["job_id"] if status == 200 else answer

    def run_(self, job_id):
        return self.ok(self.client.get(f"{HTTP}/{job_id}"))["run"]

    def act(self, item, action, **more):
        if isinstance(item, str) and len(item) == 32:
            return self.send(f"{HTTP}/{item}/{action}", {"confirm": True}, more.get("status", 200))
        return super().act(item, action, **more)

    def working(self):
        thread = threading.Thread(target=drain)
        thread.start()
        self.addCleanup(thread.join, 30)
        return thread

    def until(self, job_id, check, seconds=30):
        end = time.time() + seconds
        while time.time() < end:
            run = self.run_(job_id)
            if check(run):
                return run
            time.sleep(0.05)
        self.fail(f"not reached: {run}")

    def folder_of(self, job_id):
        return self.folder / "tools" / "tool_001" / "training_runs" / job_id


class WorkerTests(RunCase):
    def test_a_run_from_start_to_model(self):
        self.plan(maps=[0.1, 0.4, 0.3, 0.2])
        job = self.begin()
        self.assertEqual((self.run_(job)["status"], len(self.launches) > 0), ("queued", True))
        drain()
        run = self.run_(job)
        self.assertEqual((run["status"], run["epochs_done"], run["best_epoch"], run["best_map"], run["error"]), ("completed", 4, 2, 0.4, None))
        self.assertEqual([item["epoch"] for item in run["metrics"]], [1, 2, 3, 4])
        self.assertEqual((run["metrics"][1]["map50"], run["metrics"][0]["loss"], run["dataset"], run["version"]), (0.5, 10, "Set", "v1"))
        self.assertFalse((self.folder_of(job) / "last.pth").exists())
        answer = self.client.get(f"{HTTP}/{job}/model")
        self.assertEqual((answer.status_code, answer.data), (200, b"model 1"))
        answer.close()
        self.assertIn("epoch 3", self.ok(self.client.get(f"{HTTP}/{job}/log"))["log"])
        self.assertEqual(self.ok(self.client.get(f"/training/jobs/{job}"))["job"]["status"], "completed")
        execution = self.ok(self.client.get(f"/training/execution/jobs/{job}"))["execution"]
        self.assertEqual((execution["execution_state"], execution["lease"]["active"]), ("completed", False))
        for action in ("pause", "resume", "stop"):
            self.act(job, action, status=409)
        overview = self.ok(self.client.get("/platform/overview"))
        self.assertGreaterEqual(overview["totals"]["training_jobs"], 1)

    def test_pause_and_go_on(self):
        self.plan(seconds=0.4, maps=[0.1, 0.5, 0.2, 0.3, 0.1, 0.1])
        job = self.begin(epochs=6)
        thread = self.working()
        self.until(job, lambda run: run["epochs_done"] >= 2)
        self.act(job, "pause")
        thread.join(20)
        run = self.run_(job)
        self.assertEqual((run["status"], run["request"], run["finished_at"]), ("paused", None, None))
        done = run["epochs_done"]
        self.assertLess(done, 6)
        self.plan(maps=[0.1, 0.5, 0.2, 0.3, 0.1, 0.1])
        self.assertEqual(self.act(job, "resume")["run"]["status"], "queued")
        drain()
        run = self.run_(job)
        self.assertEqual((run["status"], run["epochs_done"], run["best_epoch"], len(run["metrics"])), ("completed", 6, 2, 6))
        self.assertIn("starts from ", self.ok(self.client.get(f"{HTTP}/{job}/log"))["log"].split("---")[-1])
        self.assertNotIn("starts from None", self.ok(self.client.get(f"{HTTP}/{job}/log"))["log"].split("---")[-1])

    def test_stop_in_every_state(self):
        waiting = self.begin()
        self.act(waiting, "pause", status=409)
        self.assertEqual(self.act(waiting, "stop")["run"]["status"], "cancelled")
        self.plan(seconds=1.5)
        job = self.begin()
        thread = self.working()
        self.until(job, lambda run: run["epochs_done"] >= 1)
        self.act(job, "stop")
        thread.join(20)
        run = self.run_(job)
        self.assertEqual((run["status"], run["has_model"]), ("cancelled", True))
        self.assertEqual(self.ok(self.client.get(f"/training/jobs/{job}"))["job"]["status"], "cancelled")
        self.assertEqual(self.run_(waiting)["epochs_done"], 0)
        self.act(job, "resume", status=409)

    def test_failures_are_explained(self):
        for line, text in (("torch.OutOfMemoryError: CUDA out of memory.", "smaller batch"), ("Loss is nan, stopping training", "lower learning rate"),
                           ("AIE-ERROR: Close other programs.", "Close other programs."), ("KeyError: 5", "log has the details")):
            self.plan(fail=line)
            job = self.begin()
            drain()
            run = self.run_(job)
            self.assertEqual(run["status"], "failed")
            self.assertIn(text, run["error"])
        self.plan()
        job = self.begin()
        drain()
        self.assertEqual(self.run_(job)["status"], "completed")

    def test_early_stop(self):
        self.plan(seconds=0.3, maps=[0.1, 0.5] + [0.2] * 18)
        job = self.begin(epochs=20, patience=2)
        drain()
        run = self.run_(job)
        self.assertEqual((run["status"], run["best_epoch"]), ("completed", 2))
        self.assertIn("Stopped early", run["note"])
        self.assertLess(run["epochs_done"], 20)

    def test_a_changed_dataset_version_is_not_trained(self):
        job = self.begin()
        photo = next((self.folder / "tools/tool_001/coco_masters" / self.version_id / "images/train").iterdir())
        photo.write_bytes(photo.read_bytes() + b"x")
        drain()
        self.assertEqual(self.run_(job)["status"], "failed")
        self.assertIn("integrity", self.run_(job)["error"])
        self.assertIn("integrity", self.begin(400)["error"])

    def test_projects_take_turns_and_plans_are_not_started(self):
        plan = self.send("/training/configurations", {**runs._document({"epochs": 4, "batch_size": 1}, runs._version(self.folder, self.project["projectId"], self.version_id)), "confirm": True})
        key = plan["configuration"]["configuration_id"]
        self.send(f"/training/configurations/{key}/validate", {"confirm": True})
        planned = self.send("/training/jobs", {"confirm": True, "configuration_id": key})["job"]["job_id"]
        self.assertEqual(self.send(f"/training/jobs/{planned}/validate", {"confirm": True})["job"]["status"], "ready")
        self.send(f"/training/jobs/{planned}/queue", {"confirm": True})
        first, second = self.begin(), self.begin()
        drain()
        self.assertEqual([self.run_(job)["status"] for job in (first, second)], ["completed", "completed"])
        self.assertLess(self.run_(first)["finished_at"], self.run_(second)["finished_at"] + "z")
        self.assertEqual(self.ok(self.client.get(f"/training/jobs/{planned}"))["job"]["status"], "queued")
        self.assertEqual(len(self.ok(self.client.get(HTTP))["runs"]), 2)

    def test_a_project_in_training_stays_where_it_is(self):
        self.plan(seconds=0.4)
        job = self.begin()
        self.ok(self.client.post("/projects/save"))
        thread = self.working()
        self.until(job, lambda run: run["status"] == "running")
        copy = self.send("/projects/duplicate", {"projectId": self.project["projectId"], "name": f"C{job[:10]}"})["project"]
        answer = self.client.post("/projects/rename", json={"projectId": self.project["projectId"], "name": "Another name"})
        self.assertEqual(answer.status_code, 409, answer.get_json())
        self.assertIn("training", answer.get_json()["error"])
        self.act(job, "stop")
        thread.join(20)
        self.send("/projects/open", {"projectId": copy["projectId"]})
        self.assertEqual(self.ok(self.client.get(HTTP))["runs"], [])
        self.assertFalse((self.folder.parent / copy["name"] / "tools/tool_001/training_runs").exists())


KILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # On Windows SIGTERM ends a process at once.


class ProcessTests(RunCase):
    """The worker as a real process, as in production."""

    def setUp(self):
        super().setUp()
        code = (f"import sys; sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'tests')!r}]\n"
                "from training.backends import dfine; real = dfine.prepare\n"
                f"dfine.prepare = lambda *a, **o: [sys.executable, {str(FAKE)!r}, *real(*a, **o)[3:]]\n"
                "from training.process import worker; worker.main()")
        for item in (patch.object(launcher, "COMMAND", [sys.executable, "-c", code]), patch.object(runs, "_launch", launcher.ensure_worker)):
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(self.end_worker)

    def end_worker(self):
        process = launcher._STATE["process"]
        if process is not None:
            process.wait(20) if os.name != "nt" else None  # There the worker is this process itself.
        if gpu.worker_alive(gpu.area()):
            self.end(KILL)
        launcher._STATE.update(process=None, at=0.0)

    def end(self, how):
        """Signal the worker and wait until its lock is free. Returns its process id."""
        pid = gpu.read_json(gpu.area() / "worker.json")["pid"]
        os.kill(pid, how)
        end = time.time() + 20
        while gpu.worker_alive(gpu.area()):
            self.assertLess(time.time(), end)
            time.sleep(0.05)
        return pid

    @unittest.skipIf(os.name == "nt", "Windows has no process sessions")
    def test_the_worker_is_no_child_of_the_application(self):
        self.plan(seconds=0.5)
        job = self.begin()
        self.until(job, lambda run: run["epochs_done"] >= 1)
        self.assertEqual(launcher._STATE["process"].wait(5), 0)
        pid = gpu.read_json(gpu.area() / "worker.json")["pid"]
        parent = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        self.assertNotIn(parent, (os.getpid(), launcher._STATE["process"].pid))
        self.assertNotEqual(os.getsid(pid), os.getsid(0))
        self.assertFalse(launcher.ensure_worker(asked=True))
        self.until(job, lambda run: run["status"] == "completed")

    def test_a_killed_worker_leaves_a_run_that_can_go_on(self):
        self.plan(seconds=0.5)
        job = self.begin(epochs=8)
        self.until(job, lambda run: run["epochs_done"] >= 2)
        self.assertFalse(launcher.ensure_worker())
        self.end(KILL)
        run = self.until(job, lambda run: run["status"] == "interrupted")
        self.assertIn("ended without a result", run["error"])
        self.plan()
        self.act(job, "resume")
        run = self.until(job, lambda run: run["status"] == "completed")
        self.assertEqual((len(run["metrics"]), run["error"]), (8, None))

    @unittest.skipIf(os.name == "nt", "Windows cannot ask a process to end")
    def test_a_shutdown_ends_the_run_cleanly(self):
        self.plan(seconds=0.5)
        job = self.begin(epochs=8)
        self.until(job, lambda run: run["epochs_done"] >= 1)
        self.end(signal.SIGTERM)
        self.assertEqual(self.run_(job)["status"], "interrupted")
        self.assertIn("shut down", self.run_(job)["error"])


class RequestTests(RunCase):
    def test_settings_that_cannot_work_are_refused(self):
        for settings, status, text in (
                ({"version_id": "../x"}, 400, "published"), ({"version_id": 5}, 400, "published"), ({"batch_size": 2}, 409, "larger than"),
                ({"image_size": 500}, 409, "image sizes"), ({"image_size": [640]}, 409, "image sizes"), ({"architecture": "dfine_q"}, 400, "size"), ({"epochs": 0}, 400, "Epoch"),
                ({"learning_rate": "x"}, 400, "Learning rate"), ({"output_dir": "/"}, 400, "Unknown"), ({"confirm": False}, 400, "Confirm"),
                ({"patience": 4}, 400, "patience"), ({"name": "../x"}, 400, "name")):
            with self.subTest(str(settings)):
                self.assertIn(text, self.begin(status, **settings)["error"])
        with patch.object(dfine, "weights", lambda name: None):
            self.begin(409)
        self.assertEqual(self.ok(self.client.get(HTTP))["runs"], [])

    def test_the_form_gets_what_it_needs(self):
        found = self.ok(self.client.get(f"{HTTP}/options"))
        (version,) = found["versions"]
        self.assertEqual((version["dataset"], version["splits"]["train"], version["categories"][0], found["problem"]), ("Set", 1, "present", None))
        self.assertAlmostEqual(version["object_share"], (0.25 * 0.5) ** 0.5, 3)
        self.assertTrue(next(item for item in found["sizes"] if item["architecture"] == "dfine_s")["installed"])

    def test_files_are_checked_once_per_start(self):
        import annotation.coco_master as masters

        with patch.object(masters, "verify_master", wraps=masters.verify_master) as verify:
            self.begin()
        self.assertEqual(verify.call_count, 1)
        self.assertIsNone(dataset_adapter._VERIFIED.get())

    def test_operators_can_only_look(self):
        job = self.begin()
        drain()
        operator = self.login("operator", "operator123")
        operator.post("/projects/open", json={"projectId": self.project["projectId"]})
        self.assertEqual(len(self.ok(operator.get(HTTP))["runs"]), 1)
        self.ok(operator.get(f"{HTTP}/{job}"))
        for answer in (operator.post(HTTP, json={"confirm": True}), operator.post(f"{HTTP}/{job}/stop", json={"confirm": True}), operator.get(f"{HTTP}/{job}/model")):
            self.assertEqual(answer.status_code, 403)
        self.assertEqual(self.client.get(f"{HTTP}/..%2f..%2fx/log").status_code, 404)

    def test_settings_file(self):
        details = runs._version(self.folder, self.project["projectId"], self.version_id)
        source = self.folder / details["relative_dir"]
        document = {**runs._document({"epochs": 50, "batch_size": 1, "image_size": 960, "learning_rate": 0.0004, "scheduler": "cosine"}, details)}
        target = Path(tempfile.mkdtemp(prefix="run-"))
        command = real_prepare(target, document, source, resume=True)
        self.assertIn("--tuning", command)
        import yaml

        settings = yaml.safe_load((target / "settings.yml").read_text())
        self.assertEqual((settings["num_classes"], settings["eval_spatial_size"], settings["output_dir"]), (2, [960, 960], str(target.resolve())))
        self.assertEqual(settings["optimizer"]["params"][0]["lr"], 0.0002)  # Half of the main rate, as shipped.
        self.assertEqual(settings["train_dataloader"]["collate_fn"]["stop_epoch"], 45)
        self.assertEqual([item["size"] for item in settings["train_dataloader"]["dataset"]["transforms"]["ops"] if item["type"] == "Resize"], [[960, 960]])
        self.assertEqual(settings["lr_scheduler"]["type"], "CosineAnnealingLR")
        self.assertFalse(settings["HGNetv2"]["pretrained"])
        self.assertTrue(Path(settings["train_dataloader"]["dataset"]["ann_file"]).is_file())
        (target / "last.pth").write_bytes(b"x")
        self.assertIn("--resume", real_prepare(target, document, source, resume=True))
        live, link = Path(tempfile.mkdtemp(prefix="live-")), Path(tempfile.mkdtemp(prefix="root-"))
        try:
            (link / "probe").symlink_to(live)
        except OSError:
            self.skipTest("Symbolic links need administrator rights on Windows")
        (link / "output").symlink_to(live)  # The folder with the weights for inspection may be on another disk.
        with patch.object(dfine, "ROOT", link):
            for place in (link / "output" / "model", live / "model", live, link):
                with self.assertRaises(TrainingError) as refused:
                    real_prepare(place, document, source, resume=False)
                self.assertIn("inspection", refused.exception.message)
        self.assertEqual(list(live.iterdir()), [])


class GuardTests(RunCase):
    def test_whole_camera_photos(self):
        details = runs._version(self.folder, self.project["projectId"], self.version_id)
        document = runs._document({"epochs": 50, "batch_size": 1, "image_size": 2448}, details)
        self.assertEqual((document["image_width"], document["image_height"]), (2448, 2048))
        self.assertEqual(common.settings_problems("X", document, details), [])
        self.assertTrue(common.settings_problems("X", {**document, "image_height": 2448}, details))
        target = Path(tempfile.mkdtemp(prefix="run-"))
        real_prepare(target, document, self.folder / details["relative_dir"], resume=False)
        import yaml

        settings = yaml.safe_load((target / "settings.yml").read_text())
        self.assertEqual(settings["eval_spatial_size"], [2048, 2464])  # Height first, and a multiple of 32.
        for loader in ("train_dataloader", "val_dataloader"):
            self.assertEqual([item["size"] for item in settings[loader]["dataset"]["transforms"]["ops"] if item["type"] == "Resize"], [[2048, 2464]])
        self.assertIsNone(settings["train_dataloader"]["collate_fn"]["base_size_repeat"])
        job = self.begin(image_size=2448)
        self.assertEqual([self.run_(job)["settings"][key] for key in ("image_size", "image_height")], [2448, 2048])
        self.assertIn([2448, 2048], self.ok(self.client.get(f"{HTTP}/options"))["image_sizes"])

    def test_the_station_goes_first(self):
        area = gpu.area()
        self.assertIsNone(gpu.station_busy(area))
        seen = []
        real = gpu.StationSignal.begin
        with patch.object(gpu.StationSignal, "begin", lambda signal_: (real(signal_), seen.append(gpu.station_busy(area)))):
            self.client.post("/analyze_dfine", json={})
        self.assertEqual(seen, ["inspecting"])
        self.assertIsNone(gpu.station_busy(area, time.time() + gpu.QUIET_SECONDS + 1))
        self.client.get("/operator/system_status")
        self.assertEqual(gpu.read_json(area / "station.json")["running"], 0)
        self.send("/camera-hub/arm", {"storage": "station"})
        self.assertEqual(gpu.station_busy(area, time.time() + 9999), "armed")
        self.send("/camera-hub/disarm", {})
        self.assertIsNone(gpu.station_busy(area, time.time() + 9999))
        gpu.write_json(area / "station.json", {"pid": 2 ** 22 + 5, "running": 1, "armed": True, "at": time.time()})
        self.assertIsNone(gpu.station_busy(area))  # That application is gone.

    def test_batches_wait(self):
        area, told = gpu.area(), []

        class Progress:
            def show(self, **values):
                told.append(values.get("waiting"))

        gpu.write_json(area / "station.json", {"pid": os.getpid(), "running": 0, "armed": True, "at": 0})
        threading.Timer(0.7, lambda: gpu.write_json(area / "station.json", {"pid": os.getpid(), "running": 0, "armed": False, "at": 0})).start()
        begun = time.monotonic()
        self.assertEqual(list(dfine_entry.Paced([1, 2], Progress(), area)), [1, 2])
        self.assertGreater(time.monotonic() - begun, 0.6)
        self.assertEqual((told[0], told[-1]), ("armed", None))

    def test_memory_for_the_station(self):
        gb = 1024 ** 3
        self.assertEqual(gpu.memory_limit(12 * gb, 12 * gb, 3 * gb), 9 * gb)
        self.assertEqual(gpu.memory_limit(6 * gb, 12 * gb, 3 * gb), 5 * gb)
        self.assertEqual(gpu.memory_limit(gb // 2, 12 * gb, 3 * gb), 0)

    def test_the_best_model_survives_a_pause(self):
        folder = Path(tempfile.mkdtemp(prefix="best-"))

        def save(state, path):
            Path(path).write_text(state)
            if state == "broken":
                raise OSError("disk full")

        for start in ([(0, 0.5, "good"), (1, 0.4, "worse")], [(2, 0.45, "after pause"), (3, 0.5, "equal")], [(4, 0.6, "better")]):
            best = dfine_entry.Best(folder)  # A new process each time.
            store = dfine_entry.save_with(save, best)
            for epoch, value, state in start:
                best.measured(epoch, {"coco_eval_bbox": [value, value]})
                store(state, folder / "best_stg1.pth")
                store(f"last {epoch}", folder / "last.pth")
            if epoch == 3:
                self.assertEqual((folder / "best_stg1.pth").read_text(), "good")
        self.assertEqual(((folder / "best_stg1.pth").read_text(), gpu.read_json(folder / "best.json")["epoch"]), ("better", 4))
        with self.assertRaises(OSError):
            store("broken", folder / "last.pth")
        self.assertEqual((folder / "last.pth").read_text(), "last 4")


class RealTests(RunCase):
    def test_real_dfine_training_with_a_pause(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("No GPU")
        live = dfine.ROOT / "output" / "dfine_hgnetv2_s_custom" / "best_stg1.pth"
        before = live.stat().st_mtime_ns if live.is_file() else None
        with patch.object(dfine, "prepare", real_prepare), patch.dict(os.environ, {"AIE_TRAINING_GPU_RESERVE_MB": "2048"}):
            job = self.begin(epochs=3)
            thread = self.working()
            run = self.until(job, lambda run: run["epochs_done"] >= 1 or run["status"] == "failed", 120)
            self.assertIsNone(run["error"], self.ok(self.client.get(f"{HTTP}/{job}/log"))["log"][-3000:])
            self.act(job, "pause") if run["status"] == "running" else None
            thread.join(60)
            if self.run_(job)["status"] == "paused":
                self.act(job, "resume")
                drain()
        run, log = self.run_(job), self.ok(self.client.get(f"{HTTP}/{job}/log"))["log"]
        self.assertEqual((run["status"], run["epochs_done"], run["error"]), ("completed", 3, None), log[-3000:])
        self.assertIn("GPU memory limit for training", log)
        self.assertTrue(all("loss" in item for item in run["metrics"]))
        path, _name = runs.best_file(self.folder, self.project["projectId"], job)
        state = torch.load(path, map_location="cpu", weights_only=True)
        head = [value for key, value in state["ema"]["module"].items() if key.endswith("enc_score_head.weight")]
        self.assertEqual(head[0].shape[0], 2)
        self.assertEqual(live.stat().st_mtime_ns if live.is_file() else None, before)


if __name__ == "__main__":
    unittest.main()
