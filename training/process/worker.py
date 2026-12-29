"""The training worker: takes waiting evaluations and trainings of all projects one after the other, then ends.

It starts the trainer as a child process, copies its results to the project
database, and carries out requests to pause or stop.
"""

import logging
import os
import signal
import threading
import time
import uuid

import os_compat
from annotation.store import AnnotationError, contained_path
from project_mgmt.service import now
from project_mgmt.storage import load_list, project_dir
from training import backends, evaluation, jobs, runs
from training.backends import common
from training.base import TrainingError
from training.execution import engine
from training.process import children, evaluate, gpu

LEASE_SECONDS = 300
HEARTBEAT_SECONDS = 60
POLL_SECONDS = 0.5
GPU_SECONDS = 2
log = logging.getLogger("training.worker")
_ending = threading.Event()


def main():
    if not os_compat.WINDOWS and os.fork():
        os._exit(0)  # The worker is then no child of the web application, so ending that with all its children spares it.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: _ending.set())
    _give_way()  # The station and the web application go first on the processor too.
    area = gpu.area()
    lock, failed = gpu.WorkerLock(area), set()
    while _next(failed) and lock.acquire():
        try:
            work(area, failed)
        finally:
            lock.release()  # A run queued just now saw a living worker, so look once more.


def _give_way():
    if os_compat.WINDOWS:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(10)


def _next(failed):
    """Evaluations first, because they are short and someone waits for them."""
    if _ending.is_set():
        return None
    projects = [item for item in _projects() if item[1] not in failed]
    for kind, source in (("evaluation", evaluation), ("run", runs)):
        found = source.next_queued(projects)
        if found:
            return kind, *found
    return None


def work(area, failed):
    gpu.write_json(area / "worker.json", {"pid": os.getpid(), "job_id": None})
    card = gpu.GpuLock(area)
    while not card.acquire():  # A retrain from the station pages runs.
        if _next(failed) is None:
            return
        _ending.wait(GPU_SECONDS)
    try:
        _work(area, failed)
    finally:
        card.release()


def _work(area, failed):
    while (found := _next(failed)) is not None:
        kind, job_id, folder, project_id = found
        gpu.write_json(area / "worker.json", {"pid": os.getpid(), "job_id": job_id})
        try:
            if kind == "evaluation":
                evaluate.execute(area, folder, project_id, job_id, _ending)
            else:
                Run(area, folder, project_id, job_id).execute()
        except Exception:
            log.exception("%s %s could not be recorded", kind.capitalize(), job_id)
            failed.add(project_id)  # Its database does not work now. The other projects go on.


def _projects():
    for entry in load_list().get("projects") or []:
        try:
            folder = project_dir(entry.get("folder") or entry.get("name"))
            if folder.is_dir():
                yield folder, entry["projectId"]
        except Exception:
            log.exception("A project could not be read")


class Run:
    def __init__(self, area, folder, project_id, job_id):
        self.area, self.folder, self.project_id, self.job_id = area, folder, project_id, job_id
        self.worker_id = "w_" + uuid.uuid4().hex
        self.child, self.seen, self.best, self.document, self.backend = None, {}, None, None, None
        self.quiet = threading.Event()

    def execute(self):
        log.info("Run %s starts", self.job_id)
        try:
            engine.claim_job(self.folder, self.project_id, self.job_id, self.worker_id, "worker", LEASE_SECONDS, in_order=False)
        except TrainingError as error:
            cancelled = jobs.get_job(self.folder, self.project_id, self.job_id)["status"] == "cancelled"
            runs.update(self.folder, self.job_id, status="cancelled" if cancelled else "failed", error=None if cancelled else error.message, finished_at=now())
            return
        with runs._writing(self.folder) as connection:
            started = connection.execute(
                "UPDATE training_runs SET status = 'running', worker_id = ?, request = NULL, starts = starts + 1, started_at = COALESCE(started_at, ?) "
                "WHERE job_id = ? AND status = 'queued'", (self.worker_id, now(), self.job_id)).rowcount
        if not started:  # Stopped by the user a moment ago.
            engine.release_job(self.folder, self.project_id, self.job_id, self.worker_id, "worker", "Stopped before the start.")
            return
        beat = threading.Thread(target=self._heartbeat, daemon=True)
        beat.start()
        self.before = runs._row(self.folder, self.project_id, self.job_id)["seconds"]
        self.begun = time.monotonic()
        try:
            self._move("starting", "execution_start_requested", "Training is prepared.")
            jobs.record_execution(self.folder, self.project_id, self.job_id, "running", "worker", "Training started.")
            status, error, note = self._train()
        except (TrainingError, AnnotationError) as problem:
            status, error, note = "failed", problem.message, None
        except Exception:
            log.exception("Run %s failed", self.job_id)
            status, error, note = "failed", "The training could not be carried out. See projects/_training/worker.log.", None
        finally:
            children.end(self.child)
            self.quiet.set()
            beat.join()
        self._finish(status, error, note, self.before + time.monotonic() - self.begun)

    def _train(self):
        self.document = runs.snapshot(self.folder, self.project_id, self.job_id)
        self.backend = backends.get(self.document["trainer_id"])
        reason = jobs._dataset_queue_problem(self.folder, self.project_id, jobs.get_job(self.folder, self.project_id, self.job_id))
        if reason:
            raise TrainingError(reason, 409)
        details = runs._version(self.folder, self.project_id, self.document["dataset_version_id"])
        if details is None:
            raise TrainingError("The dataset version was not found.", 404)
        target = runs.run_dir(self.folder, self.job_id)
        target.mkdir(parents=True, exist_ok=True)
        (target / common.STATE).unlink(missing_ok=True)
        command = self.backend.prepare(target, self.document, contained_path(self.folder, details["relative_dir"]), resume=True)
        self._move("running", "execution_started", "Training started.")
        with open(target / "train.log", "ab") as output:
            output.write(f"\n--- {now()} ---\n".encode())
            output.flush()
            self.child = children.begin(command, target, self.area, output)
        while True:
            code = self.child.poll()
            self._copy_metrics(target)
            if code is not None:
                return ("completed", None, None) if code == 0 else ("failed", self.backend.explain(runs.tail(target / "train.log")), None)
            request, _by = runs.requested(self.folder, self.job_id)
            if request == "stop":
                return "cancelled", None, None
            if request == "pause":
                return "paused", None, None
            if _ending.is_set():
                return "interrupted", "The computer or the training service was shut down.", None
            if self._no_progress(target):
                return "completed", None, f"Stopped early: no better result in {self.document['early_stopping']['patience']} epochs."
            _ending.wait(POLL_SECONDS)

    def _finish(self, status, error, note, seconds):
        by = runs.requested(self.folder, self.job_id)[1] or "worker"
        if status in ("paused", "interrupted"):
            runs.release(self.folder, self.project_id, self.job_id, self.worker_id, "Training paused." if status == "paused" else error)
            finished = None
        else:
            if status == "cancelled":
                self._move("cancellation_requested", "cancellation_requested", "Stop requested.", by)
                self._move("cancelling", "cancelling", "Training is stopping.", by)
            self._move(status, f"execution_{status}", error or "Training ended.", by)
            jobs.record_execution(self.folder, self.project_id, self.job_id, status, by, error or note or f"Training {status}.")
            finished = now()
        if self.backend is not None:
            self.backend.clean(runs.run_dir(self.folder, self.job_id), status == "completed")
        runs.update(self.folder, self.job_id, status=status, request=None, error=error, note=note, seconds=seconds, finished_at=finished)
        log.info("Run %s: %s %s", self.job_id, status, error or "")

    def _copy_metrics(self, target):
        found = self.backend.read_metrics(target)
        new = {epoch: values for epoch, values in found.items() if self.seen.get(epoch) != values}
        best = gpu.read_json(target / common.BEST)
        if new or best != self.best:  # The best model is saved after the results of its epoch.
            runs.save_metrics(self.folder, self.job_id, new, best)
            runs.update(self.folder, self.job_id, seconds=self.before + time.monotonic() - self.begun)
            self.seen, self.best = found, best

    def _no_progress(self, target):
        rule = self.document["early_stopping"]
        best = gpu.read_json(target / common.BEST)
        return bool(rule["enabled"] and best and self.seen and max(self.seen) - best["epoch"] >= rule["patience"])

    def _move(self, state, event, reason, by="worker"):
        engine.transition(self.folder, self.project_id, self.job_id, self.worker_id, state, by, event, reason[:240])

    def _heartbeat(self):
        while not self.quiet.wait(HEARTBEAT_SECONDS):
            try:
                engine.heartbeat(self.folder, self.project_id, self.job_id, self.worker_id, LEASE_SECONDS)
            except Exception:
                log.exception("Heartbeat of run %s failed", self.job_id)  # The lease lasts for several.


if __name__ == "__main__":
    main()
