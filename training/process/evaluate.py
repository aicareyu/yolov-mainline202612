"""One evaluation, carried out by the worker."""

import logging
import shutil
import sys

from annotation.store import AnnotationError
from training import evaluation, runs
from training.backends import common
from training.base import TrainingError
from training.process import children, gpu

COMMAND = [sys.executable, "-m", "training.backends.evaluate_entry"]
POLL_SECONDS = 0.2
log = logging.getLogger("training.worker")


def execute(area, folder, project_id, evaluation_id, ending):
    """`ending` is set when the computer shuts down. The evaluation then has to be started again."""
    if not evaluation.claim(folder, evaluation_id):
        return
    log.info("Evaluation %s starts", evaluation_id)
    status, error, target, child = "failed", None, evaluation.area(folder, evaluation_id), None
    try:
        task = evaluation.task(folder, project_id, evaluation_id)
        shutil.rmtree(target, ignore_errors=True)  # From a start that was interrupted
        target.mkdir(parents=True)
        gpu.write_json(target / "task.json", task)
        with open(target / "evaluate.log", "wb") as output:
            child = children.begin(COMMAND, target, area, output)
        status, error = _follow(child, folder, evaluation_id, target, ending)
    except (TrainingError, AnnotationError) as problem:
        error = problem.message
    except Exception:
        log.exception("Evaluation %s failed", evaluation_id)
        error = "The evaluation could not be carried out. See projects/_training/worker.log."
    finally:
        children.end(child)
        for name in ("task.json", "settings.yml", common.STATE):  # They hold paths of this computer.
            (target / name).unlink(missing_ok=True)
        shutil.rmtree(target / "work", ignore_errors=True)
    evaluation.finish(folder, evaluation_id, status, error)
    log.info("Evaluation %s: %s %s", evaluation_id, status, error or "")


def _follow(child, folder, evaluation_id, target, ending):
    while (code := child.poll()) is None:
        if evaluation.stop_requested(folder, evaluation_id):
            return "cancelled", None
        if ending.is_set():
            return "failed", "The computer or the training service was shut down. Start the evaluation again."
        ending.wait(POLL_SECONDS)
    if code == 0 and (target / "result.json").is_file():
        return "completed", None
    return "failed", common.explain(runs.tail(target / "evaluate.log"), "The evaluation")
