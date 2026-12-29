"""Starts the training worker as a process of its own, so a restart of the web application does not end a training."""

import os
import subprocess
import sys
import threading
import time

import os_compat
from app_config import APP_ROOT, logger
from training.process import gpu

COMMAND = [sys.executable, "-m", "training.process.worker"]
PAUSE_SECONDS = 20  # A worker that fails at once must not be started again with every request.
_LOCK = threading.Lock()
_STATE = {"process": None, "at": 0.0}


def ensure_worker(asked=False):
    """Start a worker unless one is alive. An extra one would find the lock taken and end.

    `asked` is for a user who starts or continues a run, which is never delayed.
    """
    with _LOCK:
        folder = gpu.area()
        folder.mkdir(parents=True, exist_ok=True)
        gpu.station.write()
        process = _STATE["process"]
        starting = process is not None and process.poll() is None
        early = not asked and process is not None and time.monotonic() - _STATE["at"] < PAUSE_SECONDS
        if starting or early or gpu.worker_alive(folder):
            return False
        log = folder / "worker.log"
        if log.is_file() and log.stat().st_size > 5 * 1024 ** 2:
            os.replace(log, folder / "worker.old.log")
        with open(log, "ab") as output:
            _STATE["process"] = subprocess.Popen(
                COMMAND, cwd=APP_ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                **os_compat.detached(), env={**os.environ, "AIE_PROJECTS_ROOT": str(folder.parent)})
        _STATE["at"] = time.monotonic()
        logger.info("Training worker started")
        return True
