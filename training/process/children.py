"""Processes that the worker starts for training and evaluating."""

import os
import signal
import subprocess

import os_compat
from training.backends import common


def begin(command, folder, area, output):
    return subprocess.Popen(
        command, cwd=folder, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, **os_compat.detached(),
        env={**common.environment(), "AIE_TRAINING_WORKER_PID": str(os.getpid()), "AIE_TRAINING_AREA": str(area)})


def end(child):
    if child is None:
        return
    if os_compat.WINDOWS:
        os_compat.end_tree(child.pid)
        child.wait(10)
        return
    for name, patience in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        try:
            os.killpg(child.pid, name)  # Its loader processes end with it.
            child.wait(patience)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            continue
        if child.poll() is not None:
            return
