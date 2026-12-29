"""What the backends share inside the training process."""

import os
import sys
import threading
import time
from pathlib import Path

import os_compat
from training.backends.common import STATE
from training.process.gpu import memory_limit, station_busy, write_json

SMALLEST = 2 * 1024 ** 3


class Progress:
    """Tells the worker where training is. Written at most once a second."""

    def __init__(self, folder):
        self.path, self.at, self.epoch, self.phase = Path(folder) / STATE, 0, 0, "starting"

    def show(self, force=False, **more):
        if force or time.time() - self.at >= 1:
            self.at = time.time()
            write_json(self.path, {"epoch": self.epoch, "phase": self.phase, **more})


def wait_for_station(progress, signals, step, steps):
    """Call this before every batch."""
    while (reason := station_busy(signals)) is not None:
        progress.show(step=step, steps=steps, waiting=reason)
        time.sleep(0.5)
    progress.show(step=step, steps=steps)


class Paced:
    """A data loader that waits while the station needs the GPU."""

    def __init__(self, loader, progress, signals):
        self._loader, self._progress, self._signals = loader, progress, signals

    def __len__(self):
        return len(self._loader)

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def __iter__(self):
        for index, batch in enumerate(self._loader):
            wait_for_station(self._progress, self._signals, index, len(self))
            yield batch


def follow_parent(parent):
    """End with the worker. Without it nobody could stop this process or read its results."""
    if os_compat.WINDOWS:
        import psutil

        # In a virtual environment python.exe starts the real interpreter, so the worker is not the direct parent.
        try:
            alive = psutil.Process(parent).is_running
        except psutil.NoSuchProcess:
            os._exit(3)
    else:
        def alive():
            return os.getppid() == parent

    def watch():
        while alive():
            time.sleep(1)
        os._exit(3)
    threading.Thread(target=watch, daemon=True).start()


def limit_memory(torch):
    reserve = int(os.environ.get("AIE_TRAINING_GPU_RESERVE_MB") or 3072) * 1024 ** 2
    free, total = torch.cuda.mem_get_info()
    limit = memory_limit(free, total, reserve)
    if limit < SMALLEST:
        sys.exit("AIE-ERROR: Too little GPU memory is free. Close other programs that use the GPU, then start again.")
    torch.cuda.set_per_process_memory_fraction(limit / total)
    print(f"GPU memory limit for training: {limit // 1024 ** 2} MB of {total // 1024 ** 2} MB", flush=True)
