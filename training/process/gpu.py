"""One training at a time, and the station always goes first.

Files in `<projects>/_training/` connect the web application, the worker, and
the trainer. The operating system releases the lock when the worker ends for
any reason, so a held lock proves that a worker is alive.
"""

import json
import os
import threading
import time
from pathlib import Path

import os_compat

if os_compat.WINDOWS:
    import msvcrt
else:
    import fcntl

QUIET_SECONDS = 5  # Training goes on this long after the last inspection.
STUCK_SECONDS = 900  # A request that takes longer does not hold training for ever.


def area(root=None):
    if root is None:
        from project_mgmt.storage import projects_root

        root = projects_root()
    return Path(root) / "_training"


def hand_over(lock, process, seconds=30):
    """Let go of the lock and wait until `process`, which calls `keep_gpu`, has it."""
    lock.release()
    end = time.time() + seconds
    while process.poll() is None and time.time() < end and not _held(GpuLock(lock.path.parent)):
        time.sleep(0.05)


# Worker --------------------------------------------------------------------
class WorkerLock:
    """Held as long as its process lives."""

    name = "worker.lock"

    def __init__(self, folder):
        self.path = Path(folder) / self.name
        self._file = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a")
        try:
            if os_compat.WINDOWS:
                os.lseek(handle.fileno(), 0, os.SEEK_SET)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._file = handle
        return True

    def release(self):
        if self._file is not None:
            self._file.close()
            self._file = None


class GpuLock(WorkerLock):
    """Held while something trains: the worker, or a retrain from the station pages."""

    name = "gpu.lock"

    def fileno(self):
        """For `pass_fds`: a child process that gets this keeps the lock until it ends."""
        return self._file.fileno()


def take_gpu():
    """The lock for a training outside the worker, or None while another training runs."""
    lock = GpuLock(area())
    return lock if lock.acquire() else None


def keep_gpu():
    """For a retrain script on Windows, where a child cannot inherit a lock: take it as soon as the web application lets go."""
    lock = GpuLock(area())
    while not lock.acquire():
        time.sleep(0.03)
    return lock


def other_training(folder):
    """True while a retrain from the station pages runs."""
    return _held(GpuLock(folder)) and current_job(folder) is None


def worker_alive(folder):
    return _held(WorkerLock(folder))


def _held(lock):
    if not lock.path.exists():
        return False
    if lock.acquire():
        lock.release()
        return False
    return True


def current_job(folder):
    """The job of the living worker, or None."""
    return (read_json(Path(folder) / "worker.json") or {}).get("job_id") if worker_alive(folder) else None


# Station -------------------------------------------------------------------
class StationSignal:
    """Written by the web application while it inspects or while the camera line is armed."""

    def __init__(self):
        self._lock = threading.Lock()
        self._running = 0
        self._armed = False
        self._at = 0.0

    def begin(self):
        with self._lock:
            self._running += 1
            self._at = time.time()
            self._write()

    def end(self):
        with self._lock:
            self._running = max(0, self._running - 1)
            self._at = time.time()
            self._write()

    def armed(self, value):
        with self._lock:
            if self._armed != bool(value):
                self._armed = bool(value)
                self._write()

    def write(self):
        with self._lock:
            self._write()

    def _write(self):
        folder = area()
        if folder.is_dir():  # It exists once a training was started. Before that nobody reads the signal.
            write_json(folder / "station.json", {"pid": os.getpid(), "running": self._running, "armed": self._armed, "at": self._at})


station = StationSignal()


def station_busy(folder, now=None):
    """'armed', 'inspecting', or None."""
    state = read_json(Path(folder) / "station.json")
    if not state or not _alive(state.get("pid")):
        return None
    if state.get("armed"):
        return "armed"
    age = (now or time.time()) - float(state.get("at") or 0)
    if age < QUIET_SECONDS or (state.get("running") and age < STUCK_SECONDS):
        return "inspecting"
    return None


def _alive(pid):
    if os_compat.WINDOWS:
        return os_compat.pid_exists(pid)
    try:
        os.kill(int(pid), 0)
    except PermissionError:
        return True
    except (OSError, TypeError, ValueError):
        return False
    return True


# Memory --------------------------------------------------------------------
def memory_limit(free, total, reserve):
    """Bytes training may use: the reserve stays free for the station, and so does 1 GB of what is free now."""
    return max(0, min(free - 1024 ** 3, total - reserve))


# Small files ---------------------------------------------------------------
def read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    os_compat.replace(temporary, path)
