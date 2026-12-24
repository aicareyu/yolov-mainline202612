"""One background thread for file work such as dataset imports.

State lives in the caller's database, not here. After a restart the caller
sees a job whose owner is gone and can resume it.
"""

import queue
import threading
import uuid

# Identifies this process. A job owned by another token belongs to another or an earlier process.
PROCESS_TOKEN = uuid.uuid4().hex


class JobRunner:
    def __init__(self, name):
        self._name = name
        self._queue = queue.Queue()
        self._active = {}
        self._lock = threading.Lock()
        self._thread = None

    def submit(self, key, function):
        """Queue one job. Returns False when the same key is already queued or running."""
        with self._lock:
            if key in self._active:
                return False
            self._active[key] = threading.Event()
            self._queue.put((key, function))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
                self._thread.start()
        return True

    def is_active(self, key):
        with self._lock:
            return key in self._active

    def wait(self, key, timeout=None):
        """Block until the job leaves the queue. Returns False on timeout."""
        with self._lock:
            event = self._active.get(key)
        return True if event is None else event.wait(timeout)

    def _loop(self):
        while True:
            key, function = self._queue.get()
            try:
                function()
            except Exception:
                # The job records its own failure. The thread must survive for the next job.
                from app_config import logger

                logger.exception("Background job %s ended with an error", key)
            finally:
                with self._lock:
                    event = self._active.pop(key, None)
                if event is not None:
                    event.set()


import_runner = JobRunner("dataset-import")
export_runner = JobRunner("dataset-export")
label_runner = JobRunner("auto-annotation")
