"""Differences between Linux and Windows that more than one module needs."""

import os
import shutil
import subprocess
import time

WINDOWS = os.name == "nt"


def pid_exists(pid):
    """For Windows, where `os.kill(pid, 0)` is not a check: it sends Ctrl+C to the process."""
    import psutil

    try:
        return psutil.pid_exists(int(pid))
    except (TypeError, ValueError, OverflowError):
        return False


def replace(source, target):
    """`os.replace`. Windows refuses it while another process has the target open, so try for a second."""
    for _ in range(50 if WINDOWS else 0):
        try:
            return os.replace(source, target)
        except PermissionError:
            time.sleep(0.02)
    return os.replace(source, target)


def link(source, target):
    """A symbolic link. Windows allows these only to administrators, so use a hard link there, or a copy on another disk."""
    try:
        os.symlink(source, target)
    except OSError:
        if not WINDOWS:
            raise
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)


def detached():
    """Options for `Popen` so that a child outlives this process and its console window."""
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def end_tree(pid, patience=10):
    """Windows has no process groups to signal, so end the process and everything it started."""
    import psutil

    try:
        parent = psutil.Process(pid)
        family = [*parent.children(recursive=True), parent]
    except psutil.NoSuchProcess:
        return
    for process in family:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    psutil.wait_procs(family, timeout=patience)
