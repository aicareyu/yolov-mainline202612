"""Execution lifecycle. Callers must pass through these transitions."""

from training.base import TrainingError

ALLOWED = {
    ("queued", "claimed"),
    ("claimed", "starting"),
    ("starting", "running"),
    ("running", "cancellation_requested"),
    ("cancellation_requested", "cancelling"),
    ("cancelling", "cancelled"),
    ("running", "completed"),
    ("running", "failed"),
    ("claimed", "failed"),
    ("starting", "failed"),
    ("interrupted", "failed"),
    ("claimed", "interrupted"),
    ("starting", "interrupted"),
    ("running", "interrupted"),
    ("interrupted", "recovery_required"),
    ("recovery_required", "queued"),
    ("recovery_required", "failed"),
}

HEARTBEAT_STATES = {"claimed", "starting", "running", "cancellation_requested", "cancelling"}
TERMINAL_STATES = {"completed", "failed", "cancelled", "recovery_required"}


def require_transition(previous, new):
    if (previous, new) not in ALLOWED:
        raise TrainingError(f"Execution cannot move from {previous} to {new}.", 409)
    return new
