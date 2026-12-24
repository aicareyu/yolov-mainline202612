"""Explicit simulation steps. This module does not call a trainer or start a process."""

from training.base import TrainingError
from training.execution.engine import claim_job, release_job, transition

_ACTIONS = {
    "starting": ("starting", "execution_start_requested", "Simulated start requested."),
    "running": ("running", "execution_started", "Simulated running state recorded."),
    "request_cancellation": ("cancellation_requested", "cancellation_requested", "Simulated cancellation requested."),
    "cancelling": ("cancelling", "cancelling", "Simulated cancellation in progress."),
    "cancelled": ("cancelled", "execution_cancelled", "Simulated cancellation completed."),
    "completed": ("completed", "execution_completed", "Simulated completion recorded."),
    "failed": ("failed", "execution_failed", "Simulated failure recorded."),
    "interrupted": ("interrupted", "worker_interrupted", "Simulated worker interruption recorded."),
    "recovery_required": ("recovery_required", "recovery_action_recorded", "Simulated recovery state recorded."),
}


def simulate(folder, project_id, job_id, worker_id, action, actor):
    if action == "claim":
        result = claim_job(folder, project_id, job_id, worker_id, actor, simulation=True)
        result["simulation"] = True
        result["metrics"] = None
        return result
    if action == "release":
        result = release_job(
            folder, project_id, job_id, worker_id, actor,
            "Simulated release. The job was not requeued.",
        )
        result["simulation"] = True
        result["metrics"] = None
        return result
    chosen = _ACTIONS.get(action)
    if chosen is None:
        raise TrainingError("Simulation action is not supported.", 400)
    state, event_type, reason = chosen
    result = transition(
        folder, project_id, job_id, worker_id, state, actor, event_type, reason, simulation=True
    )
    result["simulation"] = True
    result["metrics"] = None
    return result
