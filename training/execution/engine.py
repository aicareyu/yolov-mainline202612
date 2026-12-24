"""Claim, lease, heartbeat, and recovery records for a future worker.

The database transaction is the lock. No thread or timer is started here.
"""

import hashlib
import json
import os
import platform
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone

from training.base import TrainingError
from training.execution.process import DisabledProcessLauncher
from training.execution.state import HEARTBEAT_STATES, require_transition
from training.jobs import _db_path, _read

NOTICE = (
    "Real training execution is disabled. "
    "This phase implements execution infrastructure and simulation-only lifecycle testing."
)
_LOCAL = threading.Lock()
_LAUNCHER = DisabledProcessLauncher()
DEFAULT_LEASE_SECONDS = 30
DEFAULT_GRACE_SECONDS = 15
LEASE_STATES = {"active", "expired", "released", "revoked", "recovery_pending", "closed"}
RECOVERY_DECISIONS = {
    "wait_for_heartbeat",
    "mark_recovery_pending",
    "mark_worker_interrupted",
    "close_stale_lease",
    "require_operator_review",
    "eligible_for_explicit_requeue",
    "mark_failed",
}
_OPEN_STATES = {"closed", "revoked", "released"}


def simulation_enabled():
    return os.environ.get("AIE_TRAINING_SIMULATION") == "1"


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def execution_status(folder, project_id):
    payload = {
        "execution_available": False,
        "process_launch_available": False,
        "simulation_enabled": simulation_enabled(),
        "real_running_jobs": 0,
        "background_workers": 0,
        "simulated_leases": [],
        "leases": [],
        "workers": [],
        "message": NOTICE,
    }
    connection = _read(folder)
    if connection is None:
        return payload
    try:
        if not _table(connection, "training_execution_leases"):
            return payload
        rows = connection.execute(
            """
            SELECT * FROM training_execution_leases
            WHERE project_id = ?
            ORDER BY claimed_at, job_id
            """,
            (project_id,),
        ).fetchall()
        public = [_public_lease(row) for row in rows]
        payload["leases"] = public
        payload["simulated_leases"] = [item for item in public if item["active"]]
        if _table(connection, "training_execution_workers"):
            workers = connection.execute(
                """
                SELECT * FROM training_execution_workers
                WHERE project_id = ?
                ORDER BY created_at, worker_id
                """,
                (project_id,),
            ).fetchall()
            payload["workers"] = [_public_worker(row) for row in workers]
        return payload
    finally:
        connection.close()


def get_execution(folder, project_id, job_id):
    _require_job(folder, project_id, job_id)
    connection = _read(folder)
    try:
        lease = None
        if connection is not None and _table(connection, "training_execution_leases"):
            lease = connection.execute(
                "SELECT * FROM training_execution_leases WHERE job_id = ? AND project_id = ?",
                (job_id, project_id),
            ).fetchone()
        return {
            "job_id": job_id,
            "project_id": project_id,
            "execution_state": lease["execution_state"] if lease else "queued",
            "lease": _public_lease(lease) if lease else None,
            "execution_available": False,
            "process_launch_available": False,
            "requeue_eligible": bool(_cell(lease, "requeue_eligible", 0)) if lease else False,
            "recovery_decision": _cell(lease, "recovery_decision", None) if lease else None,
            "message": NOTICE,
        }
    finally:
        if connection is not None:
            connection.close()


def list_events(folder, project_id, job_id):
    _require_job(folder, project_id, job_id)
    connection = _read(folder)
    try:
        if connection is None or not _table(connection, "training_execution_events"):
            return []
        rows = connection.execute(
            """
            SELECT * FROM training_execution_events
            WHERE project_id = ? AND job_id = ?
            ORDER BY rowid
            """,
            (project_id, job_id),
        ).fetchall()
        return [_event_row(row) for row in rows]
    finally:
        if connection is not None:
            connection.close()


def claim_job(folder, project_id, job_id, worker_id, actor, lease_seconds=DEFAULT_LEASE_SECONDS, simulation=False, in_order=True):
    """`in_order=False` is for the training worker, which has its own order across projects."""
    worker = _worker_id(worker_id)
    seconds = _seconds(lease_seconds, "Lease")
    with _LOCAL:
        connection = _write(folder)
        try:
            _ensure_schema(connection)
            job = _lock_job(connection, project_id, job_id)
            _require_claimable(connection, job)
            existing = _lease_row(connection, project_id, job_id)
            if _blocks_claim(existing):
                raise TrainingError("This job already has execution ownership.", 409)
            if _worker_revoked(connection, worker):
                raise TrainingError("This worker can no longer claim execution.", 409)
            if _worker_busy(connection, worker):
                raise TrainingError("This worker already owns a job.", 409)
            head = _next_claimable(connection, project_id)
            if in_order and head != job_id:
                raise TrainingError("Claim the next queued job before this one.", 409)
            moment = utc_now()
            expiry = _expiry(moment, seconds)
            lease_id = uuid.uuid4().hex
            if existing is not None:
                _revoke_worker(connection, existing["worker_id"], moment)
                _snapshot(connection, existing, moment, "Previous lease closed before a new claim.")
            _upsert_worker(connection, worker, project_id, "claimed", moment)
            if existing is None:
                connection.execute(
                    """
                    INSERT INTO training_execution_leases (
                        job_id, project_id, worker_id, execution_state, claimed_at, heartbeat_at,
                        lease_expires_at, active, simulation, updated_at, lease_id, lease_state,
                        closed_at, release_reason, recovery_decision, requeue_eligible
                    ) VALUES (?, ?, ?, 'claimed', ?, ?, ?, 1, ?, ?, ?, 'active', NULL, NULL, NULL, 0)
                    """,
                    (job_id, project_id, worker, moment, moment, expiry, int(bool(simulation)), moment, lease_id),
                )
            else:
                connection.execute(
                    """
                    UPDATE training_execution_leases
                    SET worker_id = ?, execution_state = 'claimed', claimed_at = ?, heartbeat_at = ?,
                        lease_expires_at = ?, active = 1, simulation = ?, updated_at = ?, lease_id = ?,
                        lease_state = 'active', closed_at = NULL, release_reason = NULL,
                        recovery_decision = NULL, requeue_eligible = 0
                    WHERE job_id = ? AND project_id = ?
                    """,
                    (
                        worker, moment, moment, expiry, int(bool(simulation)), moment, lease_id,
                        job_id, project_id,
                    ),
                )
            _snapshot(connection, _lease_row(connection, project_id, job_id), moment, "Lease claimed.")
            _event(
                connection, job_id, project_id, worker, "job_claimed", "queued", "claimed",
                actor, moment, "Job claimed for execution.",
                bool(simulation), {"lease_expires_at": expiry, "lease_id": lease_id},
            )
            connection.execute("COMMIT")
        except Exception as exc:
            _fail(connection, exc)
        finally:
            connection.close()
    return get_execution(folder, project_id, job_id)


def heartbeat(folder, project_id, job_id, worker_id, lease_seconds=DEFAULT_LEASE_SECONDS):
    worker = _worker_id(worker_id)
    seconds = _seconds(lease_seconds, "Lease")
    with _LOCAL:
        connection = _write(folder)
        try:
            _ensure_schema(connection)
            lease = _owned_lease(connection, project_id, job_id, worker)
            if _lease_state(lease) != "active":
                raise TrainingError("This lease is not active.", 409)
            if lease["execution_state"] not in HEARTBEAT_STATES:
                raise TrainingError("This execution state does not accept a heartbeat.", 409)
            moment = utc_now()
            if _past_grace(lease, moment, DEFAULT_GRACE_SECONDS):
                raise TrainingError("The lease grace period has ended.", 409)
            expiry = _expiry(moment, seconds)
            updated = connection.execute(
                """
                UPDATE training_execution_leases
                SET heartbeat_at = ?, lease_expires_at = ?, updated_at = ?
                WHERE job_id = ? AND project_id = ? AND worker_id = ? AND active = 1
                  AND lease_state = 'active'
                  AND COALESCE(lease_id, '') = ?
                """,
                (moment, expiry, moment, job_id, project_id, worker, _cell(lease, "lease_id", "") or ""),
            )
            if updated.rowcount != 1:
                raise TrainingError("This lease changed before the heartbeat was recorded.", 409)
            connection.execute(
                """
                UPDATE training_execution_workers
                SET updated_at = ?, last_seen_at = ?, state = ?
                WHERE worker_id = ?
                """,
                (moment, moment, lease["execution_state"], worker),
            )
            _snapshot(connection, _lease_row(connection, project_id, job_id), moment, "Heartbeat recorded.")
            _event(
                connection, job_id, project_id, worker, "worker_heartbeat",
                lease["execution_state"], lease["execution_state"], worker, moment,
                "Heartbeat recorded.", bool(lease["simulation"]), {"lease_expires_at": expiry, "lease_id": _cell(lease, "lease_id", "")},
            )
            connection.execute("COMMIT")
        except Exception as exc:
            _fail(connection, exc)
        finally:
            connection.close()
    return get_execution(folder, project_id, job_id)


def transition(folder, project_id, job_id, worker_id, new_state, actor, event_type, reason, simulation=None):
    worker = _worker_id(worker_id)
    with _LOCAL:
        connection = _write(folder)
        try:
            _ensure_schema(connection)
            lease = _owned_lease(connection, project_id, job_id, worker)
            previous = lease["execution_state"]
            require_transition(previous, new_state)
            moment = utc_now()
            active = 0 if new_state in {"completed", "failed", "cancelled", "recovery_required"} else 1
            lease_state = {
                "completed": "closed",
                "failed": "closed",
                "cancelled": "closed",
                "recovery_required": "recovery_pending",
            }.get(new_state, _lease_state(lease))
            marked = bool(lease["simulation"]) if simulation is None else bool(simulation)
            connection.execute(
                """
                UPDATE training_execution_leases
                SET execution_state = ?, active = ?, simulation = ?, updated_at = ?, lease_state = ?
                WHERE job_id = ? AND project_id = ? AND worker_id = ? AND active = 1
                """,
                (new_state, active, int(marked), moment, lease_state, job_id, project_id, worker),
            )
            connection.execute(
                """
                UPDATE training_execution_workers
                SET state = ?, updated_at = ?, last_seen_at = ?
                WHERE worker_id = ?
                """,
                (new_state, moment, moment, worker),
            )
            _snapshot(connection, _lease_row(connection, project_id, job_id), moment, reason)
            _event(
                connection, job_id, project_id, worker, event_type, previous, new_state,
                actor, moment, reason, marked, {"lease_id": _cell(lease, "lease_id", "")},
            )
            connection.execute("COMMIT")
        except Exception as exc:
            _fail(connection, exc)
        finally:
            connection.close()
    return get_execution(folder, project_id, job_id)


def release_job(folder, project_id, job_id, worker_id, actor, reason):
    worker = _worker_id(worker_id)
    clean = _reason(reason, "Enter a reason for releasing this lease.")
    with _LOCAL:
        connection = _write(folder)
        try:
            _ensure_schema(connection)
            lease = _owned_lease(connection, project_id, job_id, worker)
            previous = lease["execution_state"]
            require_transition(previous, "interrupted")
            moment = utc_now()
            updated = connection.execute(
                """
                UPDATE training_execution_leases
                SET execution_state = 'interrupted', active = 0, lease_state = 'released',
                    release_reason = ?, closed_at = ?, updated_at = ?, requeue_eligible = 0
                WHERE job_id = ? AND project_id = ? AND worker_id = ? AND active = 1
                  AND COALESCE(lease_id, '') = ?
                """,
                (clean, moment, moment, job_id, project_id, worker, _cell(lease, "lease_id", "") or ""),
            )
            if updated.rowcount != 1:
                raise TrainingError("This lease changed before the release was recorded.", 409)
            _revoke_worker(connection, worker, moment)
            released = _lease_row(connection, project_id, job_id)
            _snapshot(connection, released, moment, clean)
            _event(
                connection, job_id, project_id, worker, "lease_released", previous, "interrupted",
                actor, moment, clean, bool(lease["simulation"]),
                _recovery_metadata(lease, previous, "interrupted", "released", False),
            )
            _event(
                connection, job_id, project_id, worker, "worker_interrupted", previous, "interrupted",
                actor, moment, "Worker released the claim. The job was not requeued.",
                bool(lease["simulation"]),
                _recovery_metadata(lease, previous, "interrupted", "released", False),
            )
            connection.execute("COMMIT")
        except Exception as exc:
            _fail(connection, exc)
        finally:
            connection.close()
    view = get_execution(folder, project_id, job_id)
    view["requeued"] = False
    return view


def assess_recovery(folder, project_id, job_id, actor, grace_seconds=DEFAULT_GRACE_SECONDS):
    grace = _seconds(grace_seconds, "Grace")
    _require_job(folder, project_id, job_id)
    with _LOCAL:
        connection = _write(folder)
        try:
            _ensure_schema(connection)
            job = _lock_job(connection, project_id, job_id)
            lease = _lease_row(connection, project_id, job_id)
            moment = utc_now()
            findings = _findings(lease, moment, grace)
            state = lease["execution_state"] if lease else "queued"
            worker = lease["worker_id"] if lease else ""
            simulation = bool(lease["simulation"]) if lease else False
            decision = _recommend(lease, findings, job["status"])
            prior = connection.execute(
                """
                SELECT COUNT(*) AS total FROM training_execution_events
                WHERE project_id = ? AND job_id = ? AND event_type = 'recovery_assessed'
                """,
                (project_id, job_id),
            ).fetchone()["total"]
            metadata = {
                "findings": findings,
                "requeued": False,
                "recovery_decision": decision,
                "previous_assessments": int(prior),
                "applied": False,
            }
            _event(
                connection, job_id, project_id, worker, "recovery_assessed", state, state,
                actor, moment, "Recovery assessed. The job was not requeued.", simulation, metadata,
            )
            _event(
                connection, job_id, project_id, worker, "recovery_action_recorded", state, state,
                actor, moment, "No automatic requeue.", simulation,
                {"action": "no_requeue", "requeued": False, "recovery_decision": decision, "applied": False},
            )
            connection.execute("COMMIT")
        except Exception as exc:
            _fail(connection, exc)
        finally:
            connection.close()
    view = get_execution(folder, project_id, job_id)
    view["findings"] = findings
    view["requeued"] = False
    view["expired"] = "lease_expired" in findings
    view["decision"] = decision
    view["applied"] = False
    return view


def create_worker(folder, project_id, metadata=None):
    """Register one worker identity. This does not start a thread or claim a job."""
    clean_metadata = _metadata(metadata)
    with _LOCAL:
        connection = _write(folder)
        try:
            _ensure_schema(connection)
            worker = _worker_id("w_" + uuid.uuid4().hex)
            moment = utc_now()
            connection.execute(
                """
                INSERT INTO training_execution_workers (
                    worker_id, project_id, host_label, state, created_at, updated_at,
                    process_id, metadata_json, last_seen_at
                ) VALUES (?, ?, ?, 'registered', ?, ?, ?, ?, ?)
                """,
                (worker, project_id, _host_label(), moment, moment, os.getpid(), json.dumps(clean_metadata), moment),
            )
            connection.execute("COMMIT")
        except Exception as exc:
            _fail(connection, exc)
        finally:
            connection.close()
    return _read_worker(folder, project_id, worker, private=True)


def decide_recovery(folder, project_id, job_id, actor, decision, reason, grace_seconds=DEFAULT_GRACE_SECONDS):
    chosen = (decision or "").strip()
    if chosen not in RECOVERY_DECISIONS:
        raise TrainingError("Recovery decision is not supported.", 400)
    clean = _reason(reason, "Enter a recovery reason.")
    grace = _seconds(grace_seconds, "Grace")
    with _LOCAL:
        connection = _write(folder)
        try:
            _ensure_schema(connection)
            job = _lock_job(connection, project_id, job_id)
            lease = _lease_row(connection, project_id, job_id)
            if lease is None:
                raise TrainingError("This job has no lease to recover.", 409)
            moment = utc_now()
            previous = lease["execution_state"]
            new_state, lease_state, active = _apply_decision(
                connection, job, lease, chosen, actor, moment, grace, clean
            )
            connection.execute("COMMIT")
            applied = (new_state, lease_state, active, moment, previous, lease)
        except Exception as exc:
            _fail(connection, exc)
        finally:
            connection.close()
    view = get_execution(folder, project_id, job_id)
    view["decision"] = chosen
    view["applied"] = True
    view["requeued"] = False
    _ = applied
    return view


def requeue_execution(folder, project_id, job_id, actor, reason):
    clean = _reason(reason, "Enter a recovery reason.")
    with _LOCAL:
        connection = _write(folder)
        try:
            _ensure_schema(connection)
            job = _lock_job(connection, project_id, job_id)
            if job["status"] == "cancelled":
                raise TrainingError("Cancelled jobs cannot be requeued.", 409)
            _require_claimable(connection, job)
            lease = _lease_row(connection, project_id, job_id)
            if lease is None:
                raise TrainingError("This job has no lease to requeue.", 409)
            if lease["active"]:
                raise TrainingError("An active lease is still open.", 409)
            if _lease_state(lease) not in _OPEN_STATES:
                raise TrainingError("Close or revoke the lease before requeue.", 409)
            if lease["execution_state"] in {"completed", "failed", "cancelled"}:
                raise TrainingError("Completed, failed, or cancelled execution cannot be requeued.", 409)
            if _cell(lease, "recovery_decision", None) != "eligible_for_explicit_requeue":
                raise TrainingError("Record an explicit recovery decision before requeue.", 409)
            if int(_cell(lease, "requeue_eligible", 0) or 0) == 1:
                raise TrainingError("This job is already eligible to reclaim.", 409)
            moment = utc_now()
            updated = connection.execute(
                """
                UPDATE training_execution_leases
                SET requeue_eligible = 1, updated_at = ?
                WHERE job_id = ? AND project_id = ? AND active = 0
                  AND COALESCE(lease_id, '') = ?
                  AND recovery_decision = 'eligible_for_explicit_requeue'
                  AND execution_state NOT IN ('completed', 'failed', 'cancelled')
                """,
                (moment, job_id, project_id, _cell(lease, "lease_id", "") or ""),
            )
            if updated.rowcount != 1:
                raise TrainingError("This lease changed before the requeue was recorded.", 409)
            _revoke_worker(connection, lease["worker_id"], moment)
            updated = _lease_row(connection, project_id, job_id)
            _snapshot(connection, updated, moment, clean)
            _event(
                connection, job_id, project_id, lease["worker_id"], "execution_requeued",
                lease["execution_state"], lease["execution_state"], actor, moment, clean,
                bool(lease["simulation"]),
                _recovery_metadata(lease, lease["execution_state"], lease["execution_state"], "eligible_for_explicit_requeue", True),
            )
            connection.execute("COMMIT")
        except Exception as exc:
            _fail(connection, exc)
        finally:
            connection.close()
    view = get_execution(folder, project_id, job_id)
    view["requeued"] = False
    view["requeue_eligible"] = True
    view["execution_available"] = False
    return view


def refuse_process_launch(**details):
    _LAUNCHER.launch(**details)


def _apply_decision(connection, job, lease, decision, actor, moment, grace, reason):
    previous = lease["execution_state"]
    state = _lease_state(lease)
    past = _past_grace(lease, moment, grace)
    if job["status"] == "cancelled" and decision in {"eligible_for_explicit_requeue", "mark_recovery_pending", "mark_worker_interrupted"}:
        raise TrainingError("Cancelled jobs cannot be requeued.", 409)
    if previous in {"cancellation_requested", "cancelling"} and decision != "require_operator_review":
        raise TrainingError("Cancellation is in progress.", 409)
    if _cell(lease, "recovery_decision", None) == decision and decision in {
        "wait_for_heartbeat", "require_operator_review", "eligible_for_explicit_requeue",
    }:
        raise TrainingError("This recovery decision is already recorded.", 409)
    if decision == "wait_for_heartbeat":
        if state != "active" or not lease["active"] or past:
            raise TrainingError("Wait for a heartbeat is no longer available.", 409)
        new_state, lease_state, active = previous, "active", 1
    elif decision == "mark_recovery_pending":
        if state == "recovery_pending":
            raise TrainingError("Recovery is already pending.", 409)
        if not past or state != "active" or not lease["active"] or previous not in {"claimed", "starting", "running"}:
            raise TrainingError("Mark recovery pending only after the grace period.", 409)
        new_state, lease_state, active = previous, "recovery_pending", 0
    elif decision == "mark_worker_interrupted":
        if state not in {"active", "recovery_pending"} or previous not in {"claimed", "starting", "running"}:
            raise TrainingError("This lease cannot be marked interrupted.", 409)
        if state == "active" and not past:
            raise TrainingError("The lease grace period has not ended.", 409)
        require_transition(previous, "interrupted")
        new_state, lease_state, active = "interrupted", "revoked", 0
    elif decision == "close_stale_lease":
        if state == "closed":
            raise TrainingError("This lease is already closed.", 409)
        if state == "active" and lease["active"] and not past:
            raise TrainingError("An active lease cannot be closed.", 409)
        new_state, lease_state, active = previous, "closed", 0
    elif decision == "require_operator_review":
        new_state, lease_state, active = previous, state, int(bool(lease["active"]))
    elif decision == "eligible_for_explicit_requeue":
        if previous in {"completed", "failed", "cancelled"}:
            raise TrainingError("Completed, failed, or cancelled execution cannot be requeued.", 409)
        if job["status"] != "queued" or lease["active"] or state not in _OPEN_STATES:
            raise TrainingError("Close or revoke the lease before authorizing requeue.", 409)
        new_state, lease_state, active = previous, state, 0
    elif decision == "mark_failed":
        if state == "active" and not past:
            raise TrainingError("Mark failed only after the grace period.", 409)
        require_transition(previous, "failed")
        new_state, lease_state, active = "failed", "closed", 0
    else:
        raise TrainingError("Recovery decision is not supported.", 400)
    updated_row = connection.execute(
        """
        UPDATE training_execution_leases
        SET execution_state = ?, lease_state = ?, active = ?, recovery_decision = ?, updated_at = ?,
            closed_at = CASE
                WHEN ? IN ('closed', 'released', 'revoked') THEN COALESCE(closed_at, ?)
                ELSE closed_at
            END,
            requeue_eligible = 0
        WHERE job_id = ? AND project_id = ?
          AND COALESCE(lease_id, '') = ?
          AND execution_state = ?
          AND lease_state = ?
        """,
        (
            new_state, lease_state, active, decision, moment, lease_state, moment,
            job["job_id"], job["project_id"], _cell(lease, "lease_id", "") or "",
            previous, state,
        ),
    )
    if updated_row.rowcount != 1:
        raise TrainingError("This lease changed before the recovery decision was recorded.", 409)
    if active == 0:
        _revoke_worker(connection, lease["worker_id"], moment)
    updated = _lease_row(connection, job["project_id"], job["job_id"])
    _snapshot(connection, updated, moment, reason)
    _event(
        connection, job["job_id"], job["project_id"], lease["worker_id"], "recovery_action_recorded",
        previous, new_state, actor, moment, reason, bool(lease["simulation"]),
        _recovery_metadata(lease, previous, new_state, decision, False),
    )
    return new_state, lease_state, active


def _recommend(lease, findings, job_status):
    if lease is None:
        return "ownership_missing"
    execution = lease["execution_state"]
    if job_status == "cancelled" or execution in {"cancellation_requested", "cancelling", "completed", "failed", "cancelled"}:
        return "require_operator_review"
    state = _lease_state(lease)
    if "lease_expired" in findings and state == "active":
        return "mark_recovery_pending"
    if "lease_current" in findings:
        return "wait_for_heartbeat"
    if state == "recovery_pending":
        return "mark_worker_interrupted"
    if state in _OPEN_STATES:
        return "eligible_for_explicit_requeue"
    return "require_operator_review"


def _blocks_claim(lease):
    if lease is None:
        return False
    open_lease = _lease_state(lease) in _OPEN_STATES and not lease["active"] and int(_cell(lease, "requeue_eligible", 0) or 0) == 1
    return not open_lease


def _lease_state(lease):
    value = _cell(lease, "lease_state", None)
    if value in LEASE_STATES:
        return value
    return "active" if lease and lease["active"] else "closed"


def _past_grace(lease, moment, grace):
    return moment > _plus(lease["lease_expires_at"], grace)


def _recovery_metadata(lease, previous, new_state, decision, requeued):
    return {
        "previous_state": previous,
        "new_state": new_state,
        "previous_worker": lease["worker_id"] if lease else "",
        "previous_lease": _cell(lease, "lease_id", "") if lease else "",
        "recovery_decision": decision,
        "requeued": bool(requeued),
        "simulation": bool(lease["simulation"]) if lease else False,
    }


def _findings(lease, moment, grace):
    if lease is None:
        return ["ownership_missing"]
    findings = []
    if not lease["active"]:
        findings.append("ownership_inactive")
    deadline = _plus(lease["lease_expires_at"], grace)
    if moment > deadline:
        findings.append("lease_expired")
    if lease["execution_state"] in {"starting", "running"} and "lease_expired" in findings:
        findings.append("execution_stuck")
    if not findings:
        findings.append("lease_current")
    return findings


def _require_claimable(connection, job):
    if job["status"] == "cancelled":
        raise TrainingError("Cancelled jobs cannot be claimed.", 409)
    if job["status"] != "queued":
        raise TrainingError("Only a queued job can be claimed.", 409)
    queue = connection.execute(
        "SELECT active FROM training_job_queue WHERE job_id = ? AND project_id = ?",
        (job["job_id"], job["project_id"]),
    ).fetchone()
    if queue is None or not queue["active"]:
        raise TrainingError("Only a queued job can be claimed.", 409)
    latest = connection.execute(
        """
        SELECT result FROM training_job_validations
        WHERE project_id = ? AND job_id = ?
        ORDER BY rowid DESC LIMIT 1
        """,
        (job["project_id"], job["job_id"]),
    ).fetchone()
    if latest is None or latest["result"] != "ready":
        raise TrainingError("Claim a job only after explicit validation has passed.", 409)


def _next_claimable(connection, project_id):
    rows = connection.execute(
        """
        SELECT queue.job_id
        FROM training_job_queue AS queue
        JOIN training_jobs AS job ON job.job_id = queue.job_id AND job.project_id = queue.project_id
        WHERE queue.project_id = ? AND queue.active = 1 AND job.status = 'queued'
          AND NOT EXISTS (
            SELECT 1 FROM training_execution_leases AS lease
            WHERE lease.job_id = queue.job_id AND lease.project_id = queue.project_id
              AND NOT (
                COALESCE(lease.requeue_eligible, 0) = 1
                AND COALESCE(lease.lease_state, '') IN ('closed', 'revoked', 'released')
                AND lease.active = 0
              )
          )
        ORDER BY CASE queue.priority
            WHEN 'critical' THEN 0
            WHEN 'high' THEN 1
            WHEN 'normal' THEN 2
            ELSE 3 END,
            queue.job_created_at,
            queue.rowid
        LIMIT 1
        """,
        (project_id,),
    ).fetchone()
    if rows is None:
        raise TrainingError("No queued job is available to claim.", 409)
    return rows["job_id"]


def _owned_lease(connection, project_id, job_id, worker):
    lease = _lease_row(connection, project_id, job_id)
    if lease is None or not lease["active"]:
        raise TrainingError("This job has no active execution owner.", 409)
    if lease["worker_id"] != worker:
        raise TrainingError("This worker does not own the job.", 409)
    return lease


def _lease_row(connection, project_id, job_id):
    if not _table(connection, "training_execution_leases"):
        return None
    return connection.execute(
        "SELECT * FROM training_execution_leases WHERE job_id = ? AND project_id = ?",
        (job_id, project_id),
    ).fetchone()


def _worker_busy(connection, worker):
    row = connection.execute(
        "SELECT job_id FROM training_execution_leases WHERE worker_id = ? AND active = 1",
        (worker,),
    ).fetchone()
    return row is not None


def _lock_job(connection, project_id, job_id):
    row = connection.execute(
        "SELECT * FROM training_jobs WHERE job_id = ? AND project_id = ?",
        (job_id, project_id),
    ).fetchone()
    if row is None:
        raise TrainingError("Training job was not found.", 404)
    return row


def _require_job(folder, project_id, job_id):
    connection = _read(folder)
    if connection is None:
        raise TrainingError("Training job was not found.", 404)
    try:
        row = connection.execute(
            "SELECT job_id FROM training_jobs WHERE job_id = ? AND project_id = ?",
            (job_id, project_id),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise TrainingError("Training job was not found.", 404)


def _event(connection, job_id, project_id, worker_id, event_type, previous, new, actor, moment, reason, simulation, metadata):
    connection.execute(
        """
        INSERT INTO training_execution_events (
            event_id, job_id, project_id, worker_id, event_type, previous_state, new_state,
            actor, created_at, reason, simulation, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            uuid.uuid4().hex, job_id, project_id, worker_id or "", event_type, previous, new,
            actor or "", moment, reason, int(bool(simulation)), json.dumps(metadata or {}),
        ),
    )


def _public_lease(row):
    return {
        "job_id": row["job_id"],
        "lease_id": _cell(row, "lease_id", "") or "",
        "worker_id": row["worker_id"],
        "execution_state": row["execution_state"],
        "lease_state": _lease_state(row),
        "claimed_at": row["claimed_at"],
        "heartbeat_at": row["heartbeat_at"],
        "lease_expires_at": row["lease_expires_at"],
        "heartbeat_age_seconds": _age(row["heartbeat_at"]),
        "active": bool(row["active"]),
        "simulation": bool(row["simulation"]),
        "requeue_eligible": bool(int(_cell(row, "requeue_eligible", 0) or 0)),
        "recovery_decision": _cell(row, "recovery_decision", None),
        "execution_available": False,
    }


def _public_worker(row, private=False):
    payload = {
        "worker_id": row["worker_id"],
        "state": row["state"],
        "created_at": row["created_at"],
        "last_seen_at": _cell(row, "last_seen_at", None) or row["updated_at"],
        "host_label": row["host_label"],
        "execution_available": False,
    }
    if private:
        payload["process_id"] = _cell(row, "process_id", None)
    return payload


def _event_row(row):
    return {
        "event_id": row["event_id"],
        "job_id": row["job_id"],
        "project_id": row["project_id"],
        "worker_id": row["worker_id"],
        "event_type": row["event_type"],
        "previous_state": row["previous_state"],
        "new_state": row["new_state"],
        "actor": row["actor"],
        "created_at": row["created_at"],
        "reason": row["reason"],
        "simulation": bool(row["simulation"]),
        "metadata": json.loads(row["metadata_json"]),
    }


def _upsert_worker(connection, worker, project_id, state, moment):
    connection.execute(
        """
        INSERT INTO training_execution_workers (
            worker_id, project_id, host_label, state, created_at, updated_at,
            process_id, metadata_json, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, '{}', ?)
        ON CONFLICT(worker_id) DO UPDATE SET
            state = excluded.state,
            updated_at = excluded.updated_at,
            last_seen_at = excluded.last_seen_at
        """,
        (worker, project_id, _host_label(), state, moment, moment, os.getpid(), moment),
    )


def _revoke_worker(connection, worker, moment):
    if not worker:
        return
    connection.execute(
        "UPDATE training_execution_workers SET state = 'revoked', updated_at = ? WHERE worker_id = ?",
        (moment, worker),
    )


def _worker_revoked(connection, worker):
    row = connection.execute(
        "SELECT state FROM training_execution_workers WHERE worker_id = ?",
        (worker,),
    ).fetchone()
    return row is not None and row["state"] == "revoked"


def _snapshot(connection, lease, moment, reason):
    if lease is None:
        return
    connection.execute(
        """
        INSERT INTO training_execution_lease_history (
            history_id, lease_id, job_id, project_id, worker_id, lease_state, execution_state,
            claimed_at, heartbeat_at, lease_expires_at, active, simulation, recorded_at, reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            uuid.uuid4().hex, _cell(lease, "lease_id", "") or "", lease["job_id"], lease["project_id"],
            lease["worker_id"], _lease_state(lease), lease["execution_state"], lease["claimed_at"],
            lease["heartbeat_at"], lease["lease_expires_at"], int(bool(lease["active"])),
            int(bool(lease["simulation"])), moment, reason,
        ),
    )


def _read_worker(folder, project_id, worker_id, private=False):
    connection = _read(folder)
    try:
        row = connection.execute(
            "SELECT * FROM training_execution_workers WHERE worker_id = ? AND project_id = ?",
            (worker_id, project_id),
        ).fetchone()
    finally:
        if connection is not None:
            connection.close()
    if row is None:
        raise TrainingError("Worker was not found.", 404)
    return _public_worker(row, private=private)


def _fail(connection, exc):
    try:
        connection.execute("ROLLBACK")
    except sqlite3.Error:
        pass
    if isinstance(exc, TrainingError):
        raise exc
    if isinstance(exc, sqlite3.OperationalError):
        raise TrainingError("The execution database is busy. Retry the operation.", 409) from exc
    if isinstance(exc, sqlite3.IntegrityError):
        text = str(exc).lower()
        if "foreign key" in text:
            raise TrainingError("Training job was not found.", 404) from exc
        raise TrainingError("This job already has execution ownership.", 409) from exc
    raise exc


def _host_label():
    return hashlib.sha256((platform.node() or "unknown").encode()).hexdigest()[:12]


def _reason(value, message):
    clean = (value or "").strip()
    if not clean or len(clean) > 240:
        raise TrainingError(message, 400)
    return clean


def _metadata(value):
    if value is None:
        return {}
    if not isinstance(value, dict) or len(value) > 8:
        raise TrainingError("Worker metadata must be a small object.", 400)
    clean = {}
    for key, item in value.items():
        name = str(key).strip()
        if not name or len(name) > 40 or not isinstance(item, (str, int)) or isinstance(item, bool):
            raise TrainingError("Worker metadata must be a small object.", 400)
        text = str(item)
        if len(text) > 80 or "/" in text or "\\" in text:
            raise TrainingError("Worker metadata must be a small object.", 400)
        clean[name] = text
    return clean


def _age(moment):
    try:
        then = datetime.fromisoformat(moment)
        if then.tzinfo is None:
            then = then.replace(tzinfo=timezone.utc)
        now = datetime.fromisoformat(utc_now())
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return max(0, int((now - then).total_seconds()))
    except (TypeError, ValueError):
        return None


def _cell(row, name, default):
    if row is None or name not in row.keys():
        return default
    value = row[name]
    return default if value is None else value


def _worker_id(value):
    clean = (value or "").strip()
    if not clean or len(clean) > 40 or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in clean):
        raise TrainingError("Enter a worker id.", 400)
    return clean


def _seconds(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > 3600:
        raise TrainingError(f"{label} seconds must be from 1 to 3600.", 400)
    return value


def _expiry(moment, seconds):
    return _plus(moment, seconds)


def _plus(moment, seconds):
    parsed = datetime.fromisoformat(moment)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (parsed + timedelta(seconds=seconds)).isoformat()


def _write(folder):
    path = _db_path(folder)
    if not path.is_file():
        raise TrainingError("Training job was not found.", 404)
    connection = sqlite3.connect(path, timeout=5, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("BEGIN IMMEDIATE")
    return connection


def _ensure_schema(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_execution_workers (
            worker_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            host_label TEXT NOT NULL,
            state TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_execution_leases (
            job_id TEXT PRIMARY KEY REFERENCES training_jobs(job_id),
            project_id TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            execution_state TEXT NOT NULL,
            claimed_at TEXT NOT NULL,
            heartbeat_at TEXT NOT NULL,
            lease_expires_at TEXT NOT NULL,
            active INTEGER NOT NULL,
            simulation INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_execution_events (
            event_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL REFERENCES training_jobs(job_id),
            project_id TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            previous_state TEXT,
            new_state TEXT,
            actor TEXT NOT NULL,
            created_at TEXT NOT NULL,
            reason TEXT NOT NULL,
            simulation INTEGER NOT NULL,
            metadata_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_execution_processes (
            process_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL REFERENCES training_jobs(job_id),
            project_id TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            state TEXT NOT NULL,
            requested_at TEXT NOT NULL,
            simulation INTEGER NOT NULL
        )
        """
    )
    _add_column(connection, "training_execution_workers", "process_id", "INTEGER")
    _add_column(connection, "training_execution_workers", "metadata_json", "TEXT NOT NULL DEFAULT '{}'")
    _add_column(connection, "training_execution_workers", "last_seen_at", "TEXT")
    _add_column(connection, "training_execution_leases", "lease_id", "TEXT")
    _add_column(connection, "training_execution_leases", "lease_state", "TEXT NOT NULL DEFAULT 'active'")
    _add_column(connection, "training_execution_leases", "closed_at", "TEXT")
    _add_column(connection, "training_execution_leases", "release_reason", "TEXT")
    _add_column(connection, "training_execution_leases", "recovery_decision", "TEXT")
    _add_column(connection, "training_execution_leases", "requeue_eligible", "INTEGER NOT NULL DEFAULT 0")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_execution_lease_history (
            history_id TEXT PRIMARY KEY,
            lease_id TEXT NOT NULL,
            job_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            worker_id TEXT NOT NULL,
            lease_state TEXT NOT NULL,
            execution_state TEXT NOT NULL,
            claimed_at TEXT NOT NULL,
            heartbeat_at TEXT NOT NULL,
            lease_expires_at TEXT NOT NULL,
            active INTEGER NOT NULL,
            simulation INTEGER NOT NULL,
            recorded_at TEXT NOT NULL,
            reason TEXT NOT NULL
        )
        """
    )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_execution_events_job ON training_execution_events (project_id, job_id)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_execution_leases_worker ON training_execution_leases (worker_id, active)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_execution_lease_history_job ON training_execution_lease_history (project_id, job_id)")
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_execution_one_active_worker
        ON training_execution_leases (worker_id)
        WHERE active = 1
        """
    )


def _add_column(connection, table, name, declaration):
    if _column(connection, table, name):
        return
    connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def _column(connection, table, name):
    rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    return any(row["name"] == name for row in rows)


def _table(connection, name):
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None
