"""Project-local training job records and queue planning.

Jobs keep an immutable configuration snapshot. Nothing in this module starts
training or a worker.
"""

import json
import sqlite3
import uuid
from pathlib import Path

from project_mgmt.service import now
from training.base import TrainingError
from training.configuration import _range_errors, get_configuration, list_revisions
from training.dataset_adapter import assess_dataset
from training.environment import inspect_environment
from training.preflight import _environment_errors, _environment_warnings, _public_environment
from training.registry import get_trainer

NOTICE = (
    "Training execution is not available in this development phase. "
    "Jobs are created for configuration validation and queue-management testing only."
)
FUTURE_STATUSES = ("running", "failed", "completed")
PRIORITIES = ("low", "normal", "high", "critical")
ACTIVE_STATUSES = {"created", "validating", "ready", "blocked", "queued", "cancelled"}
CANCELLABLE = {"created", "queued", "ready", "blocked"}


def list_jobs(folder, project_id):
    connection = _read(folder)
    if connection is None:
        return _empty_dashboard()
    try:
        if not _has_table(connection, "training_jobs"):
            return _empty_dashboard()
        rows = connection.execute(
            """
            SELECT * FROM training_jobs
            WHERE project_id = ?
            ORDER BY created_at, job_id
            """,
            (project_id,),
        ).fetchall()
        positions = _positions(connection, project_id)
        latest = _latest_results(connection, project_id)
        jobs = [_summary(row, positions.get(row["job_id"]), latest.get(row["job_id"])) for row in rows]
        return {
            "jobs": jobs,
            "counts": _counts(jobs),
            "queue_count": sum(1 for item in jobs if item["status"] == "queued"),
            "execution_available": False,
            "future_statuses": list(FUTURE_STATUSES),
            "message": NOTICE,
            "empty_message": "" if jobs else "No training jobs have been created.",
        }
    finally:
        connection.close()


def get_job(folder, project_id, job_id):
    connection = _read(folder)
    if connection is None:
        raise TrainingError("Training job was not found.", 404)
    try:
        row = _find(connection, project_id, job_id)
        positions = _positions(connection, project_id)
        latest = _latest_results(connection, project_id)
        detail = _detail(row, positions.get(row["job_id"]), latest.get(row["job_id"]))
        detail["validations"] = _validations(connection, project_id, job_id)
        detail["queue"] = _queue_row(connection, project_id, job_id, positions.get(job_id))
        detail["dataset_matches"] = _dataset_matches(folder, project_id, row["dataset_version_id"], row["manifest_sha256"])
        return detail
    finally:
        connection.close()


def list_history(folder, project_id, job_id):
    get_job(folder, project_id, job_id)
    connection = _read(folder)
    try:
        rows = connection.execute(
            """
            SELECT * FROM training_job_events
            WHERE project_id = ? AND job_id = ?
            ORDER BY rowid
            """,
            (project_id, job_id),
        ).fetchall()
        return [_event_row(row) for row in rows]
    finally:
        connection.close()


def list_queue(folder, project_id):
    connection = _read(folder)
    if connection is None:
        return {"queue": [], "execution_available": False, "message": NOTICE}
    try:
        if not _has_table(connection, "training_job_queue"):
            return {"queue": [], "execution_available": False, "message": NOTICE}
        rows = _ordered_queue(connection, project_id)
        queue = []
        for index, row in enumerate(rows, start=1):
            job = _find(connection, project_id, row["job_id"])
            item = _summary(job, index, _latest_results(connection, project_id).get(job["job_id"]))
            item["queue_position"] = index
            item["dataset_matches"] = _dataset_matches(folder, project_id, job["dataset_version_id"], job["manifest_sha256"])
            queue.append(item)
        return {"queue": queue, "execution_available": False, "message": NOTICE}
    finally:
        connection.close()


def create_job(folder, project_id, username, payload):
    if not isinstance(payload, dict):
        raise TrainingError("Training job must be an object.", 400)
    configuration_id = (payload.get("configuration_id") or "").strip()
    if not configuration_id or "/" in configuration_id or "\\" in configuration_id:
        raise TrainingError("Select a validated training configuration.", 400)
    priority = _priority(payload.get("priority") or "normal")
    configuration = get_configuration(folder, project_id, configuration_id)
    if configuration["status"] == "archived":
        raise TrainingError("Archived configurations cannot be used to create a job.", 409)
    if configuration["status"] != "validated":
        raise TrainingError("Validate the configuration before creating a job.", 409)
    document = configuration["document"]
    trainer = get_trainer(document["trainer_id"])
    errors = trainer.supports(document)
    errors.extend(_range_errors(document))
    if errors:
        raise TrainingError(errors[0], 400)
    dataset = assess_dataset(
        folder, project_id, document["dataset_version_id"], document["class_mapping"], document["training_splits"]
    )
    if dataset["errors"]:
        raise TrainingError(dataset["errors"][0], 400)
    checksum = dataset["details"].get("manifest_sha256") or ""
    if not checksum:
        raise TrainingError("Dataset manifest checksum is missing.", 400)
    from annotation.coco_master import job_snapshot

    document = dict(document)
    document["dataset_master"] = job_snapshot(folder, project_id, document, checksum)
    revisions = list_revisions(folder, project_id, configuration_id)
    if not any(int(item["revision"]) == int(configuration["revision"]) for item in revisions):
        raise TrainingError("Configuration revision was not found.", 404)
    job_id = uuid.uuid4().hex
    moment = now()
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        _insert_job(connection, job_id, project_id, configuration, document, checksum, priority, username, moment)
        _insert_event(
            connection, job_id, project_id, "job_created", None, "created", username, moment,
            "Job created from the validated configuration. Training was not started.",
            {"priority": priority, "configuration_revision": configuration["revision"], "execution_available": False},
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return get_job(folder, project_id, job_id)


def validate_job(folder, project_id, job_id, username):
    current = get_job(folder, project_id, job_id)
    if current["status"] != "created":
        raise TrainingError("Validate a job while its status is created.", 409)
    report = _evaluate(folder, project_id, current)
    result = "blocked" if report["blockers"] else "ready"
    final_status = "blocked" if result == "blocked" else "ready"
    validation_id = uuid.uuid4().hex
    moment = now()
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock(connection, project_id, job_id)
        if row["status"] != "created":
            raise TrainingError("Validate a job while its status is created.", 409)
        _insert_event(
            connection, job_id, project_id, "validation_started", "created", "validating", username, moment,
            "Validation started. Training was not started.",
            {"execution_available": False},
        )
        _insert_validation(connection, validation_id, job_id, project_id, username, moment, result, report)
        connection.execute(
            """
            UPDATE training_jobs
            SET status = ?, updated_at = ?, revalidation_required = 0
            WHERE job_id = ? AND project_id = ? AND status = 'created'
            """,
            (final_status, moment, job_id, project_id),
        )
        event_type = "validation_passed" if result == "ready" else "validation_blocked"
        summary = "Validation passed management checks. Training execution is still unavailable." if result == "ready" else "Validation is blocked."
        _insert_event(
            connection, job_id, project_id, event_type, "validating", final_status, username, moment,
            summary, {"validation_id": validation_id, "execution_available": False},
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    detail = get_job(folder, project_id, job_id)
    detail["validation"] = _validation_payload(validation_id, job_id, project_id, username, moment, result, report)
    return detail


def queue_job(folder, project_id, job_id, username):
    current = get_job(folder, project_id, job_id)
    if current["status"] == "cancelled":
        _reject(folder, project_id, job_id, username, current["status"], "Cancelled jobs cannot be queued.")
        raise TrainingError("Cancelled jobs cannot be queued.", 409)
    if current.get("queue"):
        _reject(folder, project_id, job_id, username, current["status"], "This job is already in the queue.")
        raise TrainingError("This job is already in the queue.", 409)
    if current["status"] != "ready":
        _reject(folder, project_id, job_id, username, current["status"], "Only a ready job can enter the queue.")
        raise TrainingError("Only a ready job can enter the queue.", 409)
    if current.get("validation_result") != "ready":
        raise TrainingError("Queue a job only after explicit validation has passed.", 409)
    configuration = get_configuration(folder, project_id, current["configuration_id"])
    if configuration["status"] != "validated":
        raise TrainingError("Archived or invalid configurations cannot be newly queued.", 409)
    dataset_problem = _dataset_queue_problem(folder, project_id, current)
    if dataset_problem:
        _mark_revalidation(folder, project_id, job_id, username, dataset_problem)
        raise TrainingError(dataset_problem, 409)
    moment = now()
    connection = _write(folder)
    committed = False
    try:
        _ensure_schema(connection)
        row = _lock(connection, project_id, job_id)
        if row["status"] == "cancelled":
            raise TrainingError("Cancelled jobs cannot be queued.", 409)
        if row["status"] != "ready":
            raise TrainingError("Only a ready job can enter the queue.", 409)
        existing = connection.execute(
            "SELECT job_id, active FROM training_job_queue WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if existing is not None:
            _insert_event(
                connection, job_id, project_id, "rejected", row["status"], row["status"], username, moment,
                "This job is already in the queue.", {"operation": "queue"},
            )
            connection.execute("COMMIT")
            committed = True
            raise TrainingError("This job is already in the queue.", 409)
        connection.execute(
            """
            INSERT INTO training_job_queue (
                job_id, project_id, priority, job_created_at, queued_at, active
            ) VALUES (?, ?, ?, ?, ?, 1)
            """,
            (job_id, project_id, row["priority"], row["created_at"], moment),
        )
        connection.execute(
            """
            UPDATE training_jobs SET status = 'queued', updated_at = ?
            WHERE job_id = ? AND project_id = ? AND status = 'ready'
            """,
            (moment, job_id, project_id),
        )
        _insert_event(
            connection, job_id, project_id, "queue_entered", "ready", "queued", username, moment,
            "Job entered the planning queue. No worker was started.",
            {"priority": row["priority"], "execution_available": False},
        )
        connection.execute("COMMIT")
        committed = True
    except TrainingError:
        if not committed:
            connection.execute("ROLLBACK")
        raise
    except Exception:
        if not committed:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return get_job(folder, project_id, job_id)


def set_priority(folder, project_id, job_id, username, priority):
    chosen = _priority(priority)
    current = get_job(folder, project_id, job_id)
    if current["status"] == "cancelled":
        raise TrainingError("Cancelled jobs cannot change priority.", 409)
    if current["priority"] == chosen:
        return current
    moment = now()
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock(connection, project_id, job_id)
        if row["status"] == "cancelled":
            raise TrainingError("Cancelled jobs cannot change priority.", 409)
        previous = row["priority"]
        connection.execute(
            "UPDATE training_jobs SET priority = ?, updated_at = ? WHERE job_id = ? AND project_id = ?",
            (chosen, moment, job_id, project_id),
        )
        connection.execute(
            "UPDATE training_job_queue SET priority = ? WHERE job_id = ? AND project_id = ?",
            (chosen, job_id, project_id),
        )
        _insert_event(
            connection, job_id, project_id, "priority_changed", row["status"], row["status"], username, moment,
            f"Priority changed from {previous} to {chosen}.",
            {"previous_priority": previous, "priority": chosen},
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return get_job(folder, project_id, job_id)


def cancel_job(folder, project_id, job_id, username, reason):
    clean = (reason or "").strip()
    if not clean or len(clean) > 240:
        raise TrainingError("Enter a reason for cancelling this job.", 400)
    current = get_job(folder, project_id, job_id)
    if current["status"] not in CANCELLABLE:
        raise TrainingError("This job cannot be cancelled.", 409)
    moment = now()
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock(connection, project_id, job_id)
        if row["status"] not in CANCELLABLE:
            raise TrainingError("This job cannot be cancelled.", 409)
        previous = row["status"]
        connection.execute(
            """
            UPDATE training_jobs
            SET status = 'cancelled', updated_at = ?, cancelled_by = ?, cancelled_at = ?, cancel_reason = ?
            WHERE job_id = ? AND project_id = ?
            """,
            (moment, username or "", moment, clean, job_id, project_id),
        )
        connection.execute(
            "UPDATE training_job_queue SET active = 0 WHERE job_id = ? AND project_id = ?",
            (job_id, project_id),
        )
        _insert_event(
            connection, job_id, project_id, "cancelled", previous, "cancelled", username, moment,
            clean, {"reason": clean, "execution_available": False},
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return get_job(folder, project_id, job_id)


def record_execution(folder, project_id, job_id, status, username, summary):
    """Copy the state of a real training run to its job. Only a queued job stays in the queue."""
    if status not in ("queued", "cancelled", *FUTURE_STATUSES):
        raise TrainingError("That job status is not supported.", 400)
    moment = now()
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _find(connection, project_id, job_id)
        connection.execute("UPDATE training_jobs SET status = ?, updated_at = ? WHERE job_id = ? AND project_id = ?",
                           (status, moment, job_id, project_id))
        if status == "cancelled":
            connection.execute("UPDATE training_jobs SET cancelled_by = ?, cancelled_at = ?, cancel_reason = ? WHERE job_id = ?",
                               (username or "", moment, summary, job_id))
        connection.execute("UPDATE training_job_queue SET active = ? WHERE job_id = ? AND project_id = ?",
                           (int(status == "queued"), job_id, project_id))
        _insert_event(connection, job_id, project_id, f"execution_{status}", row["status"], status, username, moment, summary, {})
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _evaluate(folder, project_id, job):
    snapshot = job["snapshot"]
    blockers = []
    warnings = []
    checks = []
    configuration_result = {"exists": False, "project_match": False, "revision_exists": False, "live_status": None, "snapshot_errors": []}
    try:
        configuration = get_configuration(folder, project_id, job["configuration_id"])
        configuration_result["exists"] = True
        configuration_result["project_match"] = configuration["project_id"] == project_id
        revisions = list_revisions(folder, project_id, job["configuration_id"])
        configuration_result["revision_exists"] = any(int(item["revision"]) == int(job["configuration_revision"]) for item in revisions)
        configuration_result["live_status"] = configuration["status"]
    except TrainingError as exc:
        configuration = None
        blockers.append(exc.message)
    if not configuration_result["exists"]:
        checks.append({"name": "configuration_exists", "passed": False, "detail": "Configuration was not found."})
    else:
        checks.append({"name": "configuration_exists", "passed": True, "detail": "Configuration exists."})
    checks.append({"name": "configuration_project", "passed": configuration_result["project_match"], "detail": "Configuration belongs to this project."})
    if configuration_result["exists"] and not configuration_result["project_match"]:
        blockers.append("Configuration belongs to another project.")
    checks.append({
        "name": "configuration_revision",
        "passed": configuration_result["revision_exists"],
        "detail": "Captured configuration revision exists." if configuration_result["revision_exists"] else "Captured configuration revision was not found.",
    })
    if configuration_result["exists"] and not configuration_result["revision_exists"]:
        blockers.append("Captured configuration revision was not found.")
    trainer = None
    trainer_errors = []
    try:
        trainer = get_trainer(snapshot.get("trainer_id"))
        trainer_errors = trainer.supports(snapshot)
    except TrainingError as exc:
        trainer_errors = [exc.message]
    snapshot_errors = list(trainer_errors)
    snapshot_errors.extend(_range_errors(snapshot))
    configuration_result["snapshot_errors"] = snapshot_errors
    checks.append({"name": "snapshot_valid", "passed": not snapshot_errors, "detail": snapshot_errors[0] if snapshot_errors else "Captured configuration snapshot is valid."})
    blockers.extend(snapshot_errors)
    dataset_result = _dataset_result(folder, project_id, job)
    checks.append({"name": "dataset_exists", "passed": dataset_result["exists"], "detail": dataset_result["exists_detail"]})
    checks.append({"name": "dataset_integrity", "passed": dataset_result["integrity"], "detail": dataset_result["integrity_detail"]})
    checks.append({"name": "manifest_checksum", "passed": dataset_result["checksum_matches"], "detail": dataset_result["checksum_detail"]})
    checks.append({"name": "dataset_eligible", "passed": dataset_result["eligible"], "detail": dataset_result["eligible_detail"]})
    blockers.extend(dataset_result["blockers"])
    warnings.extend(dataset_result["warnings"])
    registered = trainer is not None
    architecture_ok = registered and snapshot.get("architecture") in trainer.architectures
    format_ok = registered and snapshot.get("dataset_format") in trainer.dataset_formats
    checks.append({"name": "trainer_registered", "passed": registered, "detail": "Trainer is registered." if registered else "Trainer is not supported."})
    checks.append({"name": "architecture_supported", "passed": architecture_ok, "detail": "Architecture is supported." if architecture_ok else "Architecture is not supported."})
    checks.append({"name": "dataset_format_supported", "passed": format_ok, "detail": "Dataset format is supported." if format_ok else "Dataset format is not supported."})
    if not registered:
        blockers.append("Trainer is not supported.")
    elif not architecture_ok:
        blockers.append(f"Architecture {snapshot.get('architecture')} is not supported by {trainer.display_name}.")
    elif not format_ok:
        blockers.append(f"Dataset format {snapshot.get('dataset_format')} is not supported by {trainer.display_name}.")
    environment = inspect_environment(folder)
    environment_errors = _environment_errors(snapshot, environment, trainer)
    environment_warnings = _environment_warnings(snapshot, environment)
    dependency_ok = False
    if trainer is not None and environment.get("readable", True):
        dependency_ok = bool((environment.get("frameworks") or {}).get(trainer.dependency))
        if not dependency_ok:
            environment_errors.append(f"{trainer.display_name} training dependencies are not installed.")
    elif trainer is not None:
        environment_errors.append("The compute environment could not be inspected.")
    checks.append({"name": "dependencies", "passed": dependency_ok, "detail": "Trainer dependencies are available." if dependency_ok else "Trainer dependencies are not available."})
    checks.append({"name": "environment", "passed": not environment_errors, "detail": environment_errors[0] if environment_errors else "Environment checks passed."})
    blockers.extend(environment_errors)
    warnings.extend(environment_warnings)
    preflight_ok = not blockers
    checks.append({"name": "preflight", "passed": preflight_ok, "detail": "Preflight blockers are clear." if preflight_ok else "Preflight reported blockers."})
    reported = bool(trainer.describe().get("execution_available")) if trainer is not None else False
    return {
        "blockers": _unique(blockers),
        "warnings": _unique(warnings),
        "checks": checks,
        "dataset": dataset_result["public"],
        "configuration": configuration_result,
        "trainer": {
            "registered": registered,
            "trainer_id": snapshot.get("trainer_id"),
            "architecture": snapshot.get("architecture"),
            "dataset_format": snapshot.get("dataset_format"),
            "supports_architecture": architecture_ok,
            "supports_format": format_ok,
            "dependency_available": dependency_ok,
            "trainer_reported_execution": reported,
            "execution_available": False,
        },
        "environment": _public_environment(environment),
        "execution_available": False,
    }


def _dataset_result(folder, project_id, job):
    snapshot = job["snapshot"]
    result = {
        "exists": False,
        "integrity": False,
        "checksum_matches": False,
        "eligible": False,
        "exists_detail": "Dataset version was not found.",
        "integrity_detail": "Dataset integrity was not checked.",
        "checksum_detail": "Dataset manifest checksum does not match the job snapshot.",
        "eligible_detail": "Dataset version is not eligible.",
        "blockers": [],
        "warnings": [],
        "public": {"available": False, "verified": False, "problems": [], "checksum_matches": False, "lifecycle": None},
    }
    try:
        dataset = assess_dataset(
            folder, project_id, job["dataset_version_id"], snapshot.get("class_mapping"), snapshot.get("training_splits")
        )
    except TrainingError as exc:
        result["blockers"].append(exc.message)
        result["public"]["problems"] = [exc.message]
        return result
    details = dataset["details"]
    verification = dataset["verification"]
    result["exists"] = True
    result["exists_detail"] = "Dataset version exists."
    result["integrity"] = bool(verification.get("verified")) and not any("integrity" in item.lower() or "checksum" in item.lower() for item in dataset["errors"])
    result["integrity_detail"] = "Dataset integrity verification passed." if verification.get("verified") else "Dataset integrity verification failed."
    current = details.get("manifest_sha256") or ""
    result["checksum_matches"] = current == job["manifest_sha256"]
    result["checksum_detail"] = "Manifest checksum matches the job snapshot." if result["checksum_matches"] else "Dataset manifest checksum does not match the job snapshot."
    eligible = not dataset["errors"] and result["checksum_matches"]
    result["eligible"] = eligible
    result["eligible_detail"] = "Dataset version remains eligible." if eligible else (dataset["errors"][0] if dataset["errors"] else result["checksum_detail"])
    result["warnings"] = list(dataset["warnings"])
    if not verification.get("verified"):
        result["blockers"].append("Dataset integrity verification failed.")
        result["blockers"].extend(verification.get("problems") or [])
    if not result["checksum_matches"]:
        result["blockers"].append("Dataset manifest checksum does not match the job snapshot.")
    for item in dataset["errors"]:
        if item not in result["blockers"]:
            result["blockers"].append(item)
    result["public"] = {
        "available": True,
        "verified": bool(verification.get("verified")),
        "problems": verification.get("problems") or [],
        "checksum_matches": result["checksum_matches"],
        "lifecycle": details.get("lifecycle"),
    }
    return result


def _dataset_queue_problem(folder, project_id, job):
    if not _dataset_matches(folder, project_id, job["dataset_version_id"], job["manifest_sha256"]):
        return "Dataset manifest checksum does not match the job snapshot."
    try:
        dataset = assess_dataset(
            folder, project_id, job["dataset_version_id"], job["snapshot"].get("class_mapping"), job["snapshot"].get("training_splits")
        )
    except TrainingError as exc:
        return exc.message
    if dataset["errors"]:
        return dataset["errors"][0]
    return ""


def _dataset_matches(folder, project_id, version_id, checksum):
    from annotation.coco_master import published_checksum

    master_checksum = published_checksum(folder, project_id, version_id)
    if master_checksum is not None:
        return master_checksum == checksum
    try:
        from annotation.training_dataset_versions import version_details
        details = version_details(folder, project_id, version_id)
    except Exception:
        return False
    return (details.get("manifest_sha256") or "") == checksum


def _mark_revalidation(folder, project_id, job_id, username, reason):
    moment = now()
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock(connection, project_id, job_id)
        connection.execute(
            "UPDATE training_jobs SET revalidation_required = 1, updated_at = ? WHERE job_id = ? AND project_id = ?",
            (moment, job_id, project_id),
        )
        _insert_event(
            connection, job_id, project_id, "rejected", row["status"], row["status"], username, moment,
            reason, {"operation": "queue", "revalidation_required": True},
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _reject(folder, project_id, job_id, username, status, reason):
    moment = now()
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        _insert_event(
            connection, job_id, project_id, "rejected", status, status, username, moment,
            reason, {"operation": "queue"},
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _priority(value):
    if not isinstance(value, str) or value not in PRIORITIES:
        raise TrainingError("Priority must be low, normal, high, or critical.", 400)
    return value


def _empty_dashboard():
    return {
        "jobs": [],
        "counts": {"total": 0, "created": 0, "ready": 0, "queued": 0, "blocked": 0, "cancelled": 0},
        "queue_count": 0,
        "execution_available": False,
        "future_statuses": list(FUTURE_STATUSES),
        "message": NOTICE,
        "empty_message": "No training jobs have been created.",
    }


def _counts(jobs):
    counts = {"total": len(jobs), "created": 0, "ready": 0, "queued": 0, "blocked": 0, "cancelled": 0}
    for item in jobs:
        if item["status"] in counts:
            counts[item["status"]] += 1
    return counts


def _summary(row, position, validation_result):
    return {
        "job_id": row["job_id"],
        "project_id": row["project_id"],
        "configuration_id": row["configuration_id"],
        "configuration_revision": row["configuration_revision"],
        "configuration_name": row["configuration_name"],
        "dataset_version_id": row["dataset_version_id"],
        "manifest_sha256": row["manifest_sha256"],
        "trainer_id": row["trainer_id"],
        "architecture": row["architecture"],
        "priority": row["priority"],
        "status": row["status"],
        "created_by": row["created_by"],
        "created_at": row["created_at"],
        "validation_result": validation_result,
        "queue_position": position,
        "revalidation_required": bool(row["revalidation_required"]),
        "execution_available": False,
        "message": NOTICE,
    }


def _detail(row, position, validation_result):
    detail = _summary(row, position, validation_result)
    detail.update({
        "snapshot": json.loads(row["snapshot_json"]),
        "updated_at": row["updated_at"],
        "cancelled_by": row["cancelled_by"],
        "cancelled_at": row["cancelled_at"],
        "cancel_reason": row["cancel_reason"],
        "future_statuses": list(FUTURE_STATUSES),
    })
    return detail


def _validation_payload(validation_id, job_id, project_id, username, moment, result, report):
    return {
        "validation_id": validation_id,
        "job_id": job_id,
        "project_id": project_id,
        "user_id": username or "",
        "created_at": moment,
        "result": result,
        "checks": report["checks"],
        "blockers": report["blockers"],
        "warnings": report["warnings"],
        "dataset": report["dataset"],
        "configuration": report["configuration"],
        "trainer": report["trainer"],
        "environment": report["environment"],
        "execution_available": False,
        "message": NOTICE,
    }


def _insert_job(connection, job_id, project_id, configuration, document, checksum, priority, username, moment):
    connection.execute(
        """
        INSERT INTO training_jobs (
            job_id, project_id, configuration_id, configuration_revision, configuration_name,
            snapshot_json, dataset_version_id, manifest_sha256, trainer_id, architecture,
            priority, status, revalidation_required, created_by, created_at, updated_at,
            cancelled_by, cancelled_at, cancel_reason, execution_available
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'created', 0, ?, ?, ?, NULL, NULL, NULL, 0)
        """,
        (
            job_id, project_id, configuration["configuration_id"], int(configuration["revision"]),
            document.get("name") or configuration.get("name") or "", json.dumps(document),
            document["dataset_version_id"], checksum, document["trainer_id"], document["architecture"],
            priority, username or "", moment, moment,
        ),
    )


def _insert_validation(connection, validation_id, job_id, project_id, username, moment, result, report):
    connection.execute(
        """
        INSERT INTO training_job_validations (
            validation_id, job_id, project_id, user_id, created_at, result, checks_json,
            blockers_json, warnings_json, dataset_json, configuration_json, trainer_json, environment_json,
            execution_available
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
        """,
        (
            validation_id, job_id, project_id, username or "", moment, result,
            json.dumps(report["checks"]), json.dumps(report["blockers"]), json.dumps(report["warnings"]),
            json.dumps(report["dataset"]), json.dumps(report["configuration"]), json.dumps(report["trainer"]),
            json.dumps(report["environment"]),
        ),
    )


def _insert_event(connection, job_id, project_id, event_type, previous_status, new_status, username, moment, summary, metadata):
    connection.execute(
        """
        INSERT INTO training_job_events (
            event_id, job_id, project_id, event_type, previous_status, new_status,
            user_id, created_at, summary, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            uuid.uuid4().hex, job_id, project_id, event_type, previous_status, new_status,
            username or "", moment, summary, json.dumps(metadata or {}),
        ),
    )


def _validations(connection, project_id, job_id):
    rows = connection.execute(
        """
        SELECT * FROM training_job_validations
        WHERE project_id = ? AND job_id = ?
        ORDER BY rowid
        """,
        (project_id, job_id),
    ).fetchall()
    return [_stored_validation(row) for row in rows]


def _stored_validation(row):
    return {
        "validation_id": row["validation_id"],
        "job_id": row["job_id"],
        "project_id": row["project_id"],
        "user_id": row["user_id"],
        "created_at": row["created_at"],
        "result": row["result"],
        "checks": json.loads(row["checks_json"]),
        "blockers": json.loads(row["blockers_json"]),
        "warnings": json.loads(row["warnings_json"]),
        "dataset": json.loads(row["dataset_json"]),
        "configuration": json.loads(row["configuration_json"]),
        "trainer": json.loads(row["trainer_json"]),
        "environment": json.loads(row["environment_json"]),
        "execution_available": False,
        "message": NOTICE,
    }


def _event_row(row):
    return {
        "event_id": row["event_id"],
        "job_id": row["job_id"],
        "project_id": row["project_id"],
        "event_type": row["event_type"],
        "previous_status": row["previous_status"],
        "new_status": row["new_status"],
        "user_id": row["user_id"],
        "created_at": row["created_at"],
        "summary": row["summary"],
        "metadata": json.loads(row["metadata_json"]),
    }


def _queue_row(connection, project_id, job_id, position):
    if not _has_table(connection, "training_job_queue"):
        return None
    row = connection.execute(
        "SELECT * FROM training_job_queue WHERE job_id = ? AND project_id = ?",
        (job_id, project_id),
    ).fetchone()
    if row is None:
        return None
    return {
        "job_id": row["job_id"],
        "priority": row["priority"],
        "active": bool(row["active"]),
        "queued_at": row["queued_at"],
        "queue_position": position if row["active"] else None,
    }


def _latest_results(connection, project_id):
    if not _has_table(connection, "training_job_validations"):
        return {}
    rows = connection.execute(
        """
        SELECT job_id, result FROM training_job_validations
        WHERE project_id = ?
        ORDER BY rowid
        """,
        (project_id,),
    ).fetchall()
    latest = {}
    for row in rows:
        latest[row["job_id"]] = row["result"]
    return latest


def _ordered_queue(connection, project_id):
    return connection.execute(
        """
        SELECT * FROM training_job_queue
        WHERE project_id = ? AND active = 1
        ORDER BY CASE priority
            WHEN 'critical' THEN 0
            WHEN 'high' THEN 1
            WHEN 'normal' THEN 2
            ELSE 3 END,
            job_created_at,
            rowid
        """,
        (project_id,),
    ).fetchall()


def _positions(connection, project_id):
    if not _has_table(connection, "training_job_queue"):
        return {}
    return {row["job_id"]: index for index, row in enumerate(_ordered_queue(connection, project_id), start=1)}


def _find(connection, project_id, job_id):
    if not _has_table(connection, "training_jobs"):
        raise TrainingError("Training job was not found.", 404)
    row = connection.execute(
        "SELECT * FROM training_jobs WHERE job_id = ? AND project_id = ?",
        (job_id, project_id),
    ).fetchone()
    if row is None:
        raise TrainingError("Training job was not found.", 404)
    return row


def _lock(connection, project_id, job_id):
    row = connection.execute(
        "SELECT * FROM training_jobs WHERE job_id = ? AND project_id = ?",
        (job_id, project_id),
    ).fetchone()
    if row is None:
        raise TrainingError("Training job was not found.", 404)
    if row["status"] not in ACTIVE_STATUSES:
        raise TrainingError("That job status is not available in this phase.", 409)
    return row


def _unique(items):
    seen = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return seen


def _db_path(folder):
    root = Path(folder).resolve()
    path = (root / "tools" / "tool_001" / "training_jobs.db").resolve()
    if root != path and root not in path.parents:
        raise TrainingError("Training job path is outside the project.", 400)
    return path


def _read(folder):
    path = _db_path(folder)
    if not path.is_file():
        return None
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA query_only = ON")
    return connection


def _write(folder):
    path = _db_path(folder)
    if not path.parent.is_dir():
        raise TrainingError("The project tool folder is not available.", 409)
    connection = sqlite3.connect(path, timeout=5, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("BEGIN IMMEDIATE")
    return connection


def _ensure_schema(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_jobs (
            job_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            configuration_id TEXT NOT NULL,
            configuration_revision INTEGER NOT NULL,
            configuration_name TEXT NOT NULL,
            snapshot_json TEXT NOT NULL,
            dataset_version_id TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            trainer_id TEXT NOT NULL,
            architecture TEXT NOT NULL,
            priority TEXT NOT NULL,
            status TEXT NOT NULL,
            revalidation_required INTEGER NOT NULL DEFAULT 0,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            cancelled_by TEXT,
            cancelled_at TEXT,
            cancel_reason TEXT,
            execution_available INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_job_validations (
            validation_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL REFERENCES training_jobs(job_id),
            project_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            result TEXT NOT NULL,
            checks_json TEXT NOT NULL,
            blockers_json TEXT NOT NULL,
            warnings_json TEXT NOT NULL,
            dataset_json TEXT NOT NULL,
            configuration_json TEXT NOT NULL,
            trainer_json TEXT NOT NULL,
            environment_json TEXT NOT NULL,
            execution_available INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_job_queue (
            job_id TEXT PRIMARY KEY REFERENCES training_jobs(job_id),
            project_id TEXT NOT NULL,
            priority TEXT NOT NULL,
            job_created_at TEXT NOT NULL,
            queued_at TEXT NOT NULL,
            active INTEGER NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_job_events (
            event_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL REFERENCES training_jobs(job_id),
            project_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            previous_status TEXT,
            new_status TEXT,
            user_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            summary TEXT NOT NULL,
            metadata_json TEXT NOT NULL
        )
        """
    )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_training_jobs_project ON training_jobs (project_id, status)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_training_job_events_job ON training_job_events (project_id, job_id)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_training_job_queue_project ON training_job_queue (project_id, active)")


def _has_table(connection, name):
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None
