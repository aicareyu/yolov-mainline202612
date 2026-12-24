"""Project-local training configuration and immutable revisions.

The database is separate from annotations and dataset-version management.
Saving a configuration does not train a model or write dataset files.
"""

import json
import sqlite3
import uuid
from pathlib import Path

from project_mgmt.service import now
from training.base import TrainingError
from training.dataset_adapter import TRAINING_SPLITS, assess_dataset
from training.registry import get_trainer

SECRET_KEYS = {"password", "api_key", "secret", "token", "credential", "credentials"}
STATUSES = {"draft", "validated", "archived"}


def list_configurations(folder, project_id):
    connection = _read(folder)
    if connection is None:
        return []
    try:
        if not _has_table(connection, "training_configurations"):
            return []
        rows = connection.execute(
            """
            SELECT * FROM training_configurations
            WHERE project_id = ?
            ORDER BY updated_at, configuration_id
            """,
            (project_id,),
        ).fetchall()
        return [_summary(row) for row in rows]
    finally:
        connection.close()


def get_configuration(folder, project_id, configuration_id):
    connection = _read(folder)
    if connection is None:
        raise TrainingError("Training configuration was not found.", 404)
    try:
        row = _find(connection, project_id, configuration_id)
        return _detail(row)
    finally:
        connection.close()


def list_revisions(folder, project_id, configuration_id):
    get_configuration(folder, project_id, configuration_id)
    connection = _read(folder)
    try:
        rows = connection.execute(
            """
            SELECT * FROM training_configuration_revisions
            WHERE project_id = ? AND configuration_id = ?
            ORDER BY revision
            """,
            (project_id, configuration_id),
        ).fetchall()
        return [_revision_row(row) for row in rows]
    finally:
        connection.close()


def create_configuration(folder, project_id, username, payload):
    document = _document(folder, project_id, payload)
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        if _name_taken(connection, project_id, document["name"], None):
            raise TrainingError("A training configuration with that name already exists.", 409)
        configuration_id = uuid.uuid4().hex
        moment = now()
        _insert_configuration(connection, configuration_id, project_id, document, "draft", 1, username, moment, username, moment)
        _insert_revision(connection, configuration_id, project_id, 1, username, moment, "Created.", None, document, "draft")
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return get_configuration(folder, project_id, configuration_id)


def update_configuration(folder, project_id, configuration_id, username, payload):
    current = get_configuration(folder, project_id, configuration_id)
    if current["status"] == "archived":
        raise TrainingError("Archived configurations cannot be changed.", 409)
    expected = payload.get("revision")
    if expected is None or int(expected) != int(current["revision"]):
        raise TrainingError("The configuration changed before this update was saved.", 409)
    document = _document(folder, project_id, payload)
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock(connection, project_id, configuration_id)
        if row["status"] == "archived":
            raise TrainingError("Archived configurations cannot be changed.", 409)
        if int(row["revision"]) != int(expected):
            raise TrainingError("The configuration changed before this update was saved.", 409)
        if _name_taken(connection, project_id, document["name"], configuration_id):
            raise TrainingError("A training configuration with that name already exists.", 409)
        revision = int(row["revision"]) + 1
        moment = now()
        previous = json.loads(row["document_json"])
        connection.execute(
            """
            UPDATE training_configurations
            SET name = ?, status = 'draft', revision = ?, trainer_id = ?, dataset_version_id = ?,
                document_json = ?, updated_by = ?, updated_at = ?
            WHERE configuration_id = ? AND project_id = ? AND revision = ?
            """,
            (
                document["name"], revision, document["trainer_id"], document["dataset_version_id"],
                json.dumps(document), username, moment, configuration_id, project_id, int(expected),
            ),
        )
        _insert_revision(connection, configuration_id, project_id, revision, username, moment, "Updated. Returned to draft.", previous, document, "draft")
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return get_configuration(folder, project_id, configuration_id)


def validate_configuration(folder, project_id, configuration_id, username):
    current = get_configuration(folder, project_id, configuration_id)
    if current["status"] == "archived":
        raise TrainingError("Archived configurations cannot be validated for a future job.", 409)
    errors, warnings = check_document(folder, project_id, current["document"])
    if errors:
        if current["status"] == "validated":
            _set_status(folder, project_id, configuration_id, username, "draft", "Validation failed. Returned to draft.")
        raise TrainingError(errors[0], 400)
    _set_status(folder, project_id, configuration_id, username, "validated", "Validation succeeded. Training was not started.")
    detail = get_configuration(folder, project_id, configuration_id)
    detail["warnings"] = warnings
    detail["errors"] = []
    return detail


def archive_configuration(folder, project_id, configuration_id, username, reason):
    clean = (reason or "").strip()
    if not clean:
        raise TrainingError("Enter a reason for archiving this configuration.", 400)
    current = get_configuration(folder, project_id, configuration_id)
    if current["status"] == "archived":
        raise TrainingError("This configuration is already archived.", 409)
    _set_status(folder, project_id, configuration_id, username, "archived", clean)
    return get_configuration(folder, project_id, configuration_id)


def copy_revision(folder, project_id, configuration_id, revision, username, name):
    revisions = list_revisions(folder, project_id, configuration_id)
    match = next((item for item in revisions if int(item["revision"]) == int(revision)), None)
    if match is None:
        raise TrainingError("Configuration revision was not found.", 404)
    payload = dict(match["document"])
    payload["name"] = (name or "").strip() or f"{payload['name']} copy"
    payload["confirm"] = True
    return create_configuration(folder, project_id, username, payload)


def check_document(folder, project_id, document):
    trainer = get_trainer(document["trainer_id"])
    errors = trainer.supports(document)
    errors.extend(_range_errors(document))
    dataset = assess_dataset(
        folder, project_id, document["dataset_version_id"], document["class_mapping"], document["training_splits"]
    )
    errors.extend(dataset["errors"])
    return errors, dataset["warnings"]


def _document(folder, project_id, payload):
    if not isinstance(payload, dict):
        raise TrainingError("Training configuration must be an object.", 400)
    found = SECRET_KEYS.intersection(payload)
    if found:
        raise TrainingError("Training configuration cannot store credentials.", 400)
    trainer = get_trainer((payload.get("trainer_id") or "").strip())
    training_splits = payload.get("training_splits") or list(TRAINING_SPLITS)
    if isinstance(training_splits, str) or "test" in training_splits:
        raise TrainingError("The test split is reserved for evaluation and is not a training split.", 400)
    document = {
        "name": _name(payload.get("name")),
        "trainer_id": trainer.trainer_id,
        "architecture": payload.get("architecture"),
        "dataset_version_id": (payload.get("dataset_version_id") or "").strip(),
        "dataset_format": "YOLO detection",
        "class_mapping": payload.get("class_mapping"),
        "image_width": payload.get("image_width"),
        "image_height": payload.get("image_height"),
        "batch_size": payload.get("batch_size"),
        "epochs": payload.get("epochs"),
        "learning_rate": payload.get("learning_rate"),
        "optimizer": payload.get("optimizer"),
        "weight_decay": payload.get("weight_decay"),
        "scheduler": payload.get("scheduler"),
        "warmup_epochs": payload.get("warmup_epochs"),
        "seed": payload.get("seed"),
        "mixed_precision": payload.get("mixed_precision"),
        "device": payload.get("device"),
        "workers": payload.get("workers"),
        "checkpoint_interval": payload.get("checkpoint_interval"),
        "validation_interval": payload.get("validation_interval"),
        "early_stopping": payload.get("early_stopping") or {"enabled": False, "patience": 10},
        "training_splits": list(TRAINING_SPLITS),
        "evaluation_split": "test",
    }
    errors = trainer.supports(document)
    errors.extend(_range_errors(document))
    if errors:
        raise TrainingError(errors[0], 400)
    dataset_errors, _warnings = check_document(folder, project_id, document)
    structural = [item for item in dataset_errors if item not in errors]
    if structural:
        raise TrainingError(structural[0], 400)
    return document


def _range_errors(document):
    errors = []
    width = _integer(document.get("image_width"), "Image width", 32, 4096, errors)
    height = _integer(document.get("image_height"), "Image height", 32, 4096, errors)
    epochs = _integer(document.get("epochs"), "Epoch count", 1, 1000, errors)
    batch = _integer(document.get("batch_size"), "Batch size", 1, 256, errors)
    _number(document.get("learning_rate"), "Learning rate", 0, 1, errors, positive=True)
    _number(document.get("weight_decay"), "Weight decay", 0, 1, errors, positive=False)
    warmup = _integer(document.get("warmup_epochs"), "Warmup epochs", 0, 50, errors)
    _integer(document.get("seed"), "Random seed", 0, 2_147_483_647, errors)
    workers = _integer(document.get("workers"), "Worker count", 0, 32, errors)
    checkpoint = _integer(document.get("checkpoint_interval"), "Checkpoint interval", 1, 1000, errors)
    validation = _integer(document.get("validation_interval"), "Validation interval", 1, 1000, errors)
    if document.get("device") not in {"auto", "cpu", "cuda"}:
        errors.append("Device preference must be auto, cpu, or cuda.")
    if document.get("mixed_precision") not in {"off", "fp16"}:
        errors.append("Mixed precision must be off or fp16.")
    stopping = document.get("early_stopping")
    if not isinstance(stopping, dict) or not isinstance(stopping.get("enabled"), bool):
        errors.append("Early stopping must say whether it is enabled.")
    else:
        patience = _integer(stopping.get("patience"), "Early stopping patience", 1, 100, errors)
        if stopping.get("enabled") and epochs is not None and patience is not None and patience >= epochs:
            errors.append("Early stopping patience must be lower than the epoch count.")
    if epochs is not None and warmup is not None and warmup >= epochs:
        errors.append("Warmup epochs must be lower than the epoch count.")
    if epochs is not None and checkpoint is not None and checkpoint > epochs:
        errors.append("Checkpoint interval must not be longer than the epoch count.")
    if epochs is not None and validation is not None and validation > epochs:
        errors.append("Validation interval must not be longer than the epoch count.")
    if width is not None and width % 32:
        pass
    if height is not None and height % 32:
        pass
    if batch is None or workers is None:
        return errors
    return errors


def _integer(value, label, low, high, errors):
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(f"{label} must be an integer from {low} to {high}.")
        return None
    if value < low or value > high:
        errors.append(f"{label} must be from {low} to {high}.")
        return None
    return value


def _number(value, label, low, high, errors, positive):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{label} must be a number from {low} to {high}.")
        return None
    if positive and value <= low:
        errors.append(f"{label} must be greater than {low} and no more than {high}.")
        return None
    if value < low or value > high:
        errors.append(f"{label} must be from {low} to {high}.")
        return None
    return float(value)


def _name(value):
    clean = (value or "").strip()
    if not clean or len(clean) > 80 or "/" in clean or "\\" in clean or ".." in clean:
        raise TrainingError("Enter a configuration name.", 400)
    return clean


def _set_status(folder, project_id, configuration_id, username, status, summary):
    if status not in STATUSES:
        raise TrainingError("Configuration status is not supported.", 400)
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock(connection, project_id, configuration_id)
        revision = int(row["revision"]) + 1
        moment = now()
        document = json.loads(row["document_json"])
        connection.execute(
            """
            UPDATE training_configurations
            SET status = ?, revision = ?, updated_by = ?, updated_at = ?
            WHERE configuration_id = ? AND project_id = ?
            """,
            (status, revision, username, moment, configuration_id, project_id),
        )
        _insert_revision(connection, configuration_id, project_id, revision, username, moment, summary, document, document, status)
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _insert_configuration(connection, configuration_id, project_id, document, status, revision, created_by, created_at, updated_by, updated_at):
    connection.execute(
        """
        INSERT INTO training_configurations (
            configuration_id, project_id, name, status, revision, trainer_id, dataset_version_id,
            document_json, created_by, created_at, updated_by, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            configuration_id, project_id, document["name"], status, revision, document["trainer_id"],
            document["dataset_version_id"], json.dumps(document), created_by, created_at, updated_by, updated_at,
        ),
    )


def _insert_revision(connection, configuration_id, project_id, revision, username, moment, summary, previous, document, status):
    connection.execute(
        """
        INSERT INTO training_configuration_revisions (
            configuration_id, revision, project_id, user_id, created_at, summary,
            previous_json, document_json, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            configuration_id, revision, project_id, username or "", moment, summary,
            None if previous is None else json.dumps(previous), json.dumps(document), status,
        ),
    )


def _summary(row):
    return {
        "configuration_id": row["configuration_id"],
        "project_id": row["project_id"],
        "name": row["name"],
        "status": row["status"],
        "revision": row["revision"],
        "trainer_id": row["trainer_id"],
        "dataset_version_id": row["dataset_version_id"],
        "updated_at": row["updated_at"],
    }


def _detail(row):
    document = json.loads(row["document_json"])
    detail = _summary(row)
    detail.update({
        "document": document,
        "created_by": row["created_by"],
        "created_at": row["created_at"],
        "updated_by": row["updated_by"],
        "execution_available": False,
        "message": "Training execution is not available in this development phase.",
    })
    return detail


def _revision_row(row):
    return {
        "configuration_id": row["configuration_id"],
        "revision": row["revision"],
        "project_id": row["project_id"],
        "user_id": row["user_id"],
        "created_at": row["created_at"],
        "summary": row["summary"],
        "status": row["status"],
        "previous": json.loads(row["previous_json"]) if row["previous_json"] else None,
        "document": json.loads(row["document_json"]),
    }


def _find(connection, project_id, configuration_id):
    if not _has_table(connection, "training_configurations"):
        raise TrainingError("Training configuration was not found.", 404)
    row = connection.execute(
        "SELECT * FROM training_configurations WHERE configuration_id = ? AND project_id = ?",
        (configuration_id, project_id),
    ).fetchone()
    if row is None:
        raise TrainingError("Training configuration was not found.", 404)
    return row


def _lock(connection, project_id, configuration_id):
    row = connection.execute(
        "SELECT * FROM training_configurations WHERE configuration_id = ? AND project_id = ?",
        (configuration_id, project_id),
    ).fetchone()
    if row is None:
        raise TrainingError("Training configuration was not found.", 404)
    return row


def _name_taken(connection, project_id, name, configuration_id):
    row = connection.execute(
        "SELECT configuration_id FROM training_configurations WHERE project_id = ? AND name = ?",
        (project_id, name),
    ).fetchone()
    return row is not None and row["configuration_id"] != configuration_id


def _db_path(folder):
    root = Path(folder).resolve()
    path = (root / "tools" / "tool_001" / "training_configurations.db").resolve()
    if root != path and root not in path.parents:
        raise TrainingError("Training configuration path is outside the project.", 400)
    return path


def _read(folder):
    path = _db_path(folder)
    if not path.is_file():
        return None
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _write(folder):
    path = _db_path(folder)
    if not path.parent.is_dir():
        raise TrainingError("The project tool folder is not available.", 409)
    connection = sqlite3.connect(path, timeout=5, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("BEGIN IMMEDIATE")
    return connection


def _ensure_schema(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_configurations (
            configuration_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            revision INTEGER NOT NULL,
            trainer_id TEXT NOT NULL,
            dataset_version_id TEXT NOT NULL,
            document_json TEXT NOT NULL,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_by TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (project_id, name)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_configuration_revisions (
            configuration_id TEXT NOT NULL,
            revision INTEGER NOT NULL,
            project_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            summary TEXT NOT NULL,
            previous_json TEXT,
            document_json TEXT NOT NULL,
            status TEXT NOT NULL,
            PRIMARY KEY (configuration_id, revision)
        )
        """
    )


def _has_table(connection, name):
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None
