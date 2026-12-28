"""Register and validate model packages. This module does not train or run inference."""

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from annotation.store import contained_path
from training.backends import common
from training.base import TrainingError
from training.models.families import family_for_trainer, get_family, list_families
from training.models.schema import ARTIFACTS, FIELD_STATUS, KNOWN_FIELDS, SCHEMA_VERSION

NOTICE = (
    "Model packages describe family and outputs. "
    "Registration does not train a model or run inference."
)
_FORMATS = {"jpeg", "png", "bmp"}
_RESIZE = {"letterbox", "stretch"}
_NORMALIZE = {"0-1", "imagenet"}


def schema_document():
    return {
        "schema_version": SCHEMA_VERSION,
        "files": ["model.json", "model.onnx"],
        "fields": FIELD_STATUS,
        "execution_available": False,
        "inference_available": False,
    }


def output_contract(trainer_id):
    family = family_for_trainer(trainer_id)
    described = family.describe()
    return {
        "trainer_id": trainer_id,
        "model_family": family.family_id,
        "model_task": family.tasks[0],
        "required_capabilities": described["required_capabilities"],
        "allowed_capabilities": described["allowed_capabilities"],
        "manifest_filename": "model.json",
        "artifact_filename": "model.onnx",
        "produces_package": False,
        "trained": False,
        "executable": False,
        "inference_available": False,
        "execution_available": False,
        "licence_status": described["licence_status"],
        "licence_note": described["licence_note"],
    }


def validate_manifest(document):
    if not isinstance(document, dict):
        raise TrainingError("Model manifest must be an object.", 400)
    unknown = [key for key in document if key not in KNOWN_FIELDS]
    if unknown:
        raise TrainingError(f"Manifest field {unknown[0]} is not supported.", 400)
    version = document.get("schema_version")
    if version != SCHEMA_VERSION:
        raise TrainingError(f"Manifest schema {version} is not supported.", 400)
    model_id = _identifier(document.get("model_id"), "model id")
    name = _label(document.get("model_name"), "Model name")
    model_version = _identifier(document.get("model_version"), "model version")
    family = get_family(str(document.get("model_family") or ""))
    capabilities = _capabilities(document.get("capabilities"))
    errors = family.validate_package({"capabilities": capabilities, "model_task": document.get("model_task")})
    if errors:
        raise TrainingError(errors[0], 400)
    classes = _classes(document.get("classes"))
    tensor = _input(document.get("input"))
    created_at = _timestamp(document.get("created_at"))
    artifact = _artifact(document.get("artifact")) if "artifact" in document and document.get("artifact") is not None else None
    outputs = _outputs(document.get("outputs"), capabilities) if "outputs" in document and document.get("outputs") is not None else []
    preprocessing = _preprocessing(document.get("preprocessing")) if "preprocessing" in document and document.get("preprocessing") is not None else None
    dataset = _dataset(document.get("dataset")) if "dataset" in document and document.get("dataset") is not None else None
    training = _training(document.get("training"), family.family_id) if "training" in document and document.get("training") is not None else None
    source = _source(document.get("source")) if document.get("source") is not None else None
    future = _future(document.get("future")) if "future" in document and document.get("future") is not None else None
    normalized = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "model_name": name,
        "model_version": model_version,
        "model_family": family.family_id,
        "model_task": document.get("model_task"),
        "capabilities": capabilities,
        "classes": classes,
        "input": tensor,
        "created_at": created_at,
        "artifact": artifact,
        "outputs": outputs,
        "preprocessing": preprocessing,
        "dataset": dataset,
        "training": training,
        "source": source,
        "future": future,
    }
    return {key: value for key, value in normalized.items() if value is not None or key in ("artifact", "outputs")}


def validate_integrity(folder, manifest):
    """Hash an existing artifact when one is declared. No file is created or executed."""
    artifact = manifest.get("artifact")
    if not artifact:
        return {
            "status": "not_applicable",
            "package_status": "manifest_only",
            "trained": False,
            "executable": False,
            "inference_available": False,
            "errors": [],
        }
    path = _artifact_path(folder, manifest["model_id"], artifact["filename"])
    if not path.is_file():
        return {
            "status": "failed",
            "package_status": "manifest_only",
            "trained": False,
            "executable": False,
            "inference_available": False,
            "errors": ["The model artifact is missing."],
        }
    digest = file_sha256(path)
    if digest != artifact["sha256"]:
        return {
            "status": "failed",
            "package_status": "manifest_only",
            "trained": False,
            "executable": False,
            "inference_available": False,
            "errors": ["Artifact checksum does not match the manifest."],
        }
    return {
        "status": "passed",
        "package_status": "integrity_checked",
        "trained": False,
        "executable": False,
        "inference_available": False,
        "errors": [],
    }


def validate_compatibility(manifest, required):
    if required is None or required == []:
        requested = []
    else:
        requested = _capabilities(required)
    missing = [item for item in requested if item not in manifest["capabilities"]]
    errors = [f"The model does not provide {item}." for item in missing]
    return {
        "status": "failed" if errors else "passed",
        "required_capabilities": requested,
        "errors": errors,
    }


def inspect_manifest(folder, document, required=None):
    manifest = validate_manifest(document)
    integrity = validate_integrity(folder, manifest)
    compatibility = validate_compatibility(manifest, required or [])
    family = get_family(manifest["model_family"]).describe()
    return {
        "persisted": False,
        "manifest": "passed",
        "integrity": integrity["status"],
        "compatibility": compatibility["status"],
        "package_status": integrity["package_status"],
        "capabilities": manifest["capabilities"],
        "model_family": manifest["model_family"],
        "model_task": manifest["model_task"],
        "licence_status": family["licence_status"],
        "licence_note": family["licence_note"],
        "trained": False,
        "executable": False,
        "inference_available": False,
        "execution_available": False,
        "errors": integrity["errors"] + compatibility["errors"],
        "message": NOTICE,
    }


def list_models(folder, project_id):
    connection = _read(folder)
    if connection is None:
        return {"models": [], "execution_available": False, "inference_available": False, "message": NOTICE}
    try:
        if not _table(connection, "model_packages"):
            return {"models": [], "execution_available": False, "inference_available": False, "message": NOTICE}
        rows = connection.execute(
            """
            SELECT * FROM model_packages
            WHERE project_id = ?
            ORDER BY model_name, model_version, model_id
            """,
            (project_id,),
        ).fetchall()
        return {
            "models": [_public(connection, row, folder) for row in rows],
            "execution_available": False,
            "inference_available": False,
            "message": NOTICE,
        }
    finally:
        connection.close()


def get_model(folder, project_id, model_id):
    connection = _read(folder)
    if connection is None:
        raise TrainingError("Model package was not found.", 404)
    try:
        row = _find(connection, project_id, model_id)
        return {"model": _public(connection, row, folder), "execution_available": False, "inference_available": False}
    finally:
        connection.close()


def list_versions(folder, project_id, model_name):
    listed = list_models(folder, project_id)
    name = _label(model_name, "Model name")
    versions = [item for item in listed["models"] if item["model_name"] == name]
    return {
        "model_name": name,
        "versions": versions,
        "execution_available": False,
        "inference_available": False,
    }


def register_model(folder, project_id, actor, document):
    """A package that a user describes. It cannot claim to come from a training here."""
    manifest = validate_manifest(document)
    if manifest.get("source"):
        raise TrainingError("Only a training of this application can set the source of a model.", 400)
    if (manifest.get("artifact") or {}).get("filename", "model.onnx") != "model.onnx":
        raise TrainingError("Artifact filename must be model.onnx.", 400)
    return register_package(folder, project_id, actor, manifest)


def register_package(folder, project_id, actor, document):
    manifest = validate_manifest(document)
    integrity = validate_integrity(folder, manifest)
    if integrity["errors"]:
        raise TrainingError(integrity["errors"][0], 400)
    compatibility = validate_compatibility(manifest, [])
    if compatibility["errors"]:
        raise TrainingError(compatibility["errors"][0], 400)
    moment = _now()
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        if _find_optional(connection, project_id, manifest["model_id"]) is not None:
            raise TrainingError("This model id is already registered.", 409)
        conflict = connection.execute(
            """
            SELECT model_id FROM model_packages
            WHERE project_id = ? AND model_name = ? AND model_version = ?
            """,
            (project_id, manifest["model_name"], manifest["model_version"]),
        ).fetchone()
        if conflict is not None:
            raise TrainingError("This model name and version are already registered.", 409)
        connection.execute(
            """
            INSERT INTO model_packages (
                model_id, project_id, model_name, model_version, model_family, model_task,
                package_status, manifest_json, created_at, registered_at, registered_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                manifest["model_id"], project_id, manifest["model_name"], manifest["model_version"],
                manifest["model_family"], manifest["model_task"], integrity["package_status"],
                json.dumps(manifest), manifest["created_at"], moment, actor or "",
            ),
        )
        _event(
            connection, project_id, manifest["model_id"], "model_registered", actor, moment,
            "Model package registered. Training was not started and inference was not run.",
            {"package_status": integrity["package_status"], "trained": False, "executable": False},
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return get_model(folder, project_id, manifest["model_id"])


def activate_model(folder, project_id, actor, model_id, tool_id, reason):
    clean_tool = _tool_id(tool_id)
    clean_reason = _reason(reason)
    with _change(folder) as connection:
        row = _find(connection, project_id, model_id)
        if row["package_status"] != "integrity_checked":
            raise TrainingError("A manifest-only package cannot become the active model.", 409)
        if _active_id(connection, project_id, clean_tool) == row["model_id"]:
            raise TrainingError("This model version is already active for the tool.", 409)
        _require_intact(folder, row)
        _switch(connection, project_id, clean_tool, row["model_id"], "model_activated", actor, clean_reason)
    return _activated(folder, project_id, model_id, clean_tool)


def deactivate_model(folder, project_id, actor, tool_id, reason):
    clean_tool = _tool_id(tool_id)
    clean_reason = _reason(reason)
    with _change(folder) as connection:
        model_id = _active_id(connection, project_id, clean_tool)
        if model_id is None:
            raise TrainingError("No model is active.", 409)
        _switch(connection, project_id, clean_tool, None, "model_deactivated", actor, clean_reason)
    return get_model(folder, project_id, model_id)


def roll_back(folder, project_id, actor, tool_id, reason, expected=None):
    """Make the model active that was active before. `expected` is the one the user saw."""
    clean_tool = _tool_id(tool_id)
    clean_reason = _reason(reason)
    with _change(folder) as connection:
        model_id = _earlier_id(connection, project_id, clean_tool)
        if model_id is None:
            raise TrainingError("There is no earlier model to go back to.", 409)
        if expected is not None and expected != model_id:
            raise TrainingError("The active model was changed in the meantime. Look at the list again.", 409)
        _require_intact(folder, _find(connection, project_id, model_id))
        _switch(connection, project_id, clean_tool, model_id, "model_rolled_back", actor, clean_reason)
    return _activated(folder, project_id, model_id, clean_tool)


def active_manifest(folder, project_id, tool_id):
    """The description of the active model, or None."""
    connection = _read(folder)
    if connection is None:
        return None
    try:
        if not _table(connection, "model_activations"):
            return None
        model_id = _active_id(connection, project_id, tool_id)
        return None if model_id is None else json.loads(_find(connection, project_id, model_id)["manifest_json"])
    finally:
        connection.close()


def manifest_of(folder, project_id, model_id):
    connection = _read(folder)
    if connection is None:
        raise TrainingError("Model package was not found.", 404)
    try:
        return json.loads(_find(connection, project_id, model_id)["manifest_json"])
    finally:
        connection.close()


def earlier_model(folder, project_id, tool_id):
    """The model that roll_back() would choose, or None."""
    connection = _read(folder)
    if connection is None:
        return None
    try:
        model_id = _earlier_id(connection, project_id, tool_id)
        return None if model_id is None else _public(connection, _find(connection, project_id, model_id), folder)
    finally:
        connection.close()


def next_version(folder, project_id, model_name):
    """1, 2, 3 for models with the same name. Versions with other names do not count."""
    used = [int(item["model_version"]) for item in list_versions(folder, project_id, model_name)["versions"]
            if item["model_version"].isascii() and item["model_version"].isdigit()]
    return str(max(used, default=0) + 1)


def artifact_file(folder, project_id, model_id):
    """The weights of a package and its manifest."""
    manifest = manifest_of(folder, project_id, model_id)
    artifact = manifest.get("artifact")
    path = _artifact_path(folder, model_id, artifact["filename"]) if artifact else None
    if path is None or not path.is_file():
        raise TrainingError("The weights of this model are missing in the project folder.", 404)
    return path, manifest


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _activated(folder, project_id, model_id, tool_id):
    payload = get_model(folder, project_id, model_id)
    payload["model"]["active_for"] = [tool_id]
    payload["inference_available"] = False
    payload["execution_available"] = False
    return payload


def _require_intact(folder, row):
    errors = validate_integrity(folder, json.loads(row["manifest_json"]))["errors"]
    if errors:
        raise TrainingError(errors[0], 409)


def _active_id(connection, project_id, tool_id):
    row = connection.execute(
        "SELECT model_id FROM model_activations WHERE project_id = ? AND tool_id = ? AND active = 1", (project_id, tool_id)).fetchone()
    return row["model_id"] if row else None


def _switch(connection, project_id, tool_id, model_id, event, actor, reason):
    """`model_id` None leaves the tool without an active model."""
    moment, previous_id = _now(), _active_id(connection, project_id, tool_id)
    connection.execute("UPDATE model_activations SET active = 0 WHERE project_id = ? AND tool_id = ? AND active = 1", (project_id, tool_id))
    if model_id is not None:
        connection.execute(
            """
            INSERT INTO model_activations (
                activation_id, project_id, tool_id, model_id, previous_model_id, active, reason, actor, created_at
            ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
            (uuid.uuid4().hex, project_id, tool_id, model_id, previous_id, reason, actor or "", moment),
        )
    _event(connection, project_id, model_id or previous_id, event, actor, moment, reason,
           {"tool_id": tool_id, "previous_model_id": previous_id, "inference_available": False})


def _earlier_id(connection, project_id, tool_id):
    """Going back twice leads two models back, so this follows the whole history."""
    if not _table(connection, "model_registry_events"):
        return None
    past = []
    for row in connection.execute(
            "SELECT model_id, event_type, metadata_json FROM model_registry_events WHERE project_id = ? "
            "AND event_type IN ('model_activated', 'model_deactivated', 'model_rolled_back') ORDER BY rowid", (project_id,)):
        if json.loads(row["metadata_json"]).get("tool_id") != tool_id:
            continue
        if row["event_type"] == "model_rolled_back":
            past.pop()
            while past and past[-1] != row["model_id"]:
                past.pop()
        else:
            past.append(row["model_id"] if row["event_type"] == "model_activated" else None)
    current = past.pop() if past else None
    while past and past[-1] in (None, current):
        past.pop()
    return past[-1] if past else None


def _public(connection, row, folder=None):
    manifest = json.loads(row["manifest_json"])
    family = get_family(manifest["model_family"]).describe()
    active = []
    if _table(connection, "model_activations"):
        active = [
            item["tool_id"]
            for item in connection.execute(
                "SELECT tool_id FROM model_activations WHERE project_id = ? AND model_id = ? AND active = 1 ORDER BY tool_id",
                (row["project_id"], row["model_id"]),
            )
        ]
    relative, source = None, {}
    if manifest.get("artifact"):
        relative = f"tools/tool_001/model_packages/{row['model_id']}/{manifest['artifact']['filename']}"
    source = manifest.get("source") or {}
    shape = common.chosen_shape(manifest["input"]["width"], manifest["input"]["height"])
    return {
        "model_id": row["model_id"],
        "project_id": row["project_id"],
        "model_name": row["model_name"],
        "model_version": row["model_version"],
        "model_family": row["model_family"],
        "model_task": row["model_task"],
        "capabilities": manifest["capabilities"],
        "classes": manifest["classes"],
        "package_status": row["package_status"],
        "active_for": active,
        "artifact": relative,
        "weights_present": bool(relative and folder is not None and contained_path(folder, relative).is_file()),
        "source": source or None,
        "architecture": source.get("architecture"),
        "image_size": shape[0],
        "image_height": shape[1],
        "dataset": manifest.get("dataset"),
        "training": manifest.get("training"),
        "registered_by": row["registered_by"],
        "licence_status": family["licence_status"],
        "licence_note": family["licence_note"],
        "trained": bool(source),
        "executable": False,
        "inference_available": False,
        "execution_available": False,
        "created_at": row["created_at"],
        "registered_at": row["registered_at"],
    }


def _capabilities(value):
    if not isinstance(value, list) or not value:
        raise TrainingError("Capabilities are required.", 400)
    if any(not isinstance(item, str) for item in value):
        raise TrainingError("Capabilities are required.", 400)
    if len(set(value)) != len(value):
        raise TrainingError("Capabilities must not be repeated.", 400)
    return list(value)


def _classes(value):
    if not isinstance(value, list) or not value:
        raise TrainingError("Class names and ids are required.", 400)
    try:
        pairs = [(int(item["class_id"]), str(item["class_name"]).strip()) for item in value]
    except (KeyError, TypeError, ValueError):
        raise TrainingError("Class names and ids are required.", 400) from None
    if [item[0] for item in pairs] != list(range(len(pairs))):
        raise TrainingError("Class ids are not contiguous starting at 0.", 400)
    names = [item[1] for item in pairs]
    if any(not name or len(name) > 80 for name in names) or len(set(names)) != len(names):
        raise TrainingError("Class names must be unique.", 400)
    return [{"class_id": class_id, "class_name": name} for class_id, name in pairs]


def _input(value):
    if not isinstance(value, dict):
        raise TrainingError("Input metadata is required.", 400)
    width = value.get("width")
    height = value.get("height")
    channels = value.get("channels")
    formats = value.get("formats")
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise TrainingError("Input width and height must be positive integers.", 400)
    if width < 32 or height < 32 or width > 4096 or height > 4096 or width % 32 or height % 32:
        raise TrainingError("Input width and height must be multiples of 32 from 32 to 4096.", 400)
    if channels != 3:
        raise TrainingError("Input channels must be 3.", 400)
    if not isinstance(formats, list) or not formats or any(item not in _FORMATS for item in formats):
        raise TrainingError("Input formats must be jpeg, png, or bmp.", 400)
    layout = value.get("layout", "NCHW")
    color = value.get("color", "rgb")
    if layout != "NCHW":
        raise TrainingError("Input layout must be NCHW.", 400)
    if color not in {"rgb", "bgr"}:
        raise TrainingError("Input color must be rgb or bgr.", 400)
    return {
        "width": width,
        "height": height,
        "channels": 3,
        "formats": list(dict.fromkeys(formats)),
        "layout": layout,
        "color": color,
    }


def _artifact(value):
    if not isinstance(value, dict):
        raise TrainingError("Artifact metadata must name model.onnx and a checksum.", 400)
    if value.get("filename") not in ARTIFACTS:
        raise TrainingError("Artifact filename must be model.onnx.", 400)
    checksum = str(value.get("sha256") or "").strip().lower()
    if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
        raise TrainingError("Artifact checksum must be a sha256 hex digest.", 400)
    return {"filename": value["filename"], "sha256": checksum}


def _outputs(value, capabilities):
    if not isinstance(value, list):
        raise TrainingError("Output metadata must be a list.", 400)
    cleaned = []
    for item in value:
        if not isinstance(item, dict):
            raise TrainingError("Output metadata must name a tensor and a capability.", 400)
        name = _label(item.get("name"), "Output name")
        capability = item.get("capability")
        if capability not in capabilities:
            raise TrainingError(f"Output {name} uses capability {capability}, which the model does not provide.", 400)
        cleaned.append({"name": name, "capability": capability})
    return cleaned


def _preprocessing(value):
    if not isinstance(value, dict):
        raise TrainingError("Preprocessing metadata must be an object.", 400)
    resize = value.get("resize", "letterbox")
    normalize = value.get("normalize", "0-1")
    if resize not in _RESIZE:
        raise TrainingError("Preprocessing resize is not supported.", 400)
    if normalize not in _NORMALIZE:
        raise TrainingError("Preprocessing normalize is not supported.", 400)
    return {"resize": resize, "normalize": normalize}


def _dataset(value):
    if not isinstance(value, dict):
        raise TrainingError("Dataset metadata must include a version and checksum.", 400)
    version_id = _identifier(value.get("version_id"), "dataset version")
    checksum = str(value.get("checksum") or "").strip().lower()
    if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
        raise TrainingError("Dataset checksum must be a sha256 hex digest.", 400)
    return {"version_id": version_id, "checksum": checksum}


def _training(value, family_id):
    if not isinstance(value, dict):
        raise TrainingError("Training reference must be an object.", 400)
    trainer_id = str(value.get("trainer_id") or "")
    try:
        mapped = family_for_trainer(trainer_id).family_id
    except TrainingError as exc:
        raise TrainingError("Training reference uses an unsupported trainer.", 400) from exc
    if mapped != family_id:
        raise TrainingError("Training reference does not match the model family.", 400)
    architecture = _label(value.get("architecture"), "Architecture")
    revision = value.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise TrainingError("Training reference revision must be a positive integer.", 400)
    configuration_id = _identifier(value.get("configuration_id"), "configuration id")
    return {
        "configuration_id": configuration_id,
        "revision": revision,
        "trainer_id": trainer_id,
        "architecture": architecture,
        "resolved": False,
    }


def _source(value):
    """Where this application got the weights from: a training run, or the station's own model."""
    if not isinstance(value, dict) or value.get("kind") not in ("run", "station"):
        raise TrainingError("The source of the model is not valid.", 400)
    cleaned = {"kind": value["kind"], "architecture": _identifier(value.get("architecture"), "architecture")}
    if value["kind"] == "run":
        cleaned["job_id"] = _identifier(value.get("job_id"), "training run")
        for name in ("epoch", "map", "map50"):
            number = value.get(name)
            if isinstance(number, (int, float)) and not isinstance(number, bool):
                cleaned[name] = number
    return cleaned


def _future(value):
    if not isinstance(value, dict):
        raise TrainingError("Future metadata must be an object.", 400)
    return value


def _identifier(value, label):
    text = str(value or "").strip()
    if not text or len(text) > 64 or not text[0].isalnum():
        raise TrainingError(f"Enter a valid {label}.", 400)
    if any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for character in text):
        raise TrainingError(f"Enter a valid {label}.", 400)
    return text


def _label(value, message):
    text = str(value or "").strip()
    if not text or len(text) > 80 or "/" in text or "\\" in text:
        raise TrainingError(f"{message} is required.", 400)
    return text


def _timestamp(value):
    text = str(value or "").strip()
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise TrainingError("Creation timestamp must be an ISO time.", 400) from None
    if parsed.tzinfo is None:
        raise TrainingError("Creation timestamp must be an ISO time.", 400)
    return parsed.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def _tool_id(value):
    text = str(value or "").strip()
    if not text or len(text) > 40 or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in text):
        raise TrainingError("Enter a tool id.", 400)
    return text


def _reason(value):
    text = str(value or "").strip()
    if not text or len(text) > 240:
        raise TrainingError("Enter a reason for selecting this model version.", 400)
    return text


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _artifact_path(folder, model_id, filename="model.onnx"):
    root = Path(folder).resolve()
    path = (root / "tools" / "tool_001" / "model_packages" / model_id / filename).resolve()
    if root != path and root not in path.parents:
        raise TrainingError("Model artifact path is outside the project.", 400)
    return path


def _db_path(folder):
    root = Path(folder).resolve()
    path = (root / "tools" / "tool_001" / "model_registry.db").resolve()
    if root != path and root not in path.parents:
        raise TrainingError("Model registry path is outside the project.", 400)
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


class _change:
    """One transaction with the tables in place."""

    def __init__(self, folder):
        self._folder = folder

    def __enter__(self):
        self._connection = _write(self._folder)
        try:
            _ensure_schema(self._connection)
        except Exception:
            self._connection.close()  # Ends the transaction.
            raise
        return self._connection

    def __exit__(self, kind, *_error):
        self._connection.execute("COMMIT" if kind is None else "ROLLBACK")
        self._connection.close()


def _ensure_schema(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS model_packages (
            model_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            model_version TEXT NOT NULL,
            model_family TEXT NOT NULL,
            model_task TEXT NOT NULL,
            package_status TEXT NOT NULL,
            manifest_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            registered_at TEXT NOT NULL,
            registered_by TEXT NOT NULL,
            UNIQUE (project_id, model_name, model_version)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS model_activations (
            activation_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            tool_id TEXT NOT NULL,
            model_id TEXT NOT NULL REFERENCES model_packages(model_id),
            previous_model_id TEXT,
            active INTEGER NOT NULL,
            reason TEXT NOT NULL,
            actor TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS model_registry_events (
            event_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            actor TEXT NOT NULL,
            created_at TEXT NOT NULL,
            reason TEXT NOT NULL,
            metadata_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS model_evaluations (
            evaluation_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            model_id TEXT NOT NULL REFERENCES model_packages(model_id),
            kind TEXT NOT NULL,
            version_id TEXT,
            split TEXT,
            dataset_id TEXT,
            image_ids TEXT,
            status TEXT NOT NULL,
            request TEXT,
            queued_at REAL NOT NULL,
            images INTEGER NOT NULL,
            map REAL,
            map50 REAL,
            map75 REAL,
            milliseconds REAL,
            summary_json TEXT,
            error TEXT,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL,
            finished_at TEXT
        )
        """
    )
    # A view had one photo before it had two frames.
    columns = [row[1] for row in connection.execute("PRAGMA table_info(expected_parts)")]
    older = bool(columns) and "frame" not in columns
    if older:
        connection.execute("ALTER TABLE expected_parts RENAME TO expected_parts_before")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS expected_parts (
            project_id TEXT NOT NULL,
            camera_view TEXT NOT NULL,
            frame TEXT NOT NULL,
            image_id TEXT NOT NULL,
            photo TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            places_json TEXT NOT NULL,
            reach REAL NOT NULL,
            set_by TEXT NOT NULL,
            set_at TEXT NOT NULL,
            PRIMARY KEY (project_id, camera_view, frame)
        )
        """
    )
    if older:
        columns = "image_id, photo, width, height, places_json, reach, set_by, set_at"
        connection.execute(f"INSERT INTO expected_parts (project_id, camera_view, frame, {columns}) SELECT project_id, camera_view, 'R1', {columns} FROM expected_parts_before")
        connection.execute("DROP TABLE expected_parts_before")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_model_evaluations_model ON model_evaluations (project_id, model_id)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_model_packages_project ON model_packages (project_id, model_name)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_model_activations_tool ON model_activations (project_id, tool_id, active)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_model_registry_events_model ON model_registry_events (project_id, model_id)")


def _event(connection, project_id, model_id, event_type, actor, moment, reason, metadata):
    connection.execute(
        """
        INSERT INTO model_registry_events (
            event_id, project_id, model_id, event_type, actor, created_at, reason, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (uuid.uuid4().hex, project_id, model_id, event_type, actor or "", moment, reason, json.dumps(metadata)),
    )


def _find(connection, project_id, model_id):
    row = _find_optional(connection, project_id, model_id)
    if row is None:
        raise TrainingError("Model package was not found.", 404)
    return row


def _find_optional(connection, project_id, model_id):
    if not _table(connection, "model_packages"):
        return None
    return connection.execute(
        "SELECT * FROM model_packages WHERE project_id = ? AND model_id = ?",
        (project_id, model_id),
    ).fetchone()


def _table(connection, name):
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def families_payload():
    return {
        "families": list_families(),
        "schema": schema_document(),
        "execution_available": False,
        "inference_available": False,
        "message": NOTICE,
    }
