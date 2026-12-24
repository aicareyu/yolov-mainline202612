"""Turn trained weights into registered models. The weights are copied, so a model does not depend on its run."""

import hashlib
import os
import shutil
import uuid

from annotation.store import contained_path
from training import backends, jobs, runs
from training.backends import common
from training.base import TrainingError
from training.models import registry
from training.models.families import family_for_trainer
from training.models.schema import SCHEMA_VERSION

FOLDER = "tools/tool_001/model_packages"
TOOL = "tool_001"  # The inspection tool of a project.
ENDED = ("completed", "cancelled", "failed")


def add_run(folder, project_id, user, job_id, name=None):
    """Register the best model of a training that has ended."""
    path, _name = runs.best_file(folder, project_id, job_id)
    run = runs.get(folder, project_id, job_id)
    if run["status"] not in ENDED:
        raise TrainingError("This training has not ended. Its best model can still change.", 409)
    known = model_of_run(folder, project_id, job_id)
    if known:
        raise TrainingError(f"This training is already registered as {known['model_name']}, version {known['model_version']}.", 409)
    job = jobs.get_job(folder, project_id, job_id)
    snapshot = runs.snapshot(folder, project_id, job_id)
    return _add(folder, project_id, user, path, name or _name_for(run), {
        "classes": snapshot["class_mapping"], "size": (snapshot["image_width"], snapshot["image_height"]), "trainer_id": snapshot["trainer_id"], "created_at": run["finished_at"],
        "dataset": {"version_id": snapshot["dataset_version_id"], "checksum": job["manifest_sha256"]},
        "training": {"configuration_id": job["configuration_id"], "revision": int(job["configuration_revision"]),
                     "trainer_id": snapshot["trainer_id"], "architecture": snapshot["architecture"]},
        "source": {"kind": "run", "architecture": snapshot["architecture"], "job_id": job_id,
                   "epoch": run["best_epoch"], "map": run["best_map"], "map50": run["best_map50"]}})


def add_station(folder, project_id, user):
    """Register a copy of the D-FINE model that the station uses now, to compare new models with it."""
    from datetime import datetime

    from runtime import dfine_torch as station

    if not station.weights_ready():
        raise TrainingError("The station has no D-FINE model.", 404)
    digest = registry.file_sha256(station.DFINE_WEIGHTS)
    if station_model(folder, project_id, digest):
        raise TrainingError("The station's D-FINE model is already registered in this project.", 409)
    trained = datetime.fromtimestamp(station.DFINE_WEIGHTS.stat().st_mtime).astimezone().isoformat(timespec="seconds")
    return _add(folder, project_id, user, station.DFINE_WEIGHTS, "Station D-FINE", {
        "classes": [{"class_id": index, "class_name": name} for index, name in sorted(station.CLASS_NAMES.items())],
        "size": (station.INPUT_SIZE, station.INPUT_SIZE), "trainer_id": backends.dfine.TRAINER, "created_at": trained,
        "source": {"kind": "station", "architecture": "dfine_s"}})


def station_model(folder, project_id, digest=None):
    """The registered copy of the station's model. Without `digest` any copy counts."""
    for item in registry.list_models(folder, project_id)["models"]:
        if (item["source"] or {}).get("kind") == "station":
            if digest is None or registry.artifact_file(folder, project_id, item["model_id"])[1]["artifact"]["sha256"] == digest:
                return item
    return None


def model_of_run(folder, project_id, job_id):
    return next((item for item in registry.list_models(folder, project_id)["models"] if (item["source"] or {}).get("job_id") == job_id), None)


def weights_file(folder, project_id, model_id):
    """For a download: only the weights that were registered, unchanged."""
    path, manifest = registry.artifact_file(folder, project_id, model_id)
    if registry.file_sha256(path) != manifest["artifact"]["sha256"]:
        raise TrainingError("The weights of this model were changed after it was registered.", 409)
    return path, f"{runs._file_name(manifest['model_name'])}-v{manifest['model_version']}{path.suffix}"


def _name_for(run):
    return f"{run['dataset']} {run['model']}".replace("/", "-").replace("\\", "-").strip()[-80:].strip()


def _add(folder, project_id, user, path, name, facts):
    if not isinstance(name, str) or not name.strip():
        raise TrainingError("Enter a name.", 400)
    name = registry._label(name, "A model name of at most 80 characters without slashes")
    runs._require_disk(folder)
    model_id = "m_" + uuid.uuid4().hex
    target = contained_path(folder, f"{FOLDER}/{model_id}")
    target.mkdir(parents=True)
    try:
        filename = "model" + path.suffix
        checksum = _copy(path, target / filename)
        family = family_for_trainer(facts["trainer_id"])
        document = {
            "schema_version": SCHEMA_VERSION, "model_id": model_id, "model_name": name,
            "model_version": registry.next_version(folder, project_id, name), "model_family": family.family_id, "model_task": "detection",
            "capabilities": ["classification", "bounding_boxes"],
            "classes": [{"class_id": item["class_id"], "class_name": item["class_name"]} for item in facts["classes"]],
            "input": {"width": common.on_grid(facts["size"][0]), "height": common.on_grid(facts["size"][1]), "channels": 3, "formats": ["jpeg", "png", "bmp"]},
            "created_at": facts["created_at"], "artifact": {"filename": filename, "sha256": checksum},
            "preprocessing": {"resize": "letterbox" if family.family_id == "yolo_style" else "stretch", "normalize": "0-1"},
            "source": facts["source"], **{key: facts[key] for key in ("dataset", "training") if key in facts}}
        return registry.register_package(folder, project_id, user, document)
    except Exception:
        shutil.rmtree(target, ignore_errors=True)  # Made above, and no record points to it.
        raise


def _copy(source, target):
    digest, temporary = hashlib.sha256(), target.with_name(target.name + ".tmp")
    with open(source, "rb") as origin, open(temporary, "wb") as copy:
        while block := origin.read(1 << 20):
            digest.update(block)
            copy.write(block)
        copy.flush()
        os.fsync(copy.fileno())
    os.replace(temporary, target)
    return digest.hexdigest()
