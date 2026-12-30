"""The active model of the open project, for the D-FINE inspection of the station.

Without an open project, or without an active model that inspection can use,
the station's own D-FINE model inspects. An active model that is damaged or
missing is an error: inspecting with another model than the chosen one would
go unnoticed.
"""

import hashlib
import io
import tempfile
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from annotation.store import contained_path
from runtime import dfine_torch as station
from training import runs
from training.backends import common
from training.base import TrainingError
from training.models import expected, registry
from training.packages import TOOL

KEPT = 2  # Going back to the model before is then immediate.
_loading = threading.Lock()
_engines = OrderedDict()


class ProjectModel:
    def __init__(self, manifest, artifact, engine):
        self.model_id, self.artifact, self.engine = manifest["model_id"], artifact, engine
        self.name = f"{manifest['model_name']}, version {manifest['model_version']}"
        self.expected = {}  # The parts that each camera view must show, by frame

    def check(self, camera_view, detections, width, height):
        """The frame that a photo shows and its expected parts that were not found, or None when none are set for this view."""
        settings = self.expected.get(str(camera_view).upper())
        return expected.check(settings, detections, width, height) if settings else None

    def other_view(self, camera_view, detections, width, height):
        """The camera view that a photo shows instead of this one, or None."""
        return expected.other_view(self.expected, str(camera_view).upper(), detections, width, height)


def unsuitable(manifest):
    """Why the D-FINE inspection cannot use this model, or None."""
    if manifest["model_family"] != "dfine":
        return "The station inspects with its own YOLO models or with a D-FINE model."
    if not manifest.get("source"):
        return "It was not trained here."
    if not any(station.is_absent(item["class_name"]) for item in manifest["classes"]):
        return "It has no category ABSENT, so it could never report a missing part."
    return None


def refusal(folder, project_id, manifest):
    """Why this model must not become active, or None.

    Without an example of a missing part in training, a model calls every photo OK in which it finds something.
    Without its dataset version, such as after an import from another project, this cannot be found out.
    """
    if unsuitable(manifest):
        return None  # Inspection does not use it anyway.
    details = runs._version(folder, project_id, (manifest.get("dataset") or {}).get("version_id") or "")
    if details is None:
        return None
    try:
        path = contained_path(folder, details["relative_dir"])
        examples = _absent_examples(path, (path / "coco" / "instances_train.json").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError):
        return None
    if examples:
        return None
    return (f"It was trained on version {details['version_name']}, which has no ABSENT annotation in its training photos. "
            "It would report scooters with missing parts as OK. Annotate missing parts, create a new version, and train again.")


@lru_cache(maxsize=64)
def _absent_examples(version_folder, _changed):
    document = common.read_coco(version_folder, "train")
    absent = {item["id"] for item in document["categories"] if station.is_absent(item["name"])}
    return sum(item["category_id"] in absent for item in document["annotations"])


def active(target):
    """The model that inspects for this project, or None for the station's own. `target` comes from inspection_target()."""
    manifest = chosen(target)
    if manifest is None or unsuitable(manifest):
        return None
    model = _load(target["folder"], target["projectId"], manifest)
    model.expected = expected.saved(target["folder"], target["projectId"])
    return model


def chosen(target):
    """The description of the project's active model, also when inspection cannot use it."""
    return registry.active_manifest(target["folder"], target["projectId"], TOOL) if target else None


def prepare(folder, project_id, model_id):
    """Load a model before it becomes active, so that a broken one is refused and the next inspection does not wait."""
    manifest = registry.manifest_of(folder, project_id, model_id)
    reason = refusal(folder, project_id, manifest)
    if reason:
        raise TrainingError("This model cannot become active. " + reason, 409)
    if not unsuitable(manifest):
        _load(folder, project_id, manifest)


def _load(folder, project_id, manifest):
    checksum = manifest["artifact"]["sha256"]
    names = tuple(item["class_name"] for item in manifest["classes"])
    key = (checksum, manifest["source"]["architecture"], (manifest["input"]["width"], manifest["input"]["height"]), names)
    with _loading:
        if key not in _engines:
            path, _manifest = registry.artifact_file(folder, project_id, manifest["model_id"])
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise TrainingError("The weights of the active model were changed after it was registered.", 409)
            _engines[key] = _build(data, *key[1:])
            while len(_engines) > KEPT:
                _engines.popitem(last=False)
        _engines.move_to_end(key)
        engine = _engines[key]
    return ProjectModel(manifest, f"tools/{TOOL}/model_packages/{manifest['model_id']}/{manifest['artifact']['filename']}", engine)


def _build(data, architecture, size, names):
    import yaml

    from training.backends import dfine

    if architecture not in dfine.SIZES:
        raise TrainingError("This D-FINE size is not known.", 409)
    try:
        shape = dfine.network_shape(*size)
        with tempfile.TemporaryDirectory() as folder:
            settings = Path(folder) / "settings.yml"
            settings.write_text(yaml.safe_dump(dfine.inference_settings(architecture, len(names), shape)), encoding="utf-8")
            return station.build_engine(settings, io.BytesIO(data), dict(enumerate(names)), shape)
    except Exception as error:
        import traceback

        traceback.print_exc()
        raise TrainingError("The weights of this model cannot be loaded.", 409) from error
