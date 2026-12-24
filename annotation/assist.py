"""Models that suggest a mask while someone annotates.

To add one, write a class with the members of Sam2Assistant and list it in
ASSISTANTS. The studio reads that list, so it needs no change. A suggestion is
only a preview until someone keeps it, and then it is a draft: no model can
approve its own work.
"""

from annotation import studio
from annotation.datasets.manage import reading, require_editable
from annotation.sam2_engine import engine
from annotation.sam2_engine.lifecycle import validate_prompts
from annotation.store import AnnotationError, _require_image, image_file, save_mask_annotation


class Sam2Assistant:
    label = "SAM 2.1"
    source = "sam2"  # Stored with each annotation this model makes.
    prompts = ("point", "box")

    def status(self):
        """`available` is False when the model cannot be used at all, with the reason in `error`."""
        status = engine.status()
        error = status["error"]
        if not status["checkpoint_present"]:
            error = f"The model file {status['checkpoint']} is not installed. You can still annotate by hand."
        return {"available": status["checkpoint_present"], "state": status["state"], "error": error}

    def predict(self, path, body, project_id, image_id, width, height):
        return engine.predict(path, validate_prompts(body, width, height), project_id, image_id, width, height)

    def candidate(self, candidate_id, project_id, image_id):
        return engine.candidate(candidate_id, project_id, image_id)

    def discard(self, candidate_id):
        engine.discard_candidate(candidate_id)


ASSISTANTS = {"sam2": Sam2Assistant()}


def _assistant(name):
    if name not in ASSISTANTS:
        raise AnnotationError("This assistance model does not exist.", 404)
    return ASSISTANTS[name]


def list_assistants():
    return [{"id": name, "label": item.label, "source": item.source, "prompts": list(item.prompts), **item.status()}
            for name, item in ASSISTANTS.items()]


def predict(folder, project_id, image_id, name, body):
    assistant = _assistant(name)
    with reading(folder) as connection:
        image = _require_image(connection, project_id, image_id)
        require_editable(connection, project_id, image["dataset_id"])
    path = image_file(folder, project_id, image_id)
    return assistant.predict(path, body, project_id, image_id, image["width"], image["height"])


def save_candidate(folder, project_id, image_id, name, body, status="draft", actor=None):
    """Store a preview as a new annotation."""
    assistant = _assistant(name)
    kept = _kept(assistant, body, project_id, image_id)
    annotation = save_mask_annotation(
        folder, project_id, image_id, body.get("class_name") or "present", kept["polygon"], kept["bbox"], status,
        kept["prompts"], kept["model_version"], kept["mask"], source=assistant.source, actor=actor)
    assistant.discard(body.get("candidate_id"))
    return annotation


def keep(folder, project_id, image_id, name, body, actor):
    """Store a preview as a draft, or as the new mask of `annotation_id`. Returns the image's annotations."""
    with reading(folder) as connection:
        image = _require_image(connection, project_id, image_id)
        require_editable(connection, project_id, image["dataset_id"])
    annotation_id = body.get("annotation_id")
    if annotation_id:
        assistant = _assistant(name)
        kept = _kept(assistant, body, project_id, image_id)
        rows = studio.replace_mask(folder, project_id, image_id, actor, annotation_id, body.get("revision"), kept)
        assistant.discard(body.get("candidate_id"))
        return {"annotation_id": annotation_id, "annotations": rows}
    saved = save_candidate(folder, project_id, image_id, name, body, actor=actor)
    with reading(folder) as connection:
        return {"annotation_id": saved["annotation_id"], "annotations": studio.annotations(connection, image_id)}


def _kept(assistant, body, project_id, image_id):
    record = assistant.candidate(body.get("candidate_id"), project_id, image_id)
    width, height = float(record["width"]), float(record["height"])
    return {
        "source": assistant.source,
        "polygon": [[min(1.0, max(0.0, x / width)), min(1.0, max(0.0, y / height))] for x, y in record["polygon"]],
        "bbox": record["bbox"],
        "mask": record["mask"],
        "model_version": record["model_version"],
        "prompts": {**record["prompts"], "score": record["score"], "checkpoint": record["checkpoint"]},
    }
