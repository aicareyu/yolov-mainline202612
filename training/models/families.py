"""Family rules for package metadata. These classes do not train or run inference."""

from training.base import TrainingError
from training.models.schema import CAPABILITIES

YOLO_LICENCE_NOTE = (
    "YOLO-style names a model family. The existing YOLOv5 implementation licence "
    "is not approved for commercial use until it is verified separately."
)


class ModelFamily:
    """Shared description and metadata checks for one model family."""

    family_id = ""
    display_name = ""
    tasks = ()
    required_capabilities = ()
    allowed_capabilities = ()
    licence_status = "not_reviewed"
    licence_note = ""

    def describe(self):
        return {
            "family_id": self.family_id,
            "display_name": self.display_name,
            "tasks": list(self.tasks),
            "required_capabilities": list(self.required_capabilities),
            "allowed_capabilities": list(self.allowed_capabilities),
            "licence_status": self.licence_status,
            "licence_note": self.licence_note,
            "inference_available": False,
            "execution_available": False,
        }

    def validate_capabilities(self, capabilities):
        errors = []
        unknown = [item for item in capabilities if item not in CAPABILITIES]
        if unknown:
            errors.append(f"Capability {unknown[0]} is not supported.")
            return errors
        missing = [item for item in self.required_capabilities if item not in capabilities]
        if missing:
            errors.append(f"{self.display_name} requires {missing[0]}.")
        extra = [item for item in capabilities if item not in self.allowed_capabilities]
        if extra:
            errors.append(f"Capability {extra[0]} is not valid for {self.display_name}.")
        return errors

    def validate_task(self, task, capabilities):
        if task not in self.tasks:
            return [f"Task {task} is not valid for {self.display_name}."]
        if task == "segmentation" and "segmentation_masks" not in capabilities:
            return [f"{self.display_name} segmentation requires segmentation_masks."]
        return []

    def validate_configuration(self, document):
        """Check a future training document against this family. Nothing is executed."""
        errors = []
        trainer_id = (document or {}).get("trainer_id")
        expected = _TRAINER_FAMILY.get(trainer_id)
        if expected != self.family_id:
            errors.append(f"Trainer {trainer_id} does not belong to {self.display_name}.")
        return errors

    def validate_package(self, manifest):
        errors = self.validate_capabilities(manifest.get("capabilities") or [])
        errors.extend(self.validate_task(manifest.get("model_task"), manifest.get("capabilities") or []))
        return errors


class DFineFamily(ModelFamily):
    family_id = "dfine"
    display_name = "D-FINE"
    tasks = ("detection",)
    required_capabilities = ("classification", "bounding_boxes")
    allowed_capabilities = ("classification", "bounding_boxes")
    licence_status = "not_reviewed"
    licence_note = "D-FINE is a box-only detection family. Its licence has not been reviewed here."


class YoloStyleFamily(ModelFamily):
    family_id = "yolo_style"
    display_name = "YOLO-style"
    tasks = ("detection", "segmentation")
    required_capabilities = ("classification", "bounding_boxes")
    allowed_capabilities = (
        "classification",
        "bounding_boxes",
        "segmentation_masks",
        "rotated_boxes",
        "angles",
        "keypoints",
    )
    licence_status = "verification_required"
    licence_note = YOLO_LICENCE_NOTE


class RTDetrFamily(ModelFamily):
    family_id = "rtdetr"
    display_name = "RT-DETR"
    tasks = ("detection",)
    required_capabilities = ("classification", "bounding_boxes")
    allowed_capabilities = ("classification", "bounding_boxes")
    licence_status = "verification_required"
    licence_note = "RT-DETR is trained with the Ultralytics package. Its licence is not approved for commercial use until it is verified."


_FAMILIES = {
    "dfine": DFineFamily(),
    "yolo_style": YoloStyleFamily(),
    "rtdetr": RTDetrFamily(),
}

_TRAINER_FAMILY = {
    "dfine": "dfine",
    "yolo_compatible": "yolo_style",
    "rtdetr": "rtdetr",
}


def get_family(family_id):
    family = _FAMILIES.get(family_id)
    if family is None:
        raise TrainingError(f"Model family {family_id} is not supported.", 400)
    return family


def list_families():
    return [family.describe() for family in _FAMILIES.values()]


def family_for_trainer(trainer_id):
    family_id = _TRAINER_FAMILY.get(trainer_id)
    if family_id is None:
        raise TrainingError("Trainer is not supported.", 400)
    return get_family(family_id)
