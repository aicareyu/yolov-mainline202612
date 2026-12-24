"""Registry package authorization.

Five gates are recorded separately. One pass does not set another.
This module does not train, activate a package, approve a licence,
or open an ONNX session.
"""

from runtime.types import LOAD_FAILED, UNSUPPORTED_FAMILY, InferenceResult

_BOX_CAPABILITIES = frozenset({"classification", "bounding_boxes"})
_REFUSED_CAPABILITIES = ("segmentation_masks", "rotated_boxes", "angles", "keypoints")
_GATE_NAMES = ("licence", "integrity", "compatibility", "training", "execution")


class Authorization:
    """Gate outcomes for one package. Authorization is not inference."""

    def __init__(self, authorized, status, error, gates, family_id, model_ref):
        self.authorized = bool(authorized)
        self.status = status
        self.error = error
        self.gates = dict(gates)
        self.family_id = str(family_id or "")
        self.model_ref = str(model_ref or "")

    def inference_result(self):
        """A failed authorization has no detection list. Success is not an inference result."""
        if self.authorized:
            return None
        status = self.status if self.status in (LOAD_FAILED, UNSUPPORTED_FAMILY) else LOAD_FAILED
        return InferenceResult.failure(status, self.error, self.family_id, self.model_ref)


def authorize(subject):
    """Evaluate one package subject. Missing and inconsistent values fail closed."""
    if not isinstance(subject, dict):
        return _result(False, LOAD_FAILED, "Package record is missing.", {}, "", "")
    family_id = _text(subject.get("model_family"))
    model_ref = _text(subject.get("requested_model_id") or subject.get("model_id"))
    gates = {}
    family = _known_family(family_id)
    gates["licence"] = _licence_gate(subject)
    gates["integrity"] = _integrity_gate(subject)
    compatibility, compatibility_status = _compatibility_gate(subject, family)
    gates["compatibility"] = compatibility
    gates["training"] = _training_gate(subject)
    gates["execution"] = _execution_gate(subject)
    identity_error = _identity_error(subject)
    if identity_error and gates["integrity"][0]:
        gates["integrity"] = (False, identity_error)
    failed = [name for name in _GATE_NAMES if not gates[name][0]]
    if not failed:
        return _result(True, "authorized", "", gates, family_id, model_ref)
    status = UNSUPPORTED_FAMILY if compatibility_status == UNSUPPORTED_FAMILY else LOAD_FAILED
    detail = gates[failed[0]][1]
    if len(failed) > 1:
        detail = "; ".join(gates[name][1] for name in failed)
    return _result(False, status, detail, gates, family_id, model_ref)


def authorize_registered(folder, project_id, model_id, requested_family=""):
    """Load one package from its project registry and evaluate the live contracts."""
    if _unsafe_token(project_id) or _unsafe_token(model_id) or not _text(folder):
        return _result(False, LOAD_FAILED, "Package identity is not valid.", {}, requested_family, model_id)
    from training.base import TrainingError
    from training.models.registry import get_model, output_contract

    try:
        payload = get_model(folder, project_id, model_id)
    except TrainingError as exc:
        return _result(False, LOAD_FAILED, exc.message, {}, requested_family, model_id)
    model = payload.get("model") if isinstance(payload, dict) else None
    if not isinstance(model, dict):
        return _result(False, LOAD_FAILED, "Package record is missing.", {}, requested_family, model_id)
    family = _known_family(_text(model.get("model_family")))
    described = family.describe() if family is not None else {}
    contract = {}
    trainer_execution = None
    if family is not None:
        trainer_id = _trainer_for_family(family.family_id)
        if trainer_id:
            from training.registry import get_trainer

            try:
                trainer_execution = get_trainer(trainer_id).describe().get("execution_available")
                contract = output_contract(trainer_id)
            except TrainingError:
                trainer_execution = False
                contract = {}
    subject = {
        "model_id": model.get("model_id"),
        "requested_model_id": model_id,
        "project_id": model.get("project_id"),
        "requested_project_id": project_id,
        "model_family": model.get("model_family"),
        "requested_family": requested_family,
        "model_task": model.get("model_task"),
        "capabilities": model.get("capabilities"),
        "licence_status": described.get("licence_status"),
        "family_licence_status": described.get("licence_status"),
        "package_status": model.get("package_status"),
        "trained": model.get("trained"),
        "contract_trained": contract.get("trained", False),
        "produces_package": contract.get("produces_package", False),
        "execution_available": model.get("execution_available"),
        "trainer_execution_available": trainer_execution,
        "family_execution_available": described.get("execution_available"),
        "package_execution_available": model.get("execution_available"),
        "inference_available": model.get("inference_available"),
        "executable": model.get("executable"),
        "artifact": model.get("artifact"),
        "folder": folder,
    }
    return authorize(subject)


def _licence_gate(subject):
    status = subject.get("licence_status")
    family_status = subject.get("family_licence_status")
    if status != "approved":
        return False, "Licence status is not approved."
    if family_status is not None and family_status != status:
        return False, "Licence status is inconsistent."
    return True, "Licence status is approved."


def _integrity_gate(subject):
    if subject.get("package_status") != "integrity_checked":
        return False, "Package is not integrity checked."
    artifact = subject.get("artifact")
    if isinstance(artifact, str) and not _relative_artifact(artifact):
        return False, "Artifact path is outside the project."
    manifest = subject.get("manifest")
    if manifest is None:
        return True, "Package integrity passed."
    from training.base import TrainingError
    from training.models.registry import validate_integrity, validate_manifest

    try:
        normalized = validate_manifest(manifest)
    except TrainingError as exc:
        return False, exc.message
    if normalized.get("model_id") != subject.get("model_id"):
        return False, "Package identity does not match the request."
    if not normalized.get("artifact"):
        return False, "Package artifact is not declared."
    folder = subject.get("folder")
    if not _text(folder):
        return False, "Package folder is missing."
    checked = validate_integrity(folder, normalized)
    if checked.get("package_status") != "integrity_checked" or checked.get("errors"):
        detail = checked["errors"][0] if checked.get("errors") else "Package is not integrity checked."
        return False, detail
    return True, "Package integrity passed."


def _compatibility_gate(subject, family):
    family_id = _text(subject.get("model_family"))
    if family is None:
        if not family_id:
            return (False, "Model family is missing."), UNSUPPORTED_FAMILY
        return (False, f"Model family {family_id} is not supported."), UNSUPPORTED_FAMILY
    requested = _text(subject.get("requested_family"))
    if requested and requested != family.family_id:
        return (False, "Requested family does not match the package."), LOAD_FAILED
    task = subject.get("model_task")
    capabilities = subject.get("capabilities")
    if task != "detection":
        shown = task if isinstance(task, str) and task.strip() else "(missing)"
        return (False, f"Task {shown} is not detection."), LOAD_FAILED
    if isinstance(capabilities, (str, bytes)) or not isinstance(capabilities, (list, tuple)):
        return (False, "Capabilities are invalid."), LOAD_FAILED
    names = []
    for item in capabilities:
        if not isinstance(item, str) or not item.strip():
            return (False, "Capabilities are invalid."), LOAD_FAILED
        names.append(item.strip())
    unique = set(names)
    for banned in _REFUSED_CAPABILITIES:
        if banned in unique:
            return (False, f"Capability {banned} is not valid."), LOAD_FAILED
    if not _BOX_CAPABILITIES.issubset(unique):
        return (False, "Detection boxes are not supported."), LOAD_FAILED
    errors = family.validate_package({"capabilities": names, "model_task": task})
    if errors:
        return (False, errors[0]), LOAD_FAILED
    return (True, "Runtime compatibility passed."), LOAD_FAILED


def _training_gate(subject):
    if subject.get("trained") is not True:
        return False, "Training is not complete."
    if "contract_trained" in subject and subject.get("contract_trained") is not True:
        return False, "Training contract is not complete."
    if "produces_package" in subject and subject.get("produces_package") is not True:
        return False, "Training contract does not produce a package."
    return True, "Training is complete."


def _execution_gate(subject):
    if subject.get("execution_available") is not True:
        return False, "Execution is not available."
    for key in ("trainer_execution_available", "family_execution_available", "package_execution_available"):
        if key in subject and subject.get(key) is not True:
            return False, "Execution availability is inconsistent."
    return True, "Execution is available."


def _identity_error(subject):
    if "requested_model_id" in subject and subject.get("requested_model_id") != subject.get("model_id"):
        return "Package identity does not match the request."
    if "requested_project_id" in subject and subject.get("requested_project_id") != subject.get("project_id"):
        return "Package identity does not match the request."
    return None


def _known_family(family_id):
    if not family_id:
        return None
    from training.base import TrainingError
    from training.models.families import get_family

    try:
        return get_family(family_id)
    except TrainingError:
        return None


def _trainer_for_family(family_id):
    if family_id in ("dfine", "rtdetr"):
        return family_id
    if family_id == "yolo_style":
        return "yolo_compatible"
    return ""


def _relative_artifact(value):
    text = str(value or "").replace("\\", "/")
    if not text or text.startswith("/") or text.startswith("../") or "/../" in f"/{text}/":
        return False
    return text.endswith("model.onnx") and ".." not in text.split("/")


def _unsafe_token(value):
    text = _text(value)
    if not text:
        return True
    if any(mark in text for mark in ("/", "\\", "..")):
        return True
    return text.lower().endswith(".pt")


def _text(value):
    if not isinstance(value, str):
        return ""
    return value.strip()


def _result(authorized, status, error, gates, family_id, model_ref):
    visible = {
        name: {"passed": bool(outcome[0]), "detail": outcome[1]}
        for name, outcome in gates.items()
    }
    message = error if error else ("" if authorized else "Package authorization failed.")
    return Authorization(authorized, status, message, visible, family_id, model_ref)
