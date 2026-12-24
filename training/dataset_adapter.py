"""Read a generated dataset version without changing its files or class ids."""

import contextvars
from contextlib import contextmanager

from annotation.store import AnnotationError, contained_path
from annotation.training_dataset_builder import verify_version
from annotation.training_dataset_versions import version_details
from training.base import TrainingError

TRAINING_SPLITS = ("train", "val")
EVALUATION_SPLIT = "test"
_VERIFIED = contextvars.ContextVar("verified_versions", default=None)


@contextmanager
def verified_once():
    """Read the files of a dataset version once for several steps in a row, not once for each step."""
    token = _VERIFIED.set({})
    try:
        yield
    finally:
        _VERIFIED.reset(token)


def assess_dataset(folder, project_id, version_id, class_mapping, training_splits):
    """Return dataset compatibility errors. The version files are only read."""
    if not version_id:
        raise TrainingError("Select a verified dataset version.", 400)
    from annotation.coco_master import published_details, verify_master

    published = published_details(folder, project_id, version_id)
    if published is not None:
        return _assess_published(folder, project_id, published, class_mapping, training_splits, verify_master)
    try:
        details = version_details(folder, project_id, version_id)
        verification = verify_version(folder, project_id, version_id)
    except AnnotationError as exc:
        raise TrainingError(exc.message, exc.status) from exc
    errors = []
    warnings = []
    if details.get("lifecycle") != "verified" or details.get("archived"):
        state = "archived" if details.get("archived") or details.get("lifecycle") == "archived" else details.get("lifecycle") or "draft"
        errors.append(f"Dataset version is {state}. Only a verified dataset version can be used.")
    latest = details.get("last_verification") or {}
    if latest.get("result") == "failed":
        errors.append("The dataset version failed its last integrity verification.")
    if not verification.get("verified"):
        errors.append("Dataset integrity verification failed.")
        errors.extend(verification.get("problems") or [])
    splits = details.get("split_counts") or {}
    if not splits.get("train"):
        errors.append("The train split has no usable images.")
    if not splits.get("val"):
        errors.append("The validation split has no usable images.")
    if not splits.get("test"):
        warnings.append("The test split has no images. It stays reserved for evaluation.")
    requested = tuple(training_splits or TRAINING_SPLITS)
    if EVALUATION_SPLIT in requested or "test" in requested:
        errors.append("The test split is reserved for evaluation and is not a training split.")
    expected = details.get("classes") or []
    errors.extend(_mapping_errors(expected, class_mapping))
    errors.extend(_yaml_errors(folder, details))
    return {"details": details, "verification": verification, "errors": errors, "warnings": warnings}


def _assess_published(folder, project_id, published, class_mapping, training_splits, verify_master):
    errors = []
    warnings = []
    known, version = _VERIFIED.get(), published["version_id"]
    if known is not None and version in known:
        verification = known[version]
    else:
        verification = verify_master(folder, project_id, version)
        if known is not None:
            known[version] = verification
    if published.get("status") != "published":
        errors.append("Dataset version is not published.")
    if not verification.get("verified"):
        errors.append("Dataset integrity verification failed.")
        errors.extend(verification.get("problems") or [])
    counts = published.get("split_counts") or {}
    if not counts.get("train"):
        errors.append("The train split has no usable images.")
    if not counts.get("val"):
        errors.append("The validation split has no usable images.")
    if not counts.get("test"):
        warnings.append("The test split has no images. It stays reserved for evaluation.")
    requested = tuple(training_splits or TRAINING_SPLITS)
    if EVALUATION_SPLIT in requested or "test" in requested:
        errors.append("The test split is reserved for evaluation and is not a training split.")
    errors.extend(_mapping_errors(published.get("classes") or [], class_mapping))
    return {
        "details": published,
        "verification": {"verified": bool(verification.get("verified")), "problems": verification.get("problems") or []},
        "errors": errors,
        "warnings": warnings,
    }


def _mapping_errors(expected, supplied):
    if not isinstance(supplied, list) or not supplied:
        return ["Class mapping is required and was not changed."]
    try:
        supplied_pairs = [(int(item["class_id"]), str(item["class_name"])) for item in supplied]
        expected_pairs = [(int(item["class_id"]), str(item["class_name"])) for item in expected]
    except (KeyError, TypeError, ValueError):
        return ["Class mapping does not identify every class. Class ids were not changed."]
    if [item[0] for item in supplied_pairs] != list(range(len(supplied_pairs))):
        return ["Class ids are not contiguous starting at 0. Stored class ids were not changed."]
    if supplied_pairs != expected_pairs:
        return ["Class mapping does not match the dataset version. Stored class ids were not changed."]
    return []


def _yaml_errors(folder, details):
    relative = details.get("relative_dir")
    if not relative:
        return ["dataset.yaml is not available."]
    try:
        path = contained_path(folder, f"{relative}/dataset.yaml")
    except AnnotationError:
        return ["dataset.yaml is not a valid project path."]
    if not path.is_file():
        return ["dataset.yaml is missing."]
    text = path.read_text(encoding="utf-8")
    missing = [line for line in ("train: images/train", "val: images/val", "test: images/test") if line not in text]
    if missing:
        return ["dataset.yaml does not list the reserved train, validation, and test paths."]
    return []
