"""RT-DETR training with the installed Ultralytics package.

Files, results, and protections are the same as for YOLO. Different are the model, its
learning rate, and that photos are stretched to a square instead of being padded.
"""

from training.backends import common, yolo

ROOT = yolo.ROOT
TRAINER = "rtdetr"
FAMILIES = {"rtdetr": "RT-DETR"}
SIZES = {"rtdetr-l": "Large", "rtdetr-x": "Extra large"}
SCHEDULERS = yolo.SCHEDULERS
LEARNING_RATE = 0.0001  # Transformers become unstable with the rates of YOLO.

read_metrics, clean = yolo.read_metrics, yolo.clean


def family(_architecture):
    return "rtdetr"


def weights(architecture):
    """The start weights of one size, or None. Training never downloads them."""
    path = ROOT / f"{architecture}.pt"
    return path if architecture in SIZES and path.is_file() else None


def available():
    return missing() is None


def missing():
    """What prevents RT-DETR training on this computer, or None."""
    if not yolo.has_package():
        return yolo.NO_PACKAGE
    if not any(weights(name) for name in SIZES):
        return "No RT-DETR start weights are installed in the yolo folder."
    return None


def recommended(architecture, train_images, batch=8, epochs=120, categories=1):
    return {**yolo.recommended(architecture, train_images, batch, epochs, categories), "learning_rate": LEARNING_RATE, "weight_decay": 0.0001}


def problems(document, details):
    """Reasons why RT-DETR cannot run these settings."""
    reason = missing()
    if reason:
        return [reason]
    found = []
    if weights(document["architecture"]) is None:
        found.append(f"The start weights {document['architecture']}.pt are not installed.")
    return found + common.settings_problems("RT-DETR", document, details)


def prepare(run_dir, document, version_folder, resume):
    # - Ultralytics learns once per 64 photos. That is less than once per epoch in a small dataset, and RT-DETR then learns nothing.
    # - One of its operations has no repeatable version on the GPU.
    return yolo.prepare(run_dir, document, version_folder, resume, start=weights(document["architecture"]),
                        nbs=document["batch_size"], deterministic=False)


def explain(log):
    return common.explain(log, "RT-DETR")
