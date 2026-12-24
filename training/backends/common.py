"""What the backends share outside the training process."""

import json
import math
import os
import statistics
from pathlib import Path

from app_config import APP_ROOT
from training.base import TrainingError

# Width and height. The last one is a whole photo of the Basler cameras.
IMAGE_SIZES = ((640, 640), (800, 800), (960, 960), (1280, 1280), (2448, 2048))
GRID = 32  # The networks divide a photo into fields of this many pixels.
BEST = "best.json"
STATE = "state.json"


def image_shape(width):
    """The choice with this width. Another value gives a square, which `settings_problems` refuses."""
    return next((shape for shape in IMAGE_SIZES if shape[0] == width), (width, width))


def on_grid(pixels):
    """The next larger size that a network accepts: 2464 for 2448."""
    return math.ceil(pixels / GRID) * GRID


def chosen_shape(width, height):
    """The choice in the start form that belongs to the size of a registered model."""
    return next((shape for shape in IMAGE_SIZES if (on_grid(shape[0]), on_grid(shape[1])) == (width, height)), (width, height))


def read_coco(version_folder, split):
    return json.loads((Path(version_folder) / "coco" / f"instances_{split}.json").read_text(encoding="utf-8"))


def object_size(version_folder):
    """Typical object side as a share of the image side. Tiny objects need a larger image size."""
    document = read_coco(version_folder, "train")
    images = {item["id"]: item["width"] * item["height"] for item in document["images"]}
    shares = [math.sqrt(item["bbox"][2] * item["bbox"][3] / images[item["image_id"]]) for item in document["annotations"] if images.get(item["image_id"])]
    return statistics.median(shares) if shares else None


def settings_problems(name, document, details):
    found = []
    if (document["image_width"], document["image_height"]) not in IMAGE_SIZES:
        found.append(f"{name} needs one of these image sizes: {', '.join(f'{width} × {height}' for width, height in IMAGE_SIZES)}.")
    if document["validation_interval"] != 1:
        found.append(f"{name} checks its accuracy after every epoch. Set the validation interval to 1.")
    train = int((details.get("split_counts") or {}).get("train") or 0)
    if train < document["batch_size"]:
        found.append(f"The batch size is larger than the number of training images ({train}).")
    return found


def require_outside(run_dir, places, name):
    """Inspection uses weights from these places. Either side can be a link."""
    run_dir = Path(run_dir).resolve()
    if any(Path(place).resolve() in (run_dir, *run_dir.parents) for place in places):
        raise TrainingError(f"A training run cannot write into the {name} folder, because inspection uses weights from there.", 409)
    return run_dir


def require_validation(version_folder):
    if not read_coco(version_folder, "val")["annotations"]:
        raise TrainingError("The validation images have no annotations, so accuracy cannot be measured.", 409)


def explain(log, name):
    """One sentence for the user from the end of the training log."""
    for marker, text in (
            ("AIE-ERROR: ", None),
            ("out of memory", "There was not enough GPU memory. Use a smaller batch or image size."),
            ("OutOfMemoryError", "There was not enough GPU memory. Use a smaller batch or image size."),
            (", stopping training", "The training became unstable. Use a lower learning rate."),
            ("NaN persisted", "The training became unstable. Use a lower learning rate."),
            ("No space left on device", "The disk is full."),
            ("Bus error", "There was not enough shared memory. Use fewer loader processes.")):
        for line in reversed(log.splitlines()):
            if marker in line:
                return text or line.split(marker, 1)[1].strip()
    return f"{name} stopped with an error. The log has the details."


def uses_cuda(document):
    import torch

    return document["device"] == "cuda" or (document["device"] == "auto" and torch.cuda.is_available())


def environment():
    """For the training process: this application's modules, and no network access."""
    path = os.pathsep.join(filter(None, [str(APP_ROOT), os.environ.get("PYTHONPATH")]))
    return {**os.environ, "PYTHONPATH": path, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "WANDB_MODE": "disabled"}
