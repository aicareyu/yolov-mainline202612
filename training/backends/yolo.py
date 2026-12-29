"""Settings, metrics, and error messages of YOLO training with the installed Ultralytics package.

Ultralytics repairs damaged photos in place and keeps its caches beside the labels.
A published version must not change, so every start gets its own `work` folder with
links to the photos and copies of the labels.
"""

import csv
import importlib.util
import io
import math
import os
import shutil
import sys
from pathlib import Path

import yaml
from PIL import Image

import os_compat
from app_config import APP_ROOT, model_dir
from training.backends import common
from training.base import TrainingError

ROOT = APP_ROOT / "yolo"
TRAINER = "yolo_compatible"
FAMILIES = {"yolo11": "YOLO11", "yolov8": "YOLOv8"}
SIZES = {name + letter: size for name in FAMILIES for letter, size in
         (("n", "Nano"), ("s", "Small"), ("m", "Medium"), ("l", "Large"), ("x", "Extra large"))}
SCHEDULERS = ("linear", "cosine")  # The first one is the default.
METRICS = {"map": "metrics/mAP50-95(B)", "map50": "metrics/mAP50(B)", "precision": "metrics/precision(B)",
           "recall": "metrics/recall(B)", "learning_rate": "lr/pg0"}
LOSSES = {"loss": "train", "val_loss": "val"}  # Each is the sum of three parts.
NO_PACKAGE = "The Python package ultralytics is not installed."
LAST = "last.pt"
WORK = "work"


def family(architecture):
    return architecture[:-1]


def weights(architecture):
    """The start weights of one size, or None. Training never downloads them."""
    path = ROOT / f"{architecture}.pt"
    return path if architecture in SIZES and path.is_file() else None


def available():
    return missing() is None


def has_package():
    return importlib.util.find_spec("ultralytics") is not None


def missing():
    """What prevents YOLO training on this computer, or None."""
    if not has_package():
        return NO_PACKAGE
    if not any(weights(name) for name in SIZES):
        return "No YOLO start weights are installed in the yolo folder."
    return None


def learning_rate(categories):
    """The value Ultralytics chooses itself for AdamW."""
    return round(0.002 * 5 / (4 + categories), 6)


def recommended(_architecture, _train_images, batch=8, epochs=120, categories=1):
    return {"epochs": epochs, "batch_size": batch, "image_size": 640, "optimizer": "adamw", "weight_decay": 0.0005,
            "learning_rate": learning_rate(categories), "warmup_epochs": min(3, epochs // 10)}


def problems(document, details):
    """Reasons why YOLO cannot run these settings."""
    reason = missing()
    if reason:
        return [reason]
    found = []
    if weights(document["architecture"]) is None:
        found.append(f"The start weights {document['architecture']}.pt are not installed.")
    return found + common.settings_problems("YOLO", document, details)


def prepare(run_dir, document, version_folder, resume, start=None, **more):
    """Write the settings of this start and return the command that trains. `start` and `more` are for other models of the package."""
    run_dir = common.require_outside(run_dir, (model_dir, ROOT), "model")
    version_folder, epochs = Path(version_folder).resolve(), document["epochs"]
    common.require_validation(version_folder)
    data = _dataset(run_dir / WORK, version_folder, document["class_mapping"])
    cuda = common.uses_cuda(document)
    adam = document["optimizer"] != "sgd"
    settings = {
        "model": str(start or weights(document["architecture"])), "data": str(data), "project": str(run_dir.parent), "name": run_dir.name, "exist_ok": True,
        "epochs": epochs, "batch": document["batch_size"], "imgsz": common.on_grid(max(document["image_width"], document["image_height"])), "workers": document["workers"],
        "device": "0" if cuda else "cpu", "amp": cuda and document["mixed_precision"] == "fp16", "seed": document["seed"],
        "optimizer": {"sgd": "SGD", "adam": "Adam", "adamw": "AdamW"}[document["optimizer"]], "lr0": document["learning_rate"],
        "momentum": 0.9 if adam else 0.937, "weight_decay": document["weight_decay"], "cos_lr": document["scheduler"] == "cosine",
        # The high start rate for biases is made for SGD. Ultralytics turns it off for AdamW too.
        "warmup_epochs": document["warmup_epochs"], "warmup_bias_lr": 0.0 if adam else 0.1,
        # The last epochs train on whole photos. Ultralytics never gets there if this is longer than the run.
        "close_mosaic": min(10, epochs // 10),
        "patience": 0, "plots": False, "val": True,  # The worker stops early, for all backends in the same way.
        **more,
    }
    path, last = run_dir / "settings.yml", run_dir / LAST
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    again = ["--resume", str(last)] if resume and last.is_file() else []
    return [sys.executable, "-m", "training.backends.yolo_entry", "--settings", str(path), *again]


def _dataset(work, version_folder, classes):
    shutil.rmtree(work, ignore_errors=True)
    for split in ("train", "val"):
        photos, labels, names = work / "images" / split, work / "labels" / split, []
        photos.mkdir(parents=True)
        labels.mkdir(parents=True)
        for item in common.read_coco(version_folder, split)["images"]:
            name = Path(item["file_name"])
            _place(version_folder / "images" / split / name, photos / name)
            shutil.copyfile(version_folder / "yolo" / "labels" / split / f"{name.stem}.txt", labels / f"{name.stem}.txt")
            names.append(f"{photos / name}\n")
        # A list, because Ultralytics reads a folder name with brackets as a pattern.
        (work / f"{split}.txt").write_text("".join(names), encoding="utf-8")
    path = work / "data.yaml"
    path.write_text(yaml.safe_dump({"path": str(work), "train": "train.txt", "val": "val.txt",
                                    "names": {int(item["class_id"]): item["class_name"] for item in classes}}, allow_unicode=True), encoding="utf-8")
    return path


def _place(source, target):
    """Link a photo. Copy it if Ultralytics would repair the file, or turn the picture away from its boxes."""
    try:
        with Image.open(source) as image:
            turned = image.getexif().get(0x0112, 1) not in (0, 1)
        with open(source, "rb") as handle:
            jpeg = handle.read(2) == b"\xff\xd8"
            handle.seek(-2, os.SEEK_END)
            damaged = jpeg and handle.read() != b"\xff\xd9"
        if not turned and not damaged:
            os_compat.link(source, target)
            return
        from annotation.exporting import without_rotation

        data = without_rotation(source.read_bytes())
    except OSError:
        raise TrainingError(f"The photo {source.name} cannot be read.", 409)
    if data is None:
        raise TrainingError(f"The photo {source.name} has a rotation tag that cannot be removed. Save it as JPEG or PNG.", 409)
    target.write_bytes(data)


def read_metrics(run_dir):
    """Results of every finished epoch: {epoch: {name: value}}. A repeated epoch keeps its last result."""
    try:
        text = (Path(run_dir) / "results.csv").read_text(encoding="utf-8")
    except OSError:
        return {}
    epochs = {}
    for row in csv.DictReader(io.StringIO(text[:text.rfind("\n") + 1])):  # Without a line that is being written.
        try:
            row = {key.strip(): value for key, value in row.items()}
            found = {name: float(row[key]) for name, key in METRICS.items()}
            for name, part in LOSSES.items():  # The parts have other names in each kind of model.
                values = [float(value) for key, value in row.items() if key.startswith(f"{part}/") and key.endswith("_loss")]
                found.update({name: sum(values)} if values else {})
            epochs[int(row["epoch"]) - 1] = {name: value for name, value in found.items() if math.isfinite(value)}
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return epochs


def explain(log):
    return common.explain(log, "YOLO")


def clean(run_dir, finished):
    """After a run has ended or is paused. The next start makes `work` again."""
    shutil.rmtree(Path(run_dir) / WORK, ignore_errors=True)
    if finished:
        (Path(run_dir) / LAST).unlink(missing_ok=True)
