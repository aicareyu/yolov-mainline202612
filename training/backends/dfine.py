"""Settings, metrics, and error messages of D-FINE training.

The copy in `D-FINE/` is used as it is. Every run gets one complete settings
file, so later changes to the shipped settings do not change an old run.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import yaml

from app_config import APP_ROOT
from training.backends import common
from training.base import TrainingError

ROOT = APP_ROOT / "D-FINE"
TRAINER = "dfine"
FAMILIES = {"dfine": "D-FINE"}
SCHEDULERS = ("constant", "cosine", "step")  # The first one is the default.
SIZES = {"dfine_n": "Nano", "dfine_s": "Small", "dfine_m": "Medium", "dfine_l": "Large", "dfine_x": "Extra large"}
MODULES = ("torch", "torchvision", "faster_coco_eval", "scipy", "calflops", "transformers", "tensorboard", "loguru")
METRICS = {"map": 0, "map50": 1, "map75": 2, "recall": 8}  # Places in D-FINE's result list.
LAST = "last.pth"


def family(_architecture):
    return "dfine"


def weights(architecture):
    """The start weights of one size, or None. Training never downloads them."""
    letter = architecture.rsplit("_", 1)[-1]
    found = [ROOT / "weights" / f"dfine_{letter}_{name}.pth" for name in ("coco", "obj2coco", "obj365")]
    return next((path for path in found if path.is_file()), None)


def available():
    return missing() is None


def missing():
    """What prevents D-FINE training on this computer, or None."""
    if not (ROOT / "src" / "solver" / "det_solver.py").is_file():
        return "The D-FINE folder is not installed."
    absent = [name for name in MODULES if importlib.util.find_spec(name) is None]
    if absent:
        return f"Python packages for D-FINE are missing: {', '.join(absent)}."
    if not any(weights(name) for name in SIZES):
        return "No D-FINE start weights are installed in D-FINE/weights."
    return None


def recommended(architecture, train_images, batch=8, epochs=120, _categories=1):
    base = _base(architecture)
    steps = max(1, train_images // max(1, batch))
    return {
        "epochs": epochs,
        "batch_size": batch,
        "image_size": 640,
        "optimizer": "adamw",
        "weight_decay": 0.0001,
        "learning_rate": base["optimizer"]["lr"],
        # The authors warm up for 500 steps. A small dataset needs many epochs for that, so this is limited.
        "warmup_epochs": min(math.ceil(500 / steps), epochs // 10),
    }


def problems(document, details):
    """Reasons why D-FINE cannot run these settings."""
    found = []
    reason = missing()
    if reason:
        return [reason]
    if weights(document["architecture"]) is None:
        found.append(f"The start weights for D-FINE {SIZES.get(document['architecture'], document['architecture'])} are not installed.")
    return found + common.settings_problems("D-FINE", document, details)


def prepare(run_dir, document, version_folder, resume):
    """Write the settings of this start and return the command that trains."""
    run_dir = common.require_outside(run_dir, (ROOT, ROOT / "output"), "D-FINE")
    version_folder, shape = Path(version_folder).resolve(), network_shape(document["image_width"], document["image_height"])
    common.require_validation(version_folder)
    config = _base(document["architecture"])
    epochs = document["epochs"]
    # The last tenth trains without strong changes to the images, as in the authors' settings.
    calm = epochs - math.ceil(epochs / 10) if epochs >= 10 else epochs
    steps = max(1, len(common.read_coco(version_folder, "train")["images"]) // document["batch_size"])
    cuda = common.uses_cuda(document)
    config.update({
        "output_dir": str(run_dir), "num_classes": len(document["class_mapping"]), "remap_mscoco_category": False,
        "eval_spatial_size": shape, "epochs": epochs, "print_freq": 10, "checkpoint_freq": document["checkpoint_interval"],
        "use_amp": cuda and document["mixed_precision"] == "fp16", "use_wandb": False, "sync_bn": False,
        "seed": document["seed"], "device": "cuda" if cuda else "cpu",
    })
    config["HGNetv2"]["pretrained"] = False
    config["optimizer"] = _optimizer(config["optimizer"], document)
    warmup = document["warmup_epochs"] * steps
    config["lr_warmup_scheduler"] = {"type": "LinearWarmup", "warmup_duration": max(1, warmup)}
    config["lr_scheduler"] = _schedule(document)
    for split, name in (("train", "train_dataloader"), ("val", "val_dataloader")):
        loader = config[name]
        loader["dataset"].update({"img_folder": str(version_folder / "images" / split),
                                  "ann_file": str(version_folder / "coco" / f"instances_{split}.json")})
        loader.update({"total_batch_size": document["batch_size"], "num_workers": document["workers"]})
        for step in loader["dataset"]["transforms"]["ops"]:
            if step["type"] == "Resize":
                step["size"] = shape
    config["train_dataloader"]["dataset"]["transforms"]["policy"]["epoch"] = calm
    config["train_dataloader"]["collate_fn"].update({"stop_epoch": calm, "base_size": shape[1]})
    if shape[0] != shape[1]:
        config["train_dataloader"]["collate_fn"]["base_size_repeat"] = None  # D-FINE changes the size between batches only for squares.
    path, last = run_dir / "settings.yml", run_dir / LAST
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    start = ["--resume", str(last)] if resume and last.is_file() else ["--tuning", str(weights(document["architecture"]))]
    return [sys.executable, "-m", "training.backends.dfine_entry", "--dfine", str(ROOT), "--settings", str(path), *start]


def network_shape(width, height):
    """Height and width, in the order of D-FINE."""
    return [common.on_grid(height), common.on_grid(width)]


def inference_settings(architecture, categories, shape):
    """Settings to load a finished model."""
    config = _base(architecture)
    config.update({"num_classes": categories, "remap_mscoco_category": False, "eval_spatial_size": shape})
    config["HGNetv2"]["pretrained"] = False
    return config


def _optimizer(base, document):
    """Keep the authors' ratio between the backbone and the rest."""
    scale = document["learning_rate"] / base["lr"]
    groups = [{**group, **({"lr": group["lr"] * scale} if "lr" in group else {})} for group in base["params"]]
    result = {"type": "AdamW", "params": groups, "lr": document["learning_rate"], "betas": base["betas"], "weight_decay": document["weight_decay"]}
    if document["optimizer"] == "sgd":
        result["type"] = "SGD"
        result["momentum"] = result.pop("betas")[0]
    return result


def _schedule(document):
    remaining = max(1, document["epochs"] - document["warmup_epochs"])
    if document["scheduler"] == "cosine":
        return {"type": "CosineAnnealingLR", "T_max": remaining, "eta_min": document["learning_rate"] / 100}
    first = max(1, int(remaining * 0.8)) if document["scheduler"] == "step" else document["epochs"] + 1
    return {"type": "MultiStepLR", "milestones": [first], "gamma": 0.1}


def read_metrics(run_dir):
    """Results of every finished epoch: {epoch: {name: value}}. A repeated epoch keeps its last result."""
    epochs = {}
    try:
        lines = (Path(run_dir) / "log.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        return epochs
    for line in lines:
        try:
            item = json.loads(line)
            values = item.get("test_coco_eval_bbox") or []
            found = {name: values[place] for name, place in METRICS.items() if len(values) > place and values[place] >= 0}
            found.update({name: item[key] for name, key in (("loss", "train_loss"), ("learning_rate", "train_lr")) if key in item})
            epochs[int(item["epoch"])] = {name: float(value) for name, value in found.items() if math.isfinite(value)}
        except (KeyError, TypeError, ValueError, AttributeError):
            continue  # The line is being written, or it is damaged.
    return epochs


def explain(log):
    return common.explain(log, "D-FINE")


def clean(run_dir, finished):
    """After a run has ended or is paused. The last checkpoint is only needed to go on."""
    if finished:
        (Path(run_dir) / LAST).unlink(missing_ok=True)


def _base(architecture):
    if architecture not in SIZES:
        raise TrainingError("This D-FINE size is not supported.", 400)
    return _load(ROOT / "configs" / "dfine" / f"dfine_hgnetv2_{architecture.rsplit('_', 1)[-1]}_coco.yml")


def _load(path):
    """Read a settings file with its includes, in the way D-FINE does."""
    own, merged = yaml.safe_load(path.read_text(encoding="utf-8")) or {}, {}
    for name in own.pop("__include__", []):
        _merge(merged, _load(path.parent / name))
    return _merge(merged, own)


def _merge(target, other):
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value
    return target
