"""Registry of future trainers. Registration does not download code or start training."""

from training.base import Trainer, TrainingError


class DFineTrainer(Trainer):
    trainer_id = "dfine"
    display_name = "D-FINE"
    architectures = ("dfine_n", "dfine_s", "dfine_m", "dfine_l", "dfine_x")
    optimizers = ("adamw", "sgd")
    schedulers = ("cosine", "step", "constant")
    dependency = "dfine"


class YoloCompatibleTrainer(Trainer):
    trainer_id = "yolo_compatible"
    display_name = "YOLO-compatible"
    architectures = ("yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x",
                     "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x")
    optimizers = ("sgd", "adam", "adamw")
    schedulers = ("cosine", "linear")
    dependency = "yolo_trainer"


class RTDetrTrainer(Trainer):
    trainer_id = "rtdetr"
    display_name = "RT-DETR"
    architectures = ("rtdetr-l", "rtdetr-x")
    optimizers = ("adamw",)
    schedulers = ("linear", "cosine")
    dependency = "rtdetr"


_TRAINERS = {}


def register_trainer(trainer):
    if not getattr(trainer, "trainer_id", ""):
        raise TrainingError("A trainer needs an id.", 500)
    _TRAINERS[trainer.trainer_id] = trainer
    return trainer


def get_trainer(trainer_id):
    trainer = _TRAINERS.get(trainer_id)
    if trainer is None:
        raise TrainingError("Trainer is not supported.", 400)
    return trainer


def list_trainers():
    return [trainer.describe() for trainer in _TRAINERS.values()]


def registered_ids():
    return set(_TRAINERS)


register_trainer(DFineTrainer())
register_trainer(YoloCompatibleTrainer())
register_trainer(RTDetrTrainer())
