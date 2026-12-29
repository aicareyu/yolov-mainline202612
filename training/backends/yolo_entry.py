"""Runs YOLO or RT-DETR training in its own process, without changes to the Ultralytics package.

Adds to it:
- no network: Ultralytics would download files, install packages, and send usage data
- a checkpoint is complete or absent, also when the process is stopped while saving
- training waits between batches while the station works
- a memory limit, so that the station keeps room on the GPU
- too little memory ends the run, where Ultralytics would continue with another batch size
"""

import argparse
import os
import socket
import sys
from pathlib import Path

import yaml

import os_compat
from training.backends.child import Progress, follow_parent, limit_memory, wait_for_station
from training.backends.common import BEST
from training.backends.yolo import LAST, WORK
from training.process.gpu import read_json, write_json


def stay_offline(config_folder):
    """Call this before Ultralytics is imported."""
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(config_folder), NO_ALBUMENTATIONS_UPDATE="1")
    os.environ.pop("ULTRALYTICS_API_KEY", None)
    connect = socket.socket.connect

    def local_only(self, address):
        if self.family != getattr(socket, "AF_UNIX", None):  # Windows has no such sockets.
            raise OSError("Training has no network access.")
        return connect(self, address)

    def no_names(*_args, **_options):
        raise socket.gaierror("Training has no network access.")

    socket.socket.connect, socket.getaddrinfo = local_only, no_names


def trainer_class(progress, signals, rtdetr=False):
    if rtdetr:
        from ultralytics.models.rtdetr.train import RTDETRTrainer as Base
    else:
        from ultralytics.models.yolo.detect import DetectionTrainer as Base
    from ultralytics.utils.torch_utils import strip_optimizer

    class Trainer(Base):
        def __init__(self, overrides):
            self._place = overrides["data"], str(Path(overrides["project"]) / overrides["name"])
            super().__init__(overrides=overrides)
            if self.wdir != self.save_dir:
                self.wdir.rmdir()
            self.wdir, self.last, self.best = self.save_dir, self.save_dir / LAST, self.save_dir / "best.pt"
            self.add_callback("on_train_epoch_start", lambda _trainer: self._begin("training"))
            self.add_callback("on_train_batch_start", lambda _trainer: self._wait(len(self.train_loader)))
            self.add_callback("on_val_start", lambda _validator: self._begin("checking"))
            self.add_callback("on_val_batch_start", lambda _validator: self._wait(len(self.test_loader)))

        def check_resume(self, overrides):
            super().check_resume(overrides)
            self.args.data, self.args.save_dir = self._place  # The project may have a new name since the last start.

        def _begin(self, phase):
            progress.epoch, progress.phase, self._step = self.epoch, phase, 0

        def _wait(self, steps):
            wait_for_station(progress, signals, self._step, steps)
            self._step += 1

        def _build_train_pipeline(self):
            if getattr(self, "_oom_retries", 0):
                sys.exit("AIE-ERROR: There was not enough GPU memory. Use a smaller batch or image size.")
            super()._build_train_pipeline()

        def save_model(self):
            last, best = self.last, self.best
            self.last, self.best = (path.with_name(path.name + ".tmp") for path in (last, best))
            new_last, new_best = self.last, self.best
            try:
                saved = super().save_model()
            finally:
                self.last, self.best = last, best
            if new_best.exists():
                known, value = read_json(self.save_dir / BEST), float(self.metrics["metrics/mAP50-95(B)"])
                if known is None or not best.exists() or value > known["map"]:
                    strip_optimizer(new_best)
                    os_compat.replace(new_best, best)
                    write_json(self.save_dir / BEST, {"epoch": self.epoch, "map": value, "map50": float(self.metrics["metrics/mAP50(B)"]), "file": best.name})
                new_best.unlink(missing_ok=True)
            if new_last.exists():
                os_compat.replace(new_last, last)
            return saved

        def final_eval(self):
            """Not needed: the best model is already saved without its training state, and its accuracy is known."""

    return Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", required=True)
    parser.add_argument("--resume")
    options = parser.parse_args()
    follow_parent(int(os.environ["AIE_TRAINING_WORKER_PID"]))
    folder = Path(options.settings).parent
    stay_offline(folder / WORK)
    settings = yaml.safe_load(Path(options.settings).read_text(encoding="utf-8"))
    progress = Progress(folder)
    progress.show(force=True)

    import torch
    from ultralytics.engine import trainer as engine
    from ultralytics.utils import SETTINGS

    SETTINGS.update({name: False for name, value in SETTINGS.items() if value is True})  # Services that log elsewhere
    engine.check_amp = lambda _model: True  # The check needs another model from the network.
    if options.resume:
        if torch.load(options.resume, map_location="cpu", weights_only=False)["epoch"] + 1 >= settings["epochs"]:
            print("All epochs were finished before.", flush=True)
            return
        settings["resume"] = options.resume
    if settings["device"] != "cpu":
        limit_memory(torch)
    rtdetr = Path(yaml.safe_load(Path(options.settings).read_text(encoding="utf-8"))["model"]).stem.startswith("rtdetr")
    trainer_class(progress, Path(os.environ["AIE_TRAINING_AREA"]), rtdetr)(settings).train()
    if settings["device"] != "cpu":
        print(f"Most GPU memory used: {torch.cuda.max_memory_reserved() // 1024 ** 2} MB", flush=True)


if __name__ == "__main__":
    main()
