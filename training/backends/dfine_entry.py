"""Runs D-FINE training in its own process, without changes to the D-FINE code.

Adds five things around it:
- a checkpoint is complete or absent, also when the process is stopped while saving
- the best checkpoint stays the best one after a pause (D-FINE compares only with the last epoch then)
- training waits between batches while the station works
- a memory limit, so that the station keeps room on the GPU
- photos may be wider than high: D-FINE counts its operations for the log only with squares
"""

import argparse
import os
import sys
from pathlib import Path

import os_compat
from training.backends.child import Paced, Progress, follow_parent, limit_memory
from training.backends.common import BEST
from training.process.gpu import read_json, write_json


class Best:
    """Keeps the most accurate checkpoint of the whole run, across pauses."""

    def __init__(self, folder):
        self.path = Path(folder) / BEST
        self.latest = None

    def measured(self, epoch, stats):
        values = stats.get("coco_eval_bbox") or [-1.0, -1.0]
        self.latest = {"epoch": int(epoch), "map": float(values[0]), "map50": float(values[1])}

    def accepts(self, path):
        best = read_json(self.path)
        return self.latest is None or best is None or not path.is_file() or self.latest["map"] > best["map"]

    def saved(self, path):
        if self.latest is not None:
            write_json(self.path, {**self.latest, "file": path.name})


def save_with(save, best):
    """Replacement for D-FINE's save function."""
    def save_checkpoint(state, target, *args, **kwargs):
        target = Path(target)
        is_best = target.name.startswith("best_")
        if is_best and not best.accepts(target):
            return
        temporary = target.with_name(target.name + ".tmp")
        save(state, temporary, *args, **kwargs)
        os_compat.replace(temporary, target)
        if is_best:
            best.saved(target)
    return save_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dfine", required=True)
    parser.add_argument("--settings", required=True)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--resume")
    start.add_argument("--tuning")
    options = parser.parse_args()
    follow_parent(int(os.environ["AIE_TRAINING_WORKER_PID"]))
    signals = Path(os.environ["AIE_TRAINING_AREA"])
    sys.path.insert(0, options.dfine)

    import torch
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver import TASKS, det_solver

    settings = YAMLConfig(options.settings, **({"resume": options.resume} if options.resume else {"tuning": options.tuning}))
    if settings.device == "cuda":
        limit_memory(torch)
    folder = Path(settings.output_dir)
    progress, best = Progress(folder), Best(folder)
    progress.show(force=True)
    train, evaluate = det_solver.train_one_epoch, det_solver.evaluate

    def paced_training(model, criterion, loader, optimizer, device, epoch, *args, **kwargs):
        progress.epoch, progress.phase = epoch, "training"
        return train(model, criterion, Paced(loader, progress, signals), optimizer, device, epoch, *args, **kwargs)

    def paced_evaluation(model, criterion, postprocessor, loader, evaluator, device, epoch, *args, **kwargs):
        progress.epoch, progress.phase = epoch, "checking"
        result = evaluate(model, criterion, postprocessor, Paced(loader, progress, signals), evaluator, device, epoch, *args, **kwargs)
        best.measured(epoch, result[0])
        return result

    det_solver.train_one_epoch, det_solver.evaluate = paced_training, paced_evaluation
    height, width = settings.yaml_cfg["eval_spatial_size"]
    if height != width:
        det_solver.stats = lambda cfg: (sum(item.numel() for item in cfg.model.parameters()), {f"Photos of {width} x {height}"})
    dist_utils.save_on_master = save_with(dist_utils.save_on_master, best)
    dist_utils.setup_distributed(0, "builtin", seed=settings.seed)
    TASKS[settings.yaml_cfg["task"]](settings).fit()
    if settings.device == "cuda":
        print(f"Most GPU memory used: {torch.cuda.max_memory_reserved() // 1024 ** 2} MB", flush=True)


if __name__ == "__main__":
    main()
