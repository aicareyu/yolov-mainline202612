"""Stands in for D-FINE and YOLO in tests: same files, no learning. `fake.json` in the projects folder chooses what happens."""

import json
import os
import sys
import time
from pathlib import Path

import psutil
import yaml

plan = json.loads((Path(os.environ["AIE_TRAINING_AREA"]) / "fake.json").read_text())
settings = yaml.safe_load(Path(sys.argv[sys.argv.index("--settings") + 1]).read_text())
yolo = "output_dir" not in settings
folder, last = Path(settings["project"]) / settings["name"] if yolo else Path(settings["output_dir"]), None
LAST, BEST = ("last.pt", "best.pt") if yolo else ("last.pth", "best_stg1.pth")
if "--resume" in sys.argv:
    last = int(Path(sys.argv[sys.argv.index("--resume") + 1]).read_text())
print("starts from", last)
if plan.get("fail"):
    sys.exit(plan["fail"])
best = json.loads((folder / "best.json").read_text()) if (folder / "best.json").exists() else {"map": -1}
for epoch in range(0 if last is None else last + 1, settings["epochs"]):
    worker = int(os.environ["AIE_TRAINING_WORKER_PID"])
    if not psutil.pid_exists(worker) if os.name == "nt" else os.getppid() != worker:
        sys.exit(3)
    (folder / "state.json").write_text(json.dumps({"epoch": epoch, "phase": "training", "step": 0, "steps": 2}))
    time.sleep(plan.get("seconds", 0.01))
    (folder / LAST).write_text(str(epoch))
    value = plan["maps"][epoch] if epoch < len(plan.get("maps", [])) else 0.1 + epoch / 100
    better = value > best["map"]
    if better and not plan.get("late"):
        best = {"epoch": epoch, "map": value, "map50": value + 0.1, "file": BEST}
        (folder / BEST).write_text(f"model {epoch}")
        (folder / "best.json").write_text(json.dumps(best))
    if yolo:
        new = not (folder / "results.csv").exists()
        with open(folder / "results.csv", "a") as log:
            if new:
                log.write("epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),lr/pg0\n")
            log.write(f"{epoch + 1},1,1,2,3,0.7,0.6,{value + 0.1},{value},0.001\n")
        if better and plan.get("late"):  # Like Ultralytics, which saves a large model after its results.
            time.sleep(plan["late"])
            best = {"epoch": epoch, "map": value, "map50": value + 0.1, "file": BEST}
            (folder / BEST).write_text(f"model {epoch}")
            (folder / "best.json").write_text(json.dumps(best))
        print("epoch", epoch, flush=True)
        continue
    result = [value, value + 0.1, value, -1, -1, value, 0, 0, 0.5, 0, 0, 0]
    with open(folder / "log.txt", "a") as log:
        log.write(json.dumps({"epoch": epoch, "train_loss": 10 / (epoch + 1), "train_lr": 0.0002, "test_coco_eval_bbox": result}) + "\n")
    print("epoch", epoch, flush=True)
