"""Stands in for a model in tests. `fake.json` in the projects folder says what it finds: {photo name: boxes}. Without it, it finds the annotations."""

import json
import os
import sys
import time
from pathlib import Path

from training.backends.evaluate_entry import evaluate

plan = json.loads((Path(os.environ["AIE_TRAINING_AREA"]) / "fake.json").read_text())
task = json.loads(Path("task.json").read_text())
if plan.get("fail_evaluation"):
    sys.exit(plan["fail_evaluation"])
back = {place: index for index, place in enumerate(task["category_places"])}
photos = iter(task["photos"])


def find(_picture):
    photo = next(photos)
    time.sleep(plan.get("seconds", 0))
    if "found" in plan:
        return plan["found"].get(photo["name"], [])
    return [[back[box[0]], *box[1:], 0.9] for box in photo["truth"]]


Path("result.json").write_text(json.dumps(evaluate(task, find, lambda *_: None)))
