"""Runs one model over a list of photos in its own process and writes the boxes it finds.

Like training it has no network access, waits while the station works, and
leaves room on the GPU.
"""

import hashlib
import io
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

from training import detection
from training.backends import common, dfine
from training.backends.child import Progress, follow_parent, limit_memory, wait_for_station
from training.backends.yolo_entry import stay_offline
from training.process.gpu import write_json

MOST_BOXES = 100  # In one photo, as in the COCO calculation
FAINTEST = 0.001  # Down to here boxes count for mAP.


def dfine_model(task, torch, device, folder):
    """The same steps as in `runtime/dfine_torch.py`."""
    import torchvision.transforms as T
    import yaml

    sys.path.insert(0, str(dfine.ROOT))
    from src.core import YAMLConfig

    path, shape = folder / "settings.yml", dfine.network_shape(task["image_size"], task["image_height"])
    path.write_text(yaml.safe_dump(dfine.inference_settings(task["architecture"], task["model_categories"], shape)), encoding="utf-8")
    settings = YAMLConfig(str(path))
    state = torch.load(task["weights"], map_location="cpu", weights_only=True)
    settings.model.load_state_dict(state["ema"]["module"] if "ema" in state else state["model"])
    network, finish = settings.model.deploy().to(device).eval(), settings.postprocessor.deploy()
    prepare = T.Compose([T.Resize(shape), T.ToTensor()])

    def find(photo):
        with torch.no_grad():
            labels, boxes, scores = finish(network(prepare(photo)[None].to(device)), torch.tensor([[1.0, 1.0]], device=device))
        return [[int(label), *box, score] for label, box, score in zip(labels[0].tolist(), boxes[0].tolist(), scores[0].tolist())]
    return find


def training_size(photo_size, size):
    """The size to which Ultralytics shrinks a photo in training. It rounds the smaller side up."""
    scale = size / max(photo_size)
    return tuple(min(math.ceil(side * scale), size) for side in photo_size)


def longest(task):
    return common.on_grid(max(task["image_size"], task["image_height"]))


def yolo_model(task, torch, device, _folder):
    from ultralytics import YOLO

    return ultralytics_model(YOLO(task["weights"]), longest(task), device, training_size)


def rtdetr_model(task, torch, device, _folder):
    from ultralytics import RTDETR

    return ultralytics_model(RTDETR(task["weights"]), longest(task), device, lambda _photo_size, size: (size, size))


def ultralytics_model(network, size, device, shape):
    import cv2
    import numpy

    def find(photo):
        picture = numpy.ascontiguousarray(numpy.asarray(photo)[:, :, ::-1])  # Ultralytics expects blue first.
        # `predict` rounds differently from training. That moves boxes by half a pixel, which counts for small parts.
        if photo.size != shape(photo.size, size):
            picture = cv2.resize(picture, shape(photo.size, size), interpolation=cv2.INTER_LINEAR)
        boxes = network.predict(picture, imgsz=size, conf=FAINTEST, max_det=MOST_BOXES, device=device, verbose=False, save=False)[0].boxes
        return [[int(label), *box, score] for label, box, score in zip(boxes.cls.tolist(), boxes.xyxyn.tolist(), boxes.conf.tolist())]
    return find


def open_photo(photo):
    """The stored pixels, without following a rotation tag, because the annotations do not follow it either."""
    from PIL import Image

    try:
        data = Path(photo["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != photo["sha256"]:
            sys.exit(f"AIE-ERROR: The photo {photo['name']} was changed after it was added.")
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    except OSError:
        sys.exit(f"AIE-ERROR: The photo {photo['name']} cannot be read.")


def evaluate(task, find, before_each):
    """`find` returns [category, x1, y1, x2, y2, score] with places from 0 to 1."""
    times, photos = [], []
    for number, photo in enumerate(task["photos"]):
        before_each(number, len(task["photos"]))
        picture = open_photo(photo)
        begun = time.perf_counter()
        found = find(picture)
        times.append((time.perf_counter() - begun) * 1000)
        found = sorted(found, key=lambda box: -box[5])[:MOST_BOXES]
        photos.append({**{key: value for key, value in photo.items() if key != "path"},
                       "found": [[task["category_places"][box[0]], *box[1:]] for box in found]})
    scores = detection.scores(photos, len(task["categories"])) if task["measure"] else None
    for photo in photos:
        photo["found"] = [[box[0], *(round(value, 5) for value in box[1:])] for box in photo["found"] if box[5] >= task["lowest"]]
    # The first photos are slow, because the GPU prepares itself.
    return {"categories": task["categories"], "scores": scores, "seen_in_training": task["seen_in_training"],
            "milliseconds": statistics.median(times[3:] or times), "photos": photos}


def main():
    follow_parent(int(os.environ["AIE_TRAINING_WORKER_PID"]))
    folder, signals = Path.cwd(), Path(os.environ["AIE_TRAINING_AREA"])
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    stay_offline(folder / "work")
    progress = Progress(folder)
    progress.show(force=True)

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device != "cpu":
        limit_memory(torch)
    wait_for_station(progress, signals, 0, len(task["photos"]))
    find = {"dfine": dfine_model, "yolo_compatible": yolo_model, "rtdetr": rtdetr_model}[task["trainer_id"]](task, torch, device, folder)
    progress.phase = "checking"
    write_json(folder / "result.json", evaluate(task, find, lambda number, total: wait_for_station(progress, signals, number, total)))


if __name__ == "__main__":
    main()
