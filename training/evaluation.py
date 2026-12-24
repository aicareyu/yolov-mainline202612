"""Measure registered models on the photos of a dataset version, or try them on chosen photos.

The worker (`training/process/worker.py`) carries evaluations out one after the
other, between trainings. Numbers for the list are in `model_registry.db`. The
boxes are in `tools/tool_001/evaluations/<id>/result.json`.
"""

import json
import time
import uuid
from contextlib import closing
from functools import lru_cache

from annotation import store
from annotation.coco_master import published_details
from annotation.store import contained_path
from project_mgmt.service import now
from training import backends, detection, runs
from training.backends import common
from training.base import TrainingError
from training.models import registry
from training.process import gpu

FOLDER = "tools/tool_001/evaluations"
SPLITS = ("test", "val", "train")  # The first one with photos is the default.
CONFIDENCE = 0.4  # The value of the D-FINE inspection
LOWEST = 0.05  # Boxes below this are not kept.
MOST_IMAGES = 60
PAGE = 24
LOST = "The evaluation ended without a result. Start it again."


# Start ---------------------------------------------------------------------
def start(folder, project_id, user, body):
    if set(body) - {"confirm", "model_id", "version_id", "split", "dataset_id", "image_ids"}:
        raise TrainingError("Unknown setting.", 400)
    model_id = body.get("model_id")
    if not isinstance(model_id, str):
        raise TrainingError("Choose a model.", 400)
    _path, manifest = registry.artifact_file(folder, project_id, model_id)
    _backend(manifest)
    if body.get("image_ids") is not None:
        values = _chosen_images(folder, project_id, body)
    else:
        values = _version_photos(folder, project_id, body, manifest)
    evaluation_id = uuid.uuid4().hex
    values.update(evaluation_id=evaluation_id, project_id=project_id, model_id=model_id, status="queued", queued_at=time.time(),
                  created_by=user or "", created_at=now())
    with registry._change(folder) as connection:
        connection.execute(f"INSERT INTO model_evaluations ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})", tuple(values.values()))
    runs._launch(asked=True)
    return _public(folder, _row(folder, project_id, evaluation_id))


def _backend(manifest):
    architecture = (manifest.get("source") or {}).get("architecture")
    backend = backends.find(architecture) if architecture else None
    if backend is None:
        raise TrainingError("Only models that were trained here can be evaluated.", 409)
    reason = backend.missing()
    if reason:
        raise TrainingError(reason, 409)
    return backend


def _version_photos(folder, project_id, body, manifest):
    version_id = body.get("version_id")
    details = runs._version(folder, project_id, version_id) if isinstance(version_id, str) and version_id else None
    if details is None:
        raise TrainingError("Choose a dataset version.", 400)
    counts = details["split_counts"]
    split = body.get("split") or next((name for name in SPLITS if counts.get(name)), None)
    if split not in SPLITS or not counts.get(split):
        raise TrainingError("This version has no photos in that part.", 409)
    _category_places(manifest, details)
    return {"kind": "measure", "version_id": version_id, "split": split, "dataset_id": details["dataset_id"], "images": counts[split]}


def _category_places(manifest, details):
    """For every category of the model its place in the version. Trainings of the same dataset can have another order."""
    own, other = ([item["class_name"] for item in document["classes"]] for document in (manifest, details))
    if sorted(own) != sorted(other):
        raise TrainingError(f"The model knows {', '.join(own)}. This version has {', '.join(other)}. They must have the same categories.", 409)
    return [other.index(name) for name in own]


def _chosen_images(folder, project_id, body):
    dataset_id, chosen = body.get("dataset_id"), body["image_ids"]
    if not isinstance(dataset_id, str) or not isinstance(chosen, list) or not chosen or not all(isinstance(item, str) for item in chosen):
        raise TrainingError("Choose at least one image.", 400)
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) > MOST_IMAGES:
        raise TrainingError(f"Choose at most {MOST_IMAGES} images.", 400)
    known = {item["image_id"] for item in store.list_images(folder, project_id, dataset_id)}
    if not known.issuperset(chosen):
        raise TrainingError("Some of these images are not in the dataset any more.", 409)
    return {"kind": "try", "dataset_id": dataset_id, "image_ids": json.dumps(chosen), "images": len(chosen)}


def stop(folder, project_id, evaluation_id):
    row = _row(folder, project_id, evaluation_id)
    with registry._change(folder) as connection:
        changed = connection.execute("UPDATE model_evaluations SET status = 'cancelled', finished_at = ? WHERE evaluation_id = ? AND status = 'queued'",
                                     (now(), evaluation_id)).rowcount
        changed += connection.execute("UPDATE model_evaluations SET request = 'stop' WHERE evaluation_id = ? AND status = 'running'", (evaluation_id,)).rowcount
    if not changed:
        raise TrainingError("This evaluation has already ended.", 409)
    return _public(folder, _row(folder, project_id, row["evaluation_id"]))


# Read ----------------------------------------------------------------------
def list_evaluations(folder, project_id, model_id=None):
    rows = _rows(folder, project_id)
    if any(row["status"] == "queued" for row in rows):
        runs._launch()
    names = _names(folder, project_id)
    return [_public(folder, row, names) for row in rows if model_id in (None, row["model_id"])]


def get(folder, project_id, evaluation_id, confidence=CONFIDENCE, offset=0, mistakes=False, beside=None):
    """One evaluation with a page of its photos. `beside` is another evaluation of the same photos."""
    row = _row(folder, project_id, evaluation_id)
    if row["status"] == "queued":
        runs._launch()
    result = _public(folder, row, _names(folder, project_id))
    if row["status"] != "completed":
        return result
    document = _result(folder, evaluation_id)
    if document is None:
        result["problem"] = "The boxes of this evaluation are missing in the project folder. Its numbers are still valid."
        return result
    measured = row["kind"] == "measure"
    judged = _judged(document, confidence, measured)
    result.update(categories=document["categories"], confidence=confidence, seen_in_training=document.get("seen_in_training"),
                  category_scores=document["scores"]["categories"] if measured else None,
                  counts=detection.summary(judged, len(document["categories"])) if measured else None)
    others = None
    if beside:
        other = _result(folder, _row(folder, project_id, beside)["evaluation_id"])
        if other is None or _same_photos(other) != _same_photos(document) or other["categories"] != document["categories"]:
            raise TrainingError("The other model was not checked on the same photos.", 409)
        others = _judged(other, confidence, measured)
    wrong = lambda entries: sum(item["state"] in (detection.WRONG, detection.EXTRA, detection.MISSED) for item in entries)
    order = list(range(len(judged)))
    if measured and mistakes:
        order = [place for place in order if wrong(judged[place]) or (others and wrong(others[place]))]
        order.sort(key=lambda place: -wrong(judged[place]))
    result.update(total=len(order), offset=offset, photos=[
        {"number": place, "name": document["photos"][place]["name"], "width": document["photos"][place]["width"], "height": document["photos"][place]["height"],
         "image_id": document["photos"][place].get("image_id"), "boxes": judged[place], "beside": others[place] if others else None}
        for place in order[offset:offset + PAGE]])
    return result


def _judged(document, confidence, measured):
    if measured:
        return [detection.judge(photo["truth"], photo["found"], confidence) for photo in document["photos"]]
    return [[{"state": "found", "truth": None, "found": box[0], "score": box[5], "box": box[1:5]} for box in detection.usable(photo["found"], confidence)]
            for photo in document["photos"]]


def _same_photos(document):
    return [photo["sha256"] for photo in document["photos"]]


def photo_file(folder, project_id, evaluation_id, number):
    _row(folder, project_id, evaluation_id)
    document = _result(folder, evaluation_id)
    if document is None or not 0 <= number < len(document["photos"]):
        raise TrainingError("The photo was not found.", 404)
    path = contained_path(folder, document["photos"][number]["file"])
    if not path.is_file():
        raise TrainingError("The photo is not in the project folder any more.", 404)
    return path


def compare(folder, project_id, version_id, split):
    """The newest result of every model on the same photos, the most accurate first."""
    newest = {}
    for item in list_evaluations(folder, project_id):  # Newest first
        if item["status"] == "completed" and item["kind"] == "measure" and (item["version_id"], item["split"]) == (version_id, split):
            newest.setdefault(item["model_id"], item)
    return sorted(newest.values(), key=lambda item: -(item["map"] or 0))


def in_progress(folder, project_id):
    return any(row["status"] == "running" for row in _rows(folder, project_id))


# For the worker ------------------------------------------------------------
def next_queued(projects):
    waiting = [(row["queued_at"], row["evaluation_id"], folder, project_id)
               for folder, project_id in projects for row in _rows(folder, project_id) if row["status"] == "queued"]
    return min(waiting)[1:] if waiting else None


def claim(folder, evaluation_id):
    with registry._change(folder) as connection:
        return bool(connection.execute("UPDATE model_evaluations SET status = 'running', request = NULL WHERE evaluation_id = ? AND status = 'queued'",
                                       (evaluation_id,)).rowcount)


def stop_requested(folder, evaluation_id):
    with closing(registry._read(folder)) as connection:
        row = connection.execute("SELECT request FROM model_evaluations WHERE evaluation_id = ?", (evaluation_id,)).fetchone()
    return row is None or row["request"] == "stop"


def finish(folder, evaluation_id, status, error=None):
    values = {"status": status, "error": error, "request": None, "finished_at": now()}
    if status == "completed":
        document = _read_result(folder, evaluation_id)
        values["milliseconds"] = document["milliseconds"]
        if document["scores"]:
            values.update({name: document["scores"][name] for name in ("map", "map50", "map75")})
            counts = detection.summary(_judged(document, CONFIDENCE, True), len(document["categories"]))
            values["summary_json"] = json.dumps({**{name: counts[name] for name in ("precision", "recall", "annotated", "wrong", "extra", "missed")},
                                                 "seen_in_training": document["seen_in_training"]})
    with registry._change(folder) as connection:
        connection.execute(f"UPDATE model_evaluations SET {', '.join(f'{name} = ?' for name in values)} WHERE evaluation_id = ?", (*values.values(), evaluation_id))


def task(folder, project_id, evaluation_id):
    """What the evaluating process needs. Paths in here are not kept in the project."""
    row = _row(folder, project_id, evaluation_id)
    weights, manifest = registry.artifact_file(folder, project_id, row["model_id"])
    if registry.file_sha256(weights) != manifest["artifact"]["sha256"]:
        raise TrainingError("The weights of this model were changed after it was registered.", 409)
    backend = _backend(manifest)
    result = {"trainer_id": backend.TRAINER, "architecture": manifest["source"]["architecture"], "weights": str(weights), "image_size": manifest["input"]["width"], "image_height": manifest["input"]["height"],
              "model_categories": len(manifest["classes"]), "measure": row["kind"] == "measure", "lowest": LOWEST, "seen_in_training": None}
    if row["kind"] == "try":
        names = [item["class_name"] for item in manifest["classes"]]
        images = {item["image_id"]: item for item in store.list_images(folder, project_id, row["dataset_id"])}
        photos = [{"image_id": key, "name": images[key]["filename"], "file": images[key]["relative_image_path"], "width": images[key]["width"],
                   "height": images[key]["height"], "sha256": images[key]["checksum"], "truth": []} for key in json.loads(row["image_ids"]) if key in images]
        if not photos:
            raise TrainingError("The images were removed from the dataset.", 409)
        places = list(range(len(names)))
    else:
        details = published_details(folder, project_id, row["version_id"])
        if details is None:
            raise TrainingError("The dataset version was not found.", 404)
        names, places = [item["class_name"] for item in details["classes"]], _category_places(manifest, details)
        photos = _photos(folder, details, row["split"])
        result["seen_in_training"] = _seen(folder, project_id, manifest, photos)
    for photo in photos:
        photo["path"] = str(contained_path(folder, photo["file"]))
    return {**result, "categories": names, "category_places": places, "photos": photos}


def _photos(folder, details, split):
    document = common.read_coco(contained_path(folder, details["relative_dir"]), split)
    places = {item["class_id"]: index for index, item in enumerate(details["classes"])}
    photos = {item["id"]: {"name": item["file_name"], "file": f"{details['relative_dir']}/images/{split}/{item['file_name']}", "sha256": item["sha256"],
                           "width": item["width"], "height": item["height"], "truth": []} for item in document["images"]}
    for item in document["annotations"]:
        photo, (x, y, width, height) = photos[item["image_id"]], item["bbox"]
        photo["truth"].append([places[item["category_id"]], x / photo["width"], y / photo["height"], (x + width) / photo["width"], (y + height) / photo["height"]])
    return list(photos.values())


def _seen(folder, project_id, manifest, photos):
    """How many of these photos the model already knows from its training. None: this cannot be found out."""
    known = manifest.get("dataset")
    details = runs._version(folder, project_id, known["version_id"]) if known else None
    if details is None:
        return None
    trained = {item["sha256"] for item in common.read_coco(contained_path(folder, details["relative_dir"]), "train")["images"]}
    return sum(photo["sha256"] in trained for photo in photos)


def area(folder, evaluation_id):
    if not runs._is_id(evaluation_id):
        raise TrainingError("The evaluation was not found.", 404)
    return contained_path(folder, f"{FOLDER}/{evaluation_id}")


# Helpers -------------------------------------------------------------------
def _rows(folder, project_id, evaluation_id=None):
    connection = registry._read(folder)
    if connection is None:
        return []
    with closing(connection):
        if not registry._table(connection, "model_evaluations"):
            return []
        rows = connection.execute(
            """SELECT model_evaluations.*, model_packages.model_name, model_packages.model_version, model_packages.manifest_json
               FROM model_evaluations JOIN model_packages USING (model_id) WHERE model_evaluations.project_id = ?"""
            + (" AND evaluation_id = ?" if evaluation_id else "") + " ORDER BY model_evaluations.rowid DESC",
            (project_id, evaluation_id) if evaluation_id else (project_id,)).fetchall()
    lost = [row["evaluation_id"] for row in rows if row["status"] == "running"]
    if lost:
        alive = gpu.current_job(gpu.area())
        lost = [item for item in lost if item != alive]
    if lost:
        with registry._change(folder) as connection:  # The worker may have finished it since the row was read.
            connection.executemany("UPDATE model_evaluations SET status = 'failed', error = ?, finished_at = ? WHERE evaluation_id = ? AND status = 'running'",
                                   [(LOST, now(), item) for item in lost])
        return _rows(folder, project_id, evaluation_id)
    return rows


def _row(folder, project_id, evaluation_id):
    rows = _rows(folder, project_id, evaluation_id) if runs._is_id(evaluation_id) else []
    if not rows:
        raise TrainingError("The evaluation was not found.", 404)
    return rows[0]


def _names(folder, project_id):
    return runs._dataset_names(folder, project_id)


def _public(folder, row, names=None):
    result = {key: row[key] for key in ("evaluation_id", "model_id", "model_name", "model_version", "kind", "version_id", "split", "dataset_id", "status", "request",
                                        "images", "map", "map50", "map75", "milliseconds", "error", "created_by", "created_at", "finished_at")}
    details = runs._version(folder, row["project_id"], row["version_id"]) if row["version_id"] else None
    architecture = (json.loads(row["manifest_json"]).get("source") or {}).get("architecture")
    result.update(model=backends.label(architecture) if architecture else "", dataset=(names or _names(folder, row["project_id"])).get(row["dataset_id"], ""),
                  version=details["version_name"] if details else "", summary=json.loads(row["summary_json"]) if row["summary_json"] else None,
                  confidence=CONFIDENCE, progress=None)
    if row["status"] == "running":
        result["progress"] = gpu.read_json(area(folder, row["evaluation_id"]) / common.STATE)
    return result


def _result(folder, evaluation_id):
    path = area(folder, evaluation_id) / "result.json"
    try:
        return _load(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


def _read_result(folder, evaluation_id):
    return json.loads((area(folder, evaluation_id) / "result.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _load(path, _changed):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
