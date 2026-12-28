"""The parts that a complete scooter shows to each station camera.

A model reports a missing part only when it recognises the empty place. When it
finds nothing there, a photo would count as OK. Someone therefore chooses one
annotated photo of a complete scooter for each camera view, and inspection with
a project's model then looks for a part at each of its places.
"""

import json
from contextlib import closing

import numpy as np
from scipy.optimize import linear_sum_assignment

from annotation import store
from annotation.store import VIEWS, AnnotationError
from project_mgmt.service import now
from training.base import TrainingError
from training.models import registry

REACH, LEAST, MOST = 0.05, 0.01, 0.2  # How far a part may be from its place, as a share of the longer side of the photo.
ABSENT = "ABSENT"


def places_of(folder, project_id, image_id):
    """The places in one photo. A place marked ABSENT counts too, because a part belongs there."""
    try:
        image = store.get_image(folder, project_id, image_id)
        rows = store.list_annotations(folder, project_id, image_id)
    except AnnotationError as error:
        raise TrainingError(error.message, error.status) from error
    if any(row["status"] == "draft" for row in rows):
        raise TrainingError("This photo has annotations that nobody has checked. Accept or reject them first.", 409)
    places = [{"name": row["class_name"], "box": [row["bbox_cx"], row["bbox_cy"], row["bbox_width"], row["bbox_height"]]}
              for row in rows if row["status"] == "accepted"]
    if not places:
        raise TrainingError("This photo has no accepted annotation.", 409)
    return {"image_id": image_id, "photo": image["filename"], "width": image["width"], "height": image["height"], "places": places}


def save(folder, project_id, actor, view, image_id, reach=REACH):
    view = _view(view)
    if isinstance(reach, bool) or not isinstance(reach, (int, float)) or not LEAST <= reach <= MOST:
        raise TrainingError("Choose how far a part may be from its place.", 400)
    if not isinstance(image_id, str) or not image_id:
        raise TrainingError("Choose a photo.", 400)
    found = places_of(folder, project_id, image_id)
    with registry._change(folder) as connection:
        connection.execute(
            "INSERT OR REPLACE INTO expected_parts (project_id, camera_view, image_id, photo, width, height, places_json, reach, set_by, set_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (project_id, view, image_id, found["photo"], found["width"], found["height"], json.dumps(found["places"]), float(reach), actor or "", now()))
    return saved(folder, project_id)


def remove(folder, project_id, view):
    view = _view(view)
    with registry._change(folder) as connection:
        connection.execute("DELETE FROM expected_parts WHERE project_id = ? AND camera_view = ?", (project_id, view))
    return saved(folder, project_id)


def saved(folder, project_id):
    """{view: setting}. Later changes of the photo or its annotations do not change a setting."""
    connection = registry._read(folder)
    if connection is None:
        return {}
    with closing(connection):
        if not registry._table(connection, "expected_parts"):
            return {}
        rows = connection.execute("SELECT * FROM expected_parts WHERE project_id = ?", (project_id,)).fetchall()
    return {row["camera_view"]: {"image_id": row["image_id"], "photo": row["photo"], "width": row["width"], "height": row["height"],
                                 "places": json.loads(row["places_json"]), "reach": row["reach"], "set_by": row["set_by"], "set_at": row["set_at"]} for row in rows}


def not_found(setting, detections, width, height):
    """The places without a detection. One detection counts for one place only.

    A place where the model reports a missing part is not returned, because that report already makes the photo NG.
    """
    left = _unmatched(setting["places"], [item for item in detections if item["class"] == "Present"], setting["reach"], width, height)
    return _unmatched(left, [item for item in detections if item["class"] == "Missing"], setting["reach"], width, height)


def _unmatched(places, detections, reach, width, height):
    if not places or not detections:
        return places
    longer, far = max(width, height), 1e6  # `far` is so large that as many places as possible get a detection.
    cost = np.full((len(places), len(detections)), far)
    for line, place in enumerate(places):
        for column, item in enumerate(detections):
            distance = float(np.hypot((place["box"][0] - item["bbox"][0]) * width, (place["box"][1] - item["bbox"][1]) * height)) / longer
            if distance <= reach and _same(place["name"], item):
                cost[line, column] = distance
    matched = {line for line, column in zip(*linear_sum_assignment(cost)) if cost[line, column] < far}
    return [place for line, place in enumerate(places) if line not in matched]


def _same(name, detection):
    """Models with several kinds of parts must find the right kind."""
    name = name.strip().upper()
    return name == ABSENT or detection["class"] == "Missing" or name == detection["class_name"].strip().upper()


def _view(value):
    if value not in VIEWS:
        raise TrainingError("Camera view must be LHS, TOP, or RHS.", 400)
    return value
