"""The parts that a complete scooter shows to each station camera.

A model reports a missing part only when it recognises the empty place. When it
finds nothing there, a photo would count as OK. Someone therefore chooses an
annotated photo of a complete scooter for each camera view and frame, and
inspection with a project's model then looks for a part at each of its places.

A camera view has two frames, R1 and R2. The station is not told which one a
photo shows. The found parts say so, because the frames have their parts in
different places. A photo is complete when all places of one frame have a part.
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
FRAMES = ("R1", "R2")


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


def save(folder, project_id, actor, view, frame, image_id, reach=REACH):
    _known(view, frame)
    if isinstance(reach, bool) or not isinstance(reach, (int, float)) or not LEAST <= reach <= MOST:
        raise TrainingError("Choose how far a part may be from its place.", 400)
    if not isinstance(image_id, str) or not image_id:
        raise TrainingError("Choose a photo.", 400)
    found = places_of(folder, project_id, image_id)
    for name, other in saved(folder, project_id).get(view, {}).items():
        if name != frame:
            _tell_apart(found["places"], reach, name, other, found["width"], found["height"])
    with registry._change(folder) as connection:
        connection.execute(
            "INSERT OR REPLACE INTO expected_parts (project_id, camera_view, frame, image_id, photo, width, height, places_json, reach, set_by, set_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (project_id, view, frame, image_id, found["photo"], found["width"], found["height"], json.dumps(found["places"]), float(reach), actor or "", now()))
    return saved(folder, project_id)


def remove(folder, project_id, view, frame):
    _known(view, frame)
    with registry._change(folder) as connection:
        connection.execute("DELETE FROM expected_parts WHERE project_id = ? AND camera_view = ? AND frame = ?", (project_id, view, frame))
    return saved(folder, project_id)


def saved(folder, project_id):
    """{view: {frame: setting}}. Later changes of the photo or its annotations do not change a setting."""
    connection = registry._read(folder)
    if connection is None:
        return {}
    with closing(connection):
        if not registry._table(connection, "expected_parts"):
            return {}
        rows = connection.execute("SELECT * FROM expected_parts WHERE project_id = ?", (project_id,)).fetchall()
    found = {}
    for row in rows:
        # Before there were frames, a view had one photo. It counts as R1 until the next change moves it there.
        frame = row["frame"] if "frame" in row.keys() else FRAMES[0]
        found.setdefault(row["camera_view"], {})[frame] = {
            "image_id": row["image_id"], "photo": row["photo"], "width": row["width"], "height": row["height"],
            "places": json.loads(row["places_json"]), "reach": row["reach"], "set_by": row["set_by"], "set_at": row["set_at"]}
    return found


def check(settings, detections, width, height):
    """Which frame a photo shows and which of its parts were not found. `settings` is {frame: setting} of one view.

    The frame is the one with the largest share of its places found. It is None when no place of any frame has a part.
    """
    left = {frame: not_found(setting, detections, width, height) for frame, setting in settings.items()}
    share = {frame: 1 - len(left[frame]) / len(settings[frame]["places"]) for frame in settings}
    frame = max(sorted(settings), key=lambda name: share[name])
    return {"frame": frame, "not_found": left[frame]} if share[frame] else {"frame": None, "not_found": []}


def other_view(views, view, detections, width, height):
    """The camera view that a photo shows when it is not `view`, or None. `views` comes from saved().

    A single part can lie within reach of a place of another view, so that a wrong view could even count as complete.
    Therefore the parts must be twice as near here, and most of them must be at the places of the other view.
    A photo of the right view keeps its result when parts are missing, because the others are still at its own places.
    """
    if not views.get(view):
        return None
    at_place = {name: max(len(setting["places"]) - len(_unmatched(setting["places"], detections, setting["reach"] / 2, width, height)) for setting in frames.values())
                for name, frames in views.items() if frames}
    best = max(sorted(at_place), key=at_place.get)
    return best if at_place[best] > at_place[view] and at_place[best] * 2 > len(detections) else None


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


def _tell_apart(places, reach, name, other, width, height):
    """Refuse two frames where all parts of one could be taken for those of the other.

    Then a photo with a missing part in one frame could count as a complete photo of the other.
    """
    as_found = lambda items: [{"class": "Present", "class_name": item["name"], "bbox": item["box"]} for item in items]
    both = reach + other["reach"]
    if not not_found({"places": places, "reach": both}, as_found(other["places"]), width, height) \
            or not not_found({"places": other["places"], "reach": both}, as_found(places), width, height):
        raise TrainingError(f"The parts of this photo are in nearly the same places as those of {name}, so the station could not tell the two frames apart. "
                            "Choose a photo of the other frame, or let parts be less far off their place.", 409)


def _known(view, frame):
    if view not in VIEWS:
        raise TrainingError("Camera view must be LHS, TOP, or RHS.", 400)
    if frame not in FRAMES:
        raise TrainingError("Frame must be R1 or R2.", 400)
