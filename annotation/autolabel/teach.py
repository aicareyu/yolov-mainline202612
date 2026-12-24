"""Find in a new photo what a person annotated on sample photos.

The parts are small, about 50 of 2448 pixels, so SAM2 never sees whole photos here.

1. Points that both photos share tell how the new photo is shifted against each
   sample. Samples of another side share too few points and drop out by themselves.
2. Each annotated place is cut out of the new photo. The image features of SAM2
   show where the part is exactly, and which sample it looks like. That sample
   gives the category, so the same place can be PRESENT or ABSENT.
3. Samples with outlines get outlines: SAM2 draws them, starting from the box.

What looks different from every sample is still returned, but marked as unsure.
"""

import cv2
import numpy as np

NEAREST = 5  # Samples that decide whether a place belongs into this photo.
MIN_SHARED = 20  # Shared points below this mean another scene.
ENOUGH_VOTES = 0.5
SURE_SCORE = 0.88  # Painted-out parts reached 0.85, real ones 0.95 with 1 in 100 below 0.88.
SURE_CATEGORY = 0.7
LOST_SCORE = 0.6  # Below this the features say nothing about the exact place.
KEY_SIZE = 1000
CROP, CELLS = 1024, 64  # The input size of SAM2 and the size of its feature map.
SIDES = [96 * 1.5 ** step for step in range(9)]
BATCH = 4

LOOKS_DIFFERENT = "This place looks different from the samples."
CATEGORY_UNCLEAR = "The samples do not agree on the category here."


class Teacher:
    """`vision` needs embed(crops) -> tensor of one feature map per crop, and outlines(crops, boxes) -> masks per crop."""

    def __init__(self, vision):
        self.vision = vision
        self.samples = []

    # Samples ---------------------------------------------------------------
    def learn(self, photo, annotations):
        """annotations: dicts with class_name, box (x1, y1, x2, y2 in pixels), and polygon in pixels or None."""
        items = [{**item, "at": _centre(item["box"]), "side": _side(item["box"])} for item in annotations]
        maps = self._maps(photo, [(item["at"], item["side"]) for item in items])
        for item, features in zip(items, maps):
            # A little of the surroundings helps to find a part that is only a hole or a bolt head.
            x1, y1, x2, y2 = _cells(item["box"], item["at"], item["side"])
            margin = 0.25 * max(x2 - x1, y2 - y1)
            left, top = max(0, int(np.floor(x1 - margin))), max(0, int(np.floor(y1 - margin)))
            right, bottom = min(CELLS, int(np.ceil(x2 + margin))), min(CELLS, int(np.ceil(y2 + margin)))
            item.update(pattern=features[:, top:bottom, left:right].clone(), corner=(left, top))
        self.samples.append({"keys": _keypoints(photo), "items": items, "width": photo.shape[1]})

    # New photos ------------------------------------------------------------
    def annotate(self, photo):
        """Returns {"similar": bool, "parts": [...]}. Parts carry class_name, box, polygon, score, and unsure (a reason or None)."""
        aligned = self._aligned(photo)
        if not aligned:
            return {"similar": False, "parts": []}
        places = self._places(photo, aligned)
        self._compare(photo, places)
        parts = [_decide(place) for place in places if place["found"]]
        # One missing part looks different. If most places do, the samples show another scene with the same background.
        if parts and np.median([part["score"] for part in parts]) < LOST_SCORE:
            return {"similar": False, "parts": []}
        self._outline(photo, parts)
        for part in parts:
            part.pop("model", None)
        return {"similar": True, "parts": parts}

    def _aligned(self, photo):
        """(weight, transform, sample), the most similar sample first."""
        keys = _keypoints(photo)
        found = [(*_align(sample["keys"], keys, photo.shape[1]), sample) for sample in self.samples]
        most = max((shared for shared, _transform, _sample in found), default=0)
        kept = [item for item in found if item[0] >= max(MIN_SHARED, most / 4)]
        kept.sort(key=lambda item: -item[0])
        # Squared, because samples of another scene with the same background still share many points.
        return [((shared / most) ** 2, transform, sample) for shared, transform, sample in kept]

    def _places(self, photo, aligned):
        """Annotations of different samples that mean the same place."""
        height, width = photo.shape[:2]
        places = []
        for number, (_weight, transform, sample) in enumerate(aligned):
            scale = float(np.hypot(transform[0, 0], transform[0, 1]))
            for item in sample["items"]:
                at = transform @ np.array([*item["at"], 1.0])
                if not (0 <= at[0] < width and 0 <= at[1] < height):
                    continue
                size = ((item["box"][2] - item["box"][0]) * scale, (item["box"][3] - item["box"][1]) * scale)
                near = [(np.hypot(*(place["at"] - at)), place) for place in places
                        if number not in place["seen"] and np.hypot(*(place["at"] - at)) < 0.6 * max(16, min(place["size"], max(size)))]
                if near:
                    place = min(near, key=lambda pair: pair[0])[1]
                else:
                    place = {"at": at, "size": max(size), "seen": {}, "found": []}
                    places.append(place)
                place["seen"][number] = {"item": item, "at": at, "size": size, "scale": scale}
        nearest = aligned[:NEAREST]
        total = sum(weight for weight, _transform, _sample in nearest)
        return [place for place in places
                if sum(weight for number, (weight, _t, _s) in enumerate(nearest) if number in place["seen"]) >= ENOUGH_VOTES * total]

    def _compare(self, photo, places):
        jobs = {}
        for place in places:
            for seen in place["seen"].values():
                jobs.setdefault((id(place), seen["item"]["side"]), (place, []))[1].append(seen)
        cuts = [(place["at"], side) for (_key, side), (place, _seen) in jobs.items()]
        for (at, side), (place, group), features in zip(cuts, jobs.values(), self._maps(photo, cuts)):
            for seen in group:
                score, shift = _locate(features, seen, at, side)
                centre = at + np.array(shift) if score >= LOST_SCORE else seen["at"]
                width, height = seen["size"]
                place["found"].append({
                    "score": score, "item": seen["item"], "scale": seen["scale"],
                    "box": [centre[0] - width / 2, centre[1] - height / 2, centre[0] + width / 2, centre[1] + height / 2]})

    def _outline(self, photo, parts):
        height, width = photo.shape[:2]
        wanted = [part for part in parts if part["model"]["item"].get("polygon")]
        for start in range(0, len(wanted), BATCH):
            group = wanted[start:start + BATCH]
            frames = [(_centre(part["box"]), _side(part["box"])) for part in group]
            boxes = [[_to_crop(part["box"][:2], *frame), _to_crop(part["box"][2:], *frame)] for part, frame in zip(group, frames)]
            masks = self.vision.outlines([_cut(photo, *frame) for frame in frames], [[*first, *second] for first, second in boxes])
            for part, frame, options in zip(group, frames, masks):
                expected = _moved(part["model"], part["box"])
                points = _best_outline(options, [_to_crop(point, *frame) for point in expected])
                points = [_from_crop(point, *frame) for point in points] if points is not None else expected
                part["polygon"] = [[min(max(x, 0.0), width), min(max(y, 0.0), height)] for x, y in points]
                xs, ys = zip(*part["polygon"])
                part["box"] = [min(xs), min(ys), max(xs), max(ys)]

    def _maps(self, photo, cuts):
        """The normalised feature map of each cut-out, a few at a time so that the station keeps its GPU memory."""
        import torch

        for start in range(0, len(cuts), BATCH):
            features = self.vision.embed([_cut(photo, at, side) for at, side in cuts[start:start + BATCH]])
            yield from torch.nn.functional.normalize(features.float(), dim=1)


# Deciding ------------------------------------------------------------------
def _decide(place):
    best = sorted(place["found"], key=lambda item: -item["score"])
    votes = {}
    for item in best[:3]:
        name = item["item"]["class_name"]
        votes[name] = votes.get(name, 0.0) + float(np.exp((item["score"] - best[0]["score"]) * 30))
    name = max(votes, key=votes.get)
    unsure = (LOOKS_DIFFERENT if best[0]["score"] < SURE_SCORE
              else CATEGORY_UNCLEAR if votes[name] < SURE_CATEGORY * sum(votes.values()) else None)
    return {"class_name": name, "box": np.median([item["box"] for item in best[:NEAREST]], axis=0).tolist(), "polygon": None,
            "score": round(best[0]["score"], 4), "unsure": unsure,
            "model": next(item for item in best if item["item"]["class_name"] == name)}


def _locate(features, seen, at, side):
    """How well the sample's pattern fits, and the shift of the part from `at` in pixels."""
    import torch

    pattern, (left, top), cell = seen["item"]["pattern"], seen["item"]["corner"], side / CELLS
    fit = torch.nn.functional.conv2d(features[None], pattern[None])[0, 0] / (pattern.shape[1] * pattern.shape[2])
    rows, columns = fit.shape
    # A twin of the part nearby must not win against the expected place.
    x = torch.arange(columns, device=fit.device) - (left + (seen["at"][0] - at[0]) / cell)
    y = torch.arange(rows, device=fit.device) - (top + (seen["at"][1] - at[1]) / cell)
    fit = fit.cpu().numpy()
    likely = fit - ((x[None] ** 2 + y[:, None] ** 2) * (0.15 / 24 ** 2)).cpu().numpy()
    row, column = divmod(int(likely.argmax()), columns)
    along = _peak(fit[row, column - 1:column + 2]) if 0 < column < columns - 1 else 0.0
    down = _peak(fit[row - 1:row + 2, column]) if 0 < row < rows - 1 else 0.0
    return float(fit[row, column]), ((column + along - left) * cell, (row + down - top) * cell)


def _peak(values):
    """The place of the maximum between three neighbours."""
    before, middle, after = (float(value) for value in values)
    curve = before - 2 * middle + after
    return 0.0 if curve >= -1e-6 else max(-0.5, min(0.5, 0.5 * (before - after) / curve))


def _moved(model, box):
    """The outline of the sample at the place that was found."""
    centre, origin = _centre(box), model["item"]["at"]
    return [[centre[0] + (x - origin[0]) * model["scale"], centre[1] + (y - origin[1]) * model["scale"]] for x, y in model["item"]["polygon"]]


def _best_outline(masks, expected):
    """The mask that is most like the outline of the sample, as points, or None."""
    from annotation.sam2_engine.lifecycle import mask_to_polygon

    wanted = np.zeros((CROP, CROP), np.uint8)
    cv2.fillPoly(wanted, [np.round(np.array(expected)).astype(np.int32)], 1)
    best, share = None, 0.6
    for mask in np.asarray(masks) > 0:
        shared = np.logical_and(mask, wanted).sum() / max(np.logical_or(mask, wanted).sum(), 1)
        if shared > share:
            best, share = mask, shared
    points = mask_to_polygon(best) if best is not None else []
    return points if len(points) >= 3 else None


# Geometry ------------------------------------------------------------------
def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _side(box):
    """Edge of the cut-out: three times the part, in steps so that samples of one part get the same."""
    needed = 3 * max(box[2] - box[0], box[3] - box[1])
    return next((side for side in SIDES if side >= needed), SIDES[-1])


def _cells(box, at, side):
    scale = CELLS / side
    return [(value - at[index % 2]) * scale + CELLS / 2 for index, value in enumerate(box)]


def _to_crop(point, at, side):
    return [(point[0] - at[0]) * CROP / side + CROP / 2, (point[1] - at[1]) * CROP / side + CROP / 2]


def _from_crop(point, at, side):
    return [(point[0] - CROP / 2) * side / CROP + at[0], (point[1] - CROP / 2) * side / CROP + at[1]]


def _cut(photo, at, side):
    scale = CROP / side
    transform = np.float32([[scale, 0, CROP / 2 - at[0] * scale], [0, scale, CROP / 2 - at[1] * scale]])
    return cv2.warpAffine(photo, transform, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _keypoints(photo):
    grey = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    scale = min(1.0, KEY_SIZE / max(grey.shape))
    small = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    points, values = cv2.SIFT_create(2000).detectAndCompute(small, None)
    if values is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    values = np.sqrt(values / np.maximum(values.sum(axis=1, keepdims=True), 1e-6)).astype(np.float32)
    return np.float32([point.pt for point in points]) / scale, values


def _align(sample, photo, width):
    """(shared points, transform from the sample to the photo). The transform moves, turns, and scales."""
    if len(sample[0]) < 4 or len(photo[0]) < 4:
        return 0, None
    likeness = sample[1] @ photo[1].T
    rows = np.arange(len(likeness))
    first = likeness.argmax(axis=1)
    best = likeness[rows, first]
    likeness[rows, first] = -1
    second = likeness.max(axis=1)
    clear = np.sqrt(np.maximum(2 - 2 * best, 0)) < 0.8 * np.sqrt(np.maximum(2 - 2 * second, 0))
    if clear.sum() < 4:
        return 0, None
    transform, shared = cv2.estimateAffinePartial2D(sample[0][clear], photo[0][first[clear]], ransacReprojThreshold=width * 0.006)
    return (0, None) if transform is None else (int(shared.sum()), transform)
