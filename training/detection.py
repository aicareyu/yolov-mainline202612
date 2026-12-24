"""How well found boxes match the annotated ones.

A box is a list [class, x1, y1, x2, y2] with places from 0 to 1. A found box
has its score at the end. mAP comes from the usual COCO calculation.
"""

import contextlib
import io

OVERLAP = 0.5  # From here on two boxes are the same part. The station uses this value too.
RIGHT, WRONG, EXTRA, MISSED = "right", "wrong", "extra", "missed"


def overlap(a, b):
    """Shared area of two boxes (x1, y1, x2, y2) as a share of their joint area."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def usable(found, confidence):
    """What an inspection would report: sure enough, and only the best of boxes on the same place."""
    kept = []
    for box in sorted((box for box in found if box[5] >= confidence), key=lambda box: -box[5]):
        if all(overlap(box[1:5], other[1:5]) < OVERLAP for other in kept):
            kept.append(box)
    return kept


def judge(truth, found, confidence):
    """One entry for every part: found right, as the wrong category, not there, or missed."""
    found = usable(found, confidence)
    pairs = sorted(((overlap(real[1:5], box[1:5]), t, f) for t, real in enumerate(truth) for f, box in enumerate(found)), key=lambda pair: -pair[0])
    taken_truth, taken_found, entries = set(), set(), []
    for share, t, f in pairs:
        if share < OVERLAP:
            break
        if t in taken_truth or f in taken_found:
            continue
        taken_truth.add(t)
        taken_found.add(f)
        real, box = truth[t], found[f]
        entries.append({"state": RIGHT if real[0] == box[0] else WRONG, "truth": real[0], "found": box[0], "score": box[5], "box": box[1:5]})
    entries += [{"state": EXTRA, "truth": None, "found": box[0], "score": box[5], "box": box[1:5]} for f, box in enumerate(found) if f not in taken_found]
    entries += [{"state": MISSED, "truth": real[0], "found": None, "score": None, "box": real[1:5]} for t, real in enumerate(truth) if t not in taken_truth]
    return entries


def summary(judged, categories):
    """Counts of all photos. The last row and column of the matrix stand for 'nothing there'."""
    size = categories + 1
    matrix = [[0] * size for _ in range(size)]
    for entries in judged:
        for item in entries:
            matrix[categories if item["truth"] is None else item["truth"]][categories if item["found"] is None else item["found"]] += 1
    rows = []
    for index in range(categories):
        right, real, reported = matrix[index][index], sum(matrix[index]), sum(line[index] for line in matrix)
        rows.append({"annotated": real, "found": reported, "right": right, "precision": _share(right, reported), "recall": _share(right, real)})
    right, real, reported = (sum(row[key] for row in rows) for key in ("right", "annotated", "found"))
    return {"matrix": matrix, "categories": rows, "annotated": real, "found": reported, "right": right,
            "wrong": sum(matrix[a][b] for a in range(categories) for b in range(categories) if a != b),
            "extra": sum(matrix[categories]), "missed": sum(line[categories] for line in matrix),
            "precision": _share(right, reported), "recall": _share(right, real),
            "photos_without_mistake": sum(all(item["state"] == RIGHT for item in entries) for entries in judged)}


def _share(part, whole):
    return part / whole if whole else None


def scores(photos, categories):
    """mAP of `photos`: [{width, height, truth, found}]. None where nothing is annotated."""
    truth = {"info": {}, "images": [], "annotations": [], "categories": [{"id": index + 1, "name": str(index)} for index in range(categories)]}
    found = []
    for number, photo in enumerate(photos, 1):  # Ids start at 1, because the calculation reads 0 as 'no annotation'.
        width, height = photo["width"], photo["height"]
        place = lambda box: [box[1] * width, box[2] * height, (box[3] - box[1]) * width, (box[4] - box[2]) * height]
        truth["images"].append({"id": number, "width": width, "height": height})
        for box in photo["truth"]:
            x, y, w, h = place(box)
            truth["annotations"].append({"id": len(truth["annotations"]) + 1, "image_id": number, "category_id": box[0] + 1,
                                         "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
        found += [{"image_id": number, "category_id": box[0] + 1, "bbox": place(box), "score": box[5]} for box in photo["found"]]
    present = {item["category_id"] for item in truth["annotations"]}
    nothing = {"map": None, "map50": None, "map75": None, "categories": [{"map": None, "map50": None} for _ in range(categories)]}
    if not present:
        return nothing
    if not found:
        return {"map": 0.0, "map50": 0.0, "map75": 0.0,
                "categories": [dict.fromkeys(("map", "map50"), 0.0 if index + 1 in present else None) for index in range(categories)]}
    COCO, COCOeval = _calculation()
    with contextlib.redirect_stdout(io.StringIO()):
        reference = COCO()
        reference.dataset = truth
        reference.createIndex()
        run = COCOeval(reference, reference.loadRes(found), "bbox")
        run.evaluate()
        run.accumulate()
    table = run.eval["precision"][:, :, :, 0, -1]  # overlap, recall, category, all sizes, at most 100 boxes
    mean = lambda part: float(part[part > -1].mean()) if (part > -1).any() else None
    return {"map": mean(table), "map50": mean(table[0]), "map75": mean(table[5]),
            "categories": [{"map": mean(table[:, :, index]), "map50": mean(table[0, :, index])} for index in range(categories)]}


def _calculation():
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:  # D-FINE brings this one.
        from faster_coco_eval import COCO, COCOeval_faster as COCOeval
    return COCO, COCOeval
