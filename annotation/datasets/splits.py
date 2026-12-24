"""Divide a dataset into train, validation, and test images.

An image has one split column and appears once per dataset, so it cannot be in
two splits. Copies that Roboflow made from one source photo stay together.
"""

import json
import random
import re
import uuid

from annotation.coco_master import OUTPUT_SPLITS, _clean_ratios, _ratio_errors, _seed_value, _split_counts
from annotation.datasets.manage import record_event, require_editable, require_idle, touch, writing
from annotation.store import AnnotationError
from project_mgmt.service import now

STORED = {"train": "train", "val": "valid", "test": "test"}
SCOPES = {"all", "unassigned"}
_ROBOFLOW = re.compile(r"\.rf\.[0-9a-z]+(-[0-9a-f]{8,16})?$", re.IGNORECASE)


def source_key(filename):
    """photo_jpg.rf.<hash>.jpg names one of several copies of photo_jpg."""
    stem = filename.rsplit(".", 1)[0]
    return _ROBOFLOW.sub("", stem).casefold()


def plan_split(images, ratios, seed, scope):
    """Return {image_id: split} for the images to assign. `images` holds (image_id, filename, split)."""
    targets = _split_counts(len(images), _clean_ratios(ratios))
    remaining = {STORED[name]: targets[name] for name in OUTPUT_SPLITS}
    groups, fixed = {}, {}
    for image_id, filename, split in sorted(images):
        key = source_key(filename)
        if scope == "unassigned" and split != "capture":
            remaining[split] -= 1
            fixed.setdefault(key, split)
        else:
            groups.setdefault(key, []).append(image_id)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda key: -len(groups[key]))  # Large groups first, so the small ones even out the counts.
    assignment = {}
    for key in order:
        split = fixed.get(key) or max(remaining, key=lambda name: remaining[name])
        remaining[split] -= len(groups[key])
        assignment.update(dict.fromkeys(groups[key], split))
    return assignment


def apply_split(folder, project_id, dataset_id, actor, ratios, seed, scope):
    errors = _ratio_errors(ratios)
    if errors:
        raise AnnotationError(errors[0]["message"], 400)
    if _seed_value(seed) is None or seed >= 2**63:
        raise AnnotationError("The seed must be a whole number of 0 or more.", 400)
    if scope not in SCOPES:
        raise AnnotationError("Choose all images or only images without a split.", 400)
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        require_idle(connection, dataset_id)
        images = [tuple(row) for row in connection.execute(
            "SELECT image_id, filename, split FROM images WHERE dataset_id = ?", (dataset_id,))]
        if len(images) < len(OUTPUT_SPLITS):
            raise AnnotationError("A split needs at least 3 images.", 409)
        assignment = plan_split(images, ratios, seed, scope)
        if not assignment:
            raise AnnotationError("Every image already has a split.", 409)
        connection.executemany("UPDATE images SET split = ? WHERE image_id = ?",
                               [(split, image_id) for image_id, split in assignment.items()])
        counts = {name: 0 for name in STORED.values()}
        for row in connection.execute("SELECT split, COUNT(*) FROM images WHERE dataset_id = ? GROUP BY split", (dataset_id,)):
            counts[row[0]] = row[1]
        clean = _clean_ratios(ratios)
        connection.execute(
            """
            INSERT INTO dataset_splits (split_id, dataset_id, scope, ratios_json, seed, counts_json, created_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (uuid.uuid4().hex, dataset_id, scope, json.dumps(clean), seed, json.dumps(counts), actor, now()),
        )
        touch(connection, dataset_id)
        shares = " / ".join(f"{clean[name] * 100:g}" for name in OUTPUT_SPLITS)
        record_event(connection, project_id, dataset_id, actor, "split", f"{len(assignment)} images, {shares} %, seed {seed}")
    empty = [name for name in STORED.values() if not counts[name]]
    return {"assigned": len(assignment), "counts": counts, "empty": empty}
