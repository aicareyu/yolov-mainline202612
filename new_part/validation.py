"""Validate new-part registration payloads."""

import re

PART_ID_RE = re.compile(r"^PART_\d{3,}$", re.I)


def sanitize_part_id(part_id):
    raw = (part_id or "").strip().upper().replace(" ", "_")
    return raw


MIN_LABELED_IMAGES = 25


def parse_annotation(entry):
    """Accept [x1,y1,x2,y2] or {bbox, label}."""
    if isinstance(entry, dict):
        box = entry.get("bbox") or entry.get("box")
        label = (entry.get("label") or entry.get("class") or entry.get("name") or "").strip()
        return box, label
    return entry, ""


def validate_box(box):
    if not box or len(box) < 4:
        return False
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return x2 - x1 >= 4 and y2 - y1 >= 4


def validate_metadata(meta, existing_ids=None, require_unique=True):
    errors = []
    part_id = sanitize_part_id(meta.get("part_id"))
    if not part_id:
        errors.append("Part ID is required.")
    elif not PART_ID_RE.match(part_id):
        errors.append("Part ID must look like PART_030.")
    name = (meta.get("part_name") or "").strip()
    if not name:
        errors.append("Part name is required.")
    try:
        cp = int(meta.get("checkpoint"))
        if cp < 1:
            errors.append("Checkpoint must be a positive number.")
    except (TypeError, ValueError):
        errors.append("Checkpoint number is required.")
    try:
        thr = float(meta.get("threshold", 0.8))
        if not 0.1 <= thr <= 0.99:
            errors.append("Threshold must be between 0.10 and 0.99.")
    except (TypeError, ValueError):
        errors.append("Threshold is invalid.")
    if require_unique and existing_ids and part_id in existing_ids:
        errors.append("Part ID already exists.")
    return errors


def validate_references(refs, min_images=MIN_LABELED_IMAGES, require_label=True):
    errors = []
    ready = []
    labels = set()
    for r in refs:
        if not validate_box(r.get("bbox")):
            continue
        label = (r.get("label") or "").strip()
        if require_label and not label:
            continue
        ready.append(r)
        if label:
            labels.add(label.lower())
    if len(ready) < min_images:
        errors.append(
            f"Annotate and label at least {min_images} images of the same part "
            f"(currently {len(ready)})."
        )
    unlabeled = [r for r in refs if validate_box(r.get("bbox")) and not (r.get("label") or "").strip()]
    if require_label and unlabeled:
        errors.append("Every boxed image needs a part label.")
    if require_label and len(labels) > 1:
        errors.append("Use one label name for this part on every image.")
    return errors
