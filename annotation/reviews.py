"""Review: comments, work sent back for correction, the review queue, and the audit trail.

An annotation that needs correction keeps the status draft and has a flag. So
exports, versions, and training leave it out without knowing about review. An
image has its own flag, for example when an object was not annotated at all.

Comments cannot be edited or deleted, because they are part of the audit trail.
"""

import heapq
import json
import tempfile

from annotation.datasets.manage import (
    _image_ids,
    browse_images,
    reading,
    record_event,
    require_editable,
    writing,
)
from annotation.store import (
    AnnotationError,
    _record_revision,
    _require_annotation,
    _require_dataset,
    _require_image,
    _sync_labels,
)
from project_mgmt.service import now

MAX_COMMENT = 2000
MAX_HISTORY = 200
MAX_PREVIEW_POINTS = 80
SHAPE_KEYS = ("bbox_cx", "bbox_cy", "bbox_width", "bbox_height", "polygon_json", "mask_relative_path")
# Work of a person. Anything else was made by a model and has to be opened before it is accepted.
HAND_MADE = ("manual", "import")


# Comments ------------------------------------------------------------------
def clean_comment(value):
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        raise AnnotationError("Write a comment first.", 400)
    if len(text) > MAX_COMMENT:
        raise AnnotationError(f"A comment can have up to {MAX_COMMENT} characters.", 400)
    return text


def insert_comment(connection, image, annotation_id, actor, kind, text):
    """kind is comment, return (needs correction), or corrected."""
    connection.execute(
        """
        INSERT INTO review_comments (dataset_id, image_id, annotation_id, kind, body, author, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (image["dataset_id"], image["image_id"], annotation_id, kind, text, actor, now()))


def add_comment(folder, project_id, image_id, actor, text, annotation_id=None):
    text = clean_comment(text)
    with writing(folder) as connection:
        image = _editable_image(connection, project_id, image_id)
        if annotation_id and _require_annotation(connection, project_id, annotation_id)["image_id"] != image_id:
            raise AnnotationError("Annotation was not found.", 404)
        insert_comment(connection, image, annotation_id or None, actor, "comment", text)
    return image_review(folder, project_id, image_id)


def set_image_correction(folder, project_id, image_id, actor, needed, text=""):
    """Send a whole image back with a reason, or mark it corrected."""
    if needed:
        text = clean_comment(text)
    with writing(folder) as connection:
        image = _editable_image(connection, project_id, image_id)
        if needed or image["needs_correction"]:
            connection.execute("UPDATE images SET needs_correction = ? WHERE image_id = ?", (int(needed), image_id))
            insert_comment(connection, image, None, actor, "return" if needed else "corrected", text if needed else "")
    return image_review(folder, project_id, image_id)


def _editable_image(connection, project_id, image_id):
    image = _require_image(connection, project_id, image_id)
    require_editable(connection, project_id, image["dataset_id"])
    return image


# History -------------------------------------------------------------------
def image_review(folder, project_id, image_id):
    """The image's flag and what happened on it, newest first."""
    with reading(folder) as connection:
        image = _require_image(connection, project_id, image_id)
        revisions = connection.execute(
            "SELECT * FROM annotation_revisions WHERE image_id = ? ORDER BY revision_id", (image_id,))
        entries = _timeline(revisions)
        entries += [_comment_entry(row) for row in connection.execute(
            "SELECT * FROM review_comments WHERE image_id = ? ORDER BY comment_id", (image_id,))]
    entries.sort(key=lambda item: item["at"])  # Stable, so entries of one second keep their order.
    return {"needs_correction": bool(image["needs_correction"]), "total": len(entries), "history": entries[::-1][:MAX_HISTORY]}


def _comment_entry(row):
    action = {"comment": "commented", "return": "needs_correction", "corrected": "corrected"}[row["kind"]]
    return {"at": row["created_at"], "actor": row["author"], "action": action, "annotation_id": row["annotation_id"],
            "class_name": None, "detail": row["body"], "times": 1}


def _timeline(revisions):
    """Autosave stores many small edits. Edits in a row by one person become one entry."""
    entries, last, starts, joined = [], {}, {}, True
    for row in revisions:
        key, item = row["annotation_id"], json.loads(row["payload_json"])
        before, last[key] = last.get(key), {**item, "action": row["action"]}
        if row["action"] == "needs_correction":
            joined = False  # Its comment is shown instead. Later edits answer it, so they are a new entry.
            continue
        action = "undeleted" if row["action"] == "created" and before and before["action"] == "deleted" else row["action"]
        previous = entries[-1] if entries and joined else None
        joined = True
        if action == "edited" and previous and (previous["action"], previous["annotation_id"], previous["actor"]) == (action, key, row["actor"] or ""):
            previous.update(at=row["created_at"], class_name=item["class_name"], times=previous["times"] + 1,
                            detail=_difference(starts[key], item))
            continue
        starts[key] = before
        entries.append({"at": row["created_at"], "actor": row["actor"] or "", "action": action, "annotation_id": key,
                        "class_name": item["class_name"], "times": 1, "source": item["source"],
                        "detail": _difference(before, item) if action == "edited" else ""})
    return entries


def _difference(before, after):
    if not before:
        return ""
    parts = []
    if before["class_name"] != after["class_name"]:
        parts.append(f"Category {before['class_name']} to {after['class_name']}")
    if any(before.get(name) != after.get(name) for name in SHAPE_KEYS):
        parts.append("Shape changed")
    return ". ".join(parts)


# Queue ---------------------------------------------------------------------
def queue(folder, project_id, dataset_id, offset=0, limit=24, **filters):
    """One page of images with the shapes to draw on their previews.

    `seen` is the newest revision at this moment. accept_images() takes it back and leaves later changes alone.
    """
    with reading(folder) as connection:
        seen = connection.execute("SELECT COALESCE(MAX(revision_id), 0) FROM annotation_revisions").fetchone()[0]
    page = browse_images(folder, project_id, dataset_id, offset=offset, limit=min(limit, 60), **filters)
    found = {image["image_id"]: image for image in page["images"]}
    for image in found.values():
        image["annotations"] = []
    with reading(folder) as connection:
        for row in connection.execute(
            f"""
            SELECT image_id, annotation_id, class_name, status, needs_correction, source, bbox_cx, bbox_cy, bbox_width, bbox_height, polygon_json
            FROM annotations WHERE image_id IN ({','.join('?' * len(found))}) ORDER BY created_at, rowid
            """, list(found)):
            item = dict(row)
            item["polygon_json"] = _thin(item["polygon_json"])
            item["made_by_model"] = item.pop("source") not in HAND_MADE
            found[item.pop("image_id")]["annotations"].append(item)
    return {**page, "seen": seen}


def _thin(polygon_json):
    """A preview needs few points. The stored polygon does not change."""
    points = json.loads(polygon_json) if polygon_json else None
    return json.dumps(points[::-(-len(points) // MAX_PREVIEW_POINTS)]) if points else None


def accept_images(folder, project_id, dataset_id, actor, image_ids, seen, include_model=False):
    """Accept the drafts a reviewer saw on these images. Everything left out is counted with its reason.

    Annotations made by a model are left out unless the reviewer asks for them too. Those marked as unsure always stay.
    """
    chosen = _image_ids(image_ids)
    if isinstance(seen, bool) or not isinstance(seen, int):
        raise AnnotationError("Load the review page again.", 400)
    left = {"made_by_model": 0, "changed": 0, "needs_correction": 0}
    accepted, touched = 0, set()
    with writing(folder) as connection:
        require_editable(connection, project_id, dataset_id)
        for image_id in chosen:
            image = connection.execute("SELECT * FROM images WHERE image_id = ? AND dataset_id = ?", (image_id, dataset_id)).fetchone()
            if not image:
                raise AnnotationError("An image was not found in this dataset. Nothing was accepted.", 404)
            for row in connection.execute(
                """
                SELECT annotations.*, COALESCE((SELECT MAX(revision_id) FROM annotation_revisions r
                    WHERE r.annotation_id = annotations.annotation_id), 0) AS revision
                FROM annotations WHERE image_id = ? AND status = 'draft'
                """, (image_id,)).fetchall():
                reason = ("needs_correction" if image["needs_correction"] or row["needs_correction"]
                          else "made_by_model" if row["source"] not in HAND_MADE and not include_model
                          else "changed" if row["revision"] > seen else None)
                if reason:
                    left[reason] += 1
                    continue
                connection.execute("UPDATE annotations SET status = 'accepted', updated_at = ? WHERE annotation_id = ?",
                                   (now(), row["annotation_id"]))
                _record_revision(connection, connection.execute(
                    "SELECT * FROM annotations WHERE annotation_id = ?", (row["annotation_id"],)).fetchone(), "accepted", actor)
                accepted += 1
                touched.add(image_id)
            if image_id in touched:
                _sync_labels(connection, folder, image_id)
        if accepted:
            record_event(connection, project_id, dataset_id, actor, "bulk_accepted", f"{accepted} annotations on {len(touched)} images")
    return {"accepted": accepted, "images": len(touched), "left": left}


# Audit trail ---------------------------------------------------------------
def audit_csv(folder, project_id, dataset_id, line):
    """A file with everything recorded about one dataset, oldest first. `line` turns values into one CSV line.

    It is complete before it is sent, so a slow download does not keep the database busy.
    """
    # Large files go to disk by themselves.
    target = tempfile.SpooledTemporaryFile(max_size=8 << 20, mode="w+b")
    with reading(folder) as connection:
        _require_dataset(connection, project_id, dataset_id)
        header = ("time", "user", "action", "image", "annotation_id", "category", "status", "source", "detail")
        parts = (part(connection, dataset_id) for part in (_audit_annotations, _audit_comments, _audit_events))
        target.write(line(header).encode())
        for item in heapq.merge(*parts, key=lambda values: values[0]):
            target.write(line(item).encode())
    target.seek(0)
    return target


def _audit_annotations(connection, dataset_id):
    last = {}
    for row in connection.execute(
        """
        SELECT r.*, i.filename FROM annotation_revisions r JOIN (
            SELECT image_id, filename FROM images WHERE dataset_id = ?
            UNION ALL SELECT image_id, filename FROM removed_images WHERE dataset_id = ?
        ) i ON i.image_id = r.image_id ORDER BY r.revision_id
        """, (dataset_id, dataset_id)):
        item, key = json.loads(row["payload_json"]), row["annotation_id"]
        detail = _difference(last.get(key), item) if row["action"] == "edited" else ""
        last[key] = {name: item.get(name) for name in ("class_name", *SHAPE_KEYS)}
        yield (row["created_at"], row["actor"] or "", row["action"], row["filename"], key,
               item["class_name"], item["status"], item["source"], detail)


def _audit_comments(connection, dataset_id):
    for row in connection.execute(
        """
        SELECT c.*, COALESCE(images.filename, removed_images.filename, '') AS filename FROM review_comments c
        LEFT JOIN images ON images.image_id = c.image_id LEFT JOIN removed_images ON removed_images.image_id = c.image_id
        WHERE c.dataset_id = ? ORDER BY c.comment_id
        """, (dataset_id,)):
        # An annotation that was sent back also has its own line, from its history.
        action = "commented" if row["annotation_id"] else _comment_entry(row)["action"]
        yield (row["created_at"], row["author"], action, row["filename"], row["annotation_id"] or "", "", "", "", row["body"])


def _audit_events(connection, dataset_id):
    for row in connection.execute("SELECT * FROM dataset_events WHERE dataset_id = ? ORDER BY event_id", (dataset_id,)):
        yield (row["created_at"], row["actor"], row["action"], "", "", "", "", "", row["detail"])
