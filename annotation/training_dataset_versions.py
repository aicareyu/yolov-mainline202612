"""Lifecycle, history, comparison, and selection for generated dataset versions.

Generated images, labels, and manifests stay untouched. Lifecycle metadata lives
in a separate project-local database that is created only when a version is
generated or a management action is confirmed.
"""

import json
import sqlite3
import uuid
from pathlib import Path

from annotation.store import AnnotationError
from annotation.training_dataset_builder import get_version, list_versions, verify_version
from project_mgmt.service import now

LIFECYCLE = {"draft", "verified", "archived"}
FORMAT = "YOLO detection"


def register_generated_version(folder, project_id, version_id, username):
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        _ensure_row(connection, project_id, version_id, "draft")
        _audit(connection, project_id, version_id, username, "generated", "Dataset version created as draft.")
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def list_managed_versions(folder, project_id, dataset_id=None):
    versions = list_versions(folder, project_id, dataset_id)
    meta = _read_meta(folder, project_id)
    selected = meta["selected"]
    for item in versions:
        row = meta["versions"].get(item["version_id"])
        latest = meta["latest"].get(item["version_id"])
        lifecycle = row["status"] if row else "draft"
        item["lifecycle"] = lifecycle
        item["selected"] = selected == item["version_id"]
        item["last_verification_result"] = latest["result"] if latest else None
        item["last_verification_at"] = latest["created_at"] if latest else None
        item["selectable"] = _selectable(lifecycle, latest)
    return {
        "versions": versions,
        "selected_version_id": selected,
        "message": "" if versions else "No dataset versions have been generated.",
    }


def version_details(folder, project_id, version_id):
    loaded = get_version(folder, project_id, version_id)
    manifest = loaded["manifest"]
    report = loaded["report"] or {}
    meta = _read_meta(folder, project_id)
    row = meta["versions"].get(version_id)
    latest = meta["latest"].get(version_id)
    lifecycle = row["status"] if row else "draft"
    references = []
    for image in manifest.get("images") or []:
        for item in image.get("annotations") or []:
            references.append({
                "annotation_id": item.get("annotation_id"),
                "image_id": item.get("image_id"),
                "filename": image.get("filename"),
                "split": image.get("split"),
                "output_split": image.get("output_split"),
                "class_id": item.get("class_id"),
                "class_name": item.get("class_name"),
                "bbox_cx": item.get("bbox_cx"),
                "bbox_cy": item.get("bbox_cy"),
                "bbox_width": item.get("bbox_width"),
                "bbox_height": item.get("bbox_height"),
            })
    return {
        "version_id": manifest.get("version_id"),
        "project_id": manifest.get("project_id"),
        "project_name": manifest.get("project_name"),
        "dataset_id": manifest.get("dataset_id"),
        "dataset_name": manifest.get("dataset_name"),
        "created_at": manifest.get("created_at"),
        "created_by": manifest.get("created_by"),
        "lifecycle": lifecycle,
        "build_status": manifest.get("status"),
        "image_count": manifest.get("image_count"),
        "split_counts": manifest.get("split_counts") or {},
        "annotation_count": manifest.get("annotation_count"),
        "classes": manifest.get("classes") or [],
        "format": FORMAT,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "preparation_summary": {
            "message": report.get("message"),
            "warnings": report.get("warnings") or [],
            "errors": report.get("errors") or [],
            "available": loaded["report"] is not None,
        },
        "last_verification": latest,
        "archived": lifecycle == "archived",
        "archive_reason": row["archive_reason"] if row else None,
        "archived_by": row["archived_by"] if row else None,
        "archived_at": row["archived_at"] if row else None,
        "selected": meta["selected"] == version_id,
        "selectable": _selectable(lifecycle, latest),
        "relative_dir": manifest.get("relative_dir"),
        "source_annotations": references,
    }


def compare_versions(folder, project_id, version_a, version_b):
    if not version_a or not version_b:
        raise AnnotationError("Select two versions.", 400)
    if version_a == version_b:
        raise AnnotationError("Select two different versions.", 400)
    left = get_version(folder, project_id, version_a)
    right = get_version(folder, project_id, version_b)
    return {
        "version_a": version_a,
        "version_b": version_b,
        "baseline": version_a,
        "counts": _count_diff(left["manifest"], right["manifest"]),
        "source_dataset": _dataset_diff(left["manifest"], right["manifest"]),
        "class_mapping": _class_diff(left["manifest"].get("classes"), right["manifest"].get("classes")),
        "images": _image_diff(left["manifest"].get("images"), right["manifest"].get("images")),
        "annotations": _annotation_diff(left["manifest"].get("images"), right["manifest"].get("images")),
        "manifest_sha256": {
            "a": left["manifest"].get("manifest_sha256"),
            "b": right["manifest"].get("manifest_sha256"),
            "changed": left["manifest"].get("manifest_sha256") != right["manifest"].get("manifest_sha256"),
        },
        "preparation": _preparation_diff(left["report"], right["report"]),
        "created_at": {
            "a": left["manifest"].get("created_at"),
            "b": right["manifest"].get("created_at"),
        },
    }


def verification_history(folder, project_id, version_id):
    get_version(folder, project_id, version_id)
    connection = _read(folder)
    if connection is None:
        return []
    try:
        if not _has_table(connection, "training_dataset_verifications"):
            return []
        rows = connection.execute(
            """
            SELECT * FROM training_dataset_verifications
            WHERE project_id = ? AND version_id = ?
            ORDER BY rowid
            """,
            (project_id, version_id),
        ).fetchall()
        return [_verification_row(row) for row in rows]
    finally:
        connection.close()


def record_verification(folder, project_id, version_id, username):
    result = verify_version(folder, project_id, version_id)
    moment = now()
    verification_id = uuid.uuid4().hex
    passed = bool(result["verified"])
    checks = result["checks"]
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        _ensure_row(connection, project_id, version_id, "draft")
        connection.execute(
            """
            INSERT INTO training_dataset_verifications (
                verification_id, version_id, project_id, user_id, created_at, result,
                manifest_ok, image_ok, label_ok, yaml_ok, failure_details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                verification_id, version_id, project_id, username, moment,
                "passed" if passed else "failed",
                int(checks["manifest"]), int(checks["images"]), int(checks["labels"]), int(checks["yaml"]),
                json.dumps(result["problems"]),
            ),
        )
        if not passed:
            _invalidate_after_failure(connection, project_id, version_id, username, moment)
        _audit(
            connection, project_id, version_id, username,
            "verified" if passed else "verification_failed",
            "Integrity verification passed." if passed else "Integrity verification failed.",
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    payload = _history_payload(verification_id, version_id, project_id, username, moment, result)
    payload["lifecycle"] = version_details(folder, project_id, version_id)["lifecycle"]
    payload["selected"] = version_details(folder, project_id, version_id)["selected"]
    return payload


def mark_verified(folder, project_id, version_id, username):
    current = _lifecycle(folder, project_id, version_id)
    if current == "archived":
        _reject(folder, project_id, version_id, username, "mark_verified_rejected", "Archived versions cannot be marked verified.")
        raise AnnotationError("Archived versions cannot be marked verified. Restore the version first.", 409)
    recorded = record_verification(folder, project_id, version_id, username)
    if recorded["result"] != "passed":
        raise AnnotationError("Dataset verification failed.", 400)
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock_row(connection, project_id, version_id)
        if row["status"] == "archived":
            _audit(connection, project_id, version_id, username, "mark_verified_rejected", "The version was archived before it could be marked verified.")
            connection.execute("COMMIT")
            raise AnnotationError("Archived versions cannot be marked verified. Restore the version first.", 409)
        if row["status"] != "verified":
            connection.execute(
                "UPDATE training_dataset_versions SET status = 'verified', updated_at = ? WHERE version_id = ? AND project_id = ?",
                (now(), version_id, project_id),
            )
        _audit(connection, project_id, version_id, username, "marked_verified", "Version marked verified after a passed integrity check.")
        connection.execute("COMMIT")
    except AnnotationError:
        raise
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return version_details(folder, project_id, version_id)


def archive_version(folder, project_id, version_id, username, reason):
    clean = (reason or "").strip()
    if not clean:
        raise AnnotationError("Enter a reason for archiving this version.", 400)
    if len(clean) > 240:
        raise AnnotationError("Archive reason is too long.", 400)
    get_version(folder, project_id, version_id)
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock_row(connection, project_id, version_id)
        if row["status"] == "archived":
            raise AnnotationError("This version is already archived.", 409)
        moment = now()
        connection.execute(
            """
            UPDATE training_dataset_versions
            SET status = 'archived', previous_status = ?, archive_reason = ?, archived_by = ?, archived_at = ?, updated_at = ?
            WHERE version_id = ? AND project_id = ?
            """,
            (row["status"], clean, username, moment, moment, version_id, project_id),
        )
        cleared = _clear_selection(connection, project_id, version_id)
        if cleared:
            _audit(connection, project_id, version_id, username, "selection_invalidated", "Selection removed because the version was archived.")
        _audit(connection, project_id, version_id, username, "archived", clean)
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return version_details(folder, project_id, version_id)


def restore_version(folder, project_id, version_id, username):
    current = _lifecycle(folder, project_id, version_id)
    if current != "archived":
        raise AnnotationError("Only an archived version can be restored.", 400)
    recorded = record_verification(folder, project_id, version_id, username)
    if recorded["result"] != "passed":
        _audit_quick(folder, project_id, version_id, username, "restore_rejected", "Restore refused because integrity verification failed.")
        raise AnnotationError("Dataset verification failed. The version stays archived.", 400)
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock_row(connection, project_id, version_id)
        if row["status"] != "archived":
            raise AnnotationError("Only an archived version can be restored.", 400)
        previous = row["previous_status"] if row["previous_status"] in {"draft", "verified"} else "draft"
        moment = now()
        connection.execute(
            """
            UPDATE training_dataset_versions
            SET status = ?, previous_status = NULL, archive_reason = NULL, archived_by = NULL, archived_at = NULL, updated_at = ?
            WHERE version_id = ? AND project_id = ?
            """,
            (previous, moment, version_id, project_id),
        )
        _audit(connection, project_id, version_id, username, "restored", f"Restored to {previous} after integrity verification passed.")
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return version_details(folder, project_id, version_id)


def select_version(folder, project_id, version_id, username):
    current = _lifecycle(folder, project_id, version_id)
    if current == "archived":
        _reject(folder, project_id, version_id, username, "selection_rejected", "Archived versions cannot be selected.")
        raise AnnotationError("Archived versions cannot be selected for training preparation.", 400)
    if current != "verified":
        _reject(folder, project_id, version_id, username, "selection_rejected", "Draft versions cannot be selected.")
        raise AnnotationError("Draft versions cannot be selected for training preparation.", 400)
    recorded = record_verification(folder, project_id, version_id, username)
    if recorded["result"] != "passed":
        _reject(folder, project_id, version_id, username, "selection_rejected", "Selection refused because integrity verification failed.")
        raise AnnotationError("Dataset verification failed. The version was not selected.", 400)
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        row = _lock_row(connection, project_id, version_id)
        if row["status"] != "verified":
            _audit(connection, project_id, version_id, username, "selection_rejected", "Selection refused because the version is not verified.")
            connection.execute("COMMIT")
            raise AnnotationError("Only a verified version can be selected for training preparation.", 400)
        moment = now()
        connection.execute(
            """
            INSERT INTO training_dataset_selections (project_id, version_id, selected_by, selected_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET
                version_id = excluded.version_id,
                selected_by = excluded.selected_by,
                selected_at = excluded.selected_at
            """,
            (project_id, version_id, username, moment),
        )
        _audit(connection, project_id, version_id, username, "selected", "Selected for future training preparation. No training was started.")
        connection.execute("COMMIT")
    except AnnotationError:
        raise
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return version_details(folder, project_id, version_id)


def audit_events(folder, project_id, version_id=None):
    connection = _read(folder)
    if connection is None:
        return []
    try:
        if not _has_table(connection, "training_dataset_audit_events"):
            return []
        if version_id:
            rows = connection.execute(
                """
                SELECT * FROM training_dataset_audit_events
                WHERE project_id = ? AND version_id = ?
                ORDER BY rowid
                """,
                (project_id, version_id),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM training_dataset_audit_events WHERE project_id = ? ORDER BY rowid",
                (project_id,),
            ).fetchall()
        return [_audit_row(row) for row in rows]
    finally:
        connection.close()


def _count_diff(left, right):
    counts = {}
    for name, key in (
        ("images", "image_count"),
        ("annotations", "annotation_count"),
        ("train", None),
        ("validation", None),
        ("test", None),
    ):
        if name == "train":
            a = (left.get("split_counts") or {}).get("train")
            b = (right.get("split_counts") or {}).get("train")
        elif name == "validation":
            a = (left.get("split_counts") or {}).get("val")
            b = (right.get("split_counts") or {}).get("val")
        elif name == "test":
            a = (left.get("split_counts") or {}).get("test")
            b = (right.get("split_counts") or {}).get("test")
        else:
            a = left.get(key)
            b = right.get(key)
        counts[name] = {"a": a, "b": b, "changed": a != b, "available": a is not None and b is not None}
    return counts


def _dataset_diff(left, right):
    a = {"dataset_id": left.get("dataset_id"), "dataset_name": left.get("dataset_name")}
    b = {"dataset_id": right.get("dataset_id"), "dataset_name": right.get("dataset_name")}
    return {"a": a, "b": b, "changed": a != b}


def _class_diff(left, right):
    if not isinstance(left, list) or not isinstance(right, list):
        return {"available": False, "reason": "Class mapping is not available in the manifest."}
    if any("class_id" not in item or "class_name" not in item for item in left + right):
        return {"available": False, "reason": "Class mapping does not identify every class."}
    left_map = {int(item["class_id"]): item["class_name"] for item in left}
    right_map = {int(item["class_id"]): item["class_name"] for item in right}
    added = [{"class_id": class_id, "class_name": right_map[class_id]} for class_id in sorted(set(right_map) - set(left_map))]
    removed = [{"class_id": class_id, "class_name": left_map[class_id]} for class_id in sorted(set(left_map) - set(right_map))]
    changed = [
        {"class_id": class_id, "a": left_map[class_id], "b": right_map[class_id]}
        for class_id in sorted(set(left_map) & set(right_map))
        if left_map[class_id] != right_map[class_id]
    ]
    return {"available": True, "added": added, "removed": removed, "changed": changed}


def _image_diff(left, right):
    left = left or []
    right = right or []
    if any(not item.get("image_id") for item in left + right):
        return {"available": False, "reason": "The manifest does not identify every image."}
    left_map = {item["image_id"]: item for item in left}
    right_map = {item["image_id"]: item for item in right}
    added = [_image_ref(right_map[key]) for key in right_map if key not in left_map]
    removed = [_image_ref(left_map[key]) for key in left_map if key not in right_map]
    split_changes = []
    for key in left_map.keys() & right_map.keys():
        before = left_map[key]
        after = right_map[key]
        if before.get("split") != after.get("split") or before.get("output_split") != after.get("output_split"):
            split_changes.append({
                "image_id": key,
                "filename": after.get("filename"),
                "a": {"split": before.get("split"), "output_split": before.get("output_split")},
                "b": {"split": after.get("split"), "output_split": after.get("output_split")},
            })
    return {"available": True, "added": added, "removed": removed, "split_changes": split_changes}


def _annotation_diff(left_images, right_images):
    left = _flat_annotations(left_images)
    right = _flat_annotations(right_images)
    if left is None or right is None:
        return {"available": False, "reason": "The manifest does not identify every annotation."}
    added = [_annotation_ref(right[key]) for key in right if key not in left]
    removed = [_annotation_ref(left[key]) for key in left if key not in right]
    geometry = []
    for key in left.keys() & right.keys():
        before = _box(left[key])
        after = _box(right[key])
        if before != after:
            geometry.append({"annotation_id": key, "filename": right[key].get("filename"), "a": before, "b": after})
    return {"available": True, "added": added, "removed": removed, "geometry_changes": geometry}


def _preparation_diff(left, right):
    if left is None or right is None:
        return {"available": False, "reason": "A preparation report is not available."}
    return {
        "available": True,
        "warnings": {"a": left.get("warnings") or [], "b": right.get("warnings") or []},
        "errors": {"a": left.get("errors") or [], "b": right.get("errors") or []},
    }


def _flat_annotations(images):
    found = {}
    for image in images or []:
        for item in image.get("annotations") or []:
            if not item.get("annotation_id"):
                return None
            found[item["annotation_id"]] = {**item, "filename": image.get("filename")}
    return found


def _image_ref(image):
    return {
        "image_id": image.get("image_id"),
        "filename": image.get("filename"),
        "split": image.get("split"),
        "output_split": image.get("output_split"),
    }


def _annotation_ref(item):
    return {
        "annotation_id": item.get("annotation_id"),
        "image_id": item.get("image_id"),
        "filename": item.get("filename"),
        "class_id": item.get("class_id"),
        "class_name": item.get("class_name"),
    }


def _box(item):
    return {
        "bbox_cx": item.get("bbox_cx"),
        "bbox_cy": item.get("bbox_cy"),
        "bbox_width": item.get("bbox_width"),
        "bbox_height": item.get("bbox_height"),
        "class_id": item.get("class_id"),
    }


def _selectable(lifecycle, latest):
    return lifecycle == "verified" and latest is not None and latest["result"] == "passed"


def _lifecycle(folder, project_id, version_id):
    get_version(folder, project_id, version_id)
    meta = _read_meta(folder, project_id)
    row = meta["versions"].get(version_id)
    return row["status"] if row else "draft"


def _invalidate_after_failure(connection, project_id, version_id, username, moment):
    row = connection.execute(
        "SELECT status FROM training_dataset_versions WHERE version_id = ? AND project_id = ?",
        (version_id, project_id),
    ).fetchone()
    if row and row["status"] == "verified":
        connection.execute(
            "UPDATE training_dataset_versions SET status = 'draft', updated_at = ? WHERE version_id = ? AND project_id = ?",
            (moment, version_id, project_id),
        )
        _audit(connection, project_id, version_id, username, "demoted", "Verified status removed because integrity verification failed.")
    if _clear_selection(connection, project_id, version_id):
        _audit(connection, project_id, version_id, username, "selection_invalidated", "Selection removed because integrity verification failed.")


def _clear_selection(connection, project_id, version_id):
    cursor = connection.execute(
        "DELETE FROM training_dataset_selections WHERE project_id = ? AND version_id = ?",
        (project_id, version_id),
    )
    return cursor.rowcount > 0


def _reject(folder, project_id, version_id, username, action, detail):
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        _ensure_row(connection, project_id, version_id, "draft")
        _audit(connection, project_id, version_id, username, action, detail)
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _audit_quick(folder, project_id, version_id, username, action, detail):
    connection = _write(folder)
    try:
        _ensure_schema(connection)
        _audit(connection, project_id, version_id, username, action, detail)
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _ensure_row(connection, project_id, version_id, status):
    connection.execute(
        """
        INSERT INTO training_dataset_versions (version_id, project_id, status, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(version_id) DO NOTHING
        """,
        (version_id, project_id, status, now()),
    )


def _lock_row(connection, project_id, version_id):
    _ensure_row(connection, project_id, version_id, "draft")
    row = connection.execute(
        "SELECT * FROM training_dataset_versions WHERE version_id = ? AND project_id = ?",
        (version_id, project_id),
    ).fetchone()
    if row is None:
        raise AnnotationError("Training dataset version was not found.", 404)
    return row


def _audit(connection, project_id, version_id, username, action, detail):
    connection.execute(
        """
        INSERT INTO training_dataset_audit_events (
            event_id, project_id, version_id, user_id, action, created_at, detail
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (uuid.uuid4().hex, project_id, version_id, username or "", action, now(), detail),
    )


def _history_payload(verification_id, version_id, project_id, username, moment, result):
    checks = result["checks"]
    return {
        "verification_id": verification_id,
        "version_id": version_id,
        "project_id": project_id,
        "user_id": username or "",
        "created_at": moment,
        "result": "passed" if result["verified"] else "failed",
        "manifest_ok": checks["manifest"],
        "image_ok": checks["images"],
        "label_ok": checks["labels"],
        "yaml_ok": checks["yaml"],
        "failure_details": result["problems"],
        "verified": result["verified"],
        "problems": result["problems"],
    }


def _verification_row(row):
    return {
        "verification_id": row["verification_id"],
        "version_id": row["version_id"],
        "project_id": row["project_id"],
        "user_id": row["user_id"],
        "created_at": row["created_at"],
        "result": row["result"],
        "manifest_ok": bool(row["manifest_ok"]),
        "image_ok": bool(row["image_ok"]),
        "label_ok": bool(row["label_ok"]),
        "yaml_ok": bool(row["yaml_ok"]),
        "failure_details": json.loads(row["failure_details"] or "[]"),
    }


def _audit_row(row):
    return {
        "event_id": row["event_id"],
        "project_id": row["project_id"],
        "version_id": row["version_id"],
        "user_id": row["user_id"],
        "action": row["action"],
        "created_at": row["created_at"],
        "detail": row["detail"],
    }


def _read_meta(folder, project_id):
    empty = {"versions": {}, "latest": {}, "selected": None}
    connection = _read(folder)
    if connection is None:
        return empty
    try:
        if not _has_table(connection, "training_dataset_versions"):
            return empty
        rows = connection.execute(
            "SELECT * FROM training_dataset_versions WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        versions = {row["version_id"]: row for row in rows}
        latest = {}
        if _has_table(connection, "training_dataset_verifications"):
            events = connection.execute(
                """
                SELECT * FROM training_dataset_verifications
                WHERE project_id = ?
                ORDER BY rowid
                """,
                (project_id,),
            ).fetchall()
            for event in events:
                latest[event["version_id"]] = _verification_row(event)
        selected = None
        if _has_table(connection, "training_dataset_selections"):
            choice = connection.execute(
                "SELECT version_id FROM training_dataset_selections WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if choice:
                selected = choice["version_id"]
        return {"versions": versions, "latest": latest, "selected": selected}
    finally:
        connection.close()


def _db_path(folder):
    root = Path(folder).resolve()
    path = (root / "tools" / "tool_001" / "training_dataset_management.db").resolve()
    if root != path and root not in path.parents:
        raise AnnotationError("Annotation path is outside the project.", 400)
    return path


def _read(folder):
    path = _db_path(folder)
    if not path.is_file():
        return None
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _write(folder):
    path = _db_path(folder)
    if not path.parent.is_dir():
        raise AnnotationError("The project tool folder is not available.", 409)
    connection = sqlite3.connect(path, timeout=5, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("BEGIN IMMEDIATE")
    return connection


def _ensure_schema(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_dataset_versions (
            version_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            status TEXT NOT NULL,
            previous_status TEXT,
            archive_reason TEXT,
            archived_by TEXT,
            archived_at TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_dataset_verifications (
            verification_id TEXT PRIMARY KEY,
            version_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            result TEXT NOT NULL,
            manifest_ok INTEGER NOT NULL,
            image_ok INTEGER NOT NULL,
            label_ok INTEGER NOT NULL,
            yaml_ok INTEGER NOT NULL,
            failure_details TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_dataset_selections (
            project_id TEXT PRIMARY KEY,
            version_id TEXT NOT NULL,
            selected_by TEXT NOT NULL,
            selected_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS training_dataset_audit_events (
            event_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            version_id TEXT,
            user_id TEXT NOT NULL,
            action TEXT NOT NULL,
            created_at TEXT NOT NULL,
            detail TEXT NOT NULL
        )
        """
    )


def _has_table(connection, name):
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None
