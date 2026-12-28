"""Counts for the dataset list and the statistics view. Computed in SQL; image files are not opened."""

import json

from annotation.coco_master import list_masters
from annotation.datasets.copying import copy_state
from annotation.datasets.manage import IMAGE_STATE, IMAGE_STATES, IMAGE_TOTALS, REVIEW_FILTERS, public, reading
from annotation.store import _classes, _dataset_row, _require_dataset

# COCO's own limits for small and medium objects, in pixels at full image size.
SMALL, MEDIUM = 32 * 32, 96 * 96


COVERS = 6  # Photos from all parts of a dataset, to recognise it by.


def list_summaries(folder, project_id):
    """Every dataset in the project, archived ones included, with its counts."""
    versions = {}
    for item in list_masters(folder, project_id)["versions"]:
        entry = versions.setdefault(item["dataset_id"], {"count": 0})
        entry.update(count=entry["count"] + 1, latest=item["version_name"])
    with reading(folder) as connection:
        counts = {row["dataset_id"]: dict(row) for row in connection.execute(
            f"""
            SELECT dataset_id, COUNT(*) AS images, SUM(state != 'unannotated' AND state != 'rejected') AS annotated,
                SUM(state = 'pending') AS pending, SUM(annotations) AS annotations, SUM(drafts) AS drafts,
                SUM(split = 'train') AS train, SUM(split = 'valid') AS valid, SUM(split = 'test') AS test,
                SUM(split = 'capture') AS capture
            FROM (
                SELECT images.dataset_id, images.split, {IMAGE_STATE} AS state, COALESCE(a.drafts, 0) AS drafts,
                    COALESCE(a.drafts + a.accepted + a.rejected, 0) AS annotations
                FROM images LEFT JOIN ({IMAGE_TOTALS.format(where='')}) a ON a.image_id = images.image_id
            ) GROUP BY dataset_id
            """)}
        returned = {row["dataset_id"]: dict(row) for row in connection.execute(
            f"""
            SELECT images.dataset_id, SUM({REVIEW_FILTERS["correction"]}) AS images,
                SUM((SELECT COUNT(*) FROM annotations b WHERE b.image_id = images.image_id AND b.status = 'draft' AND b.needs_correction)) AS annotations
            FROM images GROUP BY images.dataset_id
            """)}
        covers = {}
        for row in connection.execute(
            """
            SELECT dataset_id, image_id FROM (
                SELECT dataset_id, image_id, ROW_NUMBER() OVER (PARTITION BY dataset_id ORDER BY filename, image_id) - 1 AS place,
                    COUNT(*) OVER (PARTITION BY dataset_id) AS total FROM images
            ) WHERE place = 0 OR place * :most / total != (place - 1) * :most / total ORDER BY place
            """, {"most": COVERS}):
            covers.setdefault(row["dataset_id"], []).append(row["image_id"])
        items = []
        for row in connection.execute("SELECT * FROM datasets WHERE project_id = ? ORDER BY created_at", (project_id,)).fetchall():
            dataset_id = row["dataset_id"]
            found = counts.get(dataset_id, {})
            images = found.get("images") or 0
            annotated = found.get("annotated") or 0
            items.append({
                **_dataset_row(row, _classes(connection, dataset_id)),
                "format": row["format"],
                "created_by": row["created_by"],
                "archived_at": row["archived_at"],
                "images": images,
                "covers": covers.get(dataset_id, []),
                "annotated": annotated,
                "unannotated": images - annotated,
                "pending_images": found.get("pending") or 0,
                "annotations": found.get("annotations") or 0,
                "pending_annotations": (found.get("drafts") or 0) - returned.get(dataset_id, {}).get("annotations", 0),
                "correction_images": returned.get(dataset_id, {}).get("images", 0),
                "splits": {name: found.get(name) or 0 for name in ("train", "valid", "test", "capture")},
                "versions": versions.get(dataset_id, {}).get("count", 0),
                "latest_version": versions.get(dataset_id, {}).get("latest"),
                "copy": copy_state(connection, row, images),
            })
        return items


def statistics(folder, project_id, dataset_id):
    totals = IMAGE_TOTALS.format(where="WHERE images.dataset_id = ?")
    with reading(folder) as connection:
        _require_dataset(connection, project_id, dataset_id)
        one = (dataset_id,)
        states = dict.fromkeys(IMAGE_STATES, 0)
        states.update({row[0]: row[1] for row in connection.execute(
            f"""
            SELECT {IMAGE_STATE}, COUNT(*) FROM images LEFT JOIN ({totals}) a ON a.image_id = images.image_id
            WHERE images.dataset_id = ? GROUP BY 1
            """, one * 2)})
        splits = {name: {"images": 0, "annotations": 0} for name in ("train", "valid", "test", "capture")}
        for row in connection.execute("SELECT split, COUNT(*) FROM images WHERE dataset_id = ? GROUP BY split", one):
            splits[row[0]]["images"] = row[1]
        statuses = {"draft": 0, "accepted": 0, "rejected": 0}
        sources = {}
        categories = {row["class_id"]: {**row, "total": 0, "draft": 0, "accepted": 0, "rejected": 0,
                                        "splits": dict.fromkeys(splits, 0)} for row in _classes(connection, dataset_id)}
        for row in connection.execute(
            """
            SELECT annotations.class_id, annotations.status, annotations.source, images.split, COUNT(*) AS total
            FROM annotations JOIN images USING (image_id) WHERE images.dataset_id = ? GROUP BY 1, 2, 3, 4
            """, one):
            total = row["total"]
            statuses[row["status"]] = statuses.get(row["status"], 0) + total
            sources[row["source"]] = sources.get(row["source"], 0) + total
            splits[row["split"]]["annotations"] += total
            entry = categories.get(row["class_id"])
            if entry:
                entry["total"] += total
                entry[row["status"]] = entry.get(row["status"], 0) + total
                entry["splits"][row["split"]] += total
        sizes = connection.execute(
            f"""
            SELECT COALESCE(SUM(area < {SMALL}), 0), COALESCE(SUM(area >= {SMALL} AND area < {MEDIUM}), 0),
                COALESCE(SUM(area >= {MEDIUM}), 0)
            FROM (SELECT bbox_width * images.width * bbox_height * images.height AS area
                  FROM annotations JOIN images USING (image_id) WHERE images.dataset_id = ? AND annotations.status != 'rejected')
            """, one).fetchone()
        dimensions = [dict(row) for row in connection.execute(
            "SELECT width, height, COUNT(*) AS images FROM images WHERE dataset_id = ? GROUP BY 1, 2 ORDER BY 3 DESC, 1 LIMIT 10", one)]
        corrections = connection.execute(
            f"""
            SELECT COALESCE(SUM({REVIEW_FILTERS["correction"]}), 0) AS images,
                (SELECT COUNT(*) FROM annotations JOIN images i USING (image_id)
                 WHERE i.dataset_id = ? AND status = 'draft' AND annotations.needs_correction) AS annotations
            FROM images WHERE images.dataset_id = ?
            """, one * 2).fetchone()
        removed = connection.execute("SELECT COUNT(*) FROM removed_images WHERE dataset_id = ?", one).fetchone()[0]
        history = [dict(row) for row in connection.execute(
            "SELECT actor, action, detail, created_at FROM dataset_events WHERE dataset_id = ? ORDER BY event_id DESC LIMIT 50", one)]
        last = connection.execute("SELECT * FROM dataset_splits WHERE dataset_id = ? ORDER BY rowid DESC LIMIT 1", one).fetchone()
        return {
            "dataset": public(connection, project_id, dataset_id),
            "images": {"total": sum(states.values()), "states": states, "removed": removed, "dimensions": dimensions,
                       "corrections": corrections["images"]},
            "annotations": {"total": sum(statuses.values()), "statuses": statuses, "sources": sources, "corrections": corrections["annotations"],
                            "sizes": dict(zip(("small", "medium", "large"), sizes))},
            "splits": splits,
            "categories": list(categories.values()),
            "last_split": last and {"scope": last["scope"], "seed": last["seed"], "ratios": json.loads(last["ratios_json"]),
                                    "created_by": last["created_by"], "created_at": last["created_at"]},
            "history": history,
        }
