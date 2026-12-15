"""Filesystem + JSON registry for DINO-registered parts. Does not touch YOLO weights."""

import json
import os
import shutil
from datetime import datetime

import cv2
import numpy as np

from new_part.similarity import pairwise_stats
from vector_store.faiss_manager import load_vectors, save_vectors

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS_ROOT = os.path.join(WORKSPACE, "parts")
INDEX_FILE = os.path.join(PARTS_ROOT, "index.json")


def _atomic_write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_index():
    if os.path.isfile(INDEX_FILE):
        try:
            with open(INDEX_FILE, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"parts": {}}


def save_index(index):
    bak = INDEX_FILE + ".bak"
    if os.path.isfile(INDEX_FILE):
        shutil.copy2(INDEX_FILE, bak)
    _atomic_write_json(INDEX_FILE, index)


def part_dir(part_id):
    path = os.path.join(PARTS_ROOT, part_id)
    for sub in ("reference_images", "crops", "embeddings"):
        os.makedirs(os.path.join(path, sub), exist_ok=True)
    return path


def metadata_path(part_id):
    return os.path.join(part_dir(part_id), "metadata.json")


def embeddings_path(part_id):
    return os.path.join(part_dir(part_id), "embeddings", "vectors.npy")


def load_metadata(part_id):
    path = metadata_path(part_id)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_metadata(part_id, meta):
    _atomic_write_json(metadata_path(part_id), meta)


def list_parts(active_only=False, model=None, checkpoint=None, camera_view=None):
    index = load_index()
    rows = []
    for part_id, stub in (index.get("parts") or {}).items():
        meta = load_metadata(part_id) or stub
        if active_only and str(meta.get("status", "")).lower() != "active":
            continue
        if model and meta.get("model_name") and meta.get("model_name") != model:
            continue
        if checkpoint is not None and int(meta.get("checkpoint", -1)) != int(checkpoint):
            continue
        if camera_view and meta.get("camera_view") and meta.get("camera_view") != camera_view:
            continue
        rows.append(meta)
    rows.sort(key=lambda m: int(m.get("checkpoint") or 0))
    return rows


def existing_ids():
    return set((load_index().get("parts") or {}).keys())


def next_checkpoint():
    used = [int(m.get("checkpoint") or 0) for m in list_parts()]
    used.extend(range(1, 30))
    n = 30
    while n in used:
        n += 1
    return n


def next_part_id():
    ids = existing_ids()
    n = 30
    while f"PART_{n:03d}" in ids:
        n += 1
    return f"PART_{n:03d}"


def load_embeddings(part_id):
    return load_vectors(embeddings_path(part_id))


def store_embeddings(part_id, vectors):
    save_vectors(embeddings_path(part_id), vectors)


def register_part(meta, refs, extractor):
    """Write images, crops, embeddings, metadata. Does not modify YOLO configs."""
    part_id = meta["part_id"]
    pdir = part_dir(part_id)
    vectors = []
    saved_refs = []
    for i, ref in enumerate(refs):
        img = cv2.imread(ref["image_path"]) if ref.get("image_path") else None
        if img is None:
            continue
        box = ref["bbox"]
        vec, crop = extractor.embed_image_box(img, box)
        stamp = f"{i:03d}"
        img_dest = os.path.join(pdir, "reference_images", f"{stamp}.jpg")
        crop_dest = os.path.join(pdir, "crops", f"{stamp}.jpg")
        cv2.imwrite(img_dest, img)
        cv2.imwrite(crop_dest, crop)
        vectors.append(vec)
        saved_refs.append(
            {
                "id": stamp,
                "image": f"reference_images/{stamp}.jpg",
                "crop": f"crops/{stamp}.jpg",
                "bbox": [float(v) for v in box[:4]],
                "label": (ref.get("label") or meta.get("part_label") or meta.get("part_name") or ""),
                "image_wh": [int(img.shape[1]), int(img.shape[0])],
            }
        )
    if not vectors:
        raise ValueError("Embeddings were not generated.")
    arr = np.stack(vectors)
    store_embeddings(part_id, arr)
    stats = pairwise_stats(arr)
    now = datetime.now().isoformat(timespec="seconds")
    record = {
        **meta,
        "part_id": part_id,
        "status": meta.get("status") or "active",
        "created": now,
        "updated": now,
        "images": len(saved_refs),
        "embeddings": len(vectors),
        "references": saved_refs,
        "similarity_stats": stats,
        "aggregation": meta.get("aggregation") or "max",
        "ready": True,
    }
    save_metadata(part_id, record)
    index = load_index()
    index.setdefault("parts", {})[part_id] = {
        "part_id": part_id,
        "part_name": record.get("part_name"),
        "checkpoint": record.get("checkpoint"),
        "status": record.get("status"),
        "camera_view": record.get("camera_view"),
    }
    save_index(index)
    return record


def append_references(part_id, refs, extractor):
    meta = load_metadata(part_id)
    if not meta:
        raise ValueError("Part not found.")
    existing = load_embeddings(part_id)
    vectors = list(existing) if existing.size else []
    saved = list(meta.get("references") or [])
    start = len(saved)
    pdir = part_dir(part_id)
    for j, ref in enumerate(refs):
        img = cv2.imread(ref["image_path"]) if ref.get("image_path") else None
        if img is None:
            continue
        vec, crop = extractor.embed_image_box(img, ref["bbox"])
        stamp = f"{start + j:03d}"
        cv2.imwrite(os.path.join(pdir, "reference_images", f"{stamp}.jpg"), img)
        cv2.imwrite(os.path.join(pdir, "crops", f"{stamp}.jpg"), crop)
        vectors.append(vec)
        saved.append(
            {
                "id": stamp,
                "image": f"reference_images/{stamp}.jpg",
                "crop": f"crops/{stamp}.jpg",
                "bbox": [float(v) for v in ref["bbox"][:4]],
                "label": (ref.get("label") or meta.get("part_label") or meta.get("part_name") or ""),
                "image_wh": [int(img.shape[1]), int(img.shape[0])],
            }
        )
    arr = np.stack(vectors)
    store_embeddings(part_id, arr)
    meta["references"] = saved
    meta["images"] = len(saved)
    meta["embeddings"] = len(vectors)
    meta["similarity_stats"] = pairwise_stats(arr)
    meta["updated"] = datetime.now().isoformat(timespec="seconds")
    save_metadata(part_id, meta)
    return meta


def recalculate_embeddings(part_id, extractor):
    meta = load_metadata(part_id)
    if not meta:
        raise ValueError("Part not found.")
    pdir = part_dir(part_id)
    vectors = []
    for ref in meta.get("references") or []:
        img = cv2.imread(os.path.join(pdir, ref["image"]))
        if img is None:
            continue
        vec, crop = extractor.embed_image_box(img, ref["bbox"])
        cv2.imwrite(os.path.join(pdir, ref["crop"]), crop)
        vectors.append(vec)
    if not vectors:
        raise ValueError("No embeddings could be rebuilt.")
    arr = np.stack(vectors)
    store_embeddings(part_id, arr)
    meta["embeddings"] = len(vectors)
    meta["similarity_stats"] = pairwise_stats(arr)
    meta["updated"] = datetime.now().isoformat(timespec="seconds")
    save_metadata(part_id, meta)
    return meta


def set_status(part_id, status):
    meta = load_metadata(part_id)
    if not meta:
        raise ValueError("Part not found.")
    meta["status"] = status
    meta["updated"] = datetime.now().isoformat(timespec="seconds")
    save_metadata(part_id, meta)
    index = load_index()
    if part_id in index.get("parts", {}):
        index["parts"][part_id]["status"] = status
        save_index(index)
    return meta


def update_fields(part_id, fields):
    meta = load_metadata(part_id)
    if not meta:
        raise ValueError("Part not found.")
    for key in (
        "part_name",
        "model_name",
        "description",
        "orientation",
        "threshold",
        "aggregation",
        "status",
        "checkpoint",
        "camera_view",
    ):
        if key in fields and fields[key] is not None:
            meta[key] = fields[key]
    if "threshold" in fields:
        meta["threshold"] = float(fields["threshold"])
    meta["updated"] = datetime.now().isoformat(timespec="seconds")
    save_metadata(part_id, meta)
    index = load_index()
    if part_id in index.get("parts", {}):
        index["parts"][part_id]["part_name"] = meta.get("part_name")
        index["parts"][part_id]["checkpoint"] = meta.get("checkpoint")
        index["parts"][part_id]["status"] = meta.get("status")
        index["parts"][part_id]["camera_view"] = meta.get("camera_view")
        save_index(index)
    return meta


def delete_part(part_id):
    index = load_index()
    index.get("parts", {}).pop(part_id, None)
    save_index(index)
    path = os.path.join(PARTS_ROOT, part_id)
    if os.path.isdir(path):
        archive = os.path.join(WORKSPACE, "models", "archive", "parts")
        os.makedirs(archive, exist_ok=True)
        dest = os.path.join(archive, f"{part_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        shutil.move(path, dest)
        return dest
    return None
