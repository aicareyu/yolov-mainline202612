"""New-part addition: staging, YOLO labels, verify, export, versioned production weights."""

import glob
import json
import os
import shutil
from datetime import datetime

try:
    import yaml
except Exception:
    yaml = None

from new_part.validation import MIN_LABELED_IMAGES

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
NEW_PART_ROOT = os.path.join(WORKSPACE, "incoming_annotations", "new_parts")
WS_DIR = os.path.join(WORKSPACE, "ws")
ARCHIVE_DIR = os.path.join(WORKSPACE, "models", "archive")
REGISTRY_FILE = os.path.join(WORKSPACE, "config", "model_registry.json")
STATE_FILE = os.path.join(WORKSPACE, "config", "new_part_train_state.json")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def torch_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


def gpu_status():
    info = {"cuda": False, "device": "cpu", "name": "CPU"}
    try:
        import torch
        if torch.cuda.is_available():
            info["cuda"] = True
            info["device"] = "cuda"
            info["name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def _view(view):
    """Camera view as used in paths. Anything else could lead to another folder."""
    name = str(view or "").lower()
    if name not in ("lhs", "top", "rhs"):
        raise ValueError("camera_view must be LHS, TOP, or RHS")
    return name


def _plain_name(name, label):
    """One folder or file name, never a path."""
    text = str(name)
    if text.startswith(".") or any(mark in text for mark in "/\\\0"):
        raise ValueError(f"{label} is not valid.")
    return text


def _run_dir(view):
    return os.path.join(WORKSPACE, "runs", "detect", f"newpart_{_view(view)}")


def _weights_path(view):
    return os.path.join(_run_dir(view), "weights", "best.pt")


def production_weights_path(view):
    return os.path.join(WS_DIR, f"{_view(view)}_best.pt")


def sanitize_class_name(name):
    raw = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in (name or "").strip())
    raw = raw.strip("_-") or "part"
    return raw[:64]


def add_class_name(view, part_id, name):
    """Add a customer label for the new part. Does not rewrite existing class IDs."""
    man = _sync_manifest_images(view, part_id)
    names = list(man.get("classes") or view_class_names(view))
    label = sanitize_class_name(name)
    if label not in names:
        names.append(label)
    man["classes"] = names
    save_manifest(view, part_id, man)
    return names


def merge_names_into_data_yaml(view, extra_names):
    """Append new class names to datasets/{view}/data.yaml. Keep existing IDs."""
    yaml_path = os.path.join(WORKSPACE, "datasets", view.lower(), "data.yaml")
    names = list(view_class_names(view))
    for n in extra_names or []:
        label = sanitize_class_name(n)
        if label not in names:
            names.append(label)
    if yaml and os.path.isfile(yaml_path):
        with open(yaml_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        cfg["names"] = names
        cfg["nc"] = len(names)
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    return names


def approve_all_annotated(view, part_id):
    man = _sync_manifest_images(view, part_id)
    images = man.get("images") or []
    if not images:
        return {"success": False, "error": "No image detected.", **verification_summary(man)}
    missing = [i["file"] for i in images if not i.get("annotated")]
    if missing:
        return {
            "success": False,
            "error": f"Draw a box and set a label on every image first ({len(missing)} still unlabeled).",
            **verification_summary(man),
        }
    if len(images) < MIN_LABELED_IMAGES:
        return {
            "success": False,
            "error": (
                f"Minimum {MIN_LABELED_IMAGES} images of the same part must be annotated and labeled "
                f"(currently {len(images)})."
            ),
            **verification_summary(man),
        }
    for item in images:
        item["verified"] = "approved"
    save_manifest(view, part_id, man)
    out = verification_summary(man)
    out["success"] = True
    return out


def view_class_names(view):
    yaml_path = os.path.join(WORKSPACE, "datasets", _view(view), "data.yaml")
    names = ["present"]
    if yaml and os.path.isfile(yaml_path):
        try:
            with open(yaml_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            raw = cfg.get("names")
            if isinstance(raw, dict):
                names = [raw[k] for k in sorted(raw.keys(), key=lambda x: int(x))]
            elif isinstance(raw, list) and raw:
                names = list(raw)
        except Exception:
            pass
    return names


def staging_dir(view, part_id):
    part_id = _plain_name((part_id or "new_part_001").strip() or "new_part_001", "The part name")
    path = os.path.join(NEW_PART_ROOT, _view(view), part_id)
    os.makedirs(os.path.join(path, "images"), exist_ok=True)
    os.makedirs(os.path.join(path, "labels"), exist_ok=True)
    return path


def manifest_path(view, part_id):
    return os.path.join(staging_dir(view, part_id), "manifest.json")


def load_manifest(view, part_id):
    path = manifest_path(view, part_id)
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "part_id": part_id,
        "view": view.upper(),
        "classes": view_class_names(view),
        "images": [],
    }


def save_manifest(view, part_id, data):
    path = manifest_path(view, part_id)
    data["part_id"] = part_id
    data["view"] = view.upper()
    data["classes"] = data.get("classes") or view_class_names(view)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data


def _sync_manifest_images(view, part_id):
    man = load_manifest(view, part_id)
    img_dir = os.path.join(staging_dir(view, part_id), "images")
    lbl_dir = os.path.join(staging_dir(view, part_id), "labels")
    known = {item.get("file"): item for item in man.get("images") or [] if item.get("file")}
    files = sorted(
        n for n in os.listdir(img_dir)
        if os.path.splitext(n)[1].lower() in IMAGE_EXTS
    )
    images = []
    for name in files:
        item = known.get(name) or {"file": name, "annotated": False, "verified": None}
        lbl = os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt")
        item["annotated"] = os.path.isfile(lbl) and os.path.getsize(lbl) > 0
        item["file"] = name
        images.append(item)
    man["images"] = images
    man["classes"] = man.get("classes") or view_class_names(view)
    save_manifest(view, part_id, man)
    return man


def save_staged_image(src_path, view, part_id, original_name):
    dest_dir = os.path.join(staging_dir(view, part_id), "images")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ext = os.path.splitext(original_name)[1].lower() or ".jpg"
    dest = os.path.join(dest_dir, f"{stamp}{ext}")
    shutil.copy2(src_path, dest)
    _sync_manifest_images(view, part_id)
    return dest


def count_staged(view, part_id):
    return len(_sync_manifest_images(view, part_id).get("images") or [])


def list_part_images(view, part_id):
    man = _sync_manifest_images(view, part_id)
    return man


def read_label_file(view, part_id, image_name):
    lbl = os.path.join(
        staging_dir(view, part_id), "labels", os.path.splitext(_plain_name(image_name, "The image name"))[0] + ".txt")
    boxes = []
    if os.path.isfile(lbl):
        with open(lbl, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append({
                        "class_id": int(float(parts[0])),
                        "cx": float(parts[1]),
                        "cy": float(parts[2]),
                        "w": float(parts[3]),
                        "h": float(parts[4]),
                    })
    return boxes


def save_label_file(view, part_id, image_name, boxes):
    lbl_dir = os.path.join(staging_dir(view, part_id), "labels")
    os.makedirs(lbl_dir, exist_ok=True)
    lbl = os.path.join(lbl_dir, os.path.splitext(_plain_name(image_name, "The image name"))[0] + ".txt")
    lines = []
    for box in boxes or []:
        cid = int(box.get("class_id", 0))
        cx = max(0.0, min(1.0, float(box["cx"])))
        cy = max(0.0, min(1.0, float(box["cy"])))
        w = max(0.001, min(1.0, float(box["w"])))
        h = max(0.001, min(1.0, float(box["h"])))
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    with open(lbl, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    man = _sync_manifest_images(view, part_id)
    for item in man["images"]:
        if item["file"] == image_name:
            item["annotated"] = bool(lines)
            item["verified"] = None
    save_manifest(view, part_id, man)
    return man


def set_verify(view, part_id, image_name, status):
    if status not in ("approved", "rejected"):
        raise ValueError("status must be approved or rejected")
    man = _sync_manifest_images(view, part_id)
    found = False
    for item in man["images"]:
        if item["file"] == image_name:
            if status == "approved" and not item.get("annotated"):
                raise ValueError("Cannot approve an image with no boxes")
            item["verified"] = status
            found = True
    if not found:
        raise ValueError("Image not found")
    save_manifest(view, part_id, man)
    return verification_summary(man)


def verification_summary(man):
    images = man.get("images") or []
    annotated = sum(1 for i in images if i.get("annotated"))
    approved = sum(1 for i in images if i.get("verified") == "approved")
    rejected = sum(1 for i in images if i.get("verified") == "rejected")
    pending = len(images) - approved - rejected
    all_verified = len(images) > 0 and pending == 0 and rejected == 0 and approved == len(images)
    return {
        "total": len(images),
        "annotated": annotated,
        "approved": approved,
        "rejected": rejected,
        "pending": pending,
        "all_verified": all_verified,
        "classes": man.get("classes") or ["present"],
        "part_id": man.get("part_id"),
        "view": man.get("view"),
        "images": images,
    }


def export_verified_to_dataset(view, part_id):
    """Copy approved labeled images into datasets/{view} train (and some to valid).

    Existing dataset_importer still merges Roboflow zips into train/ only.
    This path keeps train/valid split for new-part verified images.
    """
    man = _sync_manifest_images(view, part_id)
    summary = verification_summary(man)
    if not summary["all_verified"]:
        return {"success": False, "error": "Annotation verification is incomplete."}
    view_l = view.lower()
    train_img = os.path.join(WORKSPACE, "datasets", view_l, "train", "images")
    train_lbl = os.path.join(WORKSPACE, "datasets", view_l, "train", "labels")
    valid_img = os.path.join(WORKSPACE, "datasets", view_l, "valid", "images")
    valid_lbl = os.path.join(WORKSPACE, "datasets", view_l, "valid", "labels")
    merge_names_into_data_yaml(view, summary.get("classes"))
    for d in (train_img, train_lbl, valid_img, valid_lbl):
        os.makedirs(d, exist_ok=True)
    src_img = os.path.join(staging_dir(view, part_id), "images")
    src_lbl = os.path.join(staging_dir(view, part_id), "labels")
    approved = [i["file"] for i in man["images"] if i.get("verified") == "approved"]
    copied_train = 0
    copied_valid = 0
    prefix = f"np_{part_id}_"
    n = len(approved)
    valid_cut = max(1, n // 5) if n >= 5 else 0
    for idx, name in enumerate(approved):
        base = os.path.splitext(name)[0]
        lbl_name = base + ".txt"
        dest_name = prefix + name
        dest_lbl = prefix + lbl_name
        use_valid = valid_cut and idx >= (n - valid_cut)
        img_dest_dir = valid_img if use_valid else train_img
        lbl_dest_dir = valid_lbl if use_valid else train_lbl
        shutil.copy2(os.path.join(src_img, name), os.path.join(img_dest_dir, dest_name))
        src_l = os.path.join(src_lbl, lbl_name)
        if os.path.isfile(src_l):
            shutil.copy2(src_l, os.path.join(lbl_dest_dir, dest_lbl))
        if use_valid:
            copied_valid += 1
        else:
            copied_train += 1
    return {
        "success": True,
        "copied_train": copied_train,
        "copied_valid": copied_valid,
        "total": n,
        "classes": summary["classes"],
    }


def load_state():
    if not os.path.isfile(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(update):
    state = load_state()
    state.update(update)
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def trained_weights_ready(view):
    path = _weights_path(view)
    return os.path.isfile(path), path


def parse_train_log(log_path):
    progress = {
        "epoch": None,
        "epochs": None,
        "box_loss": None,
        "val_loss": None,
        "precision": None,
        "recall": None,
        "map50": None,
        "status": "idle",
        "done": False,
        "log_tail": "",
    }
    if not log_path or not os.path.isfile(log_path):
        return progress
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception:
        return progress
    progress["log_tail"] = "".join(lines[-12:])
    text = "".join(lines)
    if "NEW_PART_TRAIN_DONE" in text:
        progress["status"] = "complete"
        progress["done"] = True
    elif lines:
        progress["status"] = "running"
    import re
    for line in reversed(lines):
        m = re.search(r"(\d+)/(\d+).*(?:box_loss|box)[^\d]*([\d.]+)", line)
        if m:
            progress["epoch"] = int(m.group(1))
            progress["epochs"] = int(m.group(2))
            progress["box_loss"] = float(m.group(3))
            break
        m = re.search(r"Epoch\s+(\d+)/(\d+)", line)
        if m:
            progress["epoch"] = int(m.group(1))
            progress["epochs"] = int(m.group(2))
            break
    for line in reversed(lines):
        m = re.search(r"\b(P|precision)[^\d]*([\d.]+)", line, re.I)
        if m and progress["precision"] is None:
            try:
                progress["precision"] = float(m.group(2))
            except Exception:
                pass
        m = re.search(r"\b(R|recall)[^\d]*([\d.]+)", line, re.I)
        if m and progress["recall"] is None:
            try:
                progress["recall"] = float(m.group(2))
            except Exception:
                pass
        m = re.search(r"mAP50(?:-95)?[^\d]*([\d.]+)", line)
        if m and progress["map50"] is None:
            try:
                progress["map50"] = float(m.group(1))
            except Exception:
                pass
    return progress


def status(view, part_id):
    ready, path = trained_weights_ready(view)
    prod = production_weights_path(view)
    state = load_state()
    man = _sync_manifest_images(view, part_id)
    summary = verification_summary(man)
    progress = parse_train_log(state.get("log_file"))
    return {
        "view": view.upper(),
        "part_id": part_id,
        "staged_images": summary["total"],
        "verification": summary,
        "training_pid": state.get("pid"),
        "training_log": state.get("log_file"),
        "last_train_message": state.get("message"),
        "training_progress": progress,
        "trained_weights_ready": ready,
        "trained_weights_path": path if ready else None,
        "production_model": prod if os.path.isfile(prod) else None,
        "classes": summary["classes"],
        "gpu": gpu_status(),
    }


def load_registry():
    if os.path.isfile(REGISTRY_FILE):
        try:
            with open(REGISTRY_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    reg = {}
    for view in ("LHS", "TOP", "RHS"):
        prod = production_weights_path(view)
        reg[view] = {
            "active": prod if os.path.isfile(prod) else None,
            "version": "v1",
            "updated": None,
            "status": "ACTIVE" if os.path.isfile(prod) else "MISSING",
            "history": [],
        }
    return reg


def save_registry(reg):
    os.makedirs(os.path.dirname(REGISTRY_FILE), exist_ok=True)
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)


def validate_weights(path):
    if not path or not os.path.isfile(path):
        return False, "best.pt does not exist"
    try:
        from ultralytics import YOLO
        model = YOLO(path)
        import numpy as np
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        model.predict(dummy, imgsz=64, verbose=False, device=torch_device())
        return True, "ok"
    except Exception as e:
        return False, str(e)


def update_production_model(view):
    ready, src = trained_weights_ready(view)
    if not ready:
        last = os.path.join(_run_dir(view), "weights", "last.pt")
        if os.path.isfile(last):
            src = last
            ready = True
    if not ready:
        return {"success": False, "error": "Training failed or best.pt does not exist."}
    ok, msg = validate_weights(src)
    if not ok:
        return {"success": False, "error": f"Unable to load model. Please contact administrator. ({msg})"}
    dest = production_weights_path(view)
    os.makedirs(WS_DIR, exist_ok=True)
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    backup = None
    reg = load_registry()
    view_u = view.upper()
    entry = reg.setdefault(view_u, {"version": "v1", "history": []})
    if os.path.isfile(dest):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = os.path.join(ARCHIVE_DIR, f"{view.lower()}_{entry.get('version', 'v1')}_{stamp}.pt")
        shutil.copy2(dest, backup)
        shutil.copy2(dest, dest + ".bak")
        entry.setdefault("history", []).append({
            "path": backup,
            "version": entry.get("version", "v1"),
            "archived": stamp,
        })
    shutil.copy2(src, dest)
    ver_num = 1
    try:
        ver_num = int(str(entry.get("version", "v1")).lstrip("v")) + 1
    except Exception:
        ver_num = 2
    entry["active"] = dest
    entry["version"] = f"v{ver_num}"
    entry["updated"] = datetime.now().isoformat(timespec="seconds")
    entry["status"] = "ACTIVE"
    entry["source"] = src
    save_registry(reg)
    save_state({
        "last_update": entry["updated"],
        "production_model": dest,
        "message": f"Production model updated: {dest}",
    })
    return {
        "success": True,
        "message": f"{view_u} model is now {entry['version']} and ACTIVE.",
        "source": src,
        "destination": dest,
        "backup": backup,
        "version": entry["version"],
        "previous": backup,
    }


def rollback_model(view):
    dest = production_weights_path(view)
    bak = dest + ".bak"
    reg = load_registry()
    view_u = view.upper()
    entry = reg.get(view_u) or {}
    src = bak
    hist = entry.get("history") or []
    if hist:
        src = hist[-1].get("path") or bak
    if not src or not os.path.isfile(src):
        return {"success": False, "error": "No backup model is available to rollback."}
    shutil.copy2(src, dest)
    entry["status"] = "ACTIVE"
    entry["active"] = dest
    entry["updated"] = datetime.now().isoformat(timespec="seconds")
    entry["version"] = str(entry.get("version", "v1")) + "-rollback"
    reg[view_u] = entry
    save_registry(reg)
    return {"success": True, "message": f"Rolled back {view_u} to previous weights.", "active": dest}
