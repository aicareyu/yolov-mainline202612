"""Import user-uploaded annotated datasets (Roboflow YOLOv8 zip) into train folders."""
import glob
import os
import shutil
import zipfile

import yaml

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(WORKSPACE, "datasets")
INCOMING_DIR = os.path.join(WORKSPACE, "incoming_annotations")


def ensure_incoming_dirs():
    for view in ("lhs", "top", "rhs"):
        os.makedirs(os.path.join(INCOMING_DIR, view), exist_ok=True)


def count_dataset(view):
    """Return image/label counts for a camera view dataset."""
    view = view.lower()
    stats = {"train": 0, "valid": 0, "test": 0, "total_labels": 0}
    base = os.path.join(DATASETS_DIR, view)
    if not os.path.isdir(base):
        return stats
    for split in ("train", "valid", "test"):
        img_dir = os.path.join(base, split, "images")
        lbl_dir = os.path.join(base, split, "labels")
        if os.path.isdir(img_dir):
            stats[split] = len([
                f for f in os.listdir(img_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
        if os.path.isdir(lbl_dir):
            for lf in glob.glob(os.path.join(lbl_dir, "*.txt")):
                with open(lf) as f:
                    stats["total_labels"] += sum(1 for line in f if line.strip())
    return stats


def _parse_roboflow_names(yaml_path):
    """Read class names from Roboflow data.yaml (list or dict form)."""
    if not yaml_path or not os.path.exists(yaml_path):
        return None
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f) or {}
    raw = cfg.get("names")
    if isinstance(raw, dict):
        return [raw[k] for k in sorted(raw.keys(), key=lambda x: int(x))]
    if isinstance(raw, list):
        return list(raw)
    return None


def _infer_class_names(label_dirs):
    """Guess class list from label files when data.yaml is missing."""
    max_id = -1
    for lbl_dir in label_dirs:
        if not os.path.isdir(lbl_dir):
            continue
        for lf in glob.glob(os.path.join(lbl_dir, "*.txt")):
            with open(lf) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        max_id = max(max_id, int(parts[0]))
    if max_id < 0:
        return ["present"]
    if max_id == 0:
        return ["present"]
    # Roboflow alphabetical default: absent=0, present=1
    return ["absent", "present"]


def write_view_data_yaml(dest_base, roboflow_yaml_path=None, extra_label_dirs=None):
    """Write datasets/{view}/data.yaml with correct nc + class names."""
    label_dirs = [
        os.path.join(dest_base, "train", "labels"),
        os.path.join(dest_base, "valid", "labels"),
        os.path.join(dest_base, "test", "labels"),
    ]
    if extra_label_dirs:
        label_dirs.extend(extra_label_dirs)

    names = _parse_roboflow_names(roboflow_yaml_path)
    if not names:
        names = _infer_class_names(label_dirs)

    data_config = {
        "path": dest_base,
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    yaml_dest = os.path.join(dest_base, "data.yaml")
    with open(yaml_dest, "w") as f:
        yaml.safe_dump(data_config, f, default_flow_style=False, sort_keys=False)
    return data_config


def import_roboflow_zip(zip_path, view):
    """
    Extract Roboflow YOLOv8 zip and merge images+labels into datasets/{view}/train/.

    Historical production path: all imported splits are merged into train/ so the
    existing booth dataset stays one training pool. The new-part operator workflow
    writes approved images into train/ and a subset into valid/ instead.
    Returns summary dict.
    """
    view = view.lower()
    if view not in ("lhs", "top", "rhs"):
        return {"success": False, "error": f"Invalid view: {view}"}

    dest_base = os.path.join(DATASETS_DIR, view)
    train_img = os.path.join(dest_base, "train", "images")
    train_lbl = os.path.join(dest_base, "train", "labels")
    os.makedirs(train_img, exist_ok=True)
    os.makedirs(train_lbl, exist_ok=True)

    extract_dir = os.path.join(INCOMING_DIR, view, "extracted")
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)
    os.makedirs(extract_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    # Find data.yaml root (zip may have nested folder)
    yaml_path = None
    for root, _, files in os.walk(extract_dir):
        if "data.yaml" in files:
            yaml_path = os.path.join(root, "data.yaml")
            break
    dataset_root = os.path.dirname(yaml_path) if yaml_path else extract_dir

    imported_images = 0
    imported_labels = 0

    for split in ("train", "valid", "test"):
        img_dir = os.path.join(dataset_root, split, "images")
        lbl_dir = os.path.join(dataset_root, split, "labels")
        if not os.path.isdir(img_dir):
            continue
        for img_name in os.listdir(img_dir):
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            src_img = os.path.join(img_dir, img_name)
            base = os.path.splitext(img_name)[0]
            lbl_name = base + ".txt"
            src_lbl = os.path.join(lbl_dir, lbl_name) if os.path.isdir(lbl_dir) else None

            # Prefix to avoid overwriting existing files
            prefix = f"user_{view}_"
            dest_img_name = prefix + img_name
            shutil.copy2(src_img, os.path.join(train_img, dest_img_name))
            imported_images += 1

            if src_lbl and os.path.exists(src_lbl):
                dest_lbl = prefix + lbl_name
                shutil.copy2(src_lbl, os.path.join(train_lbl, dest_lbl))
                imported_labels += 1

    # Sync data.yaml (present / absent two-class or single present)
    write_view_data_yaml(dest_base, yaml_path, extra_label_dirs=[train_lbl])
    class_names = _parse_roboflow_names(yaml_path) or _infer_class_names([train_lbl])

    shutil.rmtree(extract_dir, ignore_errors=True)

    return {
        "success": True,
        "view": view.upper(),
        "imported_images": imported_images,
        "imported_labels": imported_labels,
        "class_names": class_names,
        "dataset_stats": count_dataset(view),
    }


def import_image_label_pair(image_path, label_path, view):
    """Import a single annotated image + YOLO label file."""
    view = view.lower()
    train_img = os.path.join(DATASETS_DIR, view, "train", "images")
    train_lbl = os.path.join(DATASETS_DIR, view, "train", "labels")
    os.makedirs(train_img, exist_ok=True)
    os.makedirs(train_lbl, exist_ok=True)

    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = os.path.splitext(image_path)[1]
    base = f"user_{view}_{ts}"
    dest_img = os.path.join(train_img, base + ext)
    dest_lbl = os.path.join(train_lbl, base + ".txt")
    shutil.copy2(image_path, dest_img)
    if label_path and os.path.exists(label_path):
        shutil.copy2(label_path, dest_lbl)
    return {"success": True, "image": dest_img, "label": dest_lbl}
