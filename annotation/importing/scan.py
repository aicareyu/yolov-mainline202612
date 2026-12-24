"""Read a staged dataset and record what would be imported.

Results go to a small SQLite file in the staging folder, so images and boxes
are not kept in memory. Files are only looked up in the staged file list. A
path written inside an annotation file is never opened directly.
"""

import hashlib
import json
import re
import sqlite3
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image

from annotation.importing import geometry
from annotation.importing.archive import UnsafePath, safe_relative
from annotation.importing.geometry import GeometryError
from annotation.store import IMAGE_SUFFIXES, AnnotationError

# Reported as images we cannot use, not as unrelated files.
OTHER_IMAGE_SUFFIXES = {".tif", ".tiff", ".gif", ".heic", ".heif", ".avif", ".jp2", ".raw", ".dng"}
_PIL_FORMATS = ("JPEG", "PNG", "BMP", "WEBP")
_SPLIT_NAMES = {"train": "train", "training": "train", "val": "valid", "valid": "valid", "validation": "valid", "test": "test"}
_SPLIT_WORD = re.compile(r"(?<![a-z])(training|train|validation|valid|val|test)(?![a-z])")
_YAML_LIMIT = 1024 * 1024
_LABEL_LIMIT = 16 * 1024 * 1024
UNASSIGNED = "capture"  # The store's existing name for an image without a split.


class Scan:
    """One validation pass. `issue(severity, code, file, detail, affected)` records a problem."""

    def __init__(self, files_root, database, limits, issue, progress):
        self.root = Path(files_root)
        self.limits = limits
        self.issue = issue
        self.progress = progress
        self.found = 0
        self.skipped = 0
        self.connection = sqlite3.connect(database)
        self.connection.executescript(
            """
            CREATE TABLE images (
                seq INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, width INTEGER, height INTEGER,
                checksum TEXT, split TEXT NOT NULL, source_image_id TEXT,
                listed INTEGER NOT NULL DEFAULT 0, usable INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX idx_images_checksum ON images(checksum);
            CREATE TABLE categories (
                category INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
                source_id TEXT, supercategory TEXT
            );
            CREATE TABLE annotations (
                seq INTEGER PRIMARY KEY, image_seq INTEGER NOT NULL, category INTEGER NOT NULL,
                cx REAL NOT NULL, cy REAL NOT NULL, width REAL NOT NULL, height REAL NOT NULL,
                geometry TEXT NOT NULL, shape TEXT, shape_hash TEXT NOT NULL, source_id TEXT,
                UNIQUE (image_seq, category, cx, cy, width, height, shape_hash)
            );
            """
        )

    def run(self):
        try:
            files = self._list_files()
            self._read_images(files["images"])
            documents = self._coco_documents(files["json"])
            if documents:
                kind = "coco"
                self._read_coco(documents)
                self._report_leftovers(files, used_labels=set(), other_yolo=True)
            else:
                labels = self._yolo_labels(files)
                if labels:
                    kind = "yolo"
                    self._read_yolo(files, labels)
                    self._report_leftovers(files, used_labels=set(labels.values()) | self._orphans, other_yolo=False)
                else:
                    kind = "images"
                    self._report_leftovers(files, used_labels=set(), other_yolo=False)
            self._drop_duplicates()
            self.connection.commit()
            return self._summary(kind, len(files["images"]) + len(files["bad_images"]))
        finally:
            self.connection.close()

    # Files -----------------------------------------------------------------

    def _list_files(self):
        files = {"images": [], "bad_images": [], "json": [], "yaml": [], "text": [], "other": []}
        for path in sorted(self.root.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(self.root).as_posix()
            suffix = path.suffix.lower()
            if suffix in IMAGE_SUFFIXES:
                files["images"].append(relative)
            elif suffix in OTHER_IMAGE_SUFFIXES:
                files["bad_images"].append(relative)
                self.issue("error", "unsupported_image_format", relative, f"{suffix} images are not supported.", 0)
            elif suffix == ".json":
                files["json"].append(relative)
            elif suffix in (".yaml", ".yml"):
                files["yaml"].append(relative)
            elif suffix in (".txt", ".names"):
                files["text"].append(relative)
            else:
                files["other"].append(relative)
        return files

    def _report_leftovers(self, files, used_labels, other_yolo):
        for relative in files["other"]:
            self.issue("warning", "unsupported_file", relative, "This file type is not part of a dataset import.", 0)
        if other_yolo:
            labels = [item for item in files["text"] if "labels" in PurePosixPath(item).parts]
            if labels:
                self.issue(
                    "warning", "second_format_ignored", labels[0],
                    f"{len(labels)} YOLO label files were ignored because COCO annotations were found.", 0,
                )
        else:
            for relative in files["text"]:
                if relative not in used_labels and "labels" in PurePosixPath(relative).parts:
                    self.issue("warning", "unsupported_file", relative, "This label file was not read.", 0)

    def _read_images(self, paths):
        total = len(paths)
        done = 0
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="import-image") as pool:
            # Small groups keep the pending work, and so the memory, bounded.
            for start in range(0, total, 32):
                group = paths[start:start + 32]
                for relative, result in zip(group, pool.map(self._probe, group)):
                    done += 1
                    if "error" in result:
                        self.issue("error", result["code"], relative, result["error"], 0)
                    elif result["rotated"]:
                        self.issue(
                            "warning", "exif_rotation", relative,
                            "The image has a rotation tag. Boxes use the stored, unrotated pixels.", 0,
                        )
                    self.connection.execute(
                        "INSERT INTO images (seq, path, width, height, checksum, split, usable) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (done, relative, result.get("width"), result.get("height"), result.get("checksum"),
                         _folder_split(relative) or UNASSIGNED, 0 if "error" in result else 1),
                    )
                self.progress(done, total)

    def _probe(self, relative):
        path = self.root / relative
        try:
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(path, formats=_PIL_FORMATS) as image:
                    width, height = image.size
                    orientation = image.getexif().get(0x0112, 1)
                    # A full decode is the only check that catches a truncated JPEG.
                    image.load()
        except Image.DecompressionBombError:
            return {"code": "image_too_large", "error": "The image has too many pixels."}
        except Exception:
            return {"code": "corrupt_image", "error": "The image is damaged or is not the type its name says."}
        return {"width": width, "height": height, "checksum": digest.hexdigest(), "rotated": orientation not in (0, 1)}

    # Shared recording ------------------------------------------------------

    def _skip(self, code, file, detail, affected=1, severity="error"):
        self.skipped += affected
        self.issue(severity, code, file, detail, affected)

    def _category(self, name, source_id, supercategory=None):
        row = self.connection.execute("SELECT category FROM categories WHERE name = ?", (name,)).fetchone()
        if row:
            return row[0]
        return self.connection.execute(
            "INSERT INTO categories (name, source_id, supercategory) VALUES (?, ?, ?)",
            (name, None if source_id is None else str(source_id), supercategory),
        ).lastrowid

    def _add(self, image_seq, category, box, kind, shape, source_id, where):
        text = json.dumps(shape) if shape is not None else None
        digest = hashlib.sha256((text or "").encode()).hexdigest()[:16]
        rounded = [round(value, 9) for value in box]
        added = self.connection.execute(
            """
            INSERT OR IGNORE INTO annotations
                (image_seq, category, cx, cy, width, height, geometry, shape, shape_hash, source_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (image_seq, category, *rounded, kind, text, digest, None if source_id is None else str(source_id)),
        ).rowcount
        if not added:
            self._skip("duplicate_annotation", where, "The same annotation appears more than once.", severity="warning")

    # COCO ------------------------------------------------------------------

    def _coco_documents(self, paths):
        documents = []
        for relative in paths:
            path = self.root / relative
            if path.stat().st_size > self.limits.json_bytes:
                raise AnnotationError(f"{relative} is larger than the annotation file limit.", 413)
            document, problem = _load_json(path)
            if problem:
                self.issue("error", "unreadable_json", relative, problem, 0)
            elif _is_coco(document):
                documents.append(relative)
            else:
                self.issue("warning", "unsupported_file", relative, "This JSON file is not a COCO annotation file.", 0)
            del document
        return documents

    def _read_coco(self, documents):
        by_path = {}
        by_name = {}
        for seq, path in self.connection.execute("SELECT seq, path FROM images"):
            by_path[path] = seq
            by_name.setdefault(PurePosixPath(path).name, []).append(path)
        for index, relative in enumerate(documents, 1):
            document, problem = _load_json(self.root / relative)
            if problem:
                raise AnnotationError(f"{relative} could not be read again.", 500)
            self._read_coco_document(relative, document, by_path, by_name)
            del document
            self.progress(index, len(documents))
        for (path,) in self.connection.execute("SELECT path FROM images WHERE usable = 1 AND listed = 0").fetchall():
            self.issue("info", "image_not_listed", path, "No annotation file lists this image. It is imported without annotations.", 0)

    def _read_coco_document(self, relative, document, by_path, by_name):
        split = _document_split(relative)
        categories = self._coco_categories(relative, document.get("categories"))
        images, refused = self._coco_images(relative, document["images"], split, by_path, by_name)
        lost = Counter()
        for index, item in enumerate(document.get("annotations", [])):
            self.found += 1
            if not isinstance(item, dict):
                self._skip("invalid_annotation", relative, f"Annotation {index} is not an object.")
                continue
            label = f"annotation {_text(item.get('id', index))}"
            image_id = _key(item.get("image_id"))
            if image_id in refused:
                lost[image_id] += 1
                continue
            image = images.get(image_id)
            if image is None:
                self._skip("unknown_image_reference", relative, f"{label} refers to image {_text(item.get('image_id'))}, which is not listed.")
                continue
            category = categories.get(_key(item.get("category_id")))
            if category is None:
                self._skip("unknown_category", image["path"], f"{label} refers to category {_text(item.get('category_id'))}, which is not listed.")
                continue
            if item.get("iscrowd") not in (None, 0, False):
                self._skip("crowd_region", image["path"], f"{label} marks a crowd, not one object.")
                continue
            self._coco_annotation(item, image, category, label)
        for image_id, (code, file, detail, severity) in refused.items():
            self._skip(code, file, detail, lost[image_id], severity)

    def _coco_categories(self, relative, items):
        result = {}
        names = {}
        for index, item in enumerate(items if isinstance(items, list) else []):
            source_id = _key(item.get("id")) if isinstance(item, dict) else None
            if source_id is None:
                self.issue("error", "invalid_category", relative, f"Category {index} has no usable ID.", 0)
                continue
            name = item.get("name")
            name = name.strip() if isinstance(name, str) else ""
            if not name or len(name) > 80:
                self.issue("warning", "invalid_category", relative, f"Category {source_id} has no usable name. It is called category_{source_id}.", 0)
                name = f"category_{source_id}"
            if source_id in result:
                self.issue("error", "duplicate_category_id", relative, f"Category ID {source_id} is used twice. {name} was ignored.", 0)
                continue
            if name in names:
                self.issue("warning", "duplicate_category_name", relative, f"{name} is used by categories {names[name]} and {source_id}. They were combined.", 0)
            else:
                names[name] = source_id
            parent = item.get("supercategory")
            parent = parent.strip()[:80] if isinstance(parent, str) else None
            result[source_id] = self._category(name, source_id, parent)
        folded = {}
        for name in names:
            other = folded.setdefault(name.casefold(), name)
            if other != name:
                self.issue("warning", "similar_category_name", relative, f"{other} and {name} differ only in letter case. They were kept apart.", 0)
        return result

    def _coco_images(self, relative, items, split, by_path, by_name):
        images = {}
        refused = {}
        for index, item in enumerate(items):
            image_id = _key(item.get("id")) if isinstance(item, dict) else None
            name = item.get("file_name") if isinstance(item, dict) else None
            if image_id is None or not isinstance(name, str) or not name.strip():
                self.issue("error", "invalid_image_entry", relative, f"Image entry {index} has no usable ID or file name.", 0)
                continue
            if image_id in images or image_id in refused:
                self.issue("error", "duplicate_image_id", relative, f"Image ID {image_id} is used twice. {_text(name)} was ignored.", 0)
                continue
            path, problem = _resolve(name, relative, split, by_path, by_name)
            if problem:
                refused[image_id] = (*problem, "error")
                continue
            row = self.connection.execute(
                "SELECT seq, width, height, usable, listed, split FROM images WHERE seq = ?", (by_path[path],)
            ).fetchone()
            seq, width, height, usable, listed, old_split = row
            if not usable:
                refused[image_id] = ("annotations_on_bad_image", path, "Its annotations were skipped because the image cannot be used.", "error")
                continue
            wanted = split or old_split
            if listed:
                if wanted != old_split:
                    self.issue("warning", "image_in_two_splits", path, f"Listed in {old_split} and {wanted}. It stays in {old_split}.", 0)
            else:
                self.connection.execute(
                    "UPDATE images SET listed = 1, split = ?, source_image_id = ? WHERE seq = ?", (wanted, str(image_id), seq)
                )
            stated = (item.get("width"), item.get("height"))
            if stated != (width, height):
                if None in stated:
                    self.issue("warning", "image_size_missing", path, "The annotation file does not state the image size. The real size was used.", 0)
                else:
                    refused[image_id] = (
                        "image_size_mismatch", path,
                        f"The annotation file says {_text(stated[0])} x {_text(stated[1])}, but the image is {width} x {height}. "
                        "The image is imported without these annotations.", "error",
                    )
                    continue
            images[image_id] = {"seq": seq, "path": path, "width": width, "height": height}
        return images, refused

    def _coco_annotation(self, item, image, category, label):
        width, height, path = image["width"], image["height"], image["path"]
        kind, shape, shape_box = "box", None, None
        segmentation = item.get("segmentation")
        if segmentation:
            try:
                kind, shape, shape_box = _coco_shape(segmentation, width, height)
            except GeometryError as exc:
                self.issue("warning", "invalid_segmentation", path, f"{label}: {exc}. Only its box is imported.", 0)
        box = None
        if item.get("bbox") is None or item.get("bbox") == []:
            if shape_box is not None:
                box = shape_box
                self.issue("warning", "box_from_segmentation", path, f"{label} has no box. It was measured from its segmentation.", 0)
            else:
                self._skip("empty_annotation", path, f"{label} has no box and no usable segmentation.")
                return
        else:
            try:
                box, clipped = geometry.coco_box(item["bbox"], width, height)
            except GeometryError as exc:
                self._skip("invalid_box", path, f"{label}: {exc}.")
                return
            if clipped:
                self.issue("warning", "box_clipped", path, f"{label} passed the image edge by up to 1 pixel and was trimmed.", 0)
        self._add(image["seq"], category, box, kind, shape, item.get("id"), path)

    # YOLO ------------------------------------------------------------------

    def _yolo_labels(self, files):
        """Map image path to label path. Also finds label files whose image is missing."""
        text = set(files["text"])
        labels = {}
        for relative in files["images"]:
            for candidate in _label_candidates(relative):
                if candidate in text:
                    labels[relative] = candidate
                    break
        self._orphans = {
            item for item in text - set(labels.values())
            if "labels" in PurePosixPath(item).parts and PurePosixPath(item).name not in ("classes.txt", "labels.txt")
        }
        return labels

    def _read_yolo(self, files, labels):
        names = self._yolo_names(files)
        categories = {}
        if names is not None:
            for class_id, name in names.items():
                categories[class_id] = self._category(name, class_id)
        for index, (image, label) in enumerate(sorted(labels.items()), 1):
            row = self.connection.execute("SELECT seq, width, height, usable FROM images WHERE path = ?", (image,)).fetchone()
            lines = self._label_lines(label)
            self.found += len(lines)
            if not row[3]:
                self._skip("annotations_on_bad_image", image, "Its annotations were skipped because the image cannot be used.", len(lines))
                continue
            self.connection.execute("UPDATE images SET listed = 1 WHERE seq = ?", (row[0],))
            for number, line in lines:
                self._yolo_line(line, f"{label}:{number}", row, names, categories)
            if index % 200 == 0 or index == len(labels):
                self.progress(index, len(labels))
        for label in sorted(self._orphans):
            lines = self._label_lines(label)
            self.found += len(lines)
            self._skip("missing_image", label, "No image matches this label file.", len(lines))

    def _label_lines(self, relative):
        path = self.root / relative
        if path.stat().st_size > _LABEL_LIMIT:
            self.issue("error", "unreadable_label", relative, "The label file is too large to be a YOLO label.", 0)
            return []
        text = path.read_text(encoding="utf-8", errors="replace")
        return [(number, line.split()) for number, line in enumerate(text.splitlines(), 1) if line.strip()]

    def _yolo_line(self, parts, where, image, names, categories):
        seq, width, height, _usable = image
        try:
            class_number = float(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError:
            self._skip("invalid_box", where, "The line contains text where numbers belong.")
            return
        if not (class_number.is_integer() and 0 <= class_number < 100_000):
            self._skip("unknown_category", where, f"{_text(parts[0])} is not a class number.")
            return
        class_id = int(class_number)
        if class_id not in categories:
            if names is not None:
                self._skip("unknown_category", where, f"Class {class_id} is not in the class list.")
                return
            categories[class_id] = self._category(f"class_{class_id}", class_id)
        try:
            if len(values) == 4:
                cx, cy, box_width, box_height = values
                box, clipped = geometry.corner_box(
                    (cx - box_width / 2) * width, (cy - box_height / 2) * height,
                    (cx + box_width / 2) * width, (cy + box_height / 2) * height, width, height,
                )
                kind, shape = "box", None
                if clipped:
                    self.issue("warning", "box_clipped", where, "The box passed the image edge by up to 1 pixel and was trimmed.", 0)
            elif len(values) >= 6 and len(values) % 2 == 0:
                flat = [value * (height if index % 2 else width) for index, value in enumerate(values)]
                points = geometry.pixel_polygon(flat, width, height)
                box, kind = geometry.polygons_box([points], width, height), "polygon"
                shape = _normalized(points, width, height)
            else:
                raise GeometryError("the line is not a YOLO box or polygon")
        except GeometryError as exc:
            self._skip("invalid_box", where, f"{str(exc)[0].upper()}{str(exc)[1:]}.")
            return
        self._add(seq, categories[class_id], box, kind, shape, None, where)

    def _yolo_names(self, files):
        for relative in sorted(files["yaml"], key=lambda item: (item.count("/"), item)):
            path = self.root / relative
            if path.stat().st_size > _YAML_LIMIT:
                continue
            try:
                document = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (yaml.YAMLError, ValueError, TypeError, RecursionError):
                self.issue("warning", "unreadable_yaml", relative, "The file could not be read.", 0)
                continue
            names = document.get("names") if isinstance(document, dict) else None
            if isinstance(names, list):
                names = dict(enumerate(names))
            if isinstance(names, dict) and names and all(isinstance(key, int) for key in names):
                return self._clean_names(names, relative)
        for relative in sorted(files["text"]):
            if PurePosixPath(relative).name.lower() in ("classes.txt", "obj.names"):
                lines = (self.root / relative).read_text(encoding="utf-8", errors="replace")[:_YAML_LIMIT].splitlines()
                while lines and not lines[-1].strip():
                    lines.pop()
                if lines:
                    return self._clean_names(dict(enumerate(lines)), relative)
        self.issue("warning", "class_names_missing", "", "No class names were found. Classes are named class_0, class_1, and so on.", 0)
        return None

    def _clean_names(self, names, relative):
        clean = {}
        used = {}
        for class_id in sorted(names):
            name = names[class_id]
            name = str(name).strip() if isinstance(name, (str, int, float)) else ""
            if not name or len(name) > 80:
                name = f"class_{class_id}"
                self.issue("warning", "invalid_category", relative, f"Class {class_id} has no usable name. It is called {name}.", 0)
            if name in used:
                self.issue("warning", "duplicate_category_name", relative, f"{name} is used by classes {used[name]} and {class_id}. They were combined.", 0)
            used.setdefault(name, class_id)
            clean[class_id] = name
        return clean

    # Result ----------------------------------------------------------------

    def _drop_duplicates(self):
        """Keep one copy of identical images: the one with the most annotations."""
        groups = self.connection.execute(
            "SELECT checksum FROM images WHERE usable = 1 GROUP BY checksum HAVING COUNT(*) > 1"
        ).fetchall()
        for (checksum,) in groups:
            rows = self.connection.execute(
                """
                SELECT images.seq, path, split, COUNT(annotations.seq) AS boxes
                FROM images LEFT JOIN annotations ON annotations.image_seq = images.seq
                WHERE checksum = ? AND usable = 1 GROUP BY images.seq ORDER BY boxes DESC, images.seq
                """,
                (checksum,),
            ).fetchall()
            kept = rows[0]
            for seq, path, split, boxes in rows[1:]:
                self.connection.execute("DELETE FROM annotations WHERE image_seq = ?", (seq,))
                self.connection.execute("UPDATE images SET usable = 0 WHERE seq = ?", (seq,))
                where = f" Splits: {kept[2]} and {split}." if split != kept[2] else ""
                self._skip(
                    "duplicate_image", path, f"Identical to {kept[1]}, which is kept.{where}", boxes,
                    "error" if boxes else "warning",
                )

    def _summary(self, kind, found_images):
        one = lambda sql: self.connection.execute(sql).fetchone()[0]
        usable = one("SELECT COUNT(*) FROM images WHERE usable = 1")
        annotated = one("SELECT COUNT(DISTINCT image_seq) FROM annotations")
        boxes = one("SELECT COUNT(*) FROM annotations")
        rows = self.connection.execute(
            """
            SELECT categories.category, name, categories.source_id, supercategory, COUNT(annotations.seq)
            FROM categories LEFT JOIN annotations ON annotations.category = categories.category
            GROUP BY categories.category ORDER BY categories.category
            """
        ).fetchall()
        parents = {row[3] for row in rows if row[3]}
        return {
            "format": kind,
            "images": {
                "found": found_images, "importable": usable, "skipped": found_images - usable,
                "annotated": annotated, "unannotated": usable - annotated,
            },
            "annotations": {"found": self.found, "importable": boxes, "skipped": self.skipped},
            "geometry": dict(self.connection.execute("SELECT geometry, COUNT(*) FROM annotations GROUP BY geometry")),
            "splits": dict(self.connection.execute("SELECT split, COUNT(*) FROM images WHERE usable = 1 GROUP BY split")),
            "categories": [
                {
                    "category": row[0], "name": row[1], "source_id": row[2], "supercategory": row[3],
                    "annotations": row[4],
                    # Roboflow adds the dataset itself as an unused parent category.
                    "suggest_skip": row[4] == 0 and row[1] in parents,
                }
                for row in rows
            ],
            "can_import": usable > 0,
        }


def _load_json(path):
    try:
        with open(path, encoding="utf-8-sig") as handle:
            return json.load(handle), None
    except (UnicodeError, ValueError, RecursionError):
        return None, "The JSON file is damaged."


def _is_coco(document):
    return (
        isinstance(document, dict)
        and isinstance(document.get("images"), list)
        and isinstance(document.get("annotations", []), list)
        and ("annotations" in document or isinstance(document.get("categories"), list))
    )


def _coco_shape(segmentation, width, height):
    """Return (geometry, stored shape, box). Several polygons or a mask are stored as a mask."""
    if isinstance(segmentation, dict):
        counts = geometry.rle_counts(segmentation, width, height)
        return "mask", {"rle": counts}, geometry.mask_box(geometry.rle_mask(counts, width, height))
    if not isinstance(segmentation, list):
        raise GeometryError("segmentation is not a polygon or a mask")
    polygons = [geometry.pixel_polygon(item, width, height) for item in segmentation]
    box = geometry.polygons_box(polygons, width, height)
    if len(polygons) == 1:
        return "polygon", _normalized(polygons[0], width, height), box
    return "mask", {"polygons": polygons}, box


def _normalized(points, width, height):
    return [[x / width, y / height] for x, y in points]


def _resolve(name, document, split, by_path, by_name):
    """Find a listed file among the staged images. Returns (path, None) or (None, problem)."""
    try:
        clean = safe_relative(name)
    except UnsafePath:
        clean = PurePosixPath(name.replace("\\", "/")).name
    folder = PurePosixPath(document).parent
    bases = [folder, folder / "images", folder.parent, folder.parent / "images"]
    for base in bases:
        candidate = (base / clean).as_posix()
        if candidate in by_path:
            return candidate, None
    matches = by_name.get(PurePosixPath(clean).name, [])
    if len(matches) > 1:
        ending = [item for item in matches if item.endswith("/" + clean) or item == clean]
        same_split = [item for item in (ending or matches) if _folder_split(item) == split]
        matches = same_split if len(same_split) == 1 else (ending or matches)
    if len(matches) == 1:
        return matches[0], None
    if matches:
        return None, ("ambiguous_image", _text(name), f"{len(matches)} images have this name. None was chosen.")
    return None, ("missing_image", _text(name), "The annotation file lists this image, but no usable file with that name was uploaded.")


def _label_candidates(image):
    path = PurePosixPath(image)
    parts = list(path.parts)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index].lower() == "images":
            yield PurePosixPath(*parts[:index], "labels", *parts[index + 1:]).with_suffix(".txt").as_posix()
            break
    yield path.with_suffix(".txt").as_posix()
    yield (path.parent / "labels" / path.name).with_suffix(".txt").as_posix()


def _folder_split(relative):
    for part in reversed(PurePosixPath(relative).parts[:-1]):
        split = _SPLIT_NAMES.get(part.lower().rstrip("0123456789"))
        if split:
            return split
    return None


def _document_split(relative):
    match = _SPLIT_WORD.search(PurePosixPath(relative).stem.lower())
    return _SPLIT_NAMES[match.group(1)] if match else _folder_split(relative)


def _key(value):
    """COCO IDs are numbers, but some tools write text. Anything else is not an ID."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    return value


def _text(value):
    text = str(value)
    return text if len(text) <= 120 else text[:117] + "..."
