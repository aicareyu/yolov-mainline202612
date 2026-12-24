"""Archive safety, format detection, and validation. These tests do not start the application."""

import io
import json
import random
import sqlite3
import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from annotation.importing import geometry
from annotation.importing.archive import UnsafePath, extract_zip, safe_relative
from annotation.importing.limits import Limits
from annotation.importing.scan import Scan
from annotation.store import AnnotationError


def picture(seed=0, width=40, height=20, kind="PNG"):
    buffer = io.BytesIO()
    pixels = np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype="uint8")
    Image.fromarray(pixels).save(buffer, format=kind)
    return buffer.getvalue()


def coco(images, annotations, categories=((1, "bolt"),)):
    return json.dumps({
        "images": images, "annotations": annotations,
        "categories": [{"id": key, "name": name} for key, name in categories],
    }).encode()


def entry(image_id, name, width=40, height=20):
    return {"id": image_id, "file_name": name, "width": width, "height": height}


def mark(annotation_id, image_id, box=(5, 5, 10, 10), category=1, **extra):
    return {"id": annotation_id, "image_id": image_id, "category_id": category, "bbox": list(box) if box else box, **extra}


class Base(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="import-")
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name)

    def scan(self, files):
        root = self.tmp / f"files{random.random()}"
        for name, data in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)
        self.issues = []
        self.database = root.with_suffix(".db")
        summary = Scan(root, self.database, Limits(), lambda *item: self.issues.append(item), lambda done, total: None).run()
        counts = summary["annotations"]
        # Every annotation read is either importable or explained by an issue.
        self.assertEqual(counts["found"], counts["importable"] + counts["skipped"])
        self.assertEqual(counts["skipped"], sum(item[4] for item in self.issues))
        self.assertEqual(summary["images"]["found"], summary["images"]["importable"] + summary["images"]["skipped"])
        return summary

    def codes(self):
        return sorted({item[1] for item in self.issues})

    def rows(self, sql):
        connection = sqlite3.connect(self.database)
        try:
            return connection.execute(sql).fetchall()
        finally:
            connection.close()


class ArchiveTests(Base):
    def zip(self, entries):
        path = self.tmp / "set.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in entries:
                archive.writestr(name, data)
        return path

    def refused(self, path, kind=AnnotationError, limits=Limits()):
        out = self.tmp / "nested" / "out"
        with self.assertRaises(kind):
            extract_zip(path, out, limits)
        # Nothing may appear outside the destination.
        self.assertEqual([item for item in self.tmp.rglob("*evil*")], [])

    def test_paths_that_leave_the_folder_are_refused(self):
        for name in ("../evil.txt", "a/../../evil.txt", "/evil.txt", "C:/evil.txt", "..\\evil.txt", "\\evil.txt"):
            with self.subTest(name):
                self.refused(self.zip([("ok.txt", b"x"), (name, b"x")]), UnsafePath)

    def test_links_and_special_files_are_refused(self):
        for mode in (stat.S_IFLNK, stat.S_IFIFO, stat.S_IFCHR):
            info = zipfile.ZipInfo("evil")
            info.create_system = 3
            info.external_attr = (mode | 0o777) << 16
            self.refused(self.zip([(info, b"/etc/passwd")]), UnsafePath)

    def test_limits_apply_to_count_size_and_ratio(self):
        self.refused(self.zip([("a", b"1"), ("b", b"2")]), limits=Limits(files=1))
        self.refused(self.zip([("a", b"1" * 100)]), limits=Limits(extracted_bytes=50))
        self.refused(self.zip([("a", b"\0" * (101 * 1024 * 1024))]))

    def test_a_header_that_understates_its_size_is_refused(self):
        path = self.zip([("a.bin", b"\0" * 5000)])
        raw = path.read_bytes()
        self.assertGreaterEqual(raw.count((5000).to_bytes(4, "little")), 2)
        path.write_bytes(raw.replace((5000).to_bytes(4, "little"), (10).to_bytes(4, "little")))
        self.refused(path)

    def test_repeated_conflicting_and_damaged_archives_are_refused(self):
        with self.assertWarns(UserWarning):
            path = self.zip([("a", b"1"), ("a", b"2")])
        self.refused(path)
        self.refused(self.zip([("a", b"1"), ("a/b", b"2")]))
        broken = self.tmp / "broken.zip"
        broken.write_bytes(b"PK not a zip")
        self.refused(broken)

    def test_nested_folders_extract_and_system_files_are_ignored(self):
        path = self.zip([("a/b/c.txt", b"x"), ("__MACOSX/a/._c.txt", b"x"), ("a/.DS_Store", b"x")])
        out = self.tmp / "out"
        self.assertEqual(extract_zip(path, out, Limits()), 1)
        self.assertEqual([item.name for item in out.rglob("*") if item.is_file()], ["c.txt"])

    def test_relative_names(self):
        self.assertEqual(safe_relative("./a//b.png"), "a/b.png")
        for name in ("", ".", "a\nb", "a/..", "x" * 300, None, 5):
            with self.subTest(name), self.assertRaises(UnsafePath):
                safe_relative(name)


class CocoTests(Base):
    def test_roboflow_layout_keeps_ids_splits_and_suggests_skipping_the_parent(self):
        categories = [
            {"id": 0, "name": "PARTS", "supercategory": "none"},
            {"id": 1, "name": "ABSENT", "supercategory": "PARTS"}, {"id": 2, "name": "PRESENT", "supercategory": "PARTS"},
        ]
        files = {}
        for index, split in enumerate(("train", "valid", "test")):
            files[f"{split}/{split}.png"] = picture(index)
            files[f"{split}/_annotations.coco.json"] = json.dumps({
                "images": [entry(7, f"{split}.png")], "annotations": [mark(9, 7, (4, 2, 8, 10), 2)], "categories": categories,
            }).encode()
        summary = self.scan(files)
        self.assertEqual(self.issues, [])
        self.assertEqual(summary["format"], "coco")
        self.assertEqual(summary["splits"], {"train": 1, "valid": 1, "test": 1})
        self.assertEqual([(c["name"], c["source_id"], c["annotations"], c["suggest_skip"]) for c in summary["categories"]],
                         [("PARTS", "0", 0, True), ("ABSENT", "1", 0, False), ("PRESENT", "2", 3, False)])
        self.assertEqual(self.rows("SELECT DISTINCT cx, cy, width, height, source_id FROM annotations"), [(0.2, 0.35, 0.2, 0.5, "9")])
        self.assertEqual({row[0] for row in self.rows("SELECT source_image_id FROM images")}, {"7"})

    def test_annotations_and_images_in_separate_folders(self):
        summary = self.scan({
            "annotations/instances_train2017.json": coco([entry(1, "a.png")], [mark(1, 1)]),
            "annotations/instances_val2017.json": coco([entry(1, "a.png")], [mark(1, 1)]),
            "images/train2017/a.png": picture(1), "images/val2017/a.png": picture(2),
        })
        self.assertEqual(self.issues, [])
        self.assertEqual(summary["splits"], {"train": 1, "valid": 1})
        self.assertEqual(summary["images"]["annotated"], 2)

    def test_every_reference_problem_is_reported(self):
        summary = self.scan({
            "a.json": coco(
                [entry(1, "a.png"), entry(2, "gone.png"), entry(3, "bad.png"), entry(4, "size.png", 999, 20), entry(1, "again.png"),
                 {"id": 5}, entry(6, "../../etc/passwd"), entry(8, "plain.png")],
                [mark(1, 1), mark(2, 99), mark(3, 1, category=42), mark(4, 2), mark(5, 3), mark(6, 4), "text", mark(7, 1, iscrowd=1),
                 mark(8, 1), mark(9, 1, None), mark(10, 6)],
            ),
            "a.png": picture(1), "bad.png": picture(2)[:60], "size.png": picture(3), "extra.png": picture(4), "plain.png": picture(5),
            "scan.tiff": b"x", "notes.docx": b"x", "broken.json": b"{", "other.json": b"{}",
        })
        self.assertEqual(self.codes(), sorted([
            "annotations_on_bad_image", "corrupt_image", "crowd_region", "duplicate_annotation", "duplicate_image_id", "empty_annotation",
            "image_not_listed", "image_size_mismatch", "invalid_annotation", "invalid_image_entry", "missing_image",
            "unknown_category", "unknown_image_reference", "unreadable_json", "unsupported_file", "unsupported_image_format",
        ]))
        self.assertEqual(summary["annotations"], {"found": 11, "importable": 1, "skipped": 10})
        self.assertEqual(summary["images"], {"found": 6, "importable": 4, "skipped": 2, "annotated": 1, "unannotated": 3})

    def test_invalid_and_edge_boxes(self):
        boxes = [(0, 0, 40.6, 20), (-5, 0, 10, 10), (0, 0, 0, 5), (0, 0, -4, 5), (1, 1, float("nan"), 2), (1, 1, 5), ("1", 1, 5, 5),
                 (True, 1, 5, 5), (1, 1, 1e400, 3)]
        summary = self.scan({"a.png": picture(), "a.json": coco([entry(1, "a.png")], [mark(i, 1, box) for i, box in enumerate(boxes)])})
        self.assertEqual(summary["annotations"]["importable"], 1)
        self.assertEqual(self.codes(), ["box_clipped", "invalid_box"])
        self.assertEqual(self.rows("SELECT cx, cy, width, height FROM annotations"), [(0.5, 0.5, 1.0, 1.0)])

    def test_category_names_and_ids(self):
        summary = self.scan({"a.png": picture(), "a.json": coco(
            [entry(1, "a.png")], [mark(1, 1, (1, 1, 5, 5), 1), mark(2, 1, (2, 2, 5, 5), 2)],
            [(1, "bolt"), (2, "bolt"), (3, "Bolt"), (1, "nut"), (4, " "), (None, "x")])})
        self.assertEqual(self.codes(), ["duplicate_category_id", "duplicate_category_name", "invalid_category", "similar_category_name"])
        self.assertEqual({c["name"]: c["annotations"] for c in summary["categories"]}, {"bolt": 2, "Bolt": 0, "category_4": 0})

    def test_duplicate_images_keep_the_annotated_copy(self):
        same = picture(3)
        summary = self.scan({"train/a.png": same, "valid/b.png": same, "valid/c.png": same,
                             "valid/v.json": coco([entry(1, "b.png")], [mark(1, 1)])})
        self.assertEqual(summary["images"]["importable"], 1)
        self.assertEqual(self.rows("SELECT path, split FROM images WHERE usable = 1"), [("valid/b.png", "valid")])
        self.assertIn("Splits: valid and train.", " ".join(item[3] for item in self.issues))

    def test_an_image_listed_in_two_splits_stays_in_one(self):
        self.scan({"a.png": picture(), "train.json": coco([entry(1, "a.png")], [mark(1, 1)]),
                   "val.json": coco([entry(1, "a.png")], [mark(1, 1, (1, 1, 3, 3))])})
        self.assertEqual(self.codes(), ["image_in_two_splits"])
        self.assertEqual(self.rows("SELECT split FROM images"), [("train",)])

    def test_ambiguous_names_are_not_guessed(self):
        summary = self.scan({"x/a.png": picture(1), "y/a.png": picture(2), "z/deep/a.json": coco([entry(1, "a.png")], [mark(1, 1)])})
        self.assertIn("ambiguous_image", self.codes())
        self.assertEqual(summary["annotations"]["importable"], 0)

    def test_segmentation(self):
        mask = np.zeros((20, 40), dtype=np.uint8)
        mask[3:9, 5:12] = 1
        flat = mask.flatten(order="F")
        edges = np.flatnonzero(np.diff(flat)) + 1
        runs = [int(value) for value in np.diff(np.concatenate([[0], edges, [flat.size]]))]
        items = [
            mark(1, 1, (4, 2, 8, 8), segmentation=[[4, 2, 12, 2, 12, 10]]),
            mark(2, 1, (4, 2, 20, 8), segmentation=[[4, 2, 12, 2, 12, 10], [14, 2, 24, 2, 24, 10]]),
            mark(3, 1, None, segmentation={"size": [20, 40], "counts": runs}),
            mark(4, 1, (1, 1, 5, 5), segmentation=[[1, 1, 2]]),
            mark(5, 1, (1, 1, 6, 6), segmentation={"size": [99, 99], "counts": runs}),
        ]
        summary = self.scan({"a.png": picture(), "a.json": coco([entry(1, "a.png")], items)})
        self.assertEqual(summary["geometry"], {"box": 2, "mask": 2, "polygon": 1})
        self.assertEqual(self.codes(), ["box_from_segmentation", "invalid_segmentation"])
        box = self.rows("SELECT cx * 40, cy * 20, width * 40, height * 20 FROM annotations WHERE source_id = '3'")[0]
        self.assertEqual([round(value, 6) for value in box], [8.5, 6, 7, 6])

    def test_compressed_masks_match_pycocotools(self):
        from pycocotools import mask as reference

        generator = np.random.default_rng(5)
        for _ in range(25):
            height, width = (int(value) for value in generator.integers(5, 90, 2))
            source = (generator.random((height, width)) > generator.random()).astype(np.uint8)
            source[0, 0] = 1
            packed = reference.encode(np.asfortranarray(source))
            counts = geometry.rle_counts({"size": [height, width], "counts": packed["counts"].decode()}, width, height)
            np.testing.assert_array_equal(geometry.rle_mask(counts, width, height), source)
        for text in ("", "~~~", "PPPP", "o" * 50, "é"):
            with self.subTest(text), self.assertRaises(geometry.GeometryError):
                geometry.rle_counts({"size": [10, 10], "counts": text}, 10, 10)

    def test_the_real_roboflow_export(self):
        source = ROOT / "MAINLINE R1-R2.v2i.coco"
        if not source.is_dir():
            self.skipTest("The local Roboflow export is not present.")
        self.issues = []
        summary = Scan(source, self.tmp / "scan.db", Limits(), lambda *item: self.issues.append(item), lambda *_: None).run()
        self.assertEqual(summary["images"]["importable"], 70)
        self.assertEqual(summary["annotations"], {"found": 347, "importable": 347, "skipped": 0})
        self.assertEqual(summary["splits"], {"train": 48, "valid": 14, "test": 8})
        self.assertEqual([(c["name"], c["annotations"]) for c in summary["categories"]],
                         [("MAINLINE-R1-R2", 0), ("ABSENT", 40), ("PRESENT", 307)])


class YoloAndImageTests(Base):
    def test_yolo_boxes_polygons_and_problems(self):
        summary = self.scan({
            "data.yaml": b"names: [bolt, nut]\n",
            "train/images/a.png": picture(1), "valid/images/b.png": picture(2),
            "train/labels/a.txt": b"0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.5 0.1 0.5 0.5\n\n5 0.5 0.5 0.1 0.1\n0 2 2 1 1\n0 0.5\nx 1 1 1 1\n0 nan 0.5 0.1 0.1\n0.5 0.5 0.5 0.1 0.1\n",
            "train/labels/lost.txt": b"0 0.5 0.5 0.2 0.2\n",
        })
        self.assertEqual(summary["format"], "yolo")
        self.assertEqual(summary["annotations"], {"found": 9, "importable": 2, "skipped": 7})
        self.assertEqual(self.codes(), ["invalid_box", "missing_image", "unknown_category"])
        self.assertEqual(summary["geometry"], {"box": 1, "polygon": 1})
        self.assertEqual([c["name"] for c in summary["categories"]], ["bolt", "nut"])
        self.assertEqual(summary["splits"], {"train": 1, "valid": 1})

    def test_yolo_without_names(self):
        summary = self.scan({"a.jpg": picture(1, kind="JPEG"), "a.txt": b"3 0.5 0.5 0.2 0.2\n"})
        self.assertEqual([c["name"] for c in summary["categories"]], ["class_3"])
        self.assertEqual(self.codes(), ["class_names_missing"])

    def test_images_only(self):
        summary = self.scan({"a/b/c.jpg": picture(1, kind="JPEG"), "d.bmp": picture(2, kind="BMP"), "e.webp": picture(3, kind="WEBP")})
        self.assertEqual((summary["format"], summary["images"]["importable"], summary["categories"]), ("images", 3, []))
        self.assertEqual(summary["splits"], {"capture": 3})

    def test_truncated_and_mislabelled_images(self):
        whole = picture(1, 200, 200, "JPEG")
        self.scan({"cut.jpg": whole[:len(whole) // 2], "text.png": b"hello", "gif.png": picture(2, kind="GIF")})
        self.assertEqual([item[1] for item in self.issues], ["corrupt_image"] * 3)

    def test_nothing_usable(self):
        self.assertFalse(self.scan({"notes.txt": b"hi"})["can_import"])


if __name__ == "__main__":
    unittest.main()
