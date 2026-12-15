"""DINO new-part registration tests. YOLO 1–29 mapping is not modified."""

import os
import sys
import unittest

os.environ["DINO_MOCK"] = "1"

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from new_part.similarity import aggregate, cosine, pairwise_stats
from new_part.validation import validate_box, validate_metadata
from new_part.embedding_manager import (
    delete_part,
    existing_ids,
    next_checkpoint,
    part_dir,
    register_part,
)
from dino.feature_extractor import DinoFeatureExtractor
from dino.preprocessing import crop_xyxy


class DinoNewPartTests(unittest.TestCase):
    def test_checkpoint_starts_at_30(self):
        self.assertGreaterEqual(next_checkpoint(), 30)

    def test_validate_part_id(self):
        err = validate_metadata({"part_id": "bad", "part_name": "x", "checkpoint": 30, "threshold": 0.8})
        self.assertTrue(any("PART_" in e for e in err))
        err = validate_metadata({"part_id": "PART_030", "part_name": "Bracket", "checkpoint": 30, "threshold": 0.8})
        self.assertEqual(err, [])

    def test_box_and_crop(self):
        self.assertFalse(validate_box([1, 1, 2, 2]))
        self.assertTrue(validate_box([10, 10, 80, 80]))
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        img[20:60, 30:70] = 200
        crop = crop_xyxy(img, [30, 20, 70, 60])
        self.assertIsNotNone(crop)
        self.assertGreater(crop.shape[0], 8)

    def test_mock_embedding_stable(self):
        ex = DinoFeatureExtractor(use_mock=True)
        img = np.zeros((80, 80, 3), dtype=np.uint8)
        img[10:50, 10:50] = (20, 80, 180)
        a = ex.embed_crop(img)
        b = ex.embed_crop(img)
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1.0, places=4)
        self.assertGreater(cosine(a, b), 0.99)

    def test_aggregate_max(self):
        self.assertAlmostEqual(aggregate([0.2, 0.9, 0.4], "max"), 0.9, places=5)
        self.assertAlmostEqual(aggregate([0.2, 0.4], "mean"), 0.3)

    def test_register_and_match(self):
        from new_part.inspection import inspect_registered_parts, merge_into_yolo_results
        part_id = "PART_931"
        if part_id in existing_ids():
            delete_part(part_id)
        tmp = os.path.join(ROOT, "incoming_annotations", "dino_staging", "test_imgs")
        os.makedirs(tmp, exist_ok=True)
        refs = []
        ex = DinoFeatureExtractor(use_mock=True)
        for i in range(5):
            img = np.zeros((160, 200, 3), dtype=np.uint8)
            img[:, :] = (30, 30, 30)
            img[40:100, 50:130] = (10, 90, 210)
            path = os.path.join(tmp, f"{i}.jpg")
            cv2.imwrite(path, img)
            refs.append({"image_path": path, "bbox": [50, 40, 130, 100]})
        meta = {
            "part_id": part_id,
            "part_name": "Test Bracket",
            "model_name": "EV_MODEL_A",
            "checkpoint": 31,
            "threshold": 0.5,
            "status": "active",
            "camera_view": "LHS",
            "aggregation": "max",
        }
        rec = register_part(meta, refs, ex)
        self.assertEqual(rec["embeddings"], 5)
        self.assertTrue(os.path.isdir(part_dir(part_id)))
        query = cv2.imread(refs[0]["image_path"])
        rows = inspect_registered_parts(query, "LHS")
        hit = next((r for r in rows if r["part_id"] == part_id), None)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["current_status"], "Present")
        yolo_cps = [{"id": 1, "name": "yolo", "status": "Common", "current_status": "Present"}]
        merged, counts, _, _, _ = merge_into_yolo_results(yolo_cps, rows, {"Missing": 0, "RFQ Matched": 1}, query)
        self.assertEqual(merged[0]["id"], 1)
        self.assertTrue(any(r.get("source") == "dino" for r in merged))
        delete_part(part_id)

    def test_inspect_frame_yolo_still_defined(self):
        import ast
        src = open(os.path.join(ROOT, "app.py"), encoding="utf-8").read()
        self.assertIn("def inspect_frame_yolo(", src)
        tree = ast.parse(src)
        names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertIn("inspect_frame_yolo", names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
