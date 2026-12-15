"""High-level Florence-2 test service used by the experimental UI/API."""

import json
import os
import time
import uuid
from datetime import datetime

import cv2

from florence2.comparison import build_comparison, format_comparison_table
from florence2.config_loader import load_florence_config
from florence2.exceptions import Florence2Unavailable, FlorenceImageError, FlorenceInferenceError
from florence2.inference import run_task
from florence2.model_loader import Florence2Loader
from florence2.performance import device_report, format_performance_summary, summarize_runs
from florence2.preprocessing import crop_roi_box, load_bgr_image, resize_for_florence
from florence2.result_parser import detections_to_components, xyxy_to_xywhn
from florence2.visualization import draw_comparison_overlay, draw_florence_detections

_SERVICE = None
WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_service():
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = Florence2Service()
    return _SERVICE


def reset_service():
    global _SERVICE
    if _SERVICE is not None:
        try:
            _SERVICE.unload()
        except Exception:
            pass
    _SERVICE = None


class Florence2Service:
    def __init__(self):
        self.cfg = load_florence_config()
        self.loader = Florence2Loader()

    def reload_config(self):
        self.cfg = load_florence_config()
        return self.cfg

    def status(self):
        st = self.loader.status_dict()
        st["enabled"] = bool(self.cfg.get("enable_florence_test"))
        st["mode"] = "FLORENCE-2 EXPERIMENTAL / NEW-PART TEST MODE"
        st["production_untouched"] = True
        return st

    def load(self):
        self.reload_config()
        return self.loader.load(
            self.cfg.get("model_id", "florence-community/Florence-2-base"),
            use_mock=bool(self.cfg.get("use_mock")),
        )

    def unload(self):
        self.loader.unload()
        return self.status()

    def _ensure_loaded(self):
        if not self.loader.loaded:
            self.load()
        if not self.loader.loaded:
            raise Florence2Unavailable(self.loader.load_error or "Florence-2 unavailable")

    def _checkpoints_for_part(self, part_id, camera_view):
        parts = self.cfg.get("new_parts") or {}
        part = parts.get(part_id) if part_id else None
        if not part and parts:
            part = next(iter(parts.values()))
            part_id = next(iter(parts.keys()))
        checkpoints = list((part or {}).get("checkpoints") or [])
        view = (part or {}).get("camera_view") or camera_view or "LHS"
        if not checkpoints:
            try:
                from app import CHASSIS_CHECKPOINTS

                for cp in CHASSIS_CHECKPOINTS.get(view, []):
                    if cp.get("status") == "Common":
                        checkpoints.append(
                            {
                                "id": cp.get("id"),
                                "name": cp.get("name"),
                                "roi": cp.get("roi"),
                            }
                        )
            except Exception:
                pass
        return part_id or "new_part_001", view, checkpoints

    def _scale_dets_to_original(self, detections, scale):
        if scale == 1.0:
            return detections
        inv = 1.0 / scale if scale else 1.0
        out = []
        for det in detections:
            d = dict(det)
            bbox = det.get("bbox")
            if bbox and len(bbox) >= 4:
                d["bbox"] = [round(v * inv, 2) for v in bbox[:4]]
            out.append(d)
        return out

    def _checkpoint_eval(self, orig_bgr, proc_bgr, scale, checkpoints, max_new_tokens):
        results = []
        phrases = [str(cp.get("name") or "") for cp in checkpoints if cp.get("name")]
        grounding = None
        if phrases:
            try:
                grounding = run_task(
                    self.loader,
                    proc_bgr,
                    "phrase_grounding",
                    extra_text=" ".join(phrases[:12]),
                    max_new_tokens=max_new_tokens,
                )
            except FlorenceInferenceError as e:
                print(f"[Florence-2] Phrase grounding failed: {e}")

        g_dets = self._scale_dets_to_original((grounding or {}).get("detections") or [], scale)
        for cp in checkpoints:
            name = str(cp.get("name") or "")
            roi = cp.get("roi")
            matched = []
            name_l = name.lower()
            for det in g_dets:
                lab = (det.get("label") or "").lower()
                if name_l and (name_l in lab or lab in name_l or lab == "checkpoint"):
                    matched.append(det)
            crop_caption = ""
            crop_box = None
            if roi and len(roi) >= 2:
                try:
                    crop, crop_box = crop_roi_box(orig_bgr, float(roi[0]), float(roi[1]))
                    crop_out = run_task(self.loader, crop, "caption", max_new_tokens=min(max_new_tokens, 256))
                    crop_caption = crop_out.get("caption") or ""
                except Exception as e:
                    crop_caption = f"(ROI caption failed: {e})"
            identified = bool(matched) or bool(crop_caption)
            results.append(
                {
                    "id": cp.get("id"),
                    "name": name,
                    "roi": roi,
                    "identified": identified,
                    "matched_detections": matched[:5],
                    "region_crop_xyxy": crop_box,
                    "region_description": crop_caption,
                }
            )
        return results, g_dets, (grounding or {}).get("inference_time_ms")

    def run_test(
        self,
        image_source,
        part_id=None,
        camera_view="LHS",
        show_boxes=True,
        compare_existing=False,
        yolo_payload=None,
        image_id=None,
    ):
        t_total = time.perf_counter()
        self.reload_config()
        self._ensure_loaded()

        orig = load_bgr_image(image_source)
        max_dim = int(self.cfg.get("max_image_dim") or 1024)
        proc, scale, preprocess_ms = resize_for_florence(orig, max_dim=max_dim)
        h0, w0 = orig.shape[:2]

        tasks = list(self.cfg.get("tasks") or ["od", "caption"])
        max_tok = int(self.cfg.get("max_new_tokens") or 1024)
        task_outputs = {}
        all_dets = []
        caption = ""
        infer_times = []

        for task in tasks:
            if task == "checkpoints":
                continue
            try:
                out = run_task(self.loader, proc, task, max_new_tokens=max_tok)
            except FlorenceInferenceError as e:
                task_outputs[task] = {"error": str(e)}
                continue
            dets = self._scale_dets_to_original(out.get("detections") or [], scale)
            for d in dets:
                if d.get("bbox"):
                    d["bbox_xywhn"] = xyxy_to_xywhn(d["bbox"], w0, h0)
            out["detections"] = dets
            task_outputs[task] = out
            all_dets.extend(dets)
            infer_times.append(out.get("inference_time_ms"))
            if out.get("caption") and not caption:
                caption = out["caption"]

        part_key, view, checkpoints = self._checkpoints_for_part(part_id, camera_view)
        checkpoint_results = []
        if "checkpoints" in tasks and checkpoints:
            checkpoint_results, g_dets, g_ms = self._checkpoint_eval(orig, proc, scale, checkpoints, max_tok)
            all_dets.extend(g_dets)
            if g_ms is not None:
                infer_times.append(g_ms)

        understanding = detections_to_components(all_dets, caption)
        infer_ms = round(sum(t for t in infer_times if t is not None), 1)
        vis = draw_florence_detections(orig, all_dets, show_boxes=show_boxes)
        if compare_existing and yolo_payload and yolo_payload.get("detections"):
            vis = draw_comparison_overlay(orig, all_dets, yolo_payload.get("detections"))

        mem = device_report()
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 1)
        result = {
            "part_id": part_key,
            "image_id": image_id or os.path.basename(str(image_source))
            if isinstance(image_source, str)
            else str(uuid.uuid4())[:8],
            "model": "Florence-2",
            "model_id": self.loader.model_id,
            "device": self.loader.device,
            "mock": self.loader.mock,
            "experimental": True,
            "mode": "FLORENCE-2 EXPERIMENTAL / NEW-PART TEST MODE",
            "camera_view": view,
            "image_size": [int(h0), int(w0)],
            "preprocess_time_ms": round(preprocess_ms, 1),
            "inference_time_ms": infer_ms,
            "total_processing_time_ms": total_ms,
            "model_load_time_ms": self.loader.load_time_ms,
            "memory": mem,
            "caption": caption,
            "understanding": understanding,
            "detections": all_dets,
            "checkpoint_tests": checkpoint_results,
            "task_outputs": {k: {kk: vv for kk, vv in v.items() if kk != "raw"} for k, v in task_outputs.items()},
            "comparison": None,
        }
        if compare_existing:
            result["comparison"] = build_comparison(yolo_payload or {}, result)
            result["comparison_table"] = format_comparison_table(result["comparison"])

        out_dir = os.path.join(WORKSPACE, self.cfg.get("results_dir") or "results/florence2")
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_name = f"{stamp}_{result['image_id']}_florence2.jpg"
        json_name = f"{stamp}_{result['image_id']}_florence2.json"
        img_path = os.path.join(out_dir, img_name)
        json_path = os.path.join(out_dir, json_name)
        cv2.imwrite(img_path, vis)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in result.items() if k != "annotated_image"}, f, indent=2, default=str)

        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        result["annotated_image"] = buf.tobytes() if ok else None
        result["saved_image"] = img_path
        result["saved_json"] = json_path
        print(
            f"[Florence-2] Test complete image={result['image_id']} "
            f"dets={len(all_dets)} infer={infer_ms}ms total={total_ms}ms device={self.loader.device}"
        )
        return result

    def run_batch(self, image_paths, **kwargs):
        times = []
        ok = 0
        fail = 0
        results = []
        errors = []
        t0 = time.perf_counter()
        for path in image_paths:
            try:
                r = self.run_test(path, **kwargs)
                times.append(r.get("inference_time_ms"))
                ok += 1
                results.append(
                    {
                        "image": path,
                        "inference_time_ms": r.get("inference_time_ms"),
                        "detections": len(r.get("detections") or []),
                        "saved_json": r.get("saved_json"),
                    }
                )
            except (FlorenceImageError, FlorenceInferenceError, Florence2Unavailable) as e:
                fail += 1
                errors.append({"image": path, "error": str(e)})
                print(f"[Florence-2] Batch item failed {path}: {e}")
        device = self.loader.device if self.loader.loaded else "unknown"
        summary = summarize_runs(
            times,
            device,
            ok,
            fail,
            extra={
                "wall_time_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "model_load_time_ms": self.loader.load_time_ms,
            },
        )
        summary["text"] = format_performance_summary(summary)
        return {"summary": summary, "results": results, "errors": errors}
