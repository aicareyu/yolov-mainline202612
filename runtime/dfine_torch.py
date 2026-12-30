"""Separate D-FINE PyTorch inspection path.

This module loads the locally trained D-FINE-S checkpoint for the D-FINE UI
option, and builds the D-FINE models that `project_model` chooses. It does not enable the disabled ONNX adapter, does not register
family `dfine` in the runtime factory, and does not change the YOLO station
loaders.
"""

import sys
import threading

import cv2

from app_config import APP_ROOT

DFINE_ROOT = APP_ROOT / "D-FINE"
DFINE_CONFIG = DFINE_ROOT / "configs" / "dfine" / "custom" / "dfine_hgnetv2_s_custom.yml"
DFINE_WEIGHTS = DFINE_ROOT / "output" / "dfine_hgnetv2_s_custom" / "best_stg1.pth"
CLASS_NAMES = {0: "ABSENT", 1: "PRESENT"}
DEFAULT_CONFIDENCE = 0.40
INPUT_SIZE = 640
NMS_IOU = 0.50
NOT_FOUND = "Expected part not found"

_LOCK = threading.Lock()
_ENGINE = None
_LOAD_ERROR = None


class DFineLoadError(RuntimeError):
    """Raised when the D-FINE checkpoint or source tree cannot be loaded."""


class WrongViewError(ValueError):
    """Raised when a photo shows another camera view than the chosen one. It gets no result."""

    def __init__(self, chosen, shown):
        super().__init__(f"Wrong camera view. This looks like a {shown} photo, but {chosen} is chosen. Choose {shown} and analyze again.")
        self.shown = shown


def is_absent(class_name):
    return class_name.strip().upper() == "ABSENT"


def weights_ready():
    return DFINE_CONFIG.is_file() and DFINE_WEIGHTS.is_file()


def status():
    return {
        "ready": weights_ready(),
        "loaded": _ENGINE is not None,
        "config": str(DFINE_CONFIG),
        "weights": str(DFINE_WEIGHTS),
        "weights_name": DFINE_WEIGHTS.name,
        "class_names": dict(CLASS_NAMES),
        "confidence": DEFAULT_CONFIDENCE,
        "error": _LOAD_ERROR,
    }


def load_engine():
    """Load the trained D-FINE checkpoint once. Later calls reuse it."""
    global _ENGINE, _LOAD_ERROR
    with _LOCK:
        if _ENGINE is not None:
            return _ENGINE
        if not DFINE_ROOT.is_dir():
            _LOAD_ERROR = "D-FINE source folder is missing."
            raise DFineLoadError(_LOAD_ERROR)
        if not DFINE_CONFIG.is_file():
            _LOAD_ERROR = "D-FINE config is missing."
            raise DFineLoadError(_LOAD_ERROR)
        if not DFINE_WEIGHTS.is_file():
            _LOAD_ERROR = "D-FINE weights best_stg1.pth are missing."
            raise DFineLoadError(_LOAD_ERROR)
        try:
            _ENGINE = _build_engine()
            _LOAD_ERROR = None
            return _ENGINE
        except DFineLoadError:
            raise
        except Exception as exc:
            _LOAD_ERROR = "Unable to load D-FINE weights."
            raise DFineLoadError(_LOAD_ERROR) from exc


def inspect_frame(frame_bgr, camera_view="LHS", confidence=None, model=None):
    """Run D-FINE on one BGR frame and return an annotated inspection result.

    `model` is a project's model from `project_model.active()`. None is the station's own.
    With a project's model, a photo is also NG when an expected part of this camera view was not found,
    or when the found parts belong to none of its frames. A photo of another camera view raises WrongViewError.
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        raise ValueError("No image detected.")
    conf = DEFAULT_CONFIDENCE if confidence is None else float(confidence)
    engine = model.engine if model else load_engine()
    detections = engine.predict(frame_bgr, confidence=conf)
    height, width = frame_bgr.shape[:2]
    shown = model.other_view(camera_view, detections, width, height) if model else None
    if shown:
        raise WrongViewError(str(camera_view).upper(), shown)
    check = model.check(camera_view, detections, width, height) if model else None
    not_found = check["not_found"] if check else []
    unknown = bool(check) and check["frame"] is None
    annotated = _draw(frame_bgr, detections, camera_view, not_found, check and (check["frame"] or "FRAME NOT RECOGNISED"), unknown)
    present = [item for item in detections if item["class"] == "Present"]
    missing = [item for item in detections if item["class"] == "Missing"]
    verdict = "NG" if missing or not_found or unknown or not detections else "OK"
    identified = [
        {
            "name": item["class_name"],
            "id": None,
            "status": item["class"],
            "source": "D-FINE",
            "score": round(float(item["confidence"]), 3),
        }
        for item in detections
    ] + [{"name": NOT_FOUND, "id": None, "status": "Missing", "source": "Expected parts", "score": None} for _place in not_found]
    counts = {
        "Present": len(present),
        "Missing": len(missing) + len(not_found),
        "Not Detected": 0 if detections else 1,
        "Part NA": 0,
        "RFQ Matched": 0,
        "Detections": len(detections),
    }
    present_parts = [{"name": item["class_name"], "confidence": item["confidence"]} for item in present]
    missing_parts = [{"name": item["class_name"], "confidence": item["confidence"]} for item in missing]
    missing_parts += [{"name": NOT_FOUND, "confidence": None} for _place in not_found]
    return {
        "annotated": annotated,
        "detections": detections,
        "identified_parts": identified,
        "checkpoint_results": [],
        "counts": counts,
        "verdict": verdict,
        "present_parts": present_parts,
        "missing_parts": missing_parts,
        "model_name": model.name if model else DFINE_WEIGHTS.name,
        "model_path": model.artifact if model else str(DFINE_WEIGHTS),
        "model_source": "project" if model else "station",
        "model_id": model.model_id if model else None,
        "expected_parts": {"checked": check is not None, "frame": check and check["frame"], "not_found": [place["box"] for place in not_found]} if model else None,
        "camera_view": camera_view,
        "confidence": conf,
    }


class _Engine:
    def __init__(self, model, device, names=CLASS_NAMES, size=INPUT_SIZE):
        self.model = model
        self.device = device
        self.names = names
        self.shape = (size, size) if isinstance(size, int) else tuple(size)  # Height and width

    def predict(self, frame_bgr, confidence):
        import torch
        from PIL import Image
        import torchvision.transforms as T

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        width, height = image.size
        tensor = T.Compose([T.Resize(self.shape), T.ToTensor()])(image)
        tensor = tensor.unsqueeze(0).to(self.device)
        orig_size = torch.tensor([[width, height]], device=self.device)
        with _LOCK:
            with torch.no_grad():
                labels, boxes, scores = self.model(tensor, orig_size)
        return _detections_from_output(labels[0], boxes[0], scores[0], width, height, confidence, self.names)


def build_engine(settings, weights, names, size):
    """An engine for another D-FINE checkpoint. The checkpoint may hold only plain data, no code."""
    import torch

    with _LOCK:
        cfg = _config(settings)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        return _engine(cfg, checkpoint, names, size)


def _config(path, **options):
    root = str(DFINE_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.core import YAMLConfig

    return YAMLConfig(str(path), **options)


def _build_engine():
    import torch

    cfg = _config(DFINE_CONFIG, resume=str(DFINE_WEIGHTS))
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    try:
        checkpoint = torch.load(str(DFINE_WEIGHTS), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(DFINE_WEIGHTS), map_location="cpu")
    return _engine(cfg, checkpoint, CLASS_NAMES, INPUT_SIZE)


def _engine(cfg, checkpoint, names, size):
    import torch
    import torch.nn as nn

    if isinstance(checkpoint, dict) and "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state = checkpoint["model"]
    else:
        raise DFineLoadError("D-FINE checkpoint does not contain model weights.")
    cfg.model.load_state_dict(state)

    class _Deploy(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            return self.postprocessor(outputs, orig_target_sizes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _Deploy().to(device).eval()
    return _Engine(model, device, names, size)


def _detections_from_output(labels, boxes, scores, width, height, confidence, names=CLASS_NAMES):
    detections = []
    label_list = labels.detach().cpu().tolist()
    box_list = boxes.detach().cpu().tolist()
    score_list = scores.detach().cpu().tolist()
    for class_id, box, score in zip(label_list, box_list, score_list):
        if float(score) < float(confidence):
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw <= 1 or bh <= 1 or width <= 0 or height <= 0:
            continue
        class_id = int(class_id)
        class_name = names.get(class_id, str(class_id))
        detections.append({
            "class_id": class_id,
            "class_name": class_name,
            "class": "Missing" if is_absent(class_name) else "Present",
            "confidence": float(score),
            "bbox": [
                ((x1 + x2) / 2.0) / float(width),
                ((y1 + y2) / 2.0) / float(height),
                bw / float(width),
                bh / float(height),
            ],
        })
    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return _nms(detections, NMS_IOU)


def _nms(detections, iou_thresh):
    kept = []
    for item in detections:
        if all(_iou(item["bbox"], other["bbox"]) < iou_thresh for other in kept):
            kept.append(item)
    return kept


def _iou(a, b):
    ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0
    ax2, ay2 = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0
    bx2, by2 = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _draw(frame_bgr, detections, camera_view, not_found=(), frame=None, unknown=False):
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]
    thickness = max(2, width // 500)
    for item in detections:
        cx, cy, bw, bh = item["bbox"]
        x1 = int((cx - bw / 2.0) * width)
        y1 = int((cy - bh / 2.0) * height)
        x2 = int((cx + bw / 2.0) * width)
        y2 = int((cy + bh / 2.0) * height)
        color = (0, 0, 220) if item["class"] == "Missing" else (0, 180, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        label = f"{item['class_name']} {item['confidence']:.2f}"
        cv2.putText(
            annotated, label, (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
        )
    for place in not_found:
        cx, cy, bw, bh = place["box"]
        x1, y1 = int((cx - bw / 2.0) * width), int((cy - bh / 2.0) * height)
        x2, y2 = int((cx + bw / 2.0) * width), int((cy + bh / 2.0) * height)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 220), thickness)
        cv2.line(annotated, (x1, y1), (x2, y2), (0, 0, 220), thickness)
        cv2.line(annotated, (x1, y2), (x2, y1), (0, 0, 220), thickness)
        cv2.putText(annotated, "NOT FOUND", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 220), 2, cv2.LINE_AA)
    missing = sum(1 for item in detections if item["class"] == "Missing")
    verdict_ok = bool(detections) and missing == 0 and not not_found and not unknown
    banner_color = (0, 200, 0) if verdict_ok else (0, 0, 220)
    banner = f"D-FINE {camera_view}{f' {frame}' if frame and not unknown else ''}: {len(detections)} box(es) | ABSENT {missing}" + (f" | NOT FOUND {len(not_found)}" if not_found else "") + (f" | {frame}" if unknown else "")
    right = 620
    if frame:
        right = max(right, 30 + cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0][0])
    cv2.rectangle(annotated, (10, 10), (min(width - 10, right), 55), (0, 0, 0), -1)
    cv2.rectangle(annotated, (10, 10), (min(width - 10, right), 55), banner_color, 2)
    cv2.putText(annotated, banner, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, banner_color, 2, cv2.LINE_AA)
    if not detections:
        cv2.putText(
            annotated, "No D-FINE detections at current confidence",
            (20, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA,
        )
    return annotated
