"""Single shared DINOv2 encoder. GPU if CUDA is available, else CPU.

Set DINO_MOCK=1 to use a deterministic local embedding (tests / offline).
"""

import hashlib
import os
import threading

import numpy as np

from dino.preprocessing import to_tensor

_LOCK = threading.Lock()
_SINGLETON = None

DEFAULT_MODEL = os.environ.get("DINO_MODEL", "vit_small_patch14_dinov2.lvd142m")
EMBED_DIM = 384


def _device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _l2_normalize(vec):
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(vec))
    if n < 1e-8:
        return vec
    return vec / n


def _mock_embed(crop_bgr):
    small = to_tensor(crop_bgr, size=32).tobytes()
    digest = hashlib.sha256(small).digest()
    raw = np.frombuffer((digest * ((EMBED_DIM // 32) + 1))[:EMBED_DIM], dtype=np.uint8)
    return _l2_normalize(raw.astype(np.float32) - 127.5)


class DinoFeatureExtractor:
    def __init__(self, model_name=DEFAULT_MODEL, use_mock=None):
        if use_mock is None:
            use_mock = os.environ.get("DINO_MOCK", "").strip().lower() in ("1", "true", "yes")
        self.model_name = model_name
        self.use_mock = use_mock
        self.device = "cpu"
        self.model = None
        self.dim = EMBED_DIM
        if not use_mock:
            self._load()

    def _load(self):
        import torch
        import timm
        self.device = _device()
        self.model = timm.create_model(self.model_name, pretrained=True, num_classes=0)
        self.model.eval()
        self.model.to(self.device)
        self.dim = int(getattr(self.model, "num_features", EMBED_DIM) or EMBED_DIM)

    def embed_crop(self, crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0:
            raise ValueError("Empty crop")
        if self.use_mock or self.model is None:
            return _mock_embed(crop_bgr)
        import torch
        tensor = to_tensor(crop_bgr, size=224)
        x = torch.from_numpy(tensor).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(x)
        vec = feat.detach().float().cpu().numpy().reshape(-1)
        return _l2_normalize(vec)

    def embed_image_box(self, image_bgr, xyxy):
        from dino.preprocessing import crop_xyxy
        crop = crop_xyxy(image_bgr, xyxy)
        if crop is None:
            raise ValueError("Invalid bounding box")
        return self.embed_crop(crop), crop


def extractor_status():
    mock_env = os.environ.get("DINO_MOCK", "").strip().lower() in ("1", "true", "yes")
    info = {
        "loaded": False,
        "mock": mock_env,
        "model": DEFAULT_MODEL,
        "device": _device(),
        "dim": EMBED_DIM,
        "name": "DINOv2",
    }
    with _LOCK:
        if _SINGLETON is not None:
            info["loaded"] = True
            info["mock"] = bool(_SINGLETON.use_mock)
            info["model"] = _SINGLETON.model_name
            info["device"] = _SINGLETON.device
            info["dim"] = int(_SINGLETON.dim)
    return info


def get_extractor():
    global _SINGLETON
    with _LOCK:
        if _SINGLETON is None:
            try:
                _SINGLETON = DinoFeatureExtractor()
            except Exception as e:
                print(f"DINOv2 load failed ({e}); using local embeddings until weights are available.")
                _SINGLETON = DinoFeatureExtractor(use_mock=True)
        return _SINGLETON
