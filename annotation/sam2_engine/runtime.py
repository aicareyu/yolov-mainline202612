"""Build and run the official SAM 2.1 image predictor.

Imported only when a segmentation request loads the checkpoint.
"""

import contextlib
import hashlib

import numpy as np

CHECKPOINT_NAME = "sam2.1_hiera_base_plus.pt"
MODEL_VERSION = "sam2.1_hiera_base_plus"
CONFIG_NAME = "configs/sam2.1/sam2.1_hiera_b+.yaml"
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt"


class OfficialPredictor:
    """Thin wrapper around facebookresearch/sam2. The checkpoint stays on disk."""

    def __init__(self, checkpoint, device):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = device
        model = build_sam2(CONFIG_NAME, str(checkpoint), device=device)
        self.predictor = SAM2ImagePredictor(model)
        self._torch = torch
        self._image_key = None

    def predict(self, image_rgb, prompts):
        import torch

        # Reading the image takes most of the time. Further points on the same image reuse it.
        key = (image_rgb.shape, hashlib.sha1(np.ascontiguousarray(image_rgb)).digest())
        if key != self._image_key:
            self._image_key = None
            self.predictor.set_image(image_rgb)
            self._image_key = key
        kwargs = {"multimask_output": True}
        points = []
        labels = []
        for point in prompts.get("positive_points") or []:
            points.append([float(point["x"]), float(point["y"])])
            labels.append(1)
        for point in prompts.get("negative_points") or []:
            points.append([float(point["x"]), float(point["y"])])
            labels.append(0)
        if points:
            kwargs["point_coords"] = np.asarray(points, dtype=np.float32)
            kwargs["point_labels"] = np.asarray(labels, dtype=np.int32)
        box = prompts.get("box")
        if box:
            kwargs["box"] = np.asarray(
                [float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])],
                dtype=np.float32,
            )
        with torch.inference_mode():
            if self.device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    masks, scores, _logits = self.predictor.predict(**kwargs)
            else:
                masks, scores, _logits = self.predictor.predict(**kwargs)
        return masks, scores

    # For annotation from samples, see annotation/autolabel/teach.py -------
    def embed(self, crops):
        """One feature map per picture. All pictures have the same size."""
        with self._running():
            self._image_key = None  # The predictor holds one set of pictures at a time.
            self.predictor.set_image_batch(crops)
            return self.predictor._features["image_embed"].float()

    def outlines(self, crops, boxes):
        """The possible masks for one box (x1, y1, x2, y2) on each picture."""
        with self._running():
            self._image_key = None
            self.predictor.set_image_batch(crops)
            masks, _scores, _logits = self.predictor.predict_batch(
                box_batch=[np.asarray([box], dtype=np.float32) for box in boxes], multimask_output=True)
        return [mask.reshape(-1, *mask.shape[-2:]) for mask in masks]

    @contextlib.contextmanager
    def _running(self):
        torch = self._torch
        with torch.inference_mode(), torch.autocast("cuda", torch.float16, enabled=self.device == "cuda"):
            yield
