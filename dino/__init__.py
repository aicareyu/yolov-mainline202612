"""DINOv2 feature extraction for registered parts. Does not replace YOLO inspection."""

from dino.feature_extractor import DinoFeatureExtractor, extractor_status, get_extractor

__all__ = ["DinoFeatureExtractor", "get_extractor"]
