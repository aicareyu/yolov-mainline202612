"""Experimental Florence-2 module for new-part feasibility testing.

This package is independent of production YOLO + ROI inspection.
"""

from florence2.config_loader import is_enabled, load_florence_config
from florence2.service import Florence2Service, get_service, reset_service

__all__ = [
    "Florence2Service",
    "get_service",
    "reset_service",
    "is_enabled",
    "load_florence_config",
]
