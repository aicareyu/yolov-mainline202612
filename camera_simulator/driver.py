"""One folder-backed camera. Loading an image does not run inspection."""

import time
from pathlib import Path

import cv2
import numpy as np


class FolderCamera:
    def __init__(self, spec, root):
        self.id = spec["id"]
        self.name = spec["name"]
        self.directory = spec["directory"]
        self.width = spec["width"]
        self.height = spec["height"]
        self.format = spec["format"]
        self.enabled = spec["enabled"]
        self.delay_ms = spec["delayMs"]
        self.trigger = spec["trigger"]
        self.root = Path(root)
        self.folder = self.root / self.directory

    def source_for(self, index):
        cycle_dir = self.folder / f"cycle_{int(index):03d}"
        if not cycle_dir.is_dir():
            return None
        suffixes = {self.format, "jpg", "jpeg", "png", "bmp"}
        files = sorted(
            path for path in cycle_dir.iterdir()
            if path.is_file() and path.suffix.lower().lstrip(".") in suffixes
        )
        return files[0] if files else None

    def load(self, index):
        """Return a capture record. The source file is left in place."""
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)
        if not self.enabled:
            return self._record(index, "disabled", error=f"{self.id} is disabled.")
        source = self.source_for(index)
        if source is None:
            return self._record(index, "missing", error=f"{self.id} has no image for cycle_{int(index):03d}.")
        relative = source.relative_to(self.root).as_posix()
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            return self._record(
                index, "invalid", source=source, relative=relative,
                error=f"{self.id} image could not be read.",
            )
        height, width = image.shape[:2]
        encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not encoded[0]:
            return self._record(
                index, "invalid", source=source, relative=relative,
                error=f"{self.id} image could not be encoded.",
            )
        return self._record(
            index, "captured", source=source, relative=relative,
            jpeg=encoded[1].tobytes(), width=width, height=height,
        )

    def _record(self, index, status, source=None, relative="", jpeg=None, width=0, height=0, error=None):
        return {
            "camera_id": self.id,
            "camera_name": self.name,
            "index": int(index),
            "status": status,
            "error": error,
            "source": source,
            "source_relative": relative,
            "jpeg": jpeg,
            "width": width,
            "height": height,
            "configured_width": self.width,
            "configured_height": self.height,
        }


def write_demo_frame(path, label):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return
    canvas = np.zeros((120, 160, 3), dtype=np.uint8)
    canvas[:] = (40, 70, 110)
    cv2.putText(canvas, label, (16, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)
