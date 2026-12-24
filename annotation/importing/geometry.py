"""Box, polygon, and mask conversion. Bad geometry raises GeometryError with a reason."""

import math

import numpy as np
from PIL import Image, ImageDraw

EDGE_TOLERANCE = 1.0  # Pixels. Exporters round coordinates by up to this much.


class GeometryError(ValueError):
    pass


def _numbers(values):
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise GeometryError("coordinates are not numbers")
        number = float(value)
        if not math.isfinite(number):
            raise GeometryError("coordinates are not finite")
        out.append(number)
    return out


def corner_box(left, top, right, bottom, width, height):
    """Clip rounding overflow of up to one pixel. Returns (normalized box, clipped)."""
    left, top, right, bottom = _numbers((left, top, right, bottom))
    if right <= left or bottom <= top:
        raise GeometryError("box width and height must be greater than 0")
    if (
        left < -EDGE_TOLERANCE or top < -EDGE_TOLERANCE
        or right > width + EDGE_TOLERANCE or bottom > height + EDGE_TOLERANCE
    ):
        raise GeometryError("box extends outside the image")
    x1, y1, x2, y2 = max(0.0, left), max(0.0, top), min(float(width), right), min(float(height), bottom)
    if x2 <= x1 or y2 <= y1:
        raise GeometryError("box is outside the image")
    clipped = max(abs(x1 - left), abs(y1 - top), abs(x2 - right), abs(y2 - bottom)) > 0.01
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height), clipped


def coco_box(value, width, height):
    if not isinstance(value, list) or len(value) != 4:
        raise GeometryError("box does not have four values")
    left, top, box_width, box_height = _numbers(value)
    return corner_box(left, top, left + box_width, top + box_height, width, height)


def pixel_polygon(flat, width, height):
    """Turn [x1, y1, x2, y2, ...] into clipped pixel points."""
    if not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2:
        raise GeometryError("polygon needs at least three points")
    values = _numbers(flat)
    points = []
    for x, y in zip(values[::2], values[1::2]):
        if not (-EDGE_TOLERANCE <= x <= width + EDGE_TOLERANCE and -EDGE_TOLERANCE <= y <= height + EDGE_TOLERANCE):
            raise GeometryError("polygon extends outside the image")
        points.append([min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height))])
    area = sum(
        points[i][0] * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * points[i][1]
        for i in range(len(points))
    )
    if abs(area) / 2 <= 0:
        raise GeometryError("polygon has no area")
    return points


def polygons_box(polygons, width, height):
    xs = [point[0] for polygon in polygons for point in polygon]
    ys = [point[1] for polygon in polygons for point in polygon]
    return corner_box(min(xs), min(ys), max(xs), max(ys), width, height)[0]


def rle_counts(value, width, height):
    """Read compressed or uncompressed COCO RLE as run lengths covering the whole image."""
    if not isinstance(value, dict) or value.get("size") != [height, width]:
        raise GeometryError("mask size does not match the image")
    counts = value.get("counts")
    if isinstance(counts, str):
        counts = _unpack(counts)
    if not isinstance(counts, list) or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in counts
    ):
        raise GeometryError("mask runs are not valid")
    if sum(counts) != width * height:
        raise GeometryError("mask runs do not cover the image")
    if sum(counts[1::2]) == 0:
        raise GeometryError("mask is empty")
    return counts


def _unpack(text):
    """COCO's compressed counts: 5 bits per character, delta coded after the third run."""
    counts = []
    position = 0
    while position < len(text):
        value = 0
        shift = 0
        while True:
            if position >= len(text) or shift > 35:
                raise GeometryError("mask runs are not valid")
            code = ord(text[position]) - 48
            if not 0 <= code < 64:
                raise GeometryError("mask runs are not valid")
            position += 1
            value |= (code & 0x1F) << shift
            shift += 5
            if not code & 0x20:
                if code & 0x10:
                    value |= -1 << shift
                break
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def rle_mask(counts, width, height):
    """Column-major COCO runs to a height x width array of 0 and 1."""
    values = np.zeros(len(counts), dtype=np.uint8)
    values[1::2] = 1
    return np.repeat(values, counts).reshape((height, width), order="F")


def mask_box(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    height, width = mask.shape
    return corner_box(int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1, width, height)[0]


def polygons_mask(polygons, width, height):
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in polygons:
        draw.polygon([tuple(point) for point in polygon], fill=1)
    return np.asarray(canvas)
