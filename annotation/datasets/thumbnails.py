"""Small previews, made on first use and kept outside the project folder.

They can be rebuilt at any time, so project copies, packages, and backups leave them out.
"""

import io
import json
import os
import uuid

from PIL import Image, ImageDraw

from annotation.datasets.manage import reading
from annotation.store import AnnotationError, _require_image, contained_path
from project_mgmt.storage import projects_root

SIZE = 320
CROP, CROP_COLUMNS, MAX_CROPS = 160, 3, 24


def thumbnail(folder, project_id, image_id):
    with reading(folder) as connection:
        image = dict(_require_image(connection, project_id, image_id))
    cache = projects_root() / "_thumbnails" / uuid.UUID(project_id).hex
    target = cache / f"{image['checksum'][:40]}.jpg"
    if target.is_file():
        return target
    source = contained_path(folder, image["relative_image_path"])
    if not source.is_file():
        raise AnnotationError("Image file is missing.", 404)
    cache.mkdir(parents=True, exist_ok=True)
    temporary = cache / f".{uuid.uuid4().hex}.tmp"
    try:
        with Image.open(source) as opened:
            opened.draft("RGB", (SIZE * 2, SIZE * 2))  # Lets JPEG files decode at reduced size.
            # Boxes use the stored pixel order, so EXIF rotation is not applied here either.
            small = opened.convert("RGB")
            small.thumbnail((SIZE, SIZE))
            small.save(temporary, format="JPEG", quality=80)
        os.replace(temporary, target)
    except OSError as exc:
        raise AnnotationError("Image file could not be read.", 422) from exc
    finally:
        temporary.unlink(missing_ok=True)
    return target


def close_ups(folder, project_id, image_id, annotation_ids):
    """One JPEG with a close-up of each annotation, three in a row, in the given order.

    Parts can be 40 pixels wide in a 5 megapixel photo, so a small preview does not show them.
    """
    wanted = [key for key in annotation_ids if key]
    if not 0 < len(wanted) <= MAX_CROPS:
        raise AnnotationError(f"Choose 1 to {MAX_CROPS} annotations.", 400)
    with reading(folder) as connection:
        image = dict(_require_image(connection, project_id, image_id))
        rows = {row["annotation_id"]: row for row in connection.execute(
            f"SELECT * FROM annotations WHERE image_id = ? AND annotation_id IN ({','.join('?' * len(wanted))})", (image_id, *wanted))}
    source = contained_path(folder, image["relative_image_path"])
    if not source.is_file():
        raise AnnotationError("Image file is missing.", 404)
    sheet = Image.new("RGB", (CROP * CROP_COLUMNS, CROP * -(-len(wanted) // CROP_COLUMNS)), "#eef3f9")
    try:
        with Image.open(source) as opened:
            photo = opened.convert("RGB")
    except OSError as exc:
        raise AnnotationError("Image file could not be read.", 422) from exc
    for index, key in enumerate(wanted):
        row = rows.get(key)
        if not row:
            continue  # Deleted meanwhile. Its place stays empty, so the others keep theirs.
        width, height = row["bbox_width"] * photo.width, row["bbox_height"] * photo.height
        side = max(width, height, 16) * 1.7
        left, top = row["bbox_cx"] * photo.width - side / 2, row["bbox_cy"] * photo.height - side / 2
        cell = photo.crop((round(left), round(top), round(left + side), round(top + side))).resize((CROP, CROP))
        points = json.loads(row["polygon_json"]) if row["polygon_json"] else [
            (row["bbox_cx"] + x * row["bbox_width"], row["bbox_cy"] + y * row["bbox_height"]) for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
        outline = [((x * photo.width - left) * CROP / side, (y * photo.height - top) * CROP / side) for x, y in points]
        ImageDraw.Draw(cell).line([*outline, outline[0]], fill="#ffd400", width=2)
        sheet.paste(cell, (index % CROP_COLUMNS * CROP, index // CROP_COLUMNS * CROP))
    target = io.BytesIO()
    sheet.save(target, format="JPEG", quality=85)
    target.seek(0)
    return target
