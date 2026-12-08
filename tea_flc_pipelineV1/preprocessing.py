"""Image and COCO dataset loading utilities for the tea FLC pipeline."""

from pathlib import Path
from typing import Any
import json

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


def load_coco(annotation_file: Path) -> dict[str, Any]:
    """Load and minimally validate a COCO annotations JSON file."""
    annotation_file = Path(annotation_file)
    if not annotation_file.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {annotation_file}")

    with annotation_file.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    required = {"images", "annotations", "categories"}
    missing = required - set(coco)
    if missing:
        raise ValueError(f"Invalid COCO JSON; missing keys: {sorted(missing)}")

    return coco


def build_coco_indices(coco: dict[str, Any]):
    """Return image/category dictionaries and annotations grouped by image ID."""
    images = {int(x["id"]): x for x in coco["images"]}
    categories = {int(x["id"]): x["name"] for x in coco["categories"]}

    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        image_id = int(ann["image_id"])
        annotations_by_image.setdefault(image_id, []).append(ann)

    return images, categories, annotations_by_image


def resolve_image_path(image_dir: Path, file_name: str) -> Path:
    """Resolve COCO file_name under image_dir, including nested relative paths."""
    image_dir = Path(image_dir)
    candidate = image_dir / file_name
    if candidate.is_file():
        return candidate

    # Some exports store only a basename or a path relative to another folder.
    basename_candidate = image_dir / Path(file_name).name
    if basename_candidate.is_file():
        return basename_candidate

    return candidate


def load_rgb_image(
    image_path: Path,
    *,
    autocontrast: bool = False,
    contrast_factor: float = 1.0,
    sharpness_factor: float = 1.0,
) -> tuple[Image.Image, np.ndarray]:
    """
    Load an RGB image.

    Enhancement is deliberately opt-in. Keep it disabled initially so the
    model sees the same image distribution as the COCO annotations.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")

    if autocontrast:
        image = ImageOps.autocontrast(image)

    if contrast_factor != 1.0:
        image = ImageEnhance.Contrast(image).enhance(contrast_factor)

    if sharpness_factor != 1.0:
        image = ImageEnhance.Sharpness(image).enhance(sharpness_factor)

    return image, np.asarray(image, dtype=np.uint8)


def coco_bbox_to_xyxy(bbox, image_size):
    """Convert COCO [x, y, width, height] to clamped [x1, y1, x2, y2]."""
    if len(bbox) != 4:
        raise ValueError(f"Expected COCO bbox [x,y,w,h], received: {bbox}")

    x, y, w, h = map(float, bbox)
    image_width, image_height = image_size

    x1 = max(0.0, min(x, image_width - 1.0))
    y1 = max(0.0, min(y, image_height - 1.0))
    x2 = max(x1 + 1.0, min(x + w, float(image_width)))
    y2 = max(y1 + 1.0, min(y + h, float(image_height)))

    return [x1, y1, x2, y2]


def scale_box(box, scale: float, image_size):
    """Scale a box about its centre; 1.0 leaves the box unchanged."""
    x1, y1, x2, y2 = map(float, box)
    image_width, image_height = image_size

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half_w = max(0.5, (x2 - x1) * scale / 2.0)
    half_h = max(0.5, (y2 - y1) * scale / 2.0)

    nx1 = max(0.0, cx - half_w)
    ny1 = max(0.0, cy - half_h)
    nx2 = min(float(image_width), cx + half_w)
    ny2 = min(float(image_height), cy + half_h)

    return [nx1, ny1, nx2, ny2]
