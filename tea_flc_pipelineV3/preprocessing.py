"""COCO loading, sampling, image loading, and bounding-box utilities."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


PRIMARY_CLASSES = ("fine", "coarse")
AMBIGUOUS_CLASSES = ("touching", "unsure")
VALID_CLASSES = set(PRIMARY_CLASSES + AMBIGUOUS_CLASSES)


def load_coco(annotation_file: Path) -> dict[str, Any]:
    """Load a COCO file and validate the fields this experiment requires."""
    annotation_file = Path(annotation_file).expanduser().resolve()
    if not annotation_file.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {annotation_file}")

    with annotation_file.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    required = {"images", "annotations", "categories"}
    missing = required.difference(coco)
    if missing:
        raise ValueError(f"Invalid COCO JSON: missing {sorted(missing)}")
    if not isinstance(coco["images"], list) or not isinstance(coco["annotations"], list):
        raise ValueError("COCO 'images' and 'annotations' must be lists")
    return coco


def build_indices(coco: dict[str, Any]) -> tuple[dict[int, dict], dict[int, str], dict[int, list[dict]]]:
    """Build stable image, category, and annotation-by-image lookups."""
    images = {int(image["id"]): image for image in coco["images"]}
    categories = {int(category["id"]): str(category["name"]).strip().lower() for category in coco["categories"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    for image_annotations in annotations_by_image.values():
        image_annotations.sort(key=lambda annotation: int(annotation.get("id", -1)))
    return images, categories, dict(annotations_by_image)


def resolve_image_path(image_dir: Path, file_name: str) -> Path:
    """Resolve a COCO filename without ever searching outside ``image_dir``."""
    image_dir = Path(image_dir).expanduser().resolve()
    relative = Path(str(file_name))
    candidate = image_dir / relative
    if candidate.is_file():
        return candidate
    basename_candidate = image_dir / relative.name
    return basename_candidate if basename_candidate.is_file() else candidate


def select_reproducible_sample(
    images: dict[int, dict],
    categories: dict[int, str],
    annotations_by_image: dict[int, list[dict]],
    image_dir: Path,
    *,
    sample_size: int,
    seed: int,
    primary_only: bool = True,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Choose a deterministic simple-random sample of existing primary-labelled images.

    Eligibility deliberately does *not* attempt to decode an image. A file that
    exists but cannot be read remains in the selected sample and is consequently
    reported as an unreadable-image exclusion instead of being silently replaced.
    """
    eligible: list[int] = []
    inventory: list[dict[str, Any]] = []
    for image_id in sorted(images):
        image = images[image_id]
        annotations = annotations_by_image.get(image_id, [])
        has_primary_annotation = any(
            categories.get(int(annotation.get("category_id", -1))) in PRIMARY_CLASSES
            for annotation in annotations
        )
        path = resolve_image_path(image_dir, image.get("file_name", ""))
        eligible_now = path.is_file() and (has_primary_annotation or not primary_only)
        inventory.append(
            {
                "image_id": image_id,
                "file_name": image.get("file_name", ""),
                "resolved_image_path": str(path),
                "has_primary_annotation": has_primary_annotation,
                "image_file_exists": path.is_file(),
                "primary_only_sampling": primary_only,
                "eligible": eligible_now,
            }
        )
        if eligible_now:
            eligible.append(image_id)

    rng = random.Random(seed)
    selected = rng.sample(eligible, k=min(sample_size, len(eligible)))
    selected.sort()
    selected_set = set(selected)
    for row in inventory:
        row["selected"] = row["image_id"] in selected_set
    return selected, inventory


def load_rgb_image(
    image_path: Path,
    *,
    autocontrast: bool = False,
    contrast_factor: float = 1.0,
    sharpness_factor: float = 1.0,
) -> tuple[Image.Image, np.ndarray]:
    """Decode an image to RGB, applying explicitly configured enhancements only."""
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    if autocontrast:
        image = ImageOps.autocontrast(image)
    if contrast_factor != 1.0:
        image = ImageEnhance.Contrast(image).enhance(contrast_factor)
    if sharpness_factor != 1.0:
        image = ImageEnhance.Sharpness(image).enhance(sharpness_factor)
    return image, np.asarray(image, dtype=np.uint8)


def clip_coco_bbox(bbox: Any, image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Clip a COCO ``[x, y, width, height]`` box to image bounds.

    Degenerate or malformed boxes remain zero-area after clipping.  This avoids
    the V1 behaviour of artificially making invalid boxes one pixel wide/high.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Expected COCO bbox [x, y, width, height], received {bbox!r}")
    x, y, width, height = (float(value) for value in bbox)
    image_width, image_height = image_size
    if not np.isfinite([x, y, width, height]).all():
        raise ValueError(f"Non-finite COCO bbox: {bbox!r}")
    x2 = x + max(0.0, width)
    y2 = y + max(0.0, height)
    x1_clipped = min(max(x, 0.0), float(image_width))
    y1_clipped = min(max(y, 0.0), float(image_height))
    x2_clipped = min(max(x2, 0.0), float(image_width))
    y2_clipped = min(max(y2, 0.0), float(image_height))
    return x1_clipped, y1_clipped, max(x1_clipped, x2_clipped), max(y1_clipped, y2_clipped)


def bbox_area_xyxy(box: tuple[float, float, float, float] | list[float]) -> float:
    """Area of a clipped XYXY box, returning zero for a degenerate box."""
    x1, y1, x2, y2 = (float(value) for value in box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def scale_box(box: tuple[float, float, float, float], scale: float, image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Scale a valid XYXY prompt box about its centre, then clip it to the image."""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return box
    image_width, image_height = image_size
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_width, half_height = (x2 - x1) * scale / 2.0, (y2 - y1) * scale / 2.0
    return (
        min(max(center_x - half_width, 0.0), float(image_width)),
        min(max(center_y - half_height, 0.0), float(image_height)),
        min(max(center_x + half_width, 0.0), float(image_width)),
        min(max(center_y + half_height, 0.0), float(image_height)),
    )
