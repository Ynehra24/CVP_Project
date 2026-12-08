"""COCO loading (single or multi-split), deduplication, sampling, and box utilities."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


PRIMARY_CLASSES = ("fine", "coarse")
AMBIGUOUS_CLASSES = ("touching", "unsure")
VALID_CLASSES = set(PRIMARY_CLASSES + AMBIGUOUS_CLASSES)

_ROBOFLOW_HASH_RE = re.compile(r"\.rf\.[0-9a-fA-F]+(\.[^.]+)$")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for an input file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_coco(annotation_file: Path) -> dict[str, Any]:
    """Load a single COCO file and validate the fields this experiment requires."""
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


def load_coco_sources(
    sources: Sequence[tuple[str, Path, Path]],
) -> tuple[dict[int, dict[str, Any]], dict[int, str], dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Load one or more ``(split_name, annotation_file, image_dir)`` sources.

    Roboflow exports reset ``image["id"]`` and ``annotation["id"]`` to 0 in
    every split.  This loader assigns globally unique sequential integer IDs
    while retaining ``source_split``, ``source_image_id``,
    ``source_annotation_id``, and ``image_dir`` on every record.
    """
    images: dict[int, dict[str, Any]] = {}
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    name_to_cat_id: dict[str, int] = {}
    categories: dict[int, str] = {}
    source_records: list[dict[str, Any]] = []

    next_image_id = 0
    next_annotation_id = 0

    for split_name, annotation_file, image_dir in sources:
        ann_path = Path(annotation_file).expanduser().resolve()
        img_dir = Path(image_dir).expanduser().resolve()
        if not img_dir.is_dir():
            raise NotADirectoryError(f"Image directory not found for split '{split_name}': {img_dir}")
        coco = load_coco(ann_path)

        local_cat_map: dict[int, int] = {}
        for category in coco["categories"]:
            cat_name = str(category["name"]).strip().lower()
            if cat_name not in name_to_cat_id:
                new_cat_id = len(name_to_cat_id)
                name_to_cat_id[cat_name] = new_cat_id
                categories[new_cat_id] = cat_name
            local_cat_map[int(category["id"])] = name_to_cat_id[cat_name]

        local_image_map: dict[int, int] = {}
        for image in sorted(coco["images"], key=lambda item: int(item["id"])):
            old_img_id = int(image["id"])
            global_img_id = next_image_id
            next_image_id += 1
            local_image_map[old_img_id] = global_img_id
            images[global_img_id] = {
                **image,
                "id": global_img_id,
                "source_split": split_name,
                "source_image_id": old_img_id,
                "image_dir": str(img_dir),
            }

        split_annotations = sorted(coco["annotations"], key=lambda item: int(item.get("id", -1)))
        for annotation in split_annotations:
            old_img_id = int(annotation["image_id"])
            if old_img_id not in local_image_map:
                continue
            global_img_id = local_image_map[old_img_id]
            old_ann_id = int(annotation.get("id", -1))
            global_ann_id = next_annotation_id
            next_annotation_id += 1
            old_cat_id = int(annotation.get("category_id", -1))
            annotations_by_image[global_img_id].append(
                {
                    **annotation,
                    "id": global_ann_id,
                    "image_id": global_img_id,
                    "category_id": local_cat_map.get(old_cat_id, -1),
                    "source_split": split_name,
                    "source_annotation_id": old_ann_id,
                }
            )

        source_records.append(
            {
                "split": split_name,
                "annotation_file": str(ann_path),
                "annotation_sha256": sha256_file(ann_path),
                "image_dir": str(img_dir),
                "image_count": len(coco["images"]),
                "annotation_count": len(coco["annotations"]),
            }
        )

    for image_annotations in annotations_by_image.values():
        image_annotations.sort(key=lambda annotation: int(annotation["id"]))

    return images, categories, dict(annotations_by_image), source_records


def roboflow_base_stem(file_name: str) -> str:
    """Strip Roboflow ``.rf.<hash>`` suffix to detect augmented copies."""
    name = Path(str(file_name)).name
    return _ROBOFLOW_HASH_RE.sub(r"\1", name)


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
    images: dict[int, dict[str, Any]],
    categories: dict[int, str],
    annotations_by_image: dict[int, list[dict[str, Any]]],
    *,
    sample_size: int | None,
    seed: int,
    primary_only: bool = True,
    deduplicate_roboflow: bool = False,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Choose a deterministic sample of eligible images.

    When ``sample_size`` is ``None`` or ``<= 0``, every eligible image is
    selected.  When ``deduplicate_roboflow`` is True, only the first image per
    Roboflow base stem (sorted by global ``image_id``) is eligible.
    """
    eligible: list[int] = []
    inventory: list[dict[str, Any]] = []
    seen_stems: set[tuple[str, str]] = set()

    for image_id in sorted(images):
        image = images[image_id]
        split_name = str(image.get("source_split", "default"))
        image_dir = Path(image["image_dir"])
        file_name = str(image.get("file_name", ""))
        annotations = annotations_by_image.get(image_id, [])
        has_primary_annotation = any(
            categories.get(int(annotation.get("category_id", -1))) in PRIMARY_CLASSES
            for annotation in annotations
        )
        path = resolve_image_path(image_dir, file_name)
        stem_key = (split_name, roboflow_base_stem(file_name))
        is_duplicate = deduplicate_roboflow and (stem_key in seen_stems)
        eligible_now = path.is_file() and (has_primary_annotation or not primary_only) and not is_duplicate
        if eligible_now:
            seen_stems.add(stem_key)
            eligible.append(image_id)

        inventory.append(
            {
                "image_id": image_id,
                "source_split": split_name,
                "source_image_id": image.get("source_image_id", image_id),
                "file_name": file_name,
                "base_stem": stem_key[1],
                "resolved_image_path": str(path),
                "has_primary_annotation": has_primary_annotation,
                "image_file_exists": path.is_file(),
                "primary_only_sampling": primary_only,
                "deduplicated_out": is_duplicate,
                "eligible": eligible_now,
            }
        )

    if sample_size is None or sample_size <= 0 or sample_size >= len(eligible):
        selected = list(eligible)
    else:
        rng = random.Random(seed)
        selected = rng.sample(eligible, k=sample_size)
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
    """Clip a COCO ``[x, y, width, height]`` box to image bounds."""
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
