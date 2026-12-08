"""Feature extraction and clearly-labelled FLC estimators."""

from __future__ import annotations

from collections import Counter
from math import pi, sqrt
from typing import Any

import cv2
import numpy as np


CLASS_ORDER = ("fine", "coarse", "touching", "unsure")


def safe_percent(numerator: float, denominator: float) -> float | None:
    """Return a percentage or ``None`` when the quantity is undefined."""
    return 100.0 * numerator / denominator if denominator > 0 else None


def mask_features(mask: np.ndarray) -> dict[str, float | int | None]:
    """Extract shape features from one binary *segmentation* mask.

    Contours across all disconnected components are aggregated.  This is more
    appropriate than pretending a fragmented SAM3 result is a single contour.
    """
    binary = np.ascontiguousarray(mask.astype(np.uint8))
    area = int(binary.sum())
    if area == 0:
        return {
            "mask_area_pixels": 0,
            "perimeter_pixels": 0.0,
            "mask_bbox_width_pixels": 0,
            "mask_bbox_height_pixels": 0,
            "aspect_ratio": None,
            "solidity": None,
            "extent_fill_ratio": None,
            "equivalent_diameter_pixels": 0.0,
            "circularity": None,
            "component_count": 0,
        }

    ys, xs = np.where(binary)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    width, height = x_max - x_min + 1, y_max - y_min + 1
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = float(sum(cv2.arcLength(contour, True) for contour in contours))
    contour_points = np.vstack(contours) if contours else np.empty((0, 1, 2), dtype=np.int32)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour_points))) if len(contour_points) >= 3 else 0.0
    return {
        "mask_area_pixels": area,
        "perimeter_pixels": perimeter,
        "mask_bbox_width_pixels": width,
        "mask_bbox_height_pixels": height,
        "aspect_ratio": float(max(width, height) / min(width, height)) if min(width, height) else None,
        "solidity": float(area / hull_area) if hull_area > 0 else None,
        "extent_fill_ratio": float(area / (width * height)) if width * height else None,
        "equivalent_diameter_pixels": float(sqrt(4.0 * area / pi)),
        "circularity": float(4.0 * pi * area / (perimeter * perimeter)) if perimeter > 0 else None,
        "component_count": len(contours),
    }


def refine_mask(mask: np.ndarray, *, min_component_pixels: int, fill_holes: bool) -> np.ndarray:
    """Remove tiny islands and optionally fill interior holes using OpenCV."""
    binary = np.ascontiguousarray(mask.astype(np.uint8))
    if binary.size == 0 or not binary.any():
        return binary.astype(bool)
    if min_component_pixels > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        filtered = np.zeros_like(binary)
        for label in range(1, count):
            if int(stats[label, cv2.CC_STAT_AREA]) >= min_component_pixels:
                filtered[labels == label] = 1
        binary = filtered
    if fill_holes and binary.any():
        height, width = binary.shape
        flood = binary.copy()
        flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
        cv2.floodFill(flood, flood_mask, (0, 0), 1)
        binary[flood == 0] = 1
    return binary.astype(bool)


def class_union_masks(records: list[dict[str, Any]], image_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Construct same-class unions so intra-class pixel overlaps count once."""
    masks = {label: np.zeros(image_shape, dtype=bool) for label in CLASS_ORDER}
    for record in records:
        if record["status"] == "success":
            masks[record["class_label"]] |= record["mask"]
    return masks


def primary_exclusive_areas(class_masks: dict[str, np.ndarray]) -> tuple[Counter, int, int]:
    """Return per-class areas after excluding fine/coarse shared pixels.

    Overlap is retained in the overall foreground-union value but excluded from
    both primary-class areas. This avoids arbitrarily assigning cross-class
    pixels to a label not supported by the annotations.
    """
    fine = class_masks["fine"]
    coarse = class_masks["coarse"]
    cross_class_overlap = fine & coarse
    areas = Counter({label: int(mask.sum()) for label, mask in class_masks.items()})
    areas["fine"] = int((fine & ~cross_class_overlap).sum())
    areas["coarse"] = int((coarse & ~cross_class_overlap).sum())
    foreground = np.zeros_like(fine, dtype=bool)
    for mask in class_masks.values():
        foreground |= mask
    return areas, int(cross_class_overlap.sum()), int(foreground.sum())


def estimate_flc(
    class_counts: Counter,
    class_areas: Counter,
    *,
    unsure_to_fine_fraction: float,
    touching_to_fine_fraction: float,
    prefix: str,
) -> dict[str, float | int | None]:
    """Calculate primary and ambiguity-adjusted FLC from generic counts/areas."""
    for value, label in ((unsure_to_fine_fraction, "unsure_to_fine_fraction"), (touching_to_fine_fraction, "touching_to_fine_fraction")):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{label} must be in [0, 1]")
    fine_count, coarse_count = int(class_counts["fine"]), int(class_counts["coarse"])
    fine_area, coarse_area = float(class_areas["fine"]), float(class_areas["coarse"])
    unsure_count, touching_count = int(class_counts["unsure"]), int(class_counts["touching"])
    unsure_area, touching_area = float(class_areas["unsure"]), float(class_areas["touching"])

    adjusted_fine_count = fine_count + unsure_to_fine_fraction * unsure_count + touching_to_fine_fraction * touching_count
    adjusted_coarse_count = coarse_count + (1.0 - unsure_to_fine_fraction) * unsure_count + (1.0 - touching_to_fine_fraction) * touching_count
    adjusted_fine_area = fine_area + unsure_to_fine_fraction * unsure_area + touching_to_fine_fraction * touching_area
    adjusted_coarse_area = coarse_area + (1.0 - unsure_to_fine_fraction) * unsure_area + (1.0 - touching_to_fine_fraction) * touching_area
    return {
        f"{prefix}_fine_count": fine_count,
        f"{prefix}_coarse_count": coarse_count,
        f"{prefix}_touching_count": touching_count,
        f"{prefix}_unsure_count": unsure_count,
        f"{prefix}_fine_area_pixels": fine_area,
        f"{prefix}_coarse_area_pixels": coarse_area,
        f"{prefix}_touching_area_pixels": touching_area,
        f"{prefix}_unsure_area_pixels": unsure_area,
        f"{prefix}_count_flc_percent": safe_percent(fine_count, fine_count + coarse_count),
        f"{prefix}_area_flc_percent": safe_percent(fine_area, fine_area + coarse_area),
        f"{prefix}_uncertainty_adjusted_count_flc_percent": safe_percent(adjusted_fine_count, adjusted_fine_count + adjusted_coarse_count),
        f"{prefix}_uncertainty_adjusted_area_flc_percent": safe_percent(adjusted_fine_area, adjusted_fine_area + adjusted_coarse_area),
    }
