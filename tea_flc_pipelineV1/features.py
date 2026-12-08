"""Particle feature extraction and FLC-style estimation."""

from collections import Counter, defaultdict
import numpy as np


PRIMARY_CLASSES = ("fine", "coarse")
OTHER_CLASSES = ("touching", "unsure")


def mask_features(mask: np.ndarray) -> dict:
    """Extract simple shape and area features from one binary mask."""
    mask = mask.astype(bool)
    area = int(mask.sum())

    if area == 0:
        return {
            "area_pixels": 0,
            "perimeter_pixels": 0,
            "bbox_width_pixels": 0,
            "bbox_height_pixels": 0,
            "aspect_ratio": 0.0,
            "fill_ratio": 0.0,
        }

    ys, xs = np.where(mask)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    width = x_max - x_min + 1
    height = y_max - y_min + 1

    # 4-neighbour boundary approximation.
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    centre = padded[1:-1, 1:-1]
    neighbours = (
        padded[:-2, 1:-1] &
        padded[2:, 1:-1] &
        padded[1:-1, :-2] &
        padded[1:-1, 2:]
    )
    perimeter = int(np.logical_and(centre, ~neighbours).sum())

    return {
        "area_pixels": area,
        "perimeter_pixels": perimeter,
        "bbox_width_pixels": width,
        "bbox_height_pixels": height,
        "aspect_ratio": float(max(width, height) / max(1, min(width, height))),
        "fill_ratio": float(area / max(1, width * height)),
    }


def estimate_flc(
    class_counts: Counter,
    class_area_pixels: Counter,
    *,
    unsure_to_fine_fraction: float = 0.5,
    touching_to_fine_fraction: float = 0.0,
) -> dict:
    """
    Produce several explicitly-labelled experimental estimates.

    The primary estimates use fine/coarse only.
    The adjusted estimate allocates configurable fractions of unsure and
    touching particles/area to the fine side; the remainder goes to coarse.
    """
    if not 0.0 <= unsure_to_fine_fraction <= 1.0:
        raise ValueError("unsure_to_fine_fraction must be between 0 and 1")
    if not 0.0 <= touching_to_fine_fraction <= 1.0:
        raise ValueError("touching_to_fine_fraction must be between 0 and 1")

    fine_n = int(class_counts["fine"])
    coarse_n = int(class_counts["coarse"])
    fine_a = int(class_area_pixels["fine"])
    coarse_a = int(class_area_pixels["coarse"])

    count_denominator = fine_n + coarse_n
    area_denominator = fine_a + coarse_a

    count_estimate = (
        100.0 * fine_n / count_denominator
        if count_denominator else None
    )
    area_estimate = (
        100.0 * fine_a / area_denominator
        if area_denominator else None
    )

    unsure_n = int(class_counts["unsure"])
    touching_n = int(class_counts["touching"])
    unsure_a = int(class_area_pixels["unsure"])
    touching_a = int(class_area_pixels["touching"])

    adjusted_fine_n = (
        fine_n
        + unsure_to_fine_fraction * unsure_n
        + touching_to_fine_fraction * touching_n
    )
    adjusted_coarse_n = (
        coarse_n
        + (1.0 - unsure_to_fine_fraction) * unsure_n
        + (1.0 - touching_to_fine_fraction) * touching_n
    )

    adjusted_fine_a = (
        fine_a
        + unsure_to_fine_fraction * unsure_a
        + touching_to_fine_fraction * touching_a
    )
    adjusted_coarse_a = (
        coarse_a
        + (1.0 - unsure_to_fine_fraction) * unsure_a
        + (1.0 - touching_to_fine_fraction) * touching_a
    )

    adjusted_count_den = adjusted_fine_n + adjusted_coarse_n
    adjusted_area_den = adjusted_fine_a + adjusted_coarse_a

    adjusted_count_estimate = (
        100.0 * adjusted_fine_n / adjusted_count_den
        if adjusted_count_den else None
    )
    adjusted_area_estimate = (
        100.0 * adjusted_fine_a / adjusted_area_den
        if adjusted_area_den else None
    )

    return {
        "fine_count": fine_n,
        "coarse_count": coarse_n,
        "touching_count": touching_n,
        "unsure_count": unsure_n,
        "fine_mask_area_pixels": fine_a,
        "coarse_mask_area_pixels": coarse_a,
        "touching_mask_area_pixels": touching_a,
        "unsure_mask_area_pixels": unsure_a,
        "count_based_flc_percent": count_estimate,
        "area_based_flc_percent": area_estimate,
        "uncertainty_adjusted_count_flc_percent": adjusted_count_estimate,
        "uncertainty_adjusted_area_flc_percent": adjusted_area_estimate,
        "unsure_to_fine_fraction": unsure_to_fine_fraction,
        "touching_to_fine_fraction": touching_to_fine_fraction,
    }


def union_area_by_class(instance_records: list[dict], image_shape) -> Counter:
    """
    Compute class-wise union pixel area within one image.

    This avoids counting the same pixel more than once within a class.
    Overlap between different classes is handled separately by the caller.
    """
    result = Counter()
    class_masks = {}

    for record in instance_records:
        class_name = record["class"]
        mask = record["mask"].astype(bool)

        if class_name not in class_masks:
            class_masks[class_name] = np.zeros(image_shape, dtype=bool)

        class_masks[class_name] |= mask

    for class_name, mask in class_masks.items():
        result[class_name] = int(mask.sum())

    return result


def resolve_cross_class_overlap(class_masks: dict[str, np.ndarray]):
    """
    Remove pixels shared between fine and coarse from both classes.
    Return exclusive areas and overlap count.
    """
    fine = class_masks.get("fine")
    coarse = class_masks.get("coarse")

    if fine is None or coarse is None:
        return class_masks, 0

    overlap = fine & coarse
    cleaned = dict(class_masks)
    cleaned["fine"] = fine & ~overlap
    cleaned["coarse"] = coarse & ~overlap

    return cleaned, int(overlap.sum())
