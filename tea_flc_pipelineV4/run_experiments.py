"""Run optimized, reproducible SAM3 tea FLC threshold experiments (V4).

Default run (clean unaugmented valid + test splits, 992 primary-labelled images):

    PYTORCH_ENABLE_MPS_FALLBACK=1 sam3-env/bin/python -m tea_flc_pipelineV4.run_experiments

The runner makes no claims of mask segmentation accuracy when the source COCO
labels contain bounding boxes without ground-truth segmentation polygons.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from . import __version__
from .features import (
    CLASS_ORDER,
    class_union_masks,
    estimate_flc,
    mask_features,
    primary_exclusive_areas,
    refine_mask,
)
from .preprocessing import (
    VALID_CLASSES,
    bbox_area_xyxy,
    clip_coco_bbox,
    load_coco_sources,
    load_rgb_image,
    resolve_image_path,
    select_reproducible_sample,
)
from .segmentation import SAM3Segmenter


DEFAULT_DATASET_ROOT = Path("~/Downloads/tea project.v2i.coco").expanduser()
DEFAULT_SPLITS = ("valid", "test")
DEFAULT_OUTPUT = Path("~/Downloads/TEA_FLC_VALID_TEST_V4").expanduser()
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
BASELINE_THRESHOLD = 0.5
CLASS_COLORS = {
    "fine": (40, 220, 70),
    "coarse": (240, 70, 70),
    "touching": (50, 150, 255),
    "unsure": (255, 220, 30),
}


def iso_now() -> str:
    """UTC ISO timestamp for machine-readable reproducibility records."""
    return datetime.now(timezone.utc).isoformat()


def format_duration(seconds: float | None) -> str:
    """Format seconds as Xh Ym Zs for logs and progress status."""
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return "unknown"
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def threshold_tag(value: float) -> str:
    return f"{value:.1f}".replace(".", "")


def threshold_dir_name(value: float) -> str:
    return f"threshold_{value:.1f}".replace(".", "")


def safe_stem(file_name: str, image_id: int) -> str:
    stem = Path(file_name).stem or f"image_{image_id}"
    cleaned = "".join(character if character.isalnum() or character in "-_" else "_" for character in stem)
    return f"{image_id}_{cleaned[:80]}"


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serialisable: {type(value)!r}")


def write_json(path: Path, data: Any) -> None:
    """Atomically write pretty JSON so an interrupt cannot leave a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, default=json_default)
        handle.write("\n")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict[str, Any]], required_fields: Iterable[str] = ()) -> None:
    """Atomically write a CSV while retaining every field found in any row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = list(required_fields)
    seen = set(fields)
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    if not fields:
        fields = ["no_data"]
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def setup_logging(output_dir: Path) -> logging.Logger:
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tea_flc_v4")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    info_handler = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
    info_handler.setFormatter(formatter)
    error_handler = logging.FileHandler(log_dir / "errors.log", encoding="utf-8")
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    logger.addHandler(info_handler)
    logger.addHandler(error_handler)
    return logger


def blended(image_array: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.42) -> np.ndarray:
    output = image_array.copy()
    if mask.any():
        output[mask] = ((1.0 - alpha) * output[mask] + alpha * np.asarray(color)).astype(np.uint8)
    return output


def label_image(image: Image.Image, lines: list[str]) -> Image.Image:
    """Add a small, opaque machine-readable caption panel to a visual."""
    caption_height = 14 * len(lines) + 10
    output = Image.new("RGB", (image.width, image.height + caption_height), "white")
    output.paste(image, (0, 0))
    draw = ImageDraw.Draw(output)
    for line_number, line in enumerate(lines):
        draw.text((5, image.height + 5 + 14 * line_number), line, fill="black")
    return output


def draw_coco_boxes(image_array: np.ndarray, annotation_metadata: list[dict[str, Any]], file_name: str, image_id: int) -> Image.Image:
    canvas = Image.fromarray(image_array.copy())
    draw = ImageDraw.Draw(canvas)
    for annotation in annotation_metadata:
        x1, y1, x2, y2 = annotation["clipped_bbox_xyxy"]
        label = annotation["class_label"]
        draw.rectangle((x1, y1, x2, y2), outline=CLASS_COLORS[label], width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), f"{label}:{annotation['annotation_id']}", fill=CLASS_COLORS[label])
    return label_image(canvas, [f"image_id={image_id}; file={file_name}", "COCO bounding boxes (not segmentation masks)"])


def save_threshold_visuals(
    output_dir: Path,
    *,
    image_id: int,
    file_name: str,
    image_array: np.ndarray,
    threshold_data: dict[float, dict[str, Any]],
    annotation_metadata: list[dict[str, Any]],
    config: dict[str, Any],
    save_original_and_boxes: bool,
) -> None:
    """Save visual evidence only for the selected representative image subset."""
    stem = safe_stem(file_name, image_id)
    if save_original_and_boxes:
        label_image(Image.fromarray(image_array), [f"image_id={image_id}; file={file_name}", "original RGB input"]).save(
            output_dir / "visualisations" / "original_images" / f"{stem}.png"
        )
        draw_coco_boxes(image_array, annotation_metadata, file_name, image_id).save(
            output_dir / "visualisations" / "coco_boxes" / f"{stem}_coco_boxes.png"
        )

    tiles: list[Image.Image] = []
    for threshold in THRESHOLDS:
        data = threshold_data[threshold]
        class_masks = data["class_masks"]
        class_overlay = image_array.copy()
        for class_label in CLASS_ORDER:
            class_overlay = blended(class_overlay, class_masks[class_label], CLASS_COLORS[class_label])
        instance_overlay = image_array.copy()
        for record in data["instance_records"]:
            instance_overlay = blended(instance_overlay, record["mask"], CLASS_COLORS[record["class_label"]])
        config_line = f"image_id={image_id}; threshold={threshold:.1f}; score_threshold={config['score_threshold']}; box_scale={config['box_scale']}"
        label_image(Image.fromarray(class_overlay), [f"file={file_name}", config_line, "same-class unions; fine/coarse overlap excluded from FLC"]).save(
            output_dir / "visualisations" / "overlays" / f"{stem}_threshold_{threshold_tag(threshold)}.png"
        )
        label_image(Image.fromarray(instance_overlay), [f"file={file_name}", config_line, "instance-level SAM3 masks"]).save(
            output_dir / "visualisations" / "instance_overlays" / f"{stem}_threshold_{threshold_tag(threshold)}_instances.png"
        )
        for class_label in CLASS_ORDER:
            binary = Image.fromarray((class_masks[class_label].astype(np.uint8) * 255))
            label_image(binary.convert("RGB"), [f"file={file_name}; image_id={image_id}", f"SAM3 {class_label} union mask; threshold={threshold:.1f}"]).save(
                output_dir / "visualisations" / "masks" / f"{stem}_threshold_{threshold_tag(threshold)}_{class_label}.png"
            )
        tiles.append(label_image(Image.fromarray(class_overlay), [f"threshold={threshold:.1f}"]))

    tile_width = max(tile.width for tile in tiles)
    tile_height = max(tile.height for tile in tiles)
    composite = Image.new("RGB", (tile_width * len(tiles), tile_height), "white")
    for index, tile in enumerate(tiles):
        composite.paste(tile, (index * tile_width, 0))
    label_image(composite, [f"file={file_name}; image_id={image_id}", "SAM3 threshold comparison: same candidate, box, prompt, and image"]).save(
        output_dir / "visualisations" / "threshold_comparisons" / f"{stem}_all_thresholds.png"
    )


def save_baseline_qc_overlay(output_dir: Path, image_id: int, file_name: str, image_array: np.ndarray, data: dict[str, Any], config: dict[str, Any]) -> Path:
    """Persist one labelled baseline overlay for selected QC/failure images."""
    class_overlay = image_array.copy()
    for class_label in CLASS_ORDER:
        class_overlay = blended(class_overlay, data["class_masks"][class_label], CLASS_COLORS[class_label])
    path = output_dir / "experiments" / "baseline_05" / "visual_qc_overlays" / f"{safe_stem(file_name, image_id)}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    label_image(
        Image.fromarray(class_overlay),
        [f"file={file_name}; image_id={image_id}", f"SAM3 text+box; threshold=0.5; score_threshold={config['score_threshold']}; box_scale={config['box_scale']}"],
    ).save(path)
    return path


def checkpoint_path(output_dir: Path) -> Path:
    return output_dir / "checkpoints" / "run_state.json"


def progress_path(output_dir: Path) -> Path:
    return output_dir / "checkpoints" / "progress.json"


def image_checkpoint_path(output_dir: Path, image_id: int) -> Path:
    return output_dir / "checkpoints" / "images" / f"{image_id}.json"


def write_progress_status(
    output_dir: Path,
    *,
    status: str,
    completed: int,
    total: int,
    elapsed_seconds: float,
    session_completed: int,
    session_elapsed_seconds: float,
    last_image_id: int | None,
    last_split: str | None,
    last_file_name: str | None,
) -> dict[str, Any]:
    """Write a human- and machine-readable live progress snapshot."""
    remaining = max(0, total - completed)
    avg_sec = (session_elapsed_seconds / session_completed) if session_completed > 0 else None
    eta_sec = (avg_sec * remaining) if avg_sec is not None else None
    rate_per_hr = (3600.0 / avg_sec) if (avg_sec is not None and avg_sec > 0) else None
    payload = {
        "status": status,
        "completed_images": completed,
        "total_images": total,
        "remaining_images": remaining,
        "percent_complete": round(100.0 * completed / total, 2) if total > 0 else 100.0,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "elapsed_human": format_duration(elapsed_seconds),
        "eta_seconds": round(eta_sec, 1) if eta_sec is not None else None,
        "eta_human": format_duration(eta_sec),
        "avg_seconds_per_image": round(avg_sec, 2) if avg_sec is not None else None,
        "images_per_hour": round(rate_per_hr, 1) if rate_per_hr is not None else None,
        "last_image_id": last_image_id,
        "last_split": last_split,
        "last_file_name": last_file_name,
        "updated_at": iso_now(),
    }
    write_json(progress_path(output_dir), payload)
    return payload


def save_image_checkpoint(
    output_dir: Path,
    *,
    image_id: int,
    particle_rows: dict[float, list[dict[str, Any]]],
    image_rows: dict[float, dict[str, Any]],
    failure_rows: list[dict[str, Any]],
    shared_forward_seconds: float,
    vision_encode_seconds: float,
) -> None:
    """Atomically checkpoint exactly one completed image for scalable resume."""
    write_json(
        image_checkpoint_path(output_dir, image_id),
        {
            "image_id": image_id,
            "particle_rows": {str(key): value for key, value in particle_rows.items()},
            "image_rows": {str(key): value for key, value in image_rows.items()},
            "failure_rows": failure_rows,
            "shared_forward_seconds": shared_forward_seconds,
            "vision_encode_seconds": vision_encode_seconds,
        },
    )


def serialise_checkpoint(
    output_dir: Path,
    *,
    run_signature: dict[str, Any],
    completed_image_ids: set[int],
    shared_forward_seconds: float,
    vision_encode_seconds: float,
    prior_wall_seconds: float,
) -> None:
    """Write lightweight progress metadata; rows live in image shards."""
    write_json(
        checkpoint_path(output_dir),
        {
            "checkpoint_format": "v4_image_shards",
            "run_signature": run_signature,
            "completed_image_ids": sorted(completed_image_ids),
            "shared_forward_seconds": shared_forward_seconds,
            "vision_encode_seconds": vision_encode_seconds,
            "prior_wall_seconds": prior_wall_seconds,
            "updated_at": iso_now(),
        },
    )


def load_checkpoint(
    output_dir: Path,
    run_signature: dict[str, Any],
) -> tuple[set[int], dict[float, list[dict[str, Any]]], dict[float, list[dict[str, Any]]], list[dict[str, Any]], float, float, float]:
    """Load a prior whole-image checkpoint and reject incompatible resumes."""
    state = read_json(checkpoint_path(output_dir))
    if state.get("checkpoint_format") != "v4_image_shards":
        raise RuntimeError("This V4 runner only resumes image-shard checkpoints created by V4.")
    if state.get("run_signature") != run_signature:
        raise RuntimeError("Checkpoint configuration/sample does not match this requested run; refusing to mix results.")
    completed_ids = set(int(image_id) for image_id in state.get("completed_image_ids", []))
    particle_rows = {threshold: [] for threshold in THRESHOLDS}
    image_rows = {threshold: [] for threshold in THRESHOLDS}
    failure_rows: list[dict[str, Any]] = []
    for image_id in sorted(completed_ids):
        shard_path = image_checkpoint_path(output_dir, image_id)
        if not shard_path.is_file():
            raise RuntimeError(f"Checkpoint says image {image_id} completed but its shard is missing: {shard_path}")
        shard = read_json(shard_path)
        if int(shard.get("image_id", -1)) != image_id:
            raise RuntimeError(f"Mismatched image checkpoint shard: {shard_path}")
        for threshold in THRESHOLDS:
            particle_rows[threshold].extend(shard.get("particle_rows", {}).get(str(threshold), []))
            image_row = shard.get("image_rows", {}).get(str(threshold))
            if image_row is None:
                raise RuntimeError(f"Missing threshold {threshold:.1f} image row in {shard_path}")
            image_rows[threshold].append(image_row)
        failure_rows.extend(shard.get("failure_rows", []))
    return (
        completed_ids,
        particle_rows,
        image_rows,
        failure_rows,
        float(state.get("shared_forward_seconds", 0.0)),
        float(state.get("vision_encode_seconds", 0.0)),
        float(state.get("prior_wall_seconds", 0.0)),
    )


def numeric_values(rows: list[dict[str, Any]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(field)
        if value not in (None, ""):
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(parsed):
                values.append(parsed)
    return values


def image_level_statistic(rows: list[dict[str, Any]], field: str) -> tuple[float | None, float | None, int]:
    values = numeric_values(rows, field)
    return (float(mean(values)) if values else None, float(median(values)) if values else None, len(values))


def threshold_summary(
    threshold: float,
    rows: list[dict[str, Any]],
    particles: list[dict[str, Any]],
    *,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate one threshold without conflating pooled and per-image FLC."""
    annotation_counts = Counter()
    bbox_areas = Counter()
    mask_areas = Counter()
    total_foreground_union = 0
    cross_class_overlap_excluded = 0
    for row in rows:
        for class_label in CLASS_ORDER:
            annotation_counts[class_label] += int(float(row.get(f"{class_label}_annotation_count", 0) or 0))
            bbox_areas[class_label] += float(row.get(f"{class_label}_bbox_area_pixels", 0) or 0)
            mask_areas[class_label] += float(row.get(f"{class_label}_mask_union_area_pixels", 0) or 0)
        total_foreground_union += int(float(row.get("segmented_foreground_union_area_pixels", 0) or 0))
        cross_class_overlap_excluded += int(float(row.get("fine_coarse_overlap_pixels_excluded", 0) or 0))

    annotation_estimate = estimate_flc(
        annotation_counts,
        Counter(),
        unsure_to_fine_fraction=config["unsure_to_fine_fraction"],
        touching_to_fine_fraction=config["touching_to_fine_fraction"],
        prefix="annotation",
    )
    bbox_estimate = estimate_flc(
        annotation_counts,
        bbox_areas,
        unsure_to_fine_fraction=config["unsure_to_fine_fraction"],
        touching_to_fine_fraction=config["touching_to_fine_fraction"],
        prefix="bbox",
    )
    mask_estimate = estimate_flc(
        annotation_counts,
        mask_areas,
        unsure_to_fine_fraction=config["unsure_to_fine_fraction"],
        touching_to_fine_fraction=config["touching_to_fine_fraction"],
        prefix="sam3_mask",
    )
    count_mean, count_median, count_n = image_level_statistic(rows, "annotation_count_flc_percent")
    bbox_mean, bbox_median, bbox_n = image_level_statistic(rows, "bbox_area_flc_percent")
    mask_mean, mask_median, mask_n = image_level_statistic(rows, "sam3_mask_area_flc_percent")

    status_counts = Counter(str(row.get("segmentation_status", "unknown")) for row in particles)
    successes = [row for row in particles if row.get("segmentation_status") == "success"]
    fine_successes = [row for row in successes if row.get("class_label") == "fine"]
    coarse_successes = [row for row in successes if row.get("class_label") == "coarse"]
    empty_masks = sum(1 for row in particles if row.get("segmentation_status") == "empty_after_refinement")
    failures = len(particles) - len(successes) - empty_masks

    return {
        "experiment": threshold_dir_name(threshold),
        "mask_threshold": threshold,
        "score_threshold": config["score_threshold"],
        "box_scale": config["box_scale"],
        "images_selected": len(rows),
        "images_loaded": sum(str(row.get("image_status", "")).startswith("loaded") for row in rows),
        "images_with_any_successful_segmentation": sum(int(row.get("successful_segmentations", 0)) > 0 for row in rows),
        "annotation_counts": dict(annotation_counts),
        "bbox_area_pixels": {key: float(value) for key, value in bbox_areas.items()},
        "mask_union_area_pixels": {key: float(value) for key, value in mask_areas.items()},
        "pooled_annotation_count_flc_percent": annotation_estimate["annotation_count_flc_percent"],
        "pooled_bbox_area_flc_percent": bbox_estimate["bbox_area_flc_percent"],
        "pooled_sam3_mask_area_flc_percent": mask_estimate["sam3_mask_area_flc_percent"],
        "pooled_annotation_count_uncertainty_adjusted_flc_percent": annotation_estimate["annotation_uncertainty_adjusted_count_flc_percent"],
        "pooled_bbox_area_uncertainty_adjusted_flc_percent": bbox_estimate["bbox_uncertainty_adjusted_area_flc_percent"],
        "pooled_sam3_mask_uncertainty_adjusted_flc_percent": mask_estimate["sam3_mask_uncertainty_adjusted_area_flc_percent"],
        "mean_per_image_annotation_count_flc_percent": count_mean,
        "median_per_image_annotation_count_flc_percent": count_median,
        "per_image_annotation_count_flc_n": count_n,
        "mean_per_image_bbox_area_flc_percent": bbox_mean,
        "median_per_image_bbox_area_flc_percent": bbox_median,
        "per_image_bbox_area_flc_n": bbox_n,
        "mean_per_image_sam3_mask_area_flc_percent": mask_mean,
        "median_per_image_sam3_mask_area_flc_percent": mask_median,
        "per_image_sam3_mask_area_flc_n": mask_n,
        "total_fine_mask_union_area_pixels": float(mask_areas["fine"]),
        "total_coarse_mask_union_area_pixels": float(mask_areas["coarse"]),
        "total_segmented_foreground_union_area_pixels": total_foreground_union,
        "fine_coarse_overlap_pixels_excluded_from_primary_fine_coarse_areas": cross_class_overlap_excluded,
        "successful_segmentations": len(successes),
        "empty_masks_after_refinement": empty_masks,
        "failed_segmentations": failures,
        "segmentation_status_counts": dict(status_counts),
        "mean_fine_particle_mask_area_pixels": float(mean(numeric_values(fine_successes, "mask_area_pixels"))) if fine_successes else None,
        "mean_coarse_particle_mask_area_pixels": float(mean(numeric_values(coarse_successes, "mask_area_pixels"))) if coarse_successes else None,
        "fine_annotation_count": annotation_counts["fine"],
        "coarse_annotation_count": annotation_counts["coarse"],
        "fine_successful_particle_count": len(fine_successes),
        "coarse_successful_particle_count": len(coarse_successes),
    }


def table_markdown(headers: list[str], rows: list[list[Any]]) -> str:
    line = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    contents = [line, divider]
    for row in rows:
        contents.append("| " + " | ".join("—" if value is None else str(value) for value in row) + " |")
    return "\n".join(contents)


def rounded(value: Any, digits: int = 2) -> Any:
    return round(float(value), digits) if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value) else value


def prepare_output_tree(output_dir: Path) -> None:
    """Create only directories common to the required, actually-run experiments."""
    for relative in (
        "reports",
        "csv",
        "experiments",
        "visualisations/original_images",
        "visualisations/coco_boxes",
        "visualisations/masks",
        "visualisations/overlays",
        "visualisations/instance_overlays",
        "visualisations/threshold_comparisons",
        "visualisations/representative_gallery",
        "graphs",
        "logs",
        "configuration",
        "checkpoints",
    ):
        (output_dir / relative).mkdir(parents=True, exist_ok=True)


def build_annotation_metadata(
    annotations: list[dict[str, Any]],
    categories: dict[int, str],
    image_size: tuple[int, int],
) -> tuple[list[dict[str, Any]], Counter, Counter]:
    """Build count/area baselines independently of SAM3 availability."""
    metadata: list[dict[str, Any]] = []
    class_counts: Counter = Counter()
    bbox_areas: Counter = Counter()
    for annotation in annotations:
        class_label = categories.get(int(annotation.get("category_id", -1)))
        if class_label not in VALID_CLASSES:
            continue
        annotation_id = int(annotation.get("id", -1))
        try:
            box = clip_coco_bbox(annotation.get("bbox"), image_size)
            area = bbox_area_xyxy(box)
            bbox_error = None
        except Exception as exc:
            box, area, bbox_error = (0.0, 0.0, 0.0, 0.0), 0.0, f"{type(exc).__name__}: {exc}"
        class_counts[class_label] += 1
        bbox_areas[class_label] += area
        metadata.append(
            {
                "annotation_id": annotation_id,
                "source_annotation_id": annotation.get("source_annotation_id", annotation_id),
                "source_split": annotation.get("source_split", "default"),
                "class_label": class_label,
                "coco_bbox": annotation.get("bbox"),
                "clipped_bbox_xyxy": box,
                "bbox_area_pixels": area,
                "bbox_validation_error": bbox_error,
            }
        )
    return metadata, class_counts, bbox_areas


def base_particle_row(
    *,
    image_id: int,
    source_split: str,
    source_image_id: int,
    file_name: str,
    metadata: dict[str, Any],
    threshold: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    x1, y1, x2, y2 = metadata["clipped_bbox_xyxy"]
    return {
        "experiment": threshold_dir_name(threshold),
        "mask_threshold": threshold,
        "score_threshold": config["score_threshold"],
        "box_scale": config["box_scale"],
        "text_prompt": config["text_prompt"],
        "image_id": image_id,
        "source_split": source_split,
        "source_image_id": source_image_id,
        "file_name": file_name,
        "annotation_id": metadata["annotation_id"],
        "source_annotation_id": metadata["source_annotation_id"],
        "class_label": metadata["class_label"],
        "coco_bbox_xywh": json.dumps(metadata["coco_bbox"]),
        "clipped_bbox_x1": x1,
        "clipped_bbox_y1": y1,
        "clipped_bbox_x2": x2,
        "clipped_bbox_y2": y2,
        "bbox_width_pixels": max(0.0, x2 - x1),
        "bbox_height_pixels": max(0.0, y2 - y1),
        "bbox_area_pixels": metadata["bbox_area_pixels"],
        "bbox_validation_error": metadata["bbox_validation_error"],
        "segmentation_status": None,
        "error_message": None,
        "confidence": None,
        "predicted_box_iou": None,
        "candidate_rank_score": None,
        "candidate_index": None,
        "candidate_count": None,
        "raw_mask_area_pixels": None,
        "mask_area_pixels": None,
        "perimeter_pixels": None,
        "mask_bbox_width_pixels": None,
        "mask_bbox_height_pixels": None,
        "aspect_ratio": None,
        "solidity": None,
        "extent_fill_ratio": None,
        "equivalent_diameter_pixels": None,
        "circularity": None,
        "component_count": None,
    }


def add_failure(
    failures: list[dict[str, Any]],
    *,
    scope: str,
    status: str,
    image_id: int,
    source_split: str,
    file_name: str,
    threshold: float | None,
    annotation_id: int | None = None,
    class_label: str | None = None,
    message: str | None = None,
) -> None:
    failures.append(
        {
            "scope": scope,
            "status": status,
            "image_id": image_id,
            "source_split": source_split,
            "file_name": file_name,
            "mask_threshold": threshold,
            "annotation_id": annotation_id,
            "class_label": class_label,
            "message": message,
        }
    )


def build_image_row(
    *,
    image_id: int,
    source_split: str,
    source_image_id: int,
    file_name: str,
    image_size: tuple[int, int],
    image_status: str,
    threshold: float,
    config: dict[str, Any],
    class_counts: Counter,
    bbox_areas: Counter,
    class_masks: dict[str, np.ndarray],
    instance_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build one all-method per-image record for a threshold."""
    mask_areas, cross_class_overlap, foreground_area = primary_exclusive_areas(class_masks)
    annotation_estimate = estimate_flc(
        class_counts,
        Counter(),
        unsure_to_fine_fraction=config["unsure_to_fine_fraction"],
        touching_to_fine_fraction=config["touching_to_fine_fraction"],
        prefix="annotation",
    )
    bbox_estimate = estimate_flc(
        class_counts,
        bbox_areas,
        unsure_to_fine_fraction=config["unsure_to_fine_fraction"],
        touching_to_fine_fraction=config["touching_to_fine_fraction"],
        prefix="bbox",
    )
    mask_estimate = estimate_flc(
        class_counts,
        mask_areas,
        unsure_to_fine_fraction=config["unsure_to_fine_fraction"],
        touching_to_fine_fraction=config["touching_to_fine_fraction"],
        prefix="sam3_mask",
    )
    successful = sum(row["segmentation_status"] == "success" for row in instance_rows)
    empty = sum(row["segmentation_status"] == "empty_after_refinement" for row in instance_rows)
    return {
        "experiment": threshold_dir_name(threshold),
        "mask_threshold": threshold,
        "score_threshold": config["score_threshold"],
        "box_scale": config["box_scale"],
        "text_prompt": config["text_prompt"],
        "image_id": image_id,
        "source_split": source_split,
        "source_image_id": source_image_id,
        "file_name": file_name,
        "image_width": image_size[0],
        "image_height": image_size[1],
        "image_status": image_status,
        "annotations_considered": sum(class_counts.values()),
        "successful_segmentations": successful,
        "empty_masks_after_refinement": empty,
        "failed_segmentations": len(instance_rows) - successful - empty,
        "fine_annotation_count": class_counts["fine"],
        "coarse_annotation_count": class_counts["coarse"],
        "touching_annotation_count": class_counts["touching"],
        "unsure_annotation_count": class_counts["unsure"],
        "fine_bbox_area_pixels": bbox_areas["fine"],
        "coarse_bbox_area_pixels": bbox_areas["coarse"],
        "touching_bbox_area_pixels": bbox_areas["touching"],
        "unsure_bbox_area_pixels": bbox_areas["unsure"],
        "fine_mask_union_area_pixels": mask_areas["fine"],
        "coarse_mask_union_area_pixels": mask_areas["coarse"],
        "touching_mask_union_area_pixels": mask_areas["touching"],
        "unsure_mask_union_area_pixels": mask_areas["unsure"],
        "fine_coarse_overlap_pixels_excluded": cross_class_overlap,
        "segmented_foreground_union_area_pixels": foreground_area,
        **annotation_estimate,
        **bbox_estimate,
        **mask_estimate,
    }


def process_one_image(
    *,
    image_id: int,
    image_info: dict[str, Any],
    annotations: list[dict[str, Any]],
    categories: dict[int, str],
    segmenter: SAM3Segmenter,
    config: dict[str, Any],
    output_dir: Path,
    representative_ids: set[int],
    failure_visuals_remaining: int,
    logger: logging.Logger,
) -> tuple[dict[float, list[dict[str, Any]]], dict[float, dict[str, Any]], list[dict[str, Any]], float, float, int]:
    """Process one complete image atomically from the checkpoint's perspective."""
    file_name = str(image_info.get("file_name", ""))
    source_split = str(image_info.get("source_split", "default"))
    source_image_id = int(image_info.get("source_image_id", image_id))
    image_dir = Path(image_info["image_dir"])
    image_size = (int(image_info.get("width", 0) or 0), int(image_info.get("height", 0) or 0))
    if image_size[0] <= 0 or image_size[1] <= 0:
        image_size = (1, 1)

    metadata, class_counts, bbox_areas = build_annotation_metadata(annotations, categories, image_size)
    particles = {threshold: [] for threshold in THRESHOLDS}
    failures: list[dict[str, Any]] = []
    instance_records = {threshold: [] for threshold in THRESHOLDS}
    shared_forward_seconds = 0.0
    vision_encode_seconds = 0.0
    image_path = resolve_image_path(image_dir, file_name)

    image: Image.Image | None = None
    image_array: np.ndarray | None = None
    if not image_path.is_file():
        image_status = "missing_image_file"
        message = f"Image file does not exist: {image_path}"
    else:
        try:
            image, image_array = load_rgb_image(
                image_path,
                autocontrast=config["autocontrast"],
                contrast_factor=config["contrast_factor"],
                sharpness_factor=config["sharpness_factor"],
            )
            image_size = image.size
            image_status = "loaded"
            message = None
            metadata, class_counts, bbox_areas = build_annotation_metadata(annotations, categories, image_size)
        except Exception as exc:
            image_status = "unreadable_image"
            message = f"{type(exc).__name__}: {exc}"
            logger.error("Image %s (%s) could not be read: %s", image_id, file_name, message)

    if image is None:
        for annotation in metadata:
            for threshold in THRESHOLDS:
                row = base_particle_row(
                    image_id=image_id,
                    source_split=source_split,
                    source_image_id=source_image_id,
                    file_name=file_name,
                    metadata=annotation,
                    threshold=threshold,
                    config=config,
                )
                row["segmentation_status"] = image_status
                row["error_message"] = message
                particles[threshold].append(row)
                add_failure(
                    failures,
                    scope="image",
                    status=image_status,
                    image_id=image_id,
                    source_split=source_split,
                    file_name=file_name,
                    threshold=threshold,
                    annotation_id=annotation["annotation_id"],
                    class_label=annotation["class_label"],
                    message=message,
                )
    else:
        session_error = None
        try:
            image_session = segmenter.prepare_image(image)
            vision_encode_seconds += image_session.vision_seconds
            shared_forward_seconds += image_session.vision_seconds
        except Exception as exc:
            image_session = None
            session_error = f"{type(exc).__name__}: {exc}"
            logger.error("SAM3 image-encoding error for image=%s: %s", image_id, session_error)

        for annotation in metadata:
            if annotation["bbox_validation_error"] or annotation["bbox_area_pixels"] <= 0:
                for threshold in THRESHOLDS:
                    row = base_particle_row(
                        image_id=image_id,
                        source_split=source_split,
                        source_image_id=source_image_id,
                        file_name=file_name,
                        metadata=annotation,
                        threshold=threshold,
                        config=config,
                    )
                    row["segmentation_status"] = "invalid_or_zero_area_bbox"
                    row["error_message"] = annotation["bbox_validation_error"] or "Clipped bounding box has zero area"
                    particles[threshold].append(row)
                    add_failure(
                        failures,
                        scope="annotation",
                        status=row["segmentation_status"],
                        image_id=image_id,
                        source_split=source_split,
                        file_name=file_name,
                        threshold=threshold,
                        annotation_id=annotation["annotation_id"],
                        class_label=annotation["class_label"],
                        message=row["error_message"],
                    )
                continue
            if image_session is None:
                for threshold in THRESHOLDS:
                    row = base_particle_row(
                        image_id=image_id,
                        source_split=source_split,
                        source_image_id=source_image_id,
                        file_name=file_name,
                        metadata=annotation,
                        threshold=threshold,
                        config=config,
                    )
                    row["segmentation_status"] = "image_embedding_error"
                    row["error_message"] = session_error
                    particles[threshold].append(row)
                    add_failure(
                        failures,
                        scope="inference",
                        status="image_embedding_error",
                        image_id=image_id,
                        source_split=source_split,
                        file_name=file_name,
                        threshold=threshold,
                        annotation_id=annotation["annotation_id"],
                        class_label=annotation["class_label"],
                        message=session_error,
                    )
                continue

            try:
                inference_started = time.perf_counter()
                _, predictions = image_session.segment_all_thresholds(annotation["coco_bbox"], THRESHOLDS)
                shared_forward_seconds += time.perf_counter() - inference_started
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                logger.error("SAM3 error for image=%s annotation=%s: %s", image_id, annotation["annotation_id"], error)
                for threshold in THRESHOLDS:
                    row = base_particle_row(
                        image_id=image_id,
                        source_split=source_split,
                        source_image_id=source_image_id,
                        file_name=file_name,
                        metadata=annotation,
                        threshold=threshold,
                        config=config,
                    )
                    row["segmentation_status"] = "inference_error"
                    row["error_message"] = error
                    particles[threshold].append(row)
                    add_failure(
                        failures,
                        scope="inference",
                        status="inference_error",
                        image_id=image_id,
                        source_split=source_split,
                        file_name=file_name,
                        threshold=threshold,
                        annotation_id=annotation["annotation_id"],
                        class_label=annotation["class_label"],
                        message=error,
                    )
                continue

            for threshold in THRESHOLDS:
                prediction = predictions[threshold]
                row = base_particle_row(
                    image_id=image_id,
                    source_split=source_split,
                    source_image_id=source_image_id,
                    file_name=file_name,
                    metadata=annotation,
                    threshold=threshold,
                    config=config,
                )
                row["segmentation_status"] = prediction["status"]
                for key in ("confidence", "predicted_box_iou", "candidate_rank_score", "candidate_index", "candidate_count", "raw_mask_area_pixels"):
                    if key in prediction:
                        row[key] = prediction[key]
                if prediction["status"] == "success":
                    refined = refine_mask(
                        prediction["mask"],
                        min_component_pixels=config["min_component_pixels"],
                        fill_holes=config["fill_mask_holes"],
                    )
                    if refined.any():
                        row.update(mask_features(refined))
                        instance_records[threshold].append({"status": "success", "class_label": annotation["class_label"], "mask": refined, "particle_row": row})
                    else:
                        row["segmentation_status"] = "empty_after_refinement"
                        row["error_message"] = "No pixels remain after configured component filtering"
                elif prediction["status"] == "empty_after_refinement":
                    row["error_message"] = "Mask dropped below min_mask_pixels at this threshold"
                if row["segmentation_status"] != "success":
                    add_failure(
                        failures,
                        scope="segmentation",
                        status=str(row["segmentation_status"]),
                        image_id=image_id,
                        source_split=source_split,
                        file_name=file_name,
                        threshold=threshold,
                        annotation_id=annotation["annotation_id"],
                        class_label=annotation["class_label"],
                        message=row.get("error_message"),
                    )
                particles[threshold].append(row)

        if image_session is not None:
            image_session.release()

    image_rows: dict[float, dict[str, Any]] = {}
    visual_data: dict[float, dict[str, Any]] = {}
    for threshold in THRESHOLDS:
        masks = class_union_masks(instance_records[threshold], (image_size[1], image_size[0]))
        image_rows[threshold] = build_image_row(
            image_id=image_id,
            source_split=source_split,
            source_image_id=source_image_id,
            file_name=file_name,
            image_size=image_size,
            image_status=image_status,
            threshold=threshold,
            config=config,
            class_counts=class_counts,
            bbox_areas=bbox_areas,
            class_masks=masks,
            instance_rows=particles[threshold],
        )
        visual_data[threshold] = {"class_masks": masks, "instance_records": instance_records[threshold]}

    saved_failure_visuals = 0
    if image_array is not None:
        has_failure = any(row["segmentation_status"] != "success" for row in particles[BASELINE_THRESHOLD])
        needs_baseline_qc = image_id in representative_ids or (has_failure and failure_visuals_remaining > 0)
        baseline_overlay = None
        if needs_baseline_qc:
            baseline_overlay = save_baseline_qc_overlay(output_dir, image_id, file_name, image_array, visual_data[BASELINE_THRESHOLD], config)
        if image_id in representative_ids:
            save_threshold_visuals(
                output_dir,
                image_id=image_id,
                file_name=file_name,
                image_array=image_array,
                threshold_data=visual_data,
                annotation_metadata=metadata,
                config=config,
                save_original_and_boxes=True,
            )
        if has_failure and failure_visuals_remaining > 0 and baseline_overlay is not None:
            failure_dir = output_dir / "visualisations" / "failure_examples"
            failure_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(baseline_overlay, failure_dir / baseline_overlay.name)
            saved_failure_visuals = 1
    return particles, image_rows, failures, shared_forward_seconds, vision_encode_seconds, saved_failure_visuals


def generate_graphs(
    output_dir: Path,
    *,
    method_rows: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    baseline_image_rows: list[dict[str, Any]],
    baseline_particle_rows: list[dict[str, Any]],
    logger: logging.Logger,
) -> list[str]:
    """Create only data-derived matplotlib figures (PNG, with key PDFs)."""
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graph_dir = output_dir / "graphs"
    made: list[str] = []

    def save(figure: Any, name: str, *, pdf: bool = False) -> None:
        png = graph_dir / f"{name}.png"
        figure.tight_layout()
        figure.savefig(png, dpi=300, bbox_inches="tight")
        if pdf:
            figure.savefig(graph_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(figure)
        made.append(str(png.relative_to(output_dir)))

    usable_methods = [row for row in method_rows if row.get("pooled_flc_percent") is not None]
    if usable_methods:
        figure, axis = plt.subplots(figsize=(8, 5))
        labels = [row["method"] for row in usable_methods]
        values = [row["pooled_flc_percent"] for row in usable_methods]
        bars = axis.bar(labels, values, color=["#4C78A8", "#F58518", "#54A24B"][: len(values)])
        axis.set_ylim(0, 100)
        axis.set_ylabel("Pooled FLC (%)")
        axis.set_title(f"Fine Leaf Content estimates by method (n={len(baseline_image_rows)} images)")
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.2f}%", ha="center", va="bottom")
        save(figure, "flc_method_comparison", pdf=True)

    threshold_values = [float(row["mask_threshold"]) for row in threshold_rows]
    pooled = [row.get("pooled_sam3_mask_area_flc_percent") for row in threshold_rows]
    average = [row.get("mean_per_image_sam3_mask_area_flc_percent") for row in threshold_rows]
    medians = [row.get("median_per_image_sam3_mask_area_flc_percent") for row in threshold_rows]
    valid = [(threshold, pool, avg, med) for threshold, pool, avg, med in zip(threshold_values, pooled, average, medians) if pool is not None]
    if valid:
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.plot([item[0] for item in valid], [item[1] for item in valid], "o-", label="Pooled mask-area FLC")
        axis.plot([item[0] for item in valid], [item[2] for item in valid], "s--", label="Mean per-image mask-area FLC")
        axis.plot([item[0] for item in valid], [item[3] for item in valid], "^:", label="Median per-image mask-area FLC")
        axis.set_xlabel("SAM3 mask threshold")
        axis.set_ylabel("FLC (%)")
        axis.set_title(f"SAM3 mask-threshold sensitivity (same n={len(baseline_image_rows)} images)")
        axis.legend()
        axis.grid(alpha=0.25)
        save(figure, "threshold_sensitivity", pdf=True)

    fine_areas = [value for value in numeric_values([row for row in baseline_particle_rows if row.get("class_label") == "fine" and row.get("segmentation_status") == "success"], "mask_area_pixels") if value > 0]
    coarse_areas = [value for value in numeric_values([row for row in baseline_particle_rows if row.get("class_label") == "coarse" and row.get("segmentation_status") == "success"], "mask_area_pixels") if value > 0]
    if fine_areas or coarse_areas:
        figure, axis = plt.subplots(figsize=(8, 5))
        maximum = max(fine_areas + coarse_areas)
        bins = np.linspace(0, maximum, 35) if maximum > 0 else 10
        if fine_areas:
            axis.hist(fine_areas, bins=bins, alpha=0.6, label=f"Fine (n={len(fine_areas)})", color="#2ca02c")
        if coarse_areas:
            axis.hist(coarse_areas, bins=bins, alpha=0.6, label=f"Coarse (n={len(coarse_areas)})", color="#d62728")
        axis.set_xlabel("SAM3 particle mask area (pixels)")
        axis.set_ylabel("Particle count")
        axis.set_title("Fine and coarse SAM3 particle-mask areas, threshold 0.5")
        axis.legend()
        save(figure, "particle_area_distribution")

    fine_counts = numeric_values(baseline_image_rows, "fine_annotation_count")
    coarse_counts = numeric_values(baseline_image_rows, "coarse_annotation_count")
    if fine_counts or coarse_counts:
        figure, axis = plt.subplots(figsize=(8, 5))
        maximum = max(fine_counts + coarse_counts)
        bins = np.arange(0, maximum + 2) - 0.5
        axis.hist(fine_counts, bins=bins, alpha=0.6, label="Fine annotations", color="#2ca02c")
        axis.hist(coarse_counts, bins=bins, alpha=0.6, label="Coarse annotations", color="#d62728")
        axis.set_xlabel("Annotations per image")
        axis.set_ylabel("Image count")
        axis.set_title(f"Fine/coarse annotation-count distribution (n={len(baseline_image_rows)} images)")
        axis.legend()
        save(figure, "particle_count_distribution")

    fields = (
        ("annotation_count_flc_percent", "Annotation count", "#4C78A8"),
        ("bbox_area_flc_percent", "Bounding-box area", "#F58518"),
        ("sam3_mask_area_flc_percent", "SAM3 mask area", "#54A24B"),
    )
    if any(numeric_values(baseline_image_rows, field) for field, _, _ in fields):
        figure, axis = plt.subplots(figsize=(8, 5))
        for field, label, color in fields:
            values = numeric_values(baseline_image_rows, field)
            if values:
                axis.hist(values, bins=np.linspace(0, 100, 21), alpha=0.45, label=f"{label} (n={len(values)})", color=color)
        axis.set_xlabel("Per-image FLC (%)")
        axis.set_ylabel("Image count")
        axis.set_title("Per-image FLC distribution, threshold 0.5")
        axis.legend()
        save(figure, "per_image_flc_distribution")

    successful_particles = [row for row in baseline_particle_rows if row.get("segmentation_status") == "success"]
    box_values = numeric_values(successful_particles, "bbox_area_pixels")
    mask_values = numeric_values(successful_particles, "mask_area_pixels")
    if box_values and mask_values and len(box_values) == len(mask_values):
        figure, axis = plt.subplots(figsize=(7, 6))
        fine_x, fine_y, coarse_x, coarse_y = [], [], [], []
        for row in successful_particles:
            try:
                x, y = float(row["bbox_area_pixels"]), float(row["mask_area_pixels"])
            except (TypeError, ValueError):
                continue
            if row.get("class_label") == "fine":
                fine_x.append(x); fine_y.append(y)
            elif row.get("class_label") == "coarse":
                coarse_x.append(x); coarse_y.append(y)
        if fine_x:
            axis.scatter(fine_x, fine_y, s=12, alpha=0.55, label=f"Fine (n={len(fine_x)})", color="#2ca02c")
        if coarse_x:
            axis.scatter(coarse_x, coarse_y, s=12, alpha=0.55, label=f"Coarse (n={len(coarse_x)})", color="#d62728")
        maximum = max(box_values + mask_values)
        axis.plot([0, maximum], [0, maximum], "k--", linewidth=1, label="equal area")
        axis.set_xlabel("Original clipped COCO bounding-box area (pixels²)")
        axis.set_ylabel("SAM3 mask area (pixels)")
        axis.set_title("Bounding-box area versus SAM3 mask area, threshold 0.5")
        axis.legend()
        save(figure, "bbox_vs_mask_area")

    fine_aspect = numeric_values([row for row in successful_particles if row.get("class_label") == "fine"], "aspect_ratio")
    coarse_aspect = numeric_values([row for row in successful_particles if row.get("class_label") == "coarse"], "aspect_ratio")
    if fine_aspect or coarse_aspect:
        figure, axis = plt.subplots(figsize=(8, 5))
        maximum = max(fine_aspect + coarse_aspect)
        bins = np.linspace(1, max(1.1, maximum), 30)
        if fine_aspect:
            axis.hist(fine_aspect, bins=bins, alpha=0.6, label=f"Fine (n={len(fine_aspect)})", color="#2ca02c")
        if coarse_aspect:
            axis.hist(coarse_aspect, bins=bins, alpha=0.6, label=f"Coarse (n={len(coarse_aspect)})", color="#d62728")
        axis.set_xlabel("Mask bounding-box aspect ratio (long/short)")
        axis.set_ylabel("Particle count")
        axis.set_title("SAM3 mask aspect-ratio distribution, threshold 0.5")
        axis.legend()
        save(figure, "aspect_ratio_distribution")

    statuses = Counter(str(row.get("segmentation_status")) for row in baseline_particle_rows)
    if statuses:
        labels = list(statuses)
        figure, axis = plt.subplots(figsize=(max(8, len(labels) * 1.15), 5))
        bars = axis.bar(labels, [statuses[label] for label in labels], color=["#54A24B" if label == "success" else "#E45756" for label in labels])
        axis.set_ylabel("Annotation attempts")
        axis.set_xlabel("Segmentation status")
        axis.set_title(f"SAM3 segmentation-status counts, threshold 0.5 (n={len(baseline_particle_rows)} attempts)")
        axis.tick_params(axis="x", rotation=25)
        for bar in bars:
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(int(bar.get_height())), ha="center", va="bottom")
        save(figure, "segmentation_success_rate")
    logger.info("Generated %d data-derived graphs", len(made))
    return made


def generate_representative_gallery(output_dir: Path, baseline_image_rows: list[dict[str, Any]], baseline_particle_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose review examples by transparent heuristics, never claimed as accuracy labels."""
    overlay_dir = output_dir / "experiments" / "baseline_05" / "visual_qc_overlays"
    by_image: dict[int, list[float]] = {}
    for row in baseline_particle_rows:
        if row.get("segmentation_status") != "success":
            continue
        try:
            bbox_area, mask_area = float(row["bbox_area_pixels"]), float(row["mask_area_pixels"])
        except (TypeError, ValueError):
            continue
        if bbox_area > 0:
            by_image.setdefault(int(row["image_id"]), []).append(mask_area / bbox_area)
    image_by_id = {int(row["image_id"]): row for row in baseline_image_rows}
    candidates = [(image_id, mean(ratios)) for image_id, ratios in by_image.items() if ratios]
    gallery: list[tuple[str, int, str]] = []
    if candidates:
        low_id, low_ratio = min(candidates, key=lambda pair: pair[1])
        high_id, high_ratio = max(candidates, key=lambda pair: pair[1])
        gallery.extend(
            [
                ("low_mask_to_box_ratio_review", low_id, f"Lowest mean mask-to-box ratio ({low_ratio:.3f}); review for incomplete segmentation."),
                ("high_mask_to_box_ratio_review", high_id, f"Highest mean mask-to-box ratio ({high_ratio:.3f}); review for possible background leakage."),
            ]
        )
    overlap_rows = [row for row in baseline_image_rows if int(row.get("fine_coarse_overlap_pixels_excluded", 0) or 0) > 0]
    if overlap_rows:
        row = max(overlap_rows, key=lambda item: int(item["fine_coarse_overlap_pixels_excluded"]))
        gallery.append(("fine_coarse_overlap_review", int(row["image_id"]), f"Largest fine/coarse overlap ({row['fine_coarse_overlap_pixels_excluded']} pixels) excluded from primary FLC."))
    failed_rows = [row for row in baseline_image_rows if int(row.get("failed_segmentations", 0) or 0) > 0 or int(row.get("empty_masks_after_refinement", 0) or 0) > 0]
    if failed_rows:
        row = failed_rows[0]
        gallery.append(("segmentation_failure_review", int(row["image_id"]), "Contains failed or empty SAM3 segmentation attempts; inspect the linked status CSV."))

    manifest: list[dict[str, Any]] = []
    target = output_dir / "visualisations" / "representative_gallery"
    for label, image_id, explanation in gallery:
        row = image_by_id.get(image_id)
        if row is None:
            continue
        source = overlay_dir / f"{safe_stem(str(row['file_name']), image_id)}.png"
        if not source.is_file():
            continue
        destination = target / f"{label}_{source.name}"
        shutil.copy2(source, destination)
        manifest.append({"gallery_label": label, "image_id": image_id, "file_name": row["file_name"], "path": str(destination.relative_to(output_dir)), "selection_note": explanation})
    write_csv(target / "gallery_manifest.csv", manifest, required_fields=("gallery_label", "image_id", "file_name", "path", "selection_note"))
    return manifest


def make_method_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "method": "COCO annotation count",
            "measurement": "fine annotations / (fine + coarse annotations)",
            "pooled_flc_percent": summary["pooled_annotation_count_flc_percent"],
            "mean_per_image_flc_percent": summary["mean_per_image_annotation_count_flc_percent"],
            "median_per_image_flc_percent": summary["median_per_image_annotation_count_flc_percent"],
            "valid_per_image_estimates": summary["per_image_annotation_count_flc_n"],
        },
        {
            "method": "COCO bounding-box area",
            "measurement": "fine clipped bbox area / (fine + coarse clipped bbox area)",
            "pooled_flc_percent": summary["pooled_bbox_area_flc_percent"],
            "mean_per_image_flc_percent": summary["mean_per_image_bbox_area_flc_percent"],
            "median_per_image_flc_percent": summary["median_per_image_bbox_area_flc_percent"],
            "valid_per_image_estimates": summary["per_image_bbox_area_flc_n"],
        },
        {
            "method": "SAM3 segmentation-mask area",
            "measurement": "fine same-class union mask area / (fine + coarse exclusive union mask areas)",
            "pooled_flc_percent": summary["pooled_sam3_mask_area_flc_percent"],
            "mean_per_image_flc_percent": summary["mean_per_image_sam3_mask_area_flc_percent"],
            "median_per_image_flc_percent": summary["median_per_image_sam3_mask_area_flc_percent"],
            "valid_per_image_estimates": summary["per_image_sam3_mask_area_flc_n"],
        },
    ]


def make_uncertainty_rows(summary: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    common = {
        "unsure_to_fine_fraction": config["unsure_to_fine_fraction"],
        "touching_to_fine_fraction": config["touching_to_fine_fraction"],
        "assumption": "Primary FLC excludes touching and unsure. Adjusted FLC allocates their count/area fractions as stated.",
    }
    return [
        {
            "method": "COCO annotation count",
            "primary_flc_percent": summary["pooled_annotation_count_flc_percent"],
            "uncertainty_adjusted_flc_percent": summary["pooled_annotation_count_uncertainty_adjusted_flc_percent"],
            **common,
        },
        {
            "method": "COCO bounding-box area",
            "primary_flc_percent": summary["pooled_bbox_area_flc_percent"],
            "uncertainty_adjusted_flc_percent": summary["pooled_bbox_area_uncertainty_adjusted_flc_percent"],
            **common,
        },
        {
            "method": "SAM3 segmentation-mask area",
            "primary_flc_percent": summary["pooled_sam3_mask_area_flc_percent"],
            "uncertainty_adjusted_flc_percent": summary["pooled_sam3_mask_uncertainty_adjusted_flc_percent"],
            **common,
        },
    ]


def write_documentation(
    output_dir: Path,
    *,
    metadata: dict[str, Any],
    config: dict[str, Any],
    baseline_summary: dict[str, Any],
    threshold_summaries: list[dict[str, Any]],
    method_rows: list[dict[str, Any]],
    uncertainty_rows: list[dict[str, Any]],
    gallery_manifest: list[dict[str, Any]],
    graphs: list[str],
    qc_overlay_count: int,
) -> None:
    """Write the presentation/report package from generated—not placeholder—data."""
    method_table = table_markdown(
        ["Method", "Pooled FLC (%)", "Mean per-image (%)", "Median per-image (%)", "n images"],
        [
            [row["method"], rounded(row["pooled_flc_percent"]), rounded(row["mean_per_image_flc_percent"]), rounded(row["median_per_image_flc_percent"]), row["valid_per_image_estimates"]]
            for row in method_rows
        ],
    )
    threshold_table = table_markdown(
        ["Threshold", "Pooled mask FLC (%)", "Mean / median per-image (%)", "Fine / coarse mask area (px)", "Successful / empty / failed"],
        [
            [
                f"{summary['mask_threshold']:.1f}",
                rounded(summary["pooled_sam3_mask_area_flc_percent"]),
                f"{rounded(summary['mean_per_image_sam3_mask_area_flc_percent'])} / {rounded(summary['median_per_image_sam3_mask_area_flc_percent'])}",
                f"{int(summary['total_fine_mask_union_area_pixels'])} / {int(summary['total_coarse_mask_union_area_pixels'])}",
                f"{summary['successful_segmentations']} / {summary['empty_masks_after_refinement']} / {summary['failed_segmentations']}",
            ]
            for summary in threshold_summaries
        ],
    )
    uncertainty_table = table_markdown(
        ["Method", "Primary FLC (%)", "Uncertainty-adjusted FLC (%)"],
        [[row["method"], rounded(row["primary_flc_percent"]), rounded(row["uncertainty_adjusted_flc_percent"])] for row in uncertainty_rows],
    )
    annotation_counts = baseline_summary["annotation_counts"]
    status_counts = baseline_summary["segmentation_status_counts"]
    runtime = metadata["runtime"]
    config_summary = metadata["model_environment"]
    actual_n = metadata["sampling"]["actual_sample_size"]
    source_lines = "\n".join(
        f"- `{src['split']}`: `{src['annotation_file']}` (SHA-256 `{src['annotation_sha256']}`, {src['image_count']} images, {src['annotation_count']} annotations)"
        for src in metadata["inputs"]["sources"]
    )
    report = f"""# Tea Fine Leaf Content (FLC%) experimental report (V4)

## 1. Executive summary

This reproducible V4 experiment evaluated **{actual_n}** COCO images (sampling method: `{metadata['sampling']['method']}`, seed **{metadata['sampling']['seed']}**). The primary, threshold-0.5 pooled estimates are shown below. They are measurements from different definitions of FLC—not interchangeable ground truth values.

{method_table}

## 2. Project objective

Estimate the proportion of labelled fine tea material using three independently defined measurements: COCO fine/coarse annotation counts, clipped COCO bounding-box areas, and SAM3 fine/coarse segmentation-mask areas. The SAM3 result is an experimental estimate based on box-prompted segmentation, not a validated accuracy claim.

## 3. Dataset description and annotation distribution

Input sources:
{source_lines}

The experiment excludes the empty `tea` supercategory. On the selected images, the labels were fine={annotation_counts['fine']}, coarse={annotation_counts['coarse']}, touching={annotation_counts['touching']}, unsure={annotation_counts['unsure']}. COCO polygon segmentations were empty, so no mask-ground-truth accuracy metric was calculated.

## 4. Experimental setup and environment

SAM3 model: `{config['model_id']}` (`{config['dtype']}`); text prompt: `{config['text_prompt']}`; score threshold: {config['score_threshold']}; box scale: {config['box_scale']}; mask cleanup: minimum component size {config['min_component_pixels']} pixels and fill-holes={config['fill_mask_holes']}. The run used `{config_summary['device_used']}` (MPS available: {config_summary['mps_available']}; MPS fallback flag: `{config_summary['pytorch_enable_mps_fallback']}`). Wall-clock runtime was {runtime['wall_clock_seconds']:.1f} seconds ({format_duration(runtime['wall_clock_seconds'])}); shared SAM3 forward-pass time was {runtime['shared_sam3_forward_seconds']:.1f} seconds (of which vision encoding was {runtime['vision_encode_seconds']:.1f} seconds).

## 5. Sampling procedure

{metadata['sampling']['method']} with seed {metadata['sampling']['seed']} (deduplicate_roboflow={metadata['sampling']['deduplicate_roboflow']}, include_all_images={metadata['sampling']['include_all_images']}). Exact image IDs, source splits, original IDs, paths, and eligibility flags are recorded in `csv/selected_images.csv`.

## 6. FLC methodologies

- **Annotation-count FLC:** `fine annotations / (fine + coarse annotations) × 100`.
- **Bounding-box-area FLC:** `fine clipped bbox area / (fine + coarse clipped bbox area) × 100`. A bounding box is not called a segmentation mask.
- **SAM3 mask-area FLC:** `fine same-class union mask area / (fine + coarse exclusive union mask areas) × 100`. Same-class overlaps are unioned once. Pixels shared by fine and coarse class unions are excluded from both primary fine and coarse areas (not assigned to either class); their amount is reported per image and pooled.

Pooled FLC divides pooled numerators by pooled denominators. Mean and median per-image FLC are separate summaries and are not treated as pooled estimates. Count and area FLC differ because particle counts and particle sizes need not be proportional.

## 7. Ambiguous categories

The primary metrics exclude `touching` and `unsure`. The sensitivity calculation allocates {config['unsure_to_fine_fraction']:.1f} of unsure and {config['touching_to_fine_fraction']:.1f} of touching count/area to fine; the complement is assigned to coarse. This is an assumption analysis, not an inferred reclassification.

{uncertainty_table}

## 8. SAM3 threshold sensitivity

Model output was generated once per annotated particle, the single winning candidate query was locked once (eliminating cross-threshold candidate switching), and its probability map was evaluated at thresholds 0.3–0.7. Thus text prompt, input image, box prompt, score threshold, model, and selected candidate query are all held strictly fixed across thresholds; only `mask_threshold` changes.

{threshold_table}

Threshold sensitivity describes how this segmentation setting changes the estimate. It is not proof of segmentation accuracy because reference segmentation masks were unavailable. Threshold 0.5 is retained as the pre-specified baseline/reference (T3); no threshold is claimed to be objectively “best” without mask ground truth and human visual quality review.

## 9. Particle-level features

`csv/particle_features.csv` contains one record per annotation per threshold, including failures. Successful masks report confidence, candidate diagnostics, original clipped bounding-box area, actual mask area, perimeter, mask bounding-box dimensions, aspect ratio, solidity, extent/fill ratio, equivalent diameter, circularity, and component count. Zero denominators are stored as blank/undefined rather than fabricated values. Field definitions are in `csv/README.md`.

## 10. Visual results and review material

Representative original images, COCO-box views, class-union masks, class overlays, instance overlays, and five-threshold panels are under `visualisations/`. `experiments/baseline_05/visual_qc_overlays/` contains {qc_overlay_count} labelled baseline QC overlays covering the {config['visual_images']} representative images and sampled failure cases. The gallery manifest has {len(gallery_manifest)} heuristic review examples.

## 11. Failure analysis

Baseline status counts: `{json.dumps(status_counts, sort_keys=True)}`. All missing files, unreadable images, invalid boxes, empty masks after refinement, no-candidate outputs, and inference errors are retained in `reports/failures_and_exclusions.csv` and in the particle CSV rather than silently dropped.

## 12. Limitations

The model is prompted with COCO boxes, so this pipeline does not detect arbitrary tea particles in unannotated photographs. The labels have no usable segmentation polygons; IoU, Dice, precision, recall, and segmentation accuracy therefore were not calculated. Cross-class mask conflicts are conservatively excluded from primary mask FLC. SAM3 confidence and predicted-box IoU are candidate-selection diagnostics, not mask-quality ground truth.

## 13. Conclusions and recommended next steps

The package provides reproducible count-, box-area-, and SAM3-mask-area FLC measurements and a controlled threshold-sensitivity analysis on the same sample. Use the difference between methods as a methodological finding: counts weight every labelled particle equally, whereas area methods weight large particles more heavily. Next, obtain manually traced masks for a small held-out validation set (e.g. 50–100 unaugmented images), evaluate segmentation quality against them, and train/validate a detector so the workflow can run without annotation boxes.
"""
    (output_dir / "reports" / "final_experimental_report.md").write_text(report, encoding="utf-8")

    output_readme = f"""# Tea FLC final experiment package (V4)

This directory was generated by `tea_flc_pipelineV4` version {__version__} on {metadata['finished_at']}.

- Main report: `reports/final_experimental_report.md`
- Presentation summary: `presentation/results_summary.md`
- Exact selected images: `csv/selected_images.csv`
- Full per-particle results: `csv/particle_features.csv`
- Per-image all-method results: `csv/image_estimates.csv`
- Live progress snapshot: `checkpoints/progress.json`
- Resume state: `checkpoints/run_state.json`
"""
    (output_dir / "README.md").write_text(output_readme, encoding="utf-8")

    presentation_summary = f"""# Presentation-ready results summary

## Main result (same {actual_n}-image sample)

{method_table}

## Threshold decision

T3 (mask threshold 0.5) is the pre-specified presentation reference. It is a central tested setting and the original baseline setting, not a threshold chosen for the largest FLC value. No objectively best threshold can be claimed without reference masks; use the threshold panels and the QC gallery for visual review.

## Important observations

- Fine/coarse annotation counts: {annotation_counts['fine']} / {annotation_counts['coarse']}.
- Baseline successful / empty / failed SAM3 attempts: {baseline_summary['successful_segmentations']} / {baseline_summary['empty_masks_after_refinement']} / {baseline_summary['failed_segmentations']}.
- Pooled SAM3 fine/coarse mask areas: {int(baseline_summary['total_fine_mask_union_area_pixels'])} / {int(baseline_summary['total_coarse_mask_union_area_pixels'])} pixels.
- Count- and area-based FLC need not agree because they weight particles differently.

## Most useful figures

{chr(10).join('- `' + graph + '`' for graph in graphs)}

## Final-slide conclusion

“On a fixed, reproducible sample of {actual_n} images, FLC depends materially on whether particles are weighted by count, annotated box area, or SAM3 mask area. The SAM3 comparison is useful for sensitivity analysis, but segmentation accuracy still requires manually traced reference masks on a held-out validation subset.”
"""
    presentation_dir = output_dir / "presentation"
    presentation_dir.mkdir(parents=True, exist_ok=True)
    (presentation_dir / "results_summary.md").write_text(presentation_summary, encoding="utf-8")
    (presentation_dir / "key_tables.md").write_text(
        "# Key tables\n\n## FLC methods\n\n" + method_table + "\n\n## Threshold sensitivity\n\n" + threshold_table + "\n\n## Ambiguity sensitivity\n\n" + uncertainty_table + "\n",
        encoding="utf-8",
    )
    (presentation_dir / "slide_recommendations.md").write_text(
        f"""# Slide recommendations

1. **Objective and data:** concise project objective; report the {actual_n}-image sample ({', '.join(src['split'] for src in metadata['inputs']['sources'])}) and COCO box-only labels.
2. **Workflow:** annotation count → clipped-box area → SAM3 text+box masks; state that SAM3 uses annotation boxes as prompts.
3. **Main methods result:** `graphs/flc_method_comparison.png` and the first table in `key_tables.md`.
4. **Threshold study:** `graphs/threshold_sensitivity.png` and one panel from `visualisations/threshold_comparisons/`.
5. **Particle evidence:** `graphs/particle_area_distribution.png`, `graphs/bbox_vs_mask_area.png`, and a representative instance overlay.
6. **Per-image variation:** `graphs/per_image_flc_distribution.png` and `graphs/particle_count_distribution.png`.
7. **Quality control and limitations:** `graphs/segmentation_success_rate.png` plus the gallery manifest; explain that labels are review cues, not accuracy labels.
8. **Conclusion/future work:** use `results_summary.md` final-slide conclusion; prioritise a small manually traced mask subset and detector validation.
""",
        encoding="utf-8",
    )
    (output_dir / "csv" / "README.md").write_text(
        """# CSV column guide

- `particle_features.csv`: one COCO annotation at one mask threshold. `image_id` and `annotation_id` are globally unique across splits; `source_split`, `source_image_id`, and `source_annotation_id` preserve the original COCO identifiers.
- `image_estimates.csv`: one selected image at one threshold. `annotation_count_*`, `bbox_area_*`, and `sam3_mask_area_*` are deliberately distinct. `*_union_area_pixels` means same-class union; fine/coarse shared pixels are reported separately and excluded from the primary fine/coarse mask calculation.
- `annotation_baseline.csv` and `bbox_area_baseline.csv`: threshold-independent COCO baselines for the selected sample.
- `sam3_mask_area_results.csv`: all per-image SAM3 results across thresholds.
- `selected_images.csv`: reproducibility inventory and exact selected sample.

FLC percentages are blank when their denominator is zero. Area units are pixels (or pixels² for rectangular bounding-box area); no physical-area calibration was supplied.
""",
        encoding="utf-8",
    )


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="Run optimized V4 SAM3 tea FLC threshold experiments.")
    command.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT, help="Root folder containing split subdirectories (e.g. valid/, test/).")
    command.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS), help="Split folder names under --dataset-root to combine (default: valid test).")
    command.add_argument("--annotation-file", type=Path, default=None, help="Optional explicit single COCO JSON file (overrides --dataset-root/--splits).")
    command.add_argument("--image-dir", type=Path, default=None, help="Optional explicit image directory when using --annotation-file.")
    command.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    command.add_argument("--sample-size", type=int, default=0, help="0 or negative selects ALL eligible images; positive samples N images deterministically.")
    command.add_argument("--include-all-images", action="store_true", help="Include images without fine/coarse labels.")
    command.add_argument("--deduplicate-roboflow", action="store_true", help="Keep only one copy per Roboflow .rf.<hash> base stem within each split.")
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--model-id", default="facebook/sam3")
    command.add_argument("--text-prompt", default="tea leaf")
    command.add_argument("--score-threshold", type=float, default=0.05)
    command.add_argument("--box-scale", type=float, default=1.0)
    command.add_argument("--candidate-iou-weight", type=float, default=1.0)
    command.add_argument("--min-component-pixels", type=int, default=8)
    command.add_argument("--fill-mask-holes", action="store_true", help="Fill interior holes after component filtering.")
    command.add_argument("--autocontrast", action="store_true")
    command.add_argument("--contrast-factor", type=float, default=1.0)
    command.add_argument("--sharpness-factor", type=float, default=1.0)
    command.add_argument("--unsure-to-fine-fraction", type=float, default=0.5)
    command.add_argument("--touching-to-fine-fraction", type=float, default=0.0)
    command.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    command.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    command.add_argument("--local-files-only", action="store_true", help="Refuse Hugging Face downloads; require a cached SAM3 model.")
    command.add_argument("--visual-images", type=int, default=10, help="Number of fixed sample images given full threshold visual bundles.")
    command.add_argument("--resume", action="store_true", help="Resume only an exactly matching checkpointed run.")
    return command


def validate_arguments(args: argparse.Namespace) -> None:
    if (args.annotation_file is None) != (args.image_dir is None):
        raise ValueError("Pass both --annotation-file and --image-dir together, or use --dataset-root and --splits")
    if args.visual_images < 0:
        raise ValueError("visual-images cannot be negative")
    if args.box_scale <= 0:
        raise ValueError("box-scale must be positive")
    if args.min_component_pixels < 0:
        raise ValueError("min-component-pixels cannot be negative")
    for value, name in ((args.unsure_to_fine_fraction, "unsure-to-fine-fraction"), (args.touching_to_fine_fraction, "touching-to-fine-fraction")):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")


def resolve_sources(args: argparse.Namespace) -> list[tuple[str, Path, Path]]:
    if args.annotation_file is not None and args.image_dir is not None:
        return [("custom", args.annotation_file.expanduser().resolve(), args.image_dir.expanduser().resolve())]
    root = args.dataset_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root not found: {root}")
    sources: list[tuple[str, Path, Path]] = []
    for split_name in args.splits:
        split_dir = root / split_name
        ann_file = split_dir / "_annotations.coco.json"
        if not split_dir.is_dir():
            raise NotADirectoryError(f"Split directory not found: {split_dir}")
        if not ann_file.is_file():
            raise FileNotFoundError(f"Annotation file not found: {ann_file}")
        sources.append((split_name, ann_file, split_dir))
    return sources


def validate_final_outputs(
    output_dir: Path,
    selected_ids: list[int],
    image_rows: dict[float, list[dict[str, Any]]],
    particle_rows: dict[float, list[dict[str, Any]]],
    graphs: list[str],
) -> None:
    """Fail loudly if the result package is incomplete or invariants diverge."""
    required = [
        output_dir / "README.md",
        output_dir / "experiment_metadata.json",
        output_dir / "reports" / "final_experimental_report.md",
        output_dir / "reports" / "dataset_summary.json",
        output_dir / "reports" / "baseline_summary.json",
        output_dir / "reports" / "threshold_comparison.csv",
        output_dir / "reports" / "method_comparison.csv",
        output_dir / "reports" / "failures_and_exclusions.csv",
        output_dir / "csv" / "particle_features.csv",
        output_dir / "csv" / "image_estimates.csv",
        output_dir / "csv" / "selected_images.csv",
        output_dir / "presentation" / "results_summary.md",
        output_dir / "experiments" / "baseline_05" / "summary.json",
    ]
    for threshold in THRESHOLDS:
        required.append(output_dir / "experiments" / threshold_dir_name(threshold) / "summary.json")

    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError("Result-package verification failed; missing/empty: " + ", ".join(missing))
    for json_path in (output_dir / "experiment_metadata.json", output_dir / "reports" / "dataset_summary.json", output_dir / "reports" / "baseline_summary.json"):
        read_json(json_path)

    expected = set(selected_ids)
    for threshold, rows in image_rows.items():
        observed = {int(row["image_id"]) for row in rows}
        if observed != expected or len(rows) != len(selected_ids):
            raise RuntimeError(f"Threshold {threshold:.1f} does not contain precisely the saved selected image sample")

    # Verify V4 invariant: candidate_index must never switch across thresholds.
    by_annotation: dict[tuple[int, int], set[Any]] = {}
    for threshold in THRESHOLDS:
        for row in particle_rows[threshold]:
            key = (int(row["image_id"]), int(row["annotation_id"]))
            by_annotation.setdefault(key, set()).add(row.get("candidate_index"))
    switched = [key for key, indices in by_annotation.items() if len(indices) > 1]
    if switched:
        raise RuntimeError(f"Candidate-consistency invariant violated on {len(switched)} annotations")

    if not graphs:
        raise RuntimeError("No data-derived graphs were generated")
    for graph in graphs:
        graph_path = output_dir / graph
        if not graph_path.is_file() or graph_path.stat().st_size == 0:
            raise RuntimeError(f"Graph missing or empty: {graph_path}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_arguments(args)
    sources = resolve_sources(args)
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"Output directory already contains files: {output_dir}. Use --resume only for an exactly matching interrupted run.")
    output_dir.mkdir(parents=True, exist_ok=True)
    prepare_output_tree(output_dir)
    logger = setup_logging(output_dir)
    started_at = iso_now()
    wall_started = time.perf_counter()

    config = {
        "pipeline_version": __version__,
        "model_id": args.model_id,
        "text_prompt": args.text_prompt,
        "score_threshold": args.score_threshold,
        "mask_thresholds": list(THRESHOLDS),
        "box_scale": args.box_scale,
        "candidate_iou_weight": args.candidate_iou_weight,
        "min_component_pixels": args.min_component_pixels,
        "fill_mask_holes": args.fill_mask_holes,
        "autocontrast": args.autocontrast,
        "contrast_factor": args.contrast_factor,
        "sharpness_factor": args.sharpness_factor,
        "unsure_to_fine_fraction": args.unsure_to_fine_fraction,
        "touching_to_fine_fraction": args.touching_to_fine_fraction,
        "requested_device": args.device,
        "dtype": args.dtype,
        "local_files_only": args.local_files_only,
        "visual_images": args.visual_images,
        "deduplicate_roboflow": args.deduplicate_roboflow,
        "include_all_images": args.include_all_images,
    }
    images, categories, annotations_by_image, source_records = load_coco_sources(sources)
    sample_arg = None if args.sample_size <= 0 else args.sample_size
    selected_ids, inventory = select_reproducible_sample(
        images,
        categories,
        annotations_by_image,
        sample_size=sample_arg,
        seed=args.seed,
        primary_only=not args.include_all_images,
        deduplicate_roboflow=args.deduplicate_roboflow,
    )
    if not selected_ids:
        raise RuntimeError("No eligible images found for the requested splits/filters")

    eligible_count = sum(1 for row in inventory if row["eligible"])
    if sample_arg is None or sample_arg >= eligible_count:
        sampling_method = "all eligible images in sorted global image_id order"
    else:
        sampling_method = f"random.Random({args.seed}).sample(sorted(eligible image IDs), k={len(selected_ids)}); sorted for processing"

    selected_set = set(selected_ids)
    selected_inventory = []
    for row in inventory:
        if row["image_id"] in selected_set:
            selected_inventory.append({**row, "processing_order": selected_ids.index(row["image_id"]) + 1, "sampling_seed": args.seed, "sampling_method": sampling_method})
    selected_inventory.sort(key=lambda row: row["processing_order"])
    write_csv(output_dir / "csv" / "selected_images.csv", selected_inventory)

    run_signature = {
        "pipeline_version": __version__,
        "sources": [{"split": src["split"], "annotation_sha256": src["annotation_sha256"]} for src in source_records],
        "selected_image_ids": selected_ids,
        "config": config,
        "sampling_seed": args.seed,
    }
    completed_ids: set[int] = set()
    particle_rows: dict[float, list[dict[str, Any]]] = {threshold: [] for threshold in THRESHOLDS}
    image_rows: dict[float, list[dict[str, Any]]] = {threshold: [] for threshold in THRESHOLDS}
    failure_rows: list[dict[str, Any]] = []
    shared_forward_seconds = 0.0
    vision_encode_seconds = 0.0
    prior_wall_seconds = 0.0
    if args.resume and checkpoint_path(output_dir).is_file():
        (
            completed_ids,
            particle_rows,
            image_rows,
            failure_rows,
            shared_forward_seconds,
            vision_encode_seconds,
            prior_wall_seconds,
        ) = load_checkpoint(output_dir, run_signature)
        logger.info("Resuming %d complete images; %d remain", len(completed_ids), len(selected_ids) - len(completed_ids))
    elif args.resume:
        raise FileNotFoundError(f"No checkpoint available for --resume: {checkpoint_path(output_dir)}")

    remaining_ids = [image_id for image_id in selected_ids if image_id not in completed_ids]
    failure_visual_dir = output_dir / "visualisations" / "failure_examples"
    existing_failure_visuals = len(list(failure_visual_dir.glob("*.png"))) if failure_visual_dir.is_dir() else 0
    representative_ids = set(selected_ids[: min(args.visual_images, len(selected_ids))])
    model_environment: dict[str, Any] = {
        "device_requested": args.device,
        "device_used": "not_loaded (all images restored from checkpoint)",
        "dtype": args.dtype,
        "mps_available": None,
        "mps_built": None,
        "pytorch_enable_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    }

    logger.info(
        "Starting V4 run: total=%d remaining=%d splits=%s output=%s",
        len(selected_ids),
        len(remaining_ids),
        [src["split"] for src in source_records],
        output_dir,
    )
    write_progress_status(
        output_dir,
        status="running" if remaining_ids else "finalizing",
        completed=len(completed_ids),
        total=len(selected_ids),
        elapsed_seconds=prior_wall_seconds,
        session_completed=0,
        session_elapsed_seconds=0.0,
        last_image_id=None,
        last_split=None,
        last_file_name=None,
    )

    if remaining_ids:
        segmenter = SAM3Segmenter(
            model_id=args.model_id,
            text_prompt=args.text_prompt,
            box_scale=args.box_scale,
            score_threshold=args.score_threshold,
            candidate_iou_weight=args.candidate_iou_weight,
            min_mask_pixels=max(1, args.min_component_pixels),
            requested_device=args.device,
            dtype_name=args.dtype,
            local_files_only=args.local_files_only,
        )
        model_environment = segmenter.environment_info()
        loop_started = time.perf_counter()
        session_done = 0
        for image_id in tqdm(remaining_ids, desc="SAM3 V4 experiments"):
            result_particles, result_images, result_failures, forward_seconds, vision_secs, saved_failure_visuals = process_one_image(
                image_id=image_id,
                image_info=images[image_id],
                annotations=annotations_by_image.get(image_id, []),
                categories=categories,
                segmenter=segmenter,
                config=config,
                output_dir=output_dir,
                representative_ids=representative_ids,
                failure_visuals_remaining=max(0, 10 - existing_failure_visuals),
                logger=logger,
            )
            existing_failure_visuals += saved_failure_visuals
            for threshold in THRESHOLDS:
                particle_rows[threshold].extend(result_particles[threshold])
                image_rows[threshold].append(result_images[threshold])
            failure_rows.extend(result_failures)
            save_image_checkpoint(
                output_dir,
                image_id=image_id,
                particle_rows=result_particles,
                image_rows=result_images,
                failure_rows=result_failures,
                shared_forward_seconds=forward_seconds,
                vision_encode_seconds=vision_secs,
            )
            completed_ids.add(image_id)
            session_done += 1
            shared_forward_seconds += forward_seconds
            vision_encode_seconds += vision_secs
            session_elapsed = time.perf_counter() - loop_started
            total_wall_so_far = prior_wall_seconds + (time.perf_counter() - wall_started)
            serialise_checkpoint(
                output_dir,
                run_signature=run_signature,
                completed_image_ids=completed_ids,
                shared_forward_seconds=shared_forward_seconds,
                vision_encode_seconds=vision_encode_seconds,
                prior_wall_seconds=total_wall_so_far,
            )
            progress = write_progress_status(
                output_dir,
                status="running",
                completed=len(completed_ids),
                total=len(selected_ids),
                elapsed_seconds=total_wall_so_far,
                session_completed=session_done,
                session_elapsed_seconds=session_elapsed,
                last_image_id=image_id,
                last_split=str(images[image_id].get("source_split", "default")),
                last_file_name=str(images[image_id].get("file_name", "")),
            )
            if session_done == 1 or len(completed_ids) % 10 == 0 or len(completed_ids) == len(selected_ids):
                logger.info(
                    "Progress: %d/%d (%.1f%%) | elapsed=%s | eta=%s | rate=%s img/h | last=%s:%s",
                    progress["completed_images"],
                    progress["total_images"],
                    progress["percent_complete"],
                    progress["elapsed_human"],
                    progress["eta_human"],
                    progress["images_per_hour"],
                    progress["last_split"],
                    progress["last_image_id"],
                )

    if set(selected_ids) != completed_ids:
        raise RuntimeError("Run ended before every selected image completed; checkpoint has been preserved for --resume.")
    for threshold in THRESHOLDS:
        particle_rows[threshold].sort(key=lambda row: (int(row["image_id"]), int(row["annotation_id"])))
        image_rows[threshold].sort(key=lambda row: int(row["image_id"]))

    threshold_summaries = [threshold_summary(threshold, image_rows[threshold], particle_rows[threshold], config=config) for threshold in THRESHOLDS]
    baseline_summary = next(summary for summary in threshold_summaries if abs(summary["mask_threshold"] - BASELINE_THRESHOLD) < 1e-9)
    method_rows = make_method_rows(baseline_summary)
    uncertainty_rows = make_uncertainty_rows(baseline_summary, config)

    for threshold, summary in zip(THRESHOLDS, threshold_summaries):
        destinations = [output_dir / "experiments" / threshold_dir_name(threshold)]
        if threshold == BASELINE_THRESHOLD:
            destinations.append(output_dir / "experiments" / "baseline_05")
        for destination in destinations:
            destination.mkdir(parents=True, exist_ok=True)
            write_csv(destination / "particle_features.csv", particle_rows[threshold])
            write_csv(destination / "image_estimates.csv", image_rows[threshold])
            write_json(destination / "summary.json", summary)

    all_particles = [row for threshold in THRESHOLDS for row in particle_rows[threshold]]
    all_image_rows = [row for threshold in THRESHOLDS for row in image_rows[threshold]]
    write_csv(output_dir / "csv" / "particle_features.csv", all_particles)
    write_csv(output_dir / "csv" / "image_estimates.csv", all_image_rows)
    annotation_fields = {"image_id", "source_split", "source_image_id", "file_name", "image_status", "fine_annotation_count", "coarse_annotation_count", "touching_annotation_count", "unsure_annotation_count", "annotation_count_flc_percent", "annotation_uncertainty_adjusted_count_flc_percent"}
    bbox_fields = {"image_id", "source_split", "source_image_id", "file_name", "image_status", "fine_bbox_area_pixels", "coarse_bbox_area_pixels", "touching_bbox_area_pixels", "unsure_bbox_area_pixels", "bbox_area_flc_percent", "bbox_uncertainty_adjusted_area_flc_percent"}
    write_csv(output_dir / "csv" / "annotation_baseline.csv", [{key: row[key] for key in row if key in annotation_fields} for row in image_rows[BASELINE_THRESHOLD]])
    write_csv(output_dir / "csv" / "bbox_area_baseline.csv", [{key: row[key] for key in row if key in bbox_fields} for row in image_rows[BASELINE_THRESHOLD]])
    write_csv(output_dir / "csv" / "sam3_mask_area_results.csv", all_image_rows)
    write_csv(output_dir / "reports" / "threshold_comparison.csv", [{key: (json.dumps(value, sort_keys=True) if isinstance(value, dict) else value) for key, value in summary.items()} for summary in threshold_summaries])
    write_json(output_dir / "reports" / "threshold_comparison.json", threshold_summaries)
    write_csv(output_dir / "reports" / "method_comparison.csv", method_rows)
    write_json(output_dir / "reports" / "method_comparison.json", method_rows)
    write_csv(output_dir / "reports" / "uncertainty_sensitivity.csv", uncertainty_rows)
    write_csv(output_dir / "reports" / "failures_and_exclusions.csv", failure_rows, required_fields=("scope", "status", "image_id", "source_split", "file_name", "mask_threshold", "annotation_id", "class_label", "message"))

    finished_at = iso_now()
    wall_clock_seconds = prior_wall_seconds + (time.perf_counter() - wall_started)
    runtime_rows = [
        {
            "experiment": "all_thresholds_shared_forward_pass",
            "thresholds": ",".join(str(value) for value in THRESHOLDS),
            "images": len(selected_ids),
            "wall_clock_seconds": wall_clock_seconds,
            "shared_sam3_forward_seconds": shared_forward_seconds,
            "vision_encode_seconds": vision_encode_seconds,
            "note": "One model forward pass and one candidate mask interpolation per annotation across all five thresholds.",
        }
    ] + [
        {
            "experiment": threshold_dir_name(summary["mask_threshold"]),
            "thresholds": summary["mask_threshold"],
            "images": summary["images_selected"],
            "wall_clock_seconds": None,
            "shared_sam3_forward_seconds": None,
            "vision_encode_seconds": None,
            "note": "Threshold-specific binarisation used the single selected candidate probability map.",
        }
        for summary in threshold_summaries
    ]
    write_csv(output_dir / "logs" / "experiment_runtime.csv", runtime_rows)
    metadata = {
        "project": "Tea Fine Leaf Content (FLC%) SAM3 experimental pipeline V4",
        "pipeline_version": __version__,
        "started_at": started_at,
        "finished_at": finished_at,
        "inputs": {
            "sources": source_records,
            "coco_images": len(images),
            "coco_annotations": sum(len(v) for v in annotations_by_image.values()),
            "coco_categories": categories,
        },
        "sampling": {
            "seed": args.seed,
            "requested_sample_size": args.sample_size,
            "actual_sample_size": len(selected_ids),
            "eligible_images": eligible_count,
            "deduplicate_roboflow": args.deduplicate_roboflow,
            "include_all_images": args.include_all_images,
            "method": sampling_method,
            "selected_image_ids": selected_ids,
        },
        "configuration": config,
        "model_environment": model_environment,
        "runtime": {
            "wall_clock_seconds": wall_clock_seconds,
            "shared_sam3_forward_seconds": shared_forward_seconds,
            "vision_encode_seconds": vision_encode_seconds,
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "completion": {
            "completed_image_count": len(completed_ids),
            "thresholds": list(THRESHOLDS),
            "note": f"Completed {len(selected_ids)} images across splits {[src['split'] for src in source_records]}.",
        },
    }
    write_json(output_dir / "experiment_metadata.json", metadata)
    write_json(output_dir / "reports" / "baseline_summary.json", baseline_summary)
    write_json(output_dir / "reports" / "dataset_summary.json", {"baseline_threshold": BASELINE_THRESHOLD, "baseline_summary": baseline_summary, "threshold_summaries": threshold_summaries, "notes": {"fine_coarse_overlap": "Fine/coarse shared mask pixels are excluded from both primary classes.", "pooled_vs_per_image": "Pooled ratios and mean/median per-image ratios are calculated separately."}})
    write_json(output_dir / "configuration" / "experiment_config.json", config)
    write_json(output_dir / "configuration" / "model_configuration.json", model_environment)
    (output_dir / "configuration" / "environment_information.txt").write_text(
        "\n".join(f"{key}: {value}" for key, value in {**metadata["runtime"], **model_environment}.items()) + "\n",
        encoding="utf-8",
    )

    qc_overlay_dir = output_dir / "experiments" / "baseline_05" / "visual_qc_overlays"
    qc_overlay_count = len(list(qc_overlay_dir.glob("*.png"))) if qc_overlay_dir.is_dir() else 0
    gallery_manifest = generate_representative_gallery(output_dir, image_rows[BASELINE_THRESHOLD], particle_rows[BASELINE_THRESHOLD])
    graphs = generate_graphs(
        output_dir,
        method_rows=method_rows,
        threshold_rows=threshold_summaries,
        baseline_image_rows=image_rows[BASELINE_THRESHOLD],
        baseline_particle_rows=particle_rows[BASELINE_THRESHOLD],
        logger=logger,
    )
    write_documentation(
        output_dir,
        metadata=metadata,
        config=config,
        baseline_summary=baseline_summary,
        threshold_summaries=threshold_summaries,
        method_rows=method_rows,
        uncertainty_rows=uncertainty_rows,
        gallery_manifest=gallery_manifest,
        graphs=graphs,
        qc_overlay_count=qc_overlay_count,
    )
    validate_final_outputs(output_dir, selected_ids, image_rows, particle_rows, graphs)
    write_progress_status(
        output_dir,
        status="completed",
        completed=len(completed_ids),
        total=len(selected_ids),
        elapsed_seconds=wall_clock_seconds,
        session_completed=len(remaining_ids),
        session_elapsed_seconds=wall_clock_seconds - prior_wall_seconds,
        last_image_id=selected_ids[-1] if selected_ids else None,
        last_split=str(images[selected_ids[-1]].get("source_split", "default")) if selected_ids else None,
        last_file_name=str(images[selected_ids[-1]].get("file_name", "")) if selected_ids else None,
    )
    logger.info("Run completed and output package verified: %s", output_dir)
    return {"output_dir": output_dir, "baseline_summary": baseline_summary, "wall_clock_seconds": wall_clock_seconds, "graphs": graphs}


def main() -> int:
    args = parser().parse_args()
    try:
        result = run(args)
    except Exception as exc:
        print(f"PIPELINE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    summary = result["baseline_summary"]
    print("\n" + "=" * 72)
    print("TEA FLC V4 EXPERIMENT PACKAGE COMPLETE")
    print("=" * 72)
    print(f"Images processed: {summary['images_selected']}")
    print(f"Successful segmentations: {summary['successful_segmentations']}")
    print(f"Failed segmentations: {summary['failed_segmentations']}")
    print(f"Empty masks after refinement: {summary['empty_masks_after_refinement']}")
    print(f"Annotation-count FLC: {summary['pooled_annotation_count_flc_percent']}")
    print(f"Bounding-box-area FLC: {summary['pooled_bbox_area_flc_percent']}")
    print(f"SAM3 mask-area FLC (T3=0.5): {summary['pooled_sam3_mask_area_flc_percent']}")
    print("Threshold reference: T3 = 0.5 (pre-specified; no accuracy-based best threshold claimed)")
    print(f"Runtime: {result['wall_clock_seconds']:.1f} seconds ({format_duration(result['wall_clock_seconds'])})")
    print(f"Output directory: {result['output_dir']}")
    print(f"Final report: {result['output_dir'] / 'reports' / 'final_experimental_report.md'}")
    print(f"Presentation summary: {result['output_dir'] / 'presentation' / 'results_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
