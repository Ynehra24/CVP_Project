"""
End-to-end tea particle segmentation and experimental FLC estimation.

Run:
    python flc_pipeline.py

This version processes COCO images that already have bounding-box annotations.
For arbitrary new photographs without boxes, a separate detector is required.
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from preprocessing import (
    load_coco,
    build_coco_indices,
    resolve_image_path,
    load_rgb_image,
)
from segmentation import SAM3Segmenter, refine_mask
from features import (
    mask_features,
    estimate_flc,
    resolve_cross_class_overlap,
)


# ============================================================
# CONFIGURATION — EDIT THESE PATHS
# ============================================================

ANNOTATION_FILE = Path(
    "/Users/yatharthnehva/Downloads/tea project.v2i.coco/train/_annotations.coco.json"
)

IMAGE_DIR = Path(
    "/Users/yatharthnehva/Downloads/tea project.v2i.coco/train"
)

OUTPUT_DIR = Path(
    "/Users/yatharthnehva/Downloads/tea_flc_pipeline_results"
)

MODEL_ID = "facebook/sam3"
TEXT_PROMPT = "tea leaf"

# None = process every image with annotations.
# Set to an integer (e.g. 10) for a quick test.
MAX_IMAGES = 5

# Use original COCO box based on the visual comparison.
BOX_SCALE = 1.0

SCORE_THRESHOLD = 0.05
MASK_THRESHOLD = 0.5

# Mask cleanup. Set to 0 to disable component filtering.
MIN_COMPONENT_PIXELS = 8
FILL_MASK_HOLES = False

# Image enhancement is disabled initially.
AUTOCONTRAST = False
CONTRAST_FACTOR = 1.0
SHARPNESS_FACTOR = 1.0

# Ambiguous-class allocation for the adjusted estimates.
# 0.5 means split unsure particles/area equally between fine and coarse.
UNSURE_TO_FINE_FRACTION = 0.5

# Touching objects are excluded from primary FLC estimates.
# For the adjusted estimate, they are assigned 0% to fine by default.
TOUCHING_TO_FINE_FRACTION = 0.0

VALID_CLASSES = {"fine", "coarse", "touching", "unsure"}

CLASS_COLORS = {
    "fine": (40, 220, 70),
    "coarse": (240, 70, 70),
    "touching": (50, 150, 255),
    "unsure": (255, 220, 30),
}

OVERLAY_ALPHA = 0.42


# ============================================================
# OUTPUT LOCATIONS
# ============================================================

MASK_DIR = OUTPUT_DIR / "masks"
OVERLAY_DIR = OUTPUT_DIR / "overlays"
INSTANCE_DIR = OUTPUT_DIR / "instance_overlays"
REPORT_DIR = OUTPUT_DIR / "reports"

PARTICLE_CSV = REPORT_DIR / "particle_features.csv"
IMAGE_CSV = REPORT_DIR / "image_estimates.csv"
SUMMARY_JSON = REPORT_DIR / "dataset_summary.json"


def save_mask(mask: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def blend_mask(image_array, mask, color):
    output = image_array.copy()
    color_array = np.asarray(color, dtype=np.float32)
    output[mask] = (
        (1.0 - OVERLAY_ALPHA) * output[mask]
        + OVERLAY_ALPHA * color_array
    ).astype(np.uint8)
    return output


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print(f"[CSV] No rows to write: {path}")
        return

    # Preserve all keys even when some rows have missing values.
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("TEA PARTICLE SEGMENTATION + FLC ESTIMATION")
    print("=" * 78)
    print("Python:", os.sys.executable)
    print("Annotation file:", ANNOTATION_FILE)
    print("Image directory:", IMAGE_DIR)
    print("Output directory:", OUTPUT_DIR)

    coco = load_coco(ANNOTATION_FILE)
    images, categories, annotations_by_image = build_coco_indices(coco)

    # Full-dataset annotation counts are reported separately from the
    # segmentation sample so users can distinguish the two populations.
    annotation_counts = Counter()
    for ann in coco["annotations"]:
        name = categories.get(int(ann["category_id"]))
        if name in VALID_CLASSES:
            annotation_counts[name] += 1

    print("\nCOCO annotation counts:")
    for name in sorted(VALID_CLASSES):
        print(f"  {name}: {annotation_counts[name]}")

    image_ids = sorted(
        image_id for image_id in annotations_by_image
        if image_id in images
    )

    if MAX_IMAGES is not None:
        image_ids = image_ids[:MAX_IMAGES]

    print(f"\nImages to process: {len(image_ids)}")

    segmenter = SAM3Segmenter(
        model_id=MODEL_ID,
        text_prompt=TEXT_PROMPT,
        box_scale=BOX_SCALE,
        score_threshold=SCORE_THRESHOLD,
        mask_threshold=MASK_THRESHOLD,
    )

    particle_rows = []
    image_rows = []

    dataset_counts = Counter()
    dataset_area = Counter()
    failed_count = 0
    processed_images = 0
    missing_images = 0

    for image_id in tqdm(image_ids, desc="Processing images"):
        image_info = images[image_id]
        image_path = resolve_image_path(IMAGE_DIR, image_info["file_name"])

        if not image_path.is_file():
            print(f"\n[SKIP] Missing image: {image_path}")
            missing_images += 1
            continue

        try:
            image, image_array = load_rgb_image(
                image_path,
                autocontrast=AUTOCONTRAST,
                contrast_factor=CONTRAST_FACTOR,
                sharpness_factor=SHARPNESS_FACTOR,
            )
        except Exception as exc:
            print(f"\n[SKIP] Could not load {image_path}: {exc}")
            missing_images += 1
            continue

        height, width = image_array.shape[:2]
        annotations = annotations_by_image[image_id]

        # Store each instance mask and its class.
        instance_records = []
        image_class_counts = Counter()
        image_particle_rows = []

        for ann in annotations:
            category_id = int(ann["category_id"])
            class_name = categories.get(category_id)

            if class_name not in VALID_CLASSES:
                continue

            image_class_counts[class_name] += 1
            dataset_counts[class_name] += 1

            ann_id = ann["id"]

            try:
                prediction = segmenter.segment(image, ann["bbox"])

                if prediction is None:
                    failed_count += 1
                    particle_rows.append({
                        "image_id": image_id,
                        "file_name": image_info["file_name"],
                        "annotation_id": ann_id,
                        "class": class_name,
                        "status": "no_mask_returned",
                    })
                    continue

                raw_mask = prediction["mask"]
                refined_mask = refine_mask(
                    raw_mask,
                    min_component_pixels=MIN_COMPONENT_PIXELS,
                    fill_holes=FILL_MASK_HOLES,
                )

                if not refined_mask.any():
                    refined_mask = raw_mask

                features = mask_features(refined_mask)

                mask_path = (
                    MASK_DIR / str(image_id)
                    / f"{ann_id}_{class_name}.png"
                )
                save_mask(refined_mask, mask_path)

                record = {
                    "annotation_id": ann_id,
                    "class": class_name,
                    "mask": refined_mask,
                    "mask_path": str(mask_path.resolve()),
                }
                instance_records.append(record)

                row = {
                    "image_id": image_id,
                    "file_name": image_info["file_name"],
                    "annotation_id": ann_id,
                    "class": class_name,
                    "status": "success",
                    "confidence": prediction["confidence"],
                    "predicted_box_iou": prediction["box_iou"],
                    "candidate_index": prediction["candidate_index"],
                    "candidate_count": prediction["candidate_count"],
                    "mask_path": str(mask_path.resolve()),
                    **features,
                }
                particle_rows.append(row)
                image_particle_rows.append(row)

            except Exception as exc:
                failed_count += 1
                print(
                    f"\n[ERROR] image={image_id}, annotation={ann_id}: {exc}"
                )
                particle_rows.append({
                    "image_id": image_id,
                    "file_name": image_info["file_name"],
                    "annotation_id": ann_id,
                    "class": class_name,
                    "status": f"error: {type(exc).__name__}: {exc}",
                })

        # Construct union masks by class. This prevents multiple instances
        # of the same class from double-counting overlapping pixels.
        class_masks = {
            name: np.zeros((height, width), dtype=bool)
            for name in VALID_CLASSES
        }

        # Separate instance overlays are retained for inspection.
        instance_overlay = image_array.copy()

        for record in instance_records:
            class_name = record["class"]
            mask = record["mask"]
            class_masks[class_name] |= mask
            instance_overlay = blend_mask(
                instance_overlay, mask, CLASS_COLORS[class_name]
            )

        # Fine/coarse pixels shared by both class unions are removed from
        # both classes before calculating the primary area estimate.
        class_masks, cross_class_overlap = resolve_cross_class_overlap(
            class_masks
        )

        class_areas = Counter({
            name: int(mask.sum())
            for name, mask in class_masks.items()
        })

        for name in VALID_CLASSES:
            dataset_area[name] += class_areas[name]

        # Class-union overlay: one colour per class.
        class_overlay = image_array.copy()
        for class_name in ("fine", "coarse", "touching", "unsure"):
            class_overlay = blend_mask(
                class_overlay,
                class_masks[class_name],
                CLASS_COLORS[class_name],
            )

        # Save overlays.
        overlay_path = OVERLAY_DIR / f"{image_id}_overlay.png"
        instance_overlay_path = INSTANCE_DIR / f"{image_id}_instances.png"

        Image.fromarray(class_overlay).save(overlay_path)
        Image.fromarray(instance_overlay).save(instance_overlay_path)

        # Per-image estimate.
        estimates = estimate_flc(
            image_class_counts,
            class_areas,
            unsure_to_fine_fraction=UNSURE_TO_FINE_FRACTION,
            touching_to_fine_fraction=TOUCHING_TO_FINE_FRACTION,
        )

        image_row = {
            "image_id": image_id,
            "file_name": image_info["file_name"],
            "image_width": width,
            "image_height": height,
            "annotations_total": sum(image_class_counts.values()),
            "successful_segmentations": len(instance_records),
            "failed_segmentations": sum(
                1 for row in particle_rows
                if row.get("image_id") == image_id
                and row.get("status") != "success"
            ),
            "fine_union_area_pixels": class_areas["fine"],
            "coarse_union_area_pixels": class_areas["coarse"],
            "touching_union_area_pixels": class_areas["touching"],
            "unsure_union_area_pixels": class_areas["unsure"],
            "fine_coarse_overlap_pixels_removed": cross_class_overlap,
            "overlay_path": str(overlay_path.resolve()),
            "instance_overlay_path": str(instance_overlay_path.resolve()),
            **estimates,
        }
        image_rows.append(image_row)
        processed_images += 1

        print(
            f"\n[IMAGE {image_id}] "
            f"count FLC={estimates['count_based_flc_percent']} | "
            f"area FLC={estimates['area_based_flc_percent']}"
        )

    # Aggregate dataset-level estimates across processed images.
    # Counts are annotation counts; areas are per-image class unions summed
    # across images, so pixels from different images are never merged.
    dataset_estimates = estimate_flc(
        dataset_counts,
        dataset_area,
        unsure_to_fine_fraction=UNSURE_TO_FINE_FRACTION,
        touching_to_fine_fraction=TOUCHING_TO_FINE_FRACTION,
    )

    write_csv(PARTICLE_CSV, particle_rows)
    write_csv(IMAGE_CSV, image_rows)

    summary = {
        "project": "Tea particle segmentation and experimental FLC estimation",
        "model": MODEL_ID,
        "text_prompt": TEXT_PROMPT,
        "box_scale": BOX_SCALE,
        "score_threshold": SCORE_THRESHOLD,
        "mask_threshold": MASK_THRESHOLD,
        "device": str(segmenter.device),
        "images_requested": len(image_ids),
        "images_processed": processed_images,
        "missing_or_unreadable_images": missing_images,
        "failed_segmentations": failed_count,
        "coco_full_dataset_annotation_counts": dict(annotation_counts),
        "processed_dataset_segmented_counts": dict(dataset_counts),
        "processed_dataset_class_union_area_pixels": dict(dataset_area),
        "processed_dataset_estimates": dataset_estimates,
        "particle_csv": str(PARTICLE_CSV.resolve()),
        "image_csv": str(IMAGE_CSV.resolve()),
        "mask_directory": str(MASK_DIR.resolve()),
        "overlay_directory": str(OVERLAY_DIR.resolve()),
        "instance_overlay_directory": str(INSTANCE_DIR.resolve()),
        "note": (
            "All FLC values are experimental estimates derived from "
            "annotation counts and/or SAM3 segmented pixel areas."
        ),
    }

    with SUMMARY_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 78)
    print("PIPELINE COMPLETE — EXPERIMENTAL ESTIMATES")
    print("=" * 78)
    print(f"Images processed: {processed_images}")
    print(f"Missing/unreadable images: {missing_images}")
    print(f"Failed segmentations: {failed_count}")

    print("\nProcessed annotation counts:")
    for name in ("fine", "coarse", "touching", "unsure"):
        print(f"  {name}: {dataset_counts[name]}")

    print("\nProcessed dataset estimates:")
    for key, value in dataset_estimates.items():
        if key.endswith("_percent"):
            print(f"  {key}: {value}")

    print("\nSaved outputs:")
    print("  Particle features:", PARTICLE_CSV.resolve())
    print("  Per-image estimates:", IMAGE_CSV.resolve())
    print("  Dataset summary:", SUMMARY_JSON.resolve())
    print("  Individual masks:", MASK_DIR.resolve())
    print("  Class overlays:", OVERLAY_DIR.resolve())
    print("  Instance overlays:", INSTANCE_DIR.resolve())


if __name__ == "__main__":
    main()
