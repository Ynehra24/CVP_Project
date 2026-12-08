
import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import csv
import torch
import numpy as np

from pathlib import Path
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import Sam3Model, Sam3Processor


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_ID = "facebook/sam3"

# YOUR DATASET PATHS
ANNOTATION_FILE = Path(
    "/Users/yatharthnehva/Downloads/tea project.v2i.coco/train/_annotations.coco.json"
)

IMAGE_DIR = Path(
    "/Users/yatharthnehva/Downloads/tea project.v2i.coco/train"
)

# OUTPUT DIRECTORY
OUTPUT_DIR = Path(
    "/Users/yatharthnehva/Downloads/sam3_ab_experiment"
)

BOX_ONLY_DIR = OUTPUT_DIR / "box_only"
TEXT_BOX_DIR = OUTPUT_DIR / "text_plus_box"

BOX_MASKS_DIR = BOX_ONLY_DIR / "masks"
TEXT_MASKS_DIR = TEXT_BOX_DIR / "masks"

BOX_OVERLAYS_DIR = BOX_ONLY_DIR / "overlays"
TEXT_OVERLAYS_DIR = TEXT_BOX_DIR / "overlays"

COMPARISON_DIR = OUTPUT_DIR / "comparisons"

REPORT_FILE = OUTPUT_DIR / "ab_comparison_report.csv"

# Process one image first. Set to None for all images.
MAX_IMAGES = 1

# Experiment prompts
TEXT_PROMPT = "tea leaf"

# Use identical thresholds for both experiments.
SCORE_THRESHOLD = 0.05
MASK_THRESHOLD = 0.5

# COCO classes
VALID_CLASSES = {
    "fine",
    "coarse",
    "touching",
    "unsure"
}

# Overlay colors
CLASS_COLORS = {
    "fine": (0, 255, 0),
    "coarse": (255, 0, 0),
    "touching": (0, 150, 255),
    "unsure": (255, 255, 0)
}

ALPHA = 0.45


# ============================================================
# 2. DEVICE
# ============================================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("=" * 75)
print("SAM3 A/B SEGMENTATION EXPERIMENT")
print("=" * 75)

print("Device:", DEVICE)
print("Python:", os.sys.executable)
print("Text prompt:", TEXT_PROMPT)


# ============================================================
# 3. LOAD MODEL
# ============================================================

print("\nLoading SAM3...")

processor = Sam3Processor.from_pretrained(MODEL_ID)

model = Sam3Model.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
).to(DEVICE)

model.eval()

print("SAM3 loaded successfully.")


# ============================================================
# 4. LOAD COCO DATASET
# ============================================================

if not ANNOTATION_FILE.is_file():
    raise FileNotFoundError(
        f"Annotation file not found: {ANNOTATION_FILE}"
    )

if not IMAGE_DIR.is_dir():
    raise NotADirectoryError(
        f"Image directory not found: {IMAGE_DIR}"
    )

with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

images = {
    image["id"]: image
    for image in coco["images"]
}

categories = {
    category["id"]: category["name"]
    for category in coco["categories"]
}

annotations_by_image = {}

for ann in coco["annotations"]:

    class_name = categories.get(ann["category_id"])

    if class_name not in VALID_CLASSES:
        continue

    annotations_by_image.setdefault(
        ann["image_id"], []
    ).append(ann)


print("\nDataset statistics:")
print("Total images:", len(images))
print("Images with annotations:", len(annotations_by_image))

for class_name in sorted(VALID_CLASSES):

    count = sum(
        1
        for ann in coco["annotations"]
        if categories.get(ann["category_id"]) == class_name
    )

    print(f"{class_name}: {count}")


# ============================================================
# 5. CREATE OUTPUT DIRECTORIES
# ============================================================

DIRECTORIES = [
    OUTPUT_DIR,
    BOX_ONLY_DIR,
    TEXT_BOX_DIR,
    BOX_MASKS_DIR,
    TEXT_MASKS_DIR,
    BOX_OVERLAYS_DIR,
    TEXT_OVERLAYS_DIR,
    COMPARISON_DIR
]

for directory in DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 6. BOUNDING BOX UTILITIES
# ============================================================

def coco_to_xyxy(bbox, image_size):

    """
    COCO format:
        [x, y, width, height]

    SAM3 format:
        [x1, y1, x2, y2]
    """

    x, y, w, h = map(float, bbox)

    image_width, image_height = image_size

    x1 = max(0, min(x, image_width - 1))
    y1 = max(0, min(y, image_height - 1))

    x2 = max(x1 + 1, min(x + w, image_width))
    y2 = max(y1 + 1, min(y + h, image_height))

    return [x1, y1, x2, y2]


def calculate_box_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)

    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    area_a = (
        max(0, ax2 - ax1) *
        max(0, ay2 - ay1)
    )

    area_b = (
        max(0, bx2 - bx1) *
        max(0, by2 - by1)
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# 7. SAM3 INFERENCE
# ============================================================

def run_sam3(image, bbox, use_text):

    """
    Run SAM3 with either:

    A. Box-only prompting
    B. Text + box prompting

    Returns every predicted candidate.
    """

    prompt_box = coco_to_xyxy(
        bbox,
        image.size
    )

    if use_text:

        inputs = processor(
            images=image,
            text=TEXT_PROMPT,
            input_boxes=[[prompt_box]],
            input_boxes_labels=[[1]],
            return_tensors="pt"
        ).to(DEVICE)

    else:

        inputs = processor(
            images=image,
            text=None,
            input_boxes=[[prompt_box]],
            input_boxes_labels=[[1]],
            return_tensors="pt"
        ).to(DEVICE)

    with torch.inference_mode():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=SCORE_THRESHOLD,
        mask_threshold=MASK_THRESHOLD,
        target_sizes=inputs["original_sizes"].tolist()
    )[0]

    masks = results["masks"]
    scores = results["scores"]
    predicted_boxes = results["boxes"]

    if len(masks) == 0:
        return [], prompt_box

    scores = scores.detach().cpu().numpy()
    predicted_boxes = predicted_boxes.detach().cpu().numpy()

    candidates = []

    for index in range(len(masks)):

        mask = masks[index]

        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()

        mask = np.squeeze(mask).astype(bool)

        predicted_box = predicted_boxes[index].tolist()

        iou = calculate_box_iou(
            predicted_box,
            prompt_box
        )

        candidates.append({
            "index": index,
            "mask": mask,
            "score": float(scores[index]),
            "predicted_box": predicted_box,
            "box_iou": float(iou)
        })

    return candidates, prompt_box


# ============================================================
# 8. SELECT BEST CANDIDATE
# ============================================================

def select_best_candidate(candidates):

    if not candidates:
        return None

    # Prefer confidence AND overlap with the annotation box.
    # If every predicted box has zero overlap, fall back to
    # the highest-confidence candidate.
    best = max(
        candidates,
        key=lambda candidate: (
            candidate["score"] * candidate["box_iou"]
        )
    )

    if all(candidate["box_iou"] == 0 for candidate in candidates):

        best = max(
            candidates,
            key=lambda candidate: candidate["score"]
        )

    return best


# ============================================================
# 9. SAVE ALL CANDIDATE MASKS
# ============================================================

def save_candidates(
    candidates,
    annotation_id,
    class_name,
    mask_directory,
    experiment_name,
    image_shape
):

    saved = []

    for candidate in candidates:

        mask = candidate["mask"]

        if mask.shape != image_shape:
            raise ValueError(
                f"{experiment_name}: Unexpected mask shape "
                f"{mask.shape}; expected {image_shape}"
            )

        index = candidate["index"]

        filename = (
            f"{annotation_id}_candidate{index}_{class_name}.png"
        )

        mask_path = mask_directory / filename

        Image.fromarray(
            (mask * 255).astype(np.uint8)
        ).save(mask_path)

        white_fraction = float(mask.mean())

        saved.append({
            "index": index,
            "score": candidate["score"],
            "box_iou": candidate["box_iou"],
            "white_fraction": white_fraction,
            "mask_path": str(mask_path.resolve())
        })

    return saved


# ============================================================
# 10. CREATE OVERLAY
# ============================================================

def add_mask_to_overlay(image_array, mask, color):

    overlay = image_array.copy()

    color = np.asarray(color, dtype=np.float32)

    overlay[mask] = (
        (1 - ALPHA) * overlay[mask] +
        ALPHA * color
    ).astype(np.uint8)

    return overlay


# ============================================================
# 11. PROCESS DATASET
# ============================================================

image_ids = sorted(annotations_by_image.keys())

if MAX_IMAGES is not None:
    image_ids = image_ids[:MAX_IMAGES]

report_rows = []

total_box_masks = 0
total_text_masks = 0

failed_annotations = 0


for image_id in tqdm(image_ids, desc="SAM3 A/B"):

    image_info = images[image_id]

    image_path = IMAGE_DIR / image_info["file_name"]

    box_overlay_path = (
        BOX_OVERLAYS_DIR / f"{image_id}_box_only.png"
    )

    text_overlay_path = (
        TEXT_OVERLAYS_DIR / f"{image_id}_text_box.png"
    )

    comparison_path = (
        COMPARISON_DIR / f"{image_id}_comparison.png"
    )

    # --------------------------------------------------------
    # PRINT EXACT PATHS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("IMAGE ID:", image_id)
    print("SOURCE IMAGE:", image_path.resolve())
    print("BOX-ONLY OVERLAY:", box_overlay_path.resolve())
    print("TEXT+BOX OVERLAY:", text_overlay_path.resolve())
    print("COMPARISON:", comparison_path.resolve())
    print("=" * 75)

    if not image_path.is_file():

        print("Source image missing. Skipping.")

        continue

    image = Image.open(image_path).convert("RGB")

    image_array = np.array(image)

    height, width = image_array.shape[:2]

    box_overlay = image_array.copy()
    text_overlay = image_array.copy()

    # Original image with COCO boxes.
    original_panel = image.copy()

    original_draw = ImageDraw.Draw(original_panel)

    annotations = annotations_by_image[image_id]

    for ann in annotations:

        ann_id = ann["id"]

        class_name = categories[ann["category_id"]]

        color = CLASS_COLORS[class_name]

        gt_box = coco_to_xyxy(
            ann["bbox"],
            image.size
        )

        # Draw original annotation box.
        original_draw.rectangle(
            gt_box,
            outline=(0, 100, 255),
            width=2
        )

        original_draw.text(
            (
                int(gt_box[0]),
                max(0, int(gt_box[1]) - 12)
            ),
            f"{class_name} | ID {ann_id}",
            fill=(0, 100, 255)
        )

        try:

            # =================================================
            # EXPERIMENT A: BOX ONLY
            # =================================================

            box_candidates, _ = run_sam3(
                image,
                ann["bbox"],
                use_text=False
            )

            # =================================================
            # EXPERIMENT B: TEXT + BOX
            # =================================================

            text_candidates, _ = run_sam3(
                image,
                ann["bbox"],
                use_text=True
            )

            # =================================================
            # SAVE ALL CANDIDATES
            # =================================================

            box_saved = save_candidates(
                box_candidates,
                ann_id,
                class_name,
                BOX_MASKS_DIR,
                "box_only",
                (height, width)
            )

            text_saved = save_candidates(
                text_candidates,
                ann_id,
                class_name,
                TEXT_MASKS_DIR,
                "text_plus_box",
                (height, width)
            )

            total_box_masks += len(box_candidates)
            total_text_masks += len(text_candidates)

            # =================================================
            # SELECT BEST CANDIDATE FOR VISUAL COMPARISON
            # =================================================

            best_box = select_best_candidate(box_candidates)

            best_text = select_best_candidate(text_candidates)

            if best_box is not None:

                box_overlay = add_mask_to_overlay(
                    box_overlay,
                    best_box["mask"],
                    color
                )

            if best_text is not None:

                text_overlay = add_mask_to_overlay(
                    text_overlay,
                    best_text["mask"],
                    color
                )

            # =================================================
            # REPORT CANDIDATE DETAILS
            # =================================================

            print(f"\nAnnotation {ann_id} | {class_name}")

            print(
                f"Box-only candidates: {len(box_candidates)}"
            )

            print(
                f"Text+box candidates: {len(text_candidates)}"
            )

            if best_box is not None:

                print(
                    "BOX ONLY | "
                    f"Score: {best_box['score']:.4f} | "
                    f"Box IoU: {best_box['box_iou']:.4f}"
                )

            else:
                print("BOX ONLY | No candidates")

            if best_text is not None:

                print(
                    "TEXT + BOX | "
                    f"Score: {best_text['score']:.4f} | "
                    f"Box IoU: {best_text['box_iou']:.4f}"
                )

            else:
                print("TEXT + BOX | No candidates")

            # =================================================
            # WRITE ONE CSV ROW PER ANNOTATION
            # =================================================

            report_rows.append({
                "image_id": image_id,
                "image_path": str(image_path.resolve()),
                "annotation_id": ann_id,
                "class": class_name,

                "box_candidate_count": len(box_candidates),
                "box_best_candidate": (
                    best_box["index"] if best_box else ""
                ),
                "box_best_score": (
                    best_box["score"] if best_box else ""
                ),
                "box_best_iou": (
                    best_box["box_iou"] if best_box else ""
                ),
                "box_best_mask_area_fraction": (
                    float(best_box["mask"].mean())
                    if best_box else ""
                ),

                "text_candidate_count": len(text_candidates),
                "text_best_candidate": (
                    best_text["index"] if best_text else ""
                ),
                "text_best_score": (
                    best_text["score"] if best_text else ""
                ),
                "text_best_iou": (
                    best_text["box_iou"] if best_text else ""
                ),
                "text_best_mask_area_fraction": (
                    float(best_text["mask"].mean())
                    if best_text else ""
                ),

                "box_candidate_paths": ";".join(
                    item["mask_path"] for item in box_saved
                ),

                "text_candidate_paths": ";".join(
                    item["mask_path"] for item in text_saved
                )
            })

        except Exception as error:

            failed_annotations += 1

            print(
                f"ERROR annotation {ann_id}: {error}"
            )

    # ========================================================
    # SAVE BOTH EXPERIMENT OVERLAYS
    # ========================================================

    Image.fromarray(box_overlay).save(box_overlay_path)

    Image.fromarray(text_overlay).save(text_overlay_path)

    # ========================================================
    # CREATE THREE-PANEL COMPARISON
    # ========================================================

    original_panel = original_panel.convert("RGB")

    box_panel = Image.fromarray(box_overlay)

    text_panel = Image.fromarray(text_overlay)

    comparison = Image.new(
        "RGB",
        (width * 3, height),
        "white"
    )

    comparison.paste(original_panel, (0, 0))
    comparison.paste(box_panel, (width, 0))
    comparison.paste(text_panel, (width * 2, 0))

    draw = ImageDraw.Draw(comparison)

    draw.text(
        (10, 10),
        "ORIGINAL + COCO BOXES",
        fill=(0, 100, 255)
    )

    draw.text(
        (width + 10, 10),
        "A: BOX ONLY",
        fill=(0, 0, 0)
    )

    draw.text(
        (width * 2 + 10, 10),
        "B: TEXT + BOX",
        fill=(0, 0, 0)
    )

    comparison.save(comparison_path)

    print("\nSAVED SOURCE:", image_path.resolve())
    print("SAVED BOX-ONLY:", box_overlay_path.resolve())
    print("SAVED TEXT+BOX:", text_overlay_path.resolve())
    print("SAVED COMPARISON:", comparison_path.resolve())


# ============================================================
# 12. SAVE CSV
# ============================================================

if report_rows:

    fieldnames = list(report_rows[0].keys())

    with open(REPORT_FILE, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(report_rows)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("SAM3 A/B EXPERIMENT COMPLETE")
print("=" * 75)

print("Device:", DEVICE)
print("Images processed:", len(image_ids))

print("Box-only masks generated:", total_box_masks)
print("Text+box masks generated:", total_text_masks)

print("Failed annotations:", failed_annotations)

print("\nOUTPUT PATHS:")

print("BOX-ONLY MASKS:", BOX_MASKS_DIR.resolve())
print("TEXT+BOX MASKS:", TEXT_MASKS_DIR.resolve())

print("BOX-ONLY OVERLAYS:", BOX_OVERLAYS_DIR.resolve())
print("TEXT+BOX OVERLAYS:", TEXT_OVERLAYS_DIR.resolve())

print("COMPARISONS:", COMPARISON_DIR.resolve())
print("CSV REPORT:", REPORT_FILE.resolve())

print("\nDone.")
