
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

# YOUR INPUT PATHS
ANNOTATION_FILE = Path(
    "/Users/yatharthnehva/Downloads/tea project.v2i.coco/train/_annotations.coco.json"
)

IMAGE_DIR = Path(
    "/Users/yatharthnehva/Downloads/tea project.v2i.coco/train"
)

# OUTPUT DIRECTORY
OUTPUT_DIR = Path(
    "/Users/yatharthnehva/Downloads/sam3_box_size_experiment"
)

MASK_DIR = OUTPUT_DIR / "masks"
OVERLAY_DIR = OUTPUT_DIR / "overlays"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"

REPORT_FILE = OUTPUT_DIR / "segmentation_report.csv"

# Test one image first. Set to None for all images.
MAX_IMAGES = 1

# Text prompt
TEXT_PROMPT = "tea leaf"

# SAM3 thresholds
SCORE_THRESHOLD = 0.05
MASK_THRESHOLD = 0.5

# Box scaling experiments
BOX_SCALES = {
    "contracted_0.9x": 0.9,
    "original_1.0x": 1.0,
    "expanded_1.1x": 1.1
}

VALID_CLASSES = {
    "fine",
    "coarse",
    "touching",
    "unsure"
}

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
print("SAM3 BOX-SIZE EXPERIMENT")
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

MASK_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

for scale_name in BOX_SCALES:

    (MASK_DIR / scale_name).mkdir(
        parents=True,
        exist_ok=True
    )

    (OVERLAY_DIR / scale_name).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 6. BOX UTILITIES
# ============================================================

def coco_to_xyxy(bbox, image_size):

    x, y, w, h = map(float, bbox)

    image_width, image_height = image_size

    x1 = max(0, min(x, image_width - 1))
    y1 = max(0, min(y, image_height - 1))

    x2 = max(x1 + 1, min(x + w, image_width))
    y2 = max(y1 + 1, min(y + h, image_height))

    return [x1, y1, x2, y2]


def scale_box(box, scale, image_size):

    """
    Scale a box around its centre.

    scale < 1: contracted box
    scale = 1: original box
    scale > 1: expanded box
    """

    x1, y1, x2, y2 = box

    image_width, image_height = image_size

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    half_width = (x2 - x1) * scale / 2
    half_height = (y2 - y1) * scale / 2

    new_x1 = max(0, center_x - half_width)
    new_y1 = max(0, center_y - half_height)

    new_x2 = min(image_width, center_x + half_width)
    new_y2 = min(image_height, center_y + half_height)

    return [
        new_x1,
        new_y1,
        new_x2,
        new_y2
    ]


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

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# ============================================================
# 7. SAM3 TEXT + BOX INFERENCE
# ============================================================

def run_sam3(image, prompt_box):

    inputs = processor(
        images=image,
        text=TEXT_PROMPT,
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
        return []

    scores = scores.detach().cpu().numpy()
    predicted_boxes = predicted_boxes.detach().cpu().numpy()

    candidates = []

    for index in range(len(masks)):

        mask = masks[index]

        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()

        mask = np.squeeze(mask).astype(bool)

        predicted_box = predicted_boxes[index].tolist()

        prompt_iou = calculate_box_iou(
            predicted_box,
            prompt_box
        )

        candidates.append({
            "index": index,
            "mask": mask,
            "score": float(scores[index]),
            "predicted_box": predicted_box,
            "box_iou": float(prompt_iou)
        })

    return candidates


# ============================================================
# 8. SELECT CANDIDATE
# ============================================================

def select_best_candidate(candidates):

    if not candidates:
        return None

    # Diagnostic ranking heuristic.
    # This is NOT a substitute for mask IoU evaluation.

    if all(c["box_iou"] == 0 for c in candidates):

        return max(
            candidates,
            key=lambda c: c["score"]
        )

    return max(
        candidates,
        key=lambda c: c["score"] * c["box_iou"]
    )


# ============================================================
# 9. CREATE MASK OVERLAY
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
# 10. PROCESS ONE ANNOTATION AT ALL BOX SCALES
# ============================================================

def process_annotation(
    image,
    image_array,
    annotation,
    class_name,
    image_id,
    image_path,
    overlays,
    report_rows
):

    ann_id = annotation["id"]

    original_box = coco_to_xyxy(
        annotation["bbox"],
        image.size
    )

    image_shape = image_array.shape[:2]

    for scale_name, scale in BOX_SCALES.items():

        prompt_box = scale_box(
            original_box,
            scale,
            image.size
        )

        print("\n" + "-" * 65)
        print("ANNOTATION:", ann_id)
        print("CLASS:", class_name)
        print("BOX EXPERIMENT:", scale_name)
        print("PROMPT BOX:", prompt_box)

        try:

            candidates = run_sam3(
                image,
                prompt_box
            )

            if not candidates:

                print("No masks returned.")

                report_rows.append({
                    "image_id": image_id,
                    "image_path": str(image_path.resolve()),
                    "annotation_id": ann_id,
                    "class": class_name,
                    "box_experiment": scale_name,
                    "candidate_count": 0,
                    "best_candidate": "",
                    "confidence": "",
                    "box_iou": "",
                    "mask_area_fraction": "",
                    "status": "no_candidates"
                })

                continue

            # Save EVERY candidate.
            for candidate in candidates:

                mask = candidate["mask"]

                if mask.shape != image_shape:

                    raise ValueError(
                        f"Mask shape {mask.shape} does not match "
                        f"image shape {image_shape}"
                    )

                filename = (
                    f"{ann_id}_candidate{candidate['index']}_"
                    f"{class_name}.png"
                )

                mask_path = (
                    MASK_DIR / scale_name / filename
                )

                Image.fromarray(
                    (mask * 255).astype(np.uint8)
                ).save(mask_path)

            best = select_best_candidate(candidates)

            best_mask = best["mask"]

            # Add selected mask to this experiment's overlay.
            color = CLASS_COLORS[class_name]

            overlays[scale_name] = add_mask_to_overlay(
                overlays[scale_name],
                best_mask,
                color
            )

            # Save selected mask separately.
            selected_path = (
                MASK_DIR /
                scale_name /
                f"{ann_id}_SELECTED_{class_name}.png"
            )

            Image.fromarray(
                (best_mask * 255).astype(np.uint8)
            ).save(selected_path)

            mask_area_fraction = float(best_mask.mean())

            print("Candidates:", len(candidates))
            print("Selected candidate:", best["index"])
            print("Confidence:", round(best["score"], 4))
            print("Box IoU:", round(best["box_iou"], 4))
            print(
                "Mask area fraction:",
                round(mask_area_fraction, 4)
            )

            report_rows.append({
                "image_id": image_id,
                "image_path": str(image_path.resolve()),
                "annotation_id": ann_id,
                "class": class_name,
                "box_experiment": scale_name,
                "candidate_count": len(candidates),
                "best_candidate": best["index"],
                "confidence": best["score"],
                "box_iou": best["box_iou"],
                "mask_area_fraction": mask_area_fraction,
                "selected_mask_path": str(selected_path.resolve()),
                "status": "success"
            })

        except Exception as error:

            print(
                f"ERROR annotation {ann_id}, "
                f"scale {scale_name}: {error}"
            )

            report_rows.append({
                "image_id": image_id,
                "image_path": str(image_path.resolve()),
                "annotation_id": ann_id,
                "class": class_name,
                "box_experiment": scale_name,
                "candidate_count": "",
                "best_candidate": "",
                "confidence": "",
                "box_iou": "",
                "mask_area_fraction": "",
                "status": f"error: {error}"
            })


# ============================================================
# 11. MAIN PROCESSING LOOP
# ============================================================

image_ids = sorted(annotations_by_image.keys())

if MAX_IMAGES is not None:
    image_ids = image_ids[:MAX_IMAGES]

report_rows = []

for image_id in tqdm(image_ids, desc="SAM3 box experiments"):

    image_info = images[image_id]

    image_path = IMAGE_DIR / image_info["file_name"]

    comparison_path = (
        COMPARISON_DIR /
        f"{image_id}_box_scale_comparison.png"
    )

    print("\n\n" + "=" * 75)
    print("IMAGE ID:", image_id)
    print("INPUT IMAGE:", image_path.resolve())
    print("COMPARISON OUTPUT:", comparison_path.resolve())
    print("=" * 75)

    if not image_path.is_file():

        print("Source image missing. Skipping.")

        continue

    image = Image.open(image_path).convert("RGB")

    image_array = np.array(image)

    height, width = image_array.shape[:2]

    # One separate overlay per experiment.
    overlays = {
        name: image_array.copy()
        for name in BOX_SCALES
    }

    # Original image and COCO boxes.
    original_panel = image.copy()

    draw = ImageDraw.Draw(original_panel)

    annotations = annotations_by_image[image_id]

    for ann in annotations:

        class_name = categories[ann["category_id"]]

        original_box = coco_to_xyxy(
            ann["bbox"],
            image.size
        )

        draw.rectangle(
            original_box,
            outline=(0, 100, 255),
            width=2
        )

        draw.text(
            (
                int(original_box[0]),
                max(0, int(original_box[1]) - 12)
            ),
            f"{class_name} | ID {ann['id']}",
            fill=(0, 100, 255)
        )

        # Process all three box sizes.
        process_annotation(
            image=image,
            image_array=image_array,
            annotation=ann,
            class_name=class_name,
            image_id=image_id,
            image_path=image_path,
            overlays=overlays,
            report_rows=report_rows
        )

    # ========================================================
    # SAVE INDIVIDUAL OVERLAYS
    # ========================================================

    for scale_name, overlay in overlays.items():

        overlay_path = (
            OVERLAY_DIR /
            scale_name /
            f"{image_id}_{scale_name}.png"
        )

        Image.fromarray(overlay).save(overlay_path)

        print(
            f"SAVED OVERLAY: {overlay_path.resolve()}"
        )

    # ========================================================
    # CREATE FOUR-PANEL COMPARISON
    # ========================================================

    panels = [
        original_panel.convert("RGB"),
        Image.fromarray(overlays["contracted_0.9x"]),
        Image.fromarray(overlays["original_1.0x"]),
        Image.fromarray(overlays["expanded_1.1x"])
    ]

    comparison = Image.new(
        "RGB",
        (width * 4, height),
        "white"
    )

    for i, panel in enumerate(panels):
        comparison.paste(panel, (i * width, 0))

    comparison_draw = ImageDraw.Draw(comparison)

    titles = [
        "ORIGINAL + COCO BOXES",
        "CONTRACTED 0.9X",
        "ORIGINAL 1.0X",
        "EXPANDED 1.1X"
    ]

    for i, title in enumerate(titles):

        comparison_draw.text(
            (i * width + 10, 10),
            title,
            fill=(0, 0, 0)
        )

    comparison.save(comparison_path)

    print("\nSOURCE IMAGE:", image_path.resolve())
    print("COMPARISON:", comparison_path.resolve())


# ============================================================
# 12. SAVE CSV REPORT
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
print("SAM3 BOX-SIZE EXPERIMENT COMPLETE")
print("=" * 75)

print("Device:", DEVICE)
print("Images processed:", len(image_ids))

print("\nOUTPUT DIRECTORIES:")

print("Masks:", MASK_DIR.resolve())
print("Overlays:", OVERLAY_DIR.resolve())
print("Comparisons:", COMPARISON_DIR.resolve())
print("CSV:", REPORT_FILE.resolve())

print("\nDone.")
