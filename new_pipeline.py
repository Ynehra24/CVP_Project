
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

ANNOTATION_FILE = Path(
    "/Users/yatharthnehva/Downloads/tea project.v2i.coco/train/_annotations.coco.json"
)

IMAGE_DIR = Path(
    "/Users/yatharthnehva/Downloads/tea project.v2i.coco/train"
)

OUTPUT_DIR = Path(
    "/Users/yatharthnehva/Downloads/sam3_diagnostic"
)

MASK_DIR = OUTPUT_DIR / "masks"
INVERTED_DIR = OUTPUT_DIR / "inverted_masks"
CLIPPED_DIR = OUTPUT_DIR / "clipped_masks"
OVERLAY_DIR = OUTPUT_DIR / "overlays"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"

REPORT_FILE = OUTPUT_DIR / "segmentation_report.csv"

# Test the same image first.
# None = process every image.
MAX_IMAGES = 1

# Prompt settings
TEXT_PROMPT = "tea leaf"

# Keep the threshold low for diagnostic purposes.
SCORE_THRESHOLD = 0.05
MASK_THRESHOLD = 0.5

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

print("=" * 70)
print("SAM3 BOX-PROMPTED SEGMENTATION")
print("=" * 70)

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

print("SAM3 loaded.")


# ============================================================
# 4. LOAD COCO DATASET
# ============================================================

if not ANNOTATION_FILE.is_file():
    raise FileNotFoundError(ANNOTATION_FILE)

if not IMAGE_DIR.is_dir():
    raise NotADirectoryError(IMAGE_DIR)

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
print("Images:", len(images))
print("Images with annotations:", len(annotations_by_image))

for class_name in sorted(VALID_CLASSES):

    count = sum(
        1 for ann in coco["annotations"]
        if categories.get(ann["category_id"]) == class_name
    )

    print(f"{class_name}: {count}")


# ============================================================
# 5. CREATE DIRECTORIES
# ============================================================

for directory in [
    OUTPUT_DIR,
    MASK_DIR,
    INVERTED_DIR,
    CLIPPED_DIR,
    OVERLAY_DIR,
    COMPARISON_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 6. BOUNDING BOX UTILITIES
# ============================================================

def coco_to_xyxy(bbox, image_size):

    x, y, w, h = map(float, bbox)

    image_width, image_height = image_size

    x1 = max(0, min(x, image_width - 1))
    y1 = max(0, min(y, image_height - 1))

    x2 = max(x1 + 1, min(x + w, image_width))
    y2 = max(y1 + 1, min(y + h, image_height))

    return [
        x1, y1, x2, y2
    ]


def box_iou(box_a, box_b):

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


def make_box_region(box, image_size):

    width, height = image_size

    x1, y1, x2, y2 = box

    region = np.zeros((height, width), dtype=bool)

    x1 = max(0, int(np.floor(x1)))
    y1 = max(0, int(np.floor(y1)))
    x2 = min(width, int(np.ceil(x2)))
    y2 = min(height, int(np.ceil(y2)))

    region[y1:y2, x1:x2] = True

    return region


# ============================================================
# 7. SAM3 INFERENCE
# ============================================================

def segment_box(image, bbox):

    """
    Combines:
      - Positive COCO bounding-box prompt
      - Text prompt: tea leaf

    Returns every predicted candidate.
    """

    prompt_box = coco_to_xyxy(
        bbox,
        image.size
    )

    inputs = processor(
        images=image,
        text=TEXT_PROMPT,
        input_boxes=[[prompt_box]],
        input_boxes_labels=[[1]],
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model(**inputs)

    # Inspect raw model output.
    raw_diagnostics = {}

    for key, value in outputs.items():

        if isinstance(value, torch.Tensor):

            raw_diagnostics[key] = {
                "shape": tuple(value.shape),
                "min": float(value.min().detach().cpu()),
                "max": float(value.max().detach().cpu())
            }

    # Convert model predictions into image-sized masks.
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
        return [], prompt_box, raw_diagnostics

    scores = scores.detach().cpu().numpy()
    predicted_boxes = predicted_boxes.detach().cpu().numpy()

    candidates = []

    for index in range(len(masks)):

        mask = masks[index]

        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()

        mask = np.squeeze(mask).astype(bool)

        predicted_box = predicted_boxes[index].tolist()

        iou = box_iou(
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

    return candidates, prompt_box, raw_diagnostics


# ============================================================
# 8. OVERLAY FUNCTION
# ============================================================

def make_overlay(image_array, mask, color):

    overlay = image_array.copy()

    color = np.array(color, dtype=np.float32)

    overlay[mask] = (
        (1 - ALPHA) * overlay[mask] +
        ALPHA * color
    ).astype(np.uint8)

    return overlay


# ============================================================
# 9. PROCESS DATASET
# ============================================================

image_ids = sorted(annotations_by_image.keys())

if MAX_IMAGES is not None:
    image_ids = image_ids[:MAX_IMAGES]

report_rows = []

total_candidates = 0
failed_annotations = 0

for image_id in tqdm(image_ids, desc="SAM3"):

    image_info = images[image_id]

    image_path = IMAGE_DIR / image_info["file_name"]

    overlay_path = (
        OVERLAY_DIR / f"{image_id}_overlay.png"
    )

    comparison_path = (
        COMPARISON_DIR / f"{image_id}_comparison.png"
    )

    print("\n" + "=" * 75)
    print("IMAGE ID:", image_id)
    print("INPUT IMAGE:", image_path.resolve())
    print("OUTPUT OVERLAY:", overlay_path.resolve())
    print("OUTPUT COMPARISON:", comparison_path.resolve())
    print("=" * 75)

    if not image_path.is_file():
        print("Image missing. Skipping.")
        continue

    image = Image.open(image_path).convert("RGB")

    image_array = np.array(image)

    height, width = image_array.shape[:2]

    overlay = image_array.copy()

    original_panel = image.copy()
    original_draw = ImageDraw.Draw(original_panel)

    annotations = annotations_by_image[image_id]

    for ann in annotations:

        ann_id = ann["id"]

        class_name = categories[ann["category_id"]]

        color = CLASS_COLORS[class_name]

        prompt_box = coco_to_xyxy(
            ann["bbox"],
            image.size
        )

        # Draw original COCO box.
        original_draw.rectangle(
            prompt_box,
            outline=(0, 100, 255),
            width=2
        )

        original_draw.text(
            (int(prompt_box[0]), max(0, int(prompt_box[1]) - 12)),
            f"GT: {class_name}",
            fill=(0, 100, 255)
        )

        try:

            candidates, gt_box, raw_info = segment_box(
                image,
                ann["bbox"]
            )

            if len(candidates) == 0:

                failed_annotations += 1

                print(f"Annotation {ann_id}: No candidates.")

                report_rows.append({
                    "image_id": image_id,
                    "image_path": str(image_path.resolve()),
                    "annotation_id": ann_id,
                    "class": class_name,
                    "candidate": "",
                    "confidence": "",
                    "box_iou": "",
                    "raw_mask_white_fraction": "",
                    "inverted_white_fraction": "",
                    "status": "no_candidates"
                })

                continue

            # Print raw model tensor information.
            print(f"\nAnnotation {ann_id} - RAW OUTPUTS")

            for key, info in raw_info.items():
                print(
                    key,
                    "| shape:", info["shape"],
                    "| min:", info["min"],
                    "| max:", info["max"]
                )

            gt_region = make_box_region(
                gt_box,
                image.size
            )

            # Save ALL candidate masks and variants.
            for candidate in candidates:

                index = candidate["index"]
                mask = candidate["mask"]

                score = candidate["score"]
                iou = candidate["box_iou"]

                if mask.shape != (height, width):
                    raise ValueError(
                        f"Unexpected mask dimensions: {mask.shape}"
                    )

                inverted_mask = ~mask

                # Clip both variants to the original COCO box.
                clipped_mask = mask & gt_region
                clipped_inverted = inverted_mask & gt_region

                # ------------------------------------------------
                # SAVE RAW MASK
                # ------------------------------------------------

                raw_path = (
                    MASK_DIR /
                    f"{ann_id}_candidate{index}_{class_name}.png"
                )

                Image.fromarray(
                    (mask * 255).astype(np.uint8)
                ).save(raw_path)

                # ------------------------------------------------
                # SAVE INVERTED MASK
                # ------------------------------------------------

                inverted_path = (
                    INVERTED_DIR /
                    f"{ann_id}_candidate{index}_{class_name}.png"
                )

                Image.fromarray(
                    (inverted_mask * 255).astype(np.uint8)
                ).save(inverted_path)

                # ------------------------------------------------
                # SAVE CLIPPED MASKS
                # ------------------------------------------------

                clipped_path = (
                    CLIPPED_DIR /
                    f"{ann_id}_candidate{index}_{class_name}_clipped.png"
                )

                Image.fromarray(
                    (clipped_mask * 255).astype(np.uint8)
                ).save(clipped_path)

                clipped_inverted_path = (
                    CLIPPED_DIR /
                    f"{ann_id}_candidate{index}_{class_name}_inverted_clipped.png"
                )

                Image.fromarray(
                    (clipped_inverted * 255).astype(np.uint8)
                ).save(clipped_inverted_path)

                # ------------------------------------------------
                # PIXEL DIAGNOSTICS
                # ------------------------------------------------

                raw_fraction = float(mask.mean())

                inverted_fraction = float(inverted_mask.mean())

                clipped_fraction = float(clipped_mask.mean())

                clipped_inverted_fraction = float(
                    clipped_inverted.mean()
                )

                print(
                    f"Candidate {index} | "
                    f"Score: {score:.4f} | "
                    f"Box IoU: {iou:.4f} | "
                    f"Raw white: {raw_fraction:.4f} | "
                    f"Inverted white: {inverted_fraction:.4f}"
                )

                # ------------------------------------------------
                # REPORT
                # ------------------------------------------------

                report_rows.append({
                    "image_id": image_id,
                    "image_path": str(image_path.resolve()),
                    "annotation_id": ann_id,
                    "class": class_name,
                    "candidate": index,
                    "confidence": score,
                    "box_iou": iou,
                    "raw_mask_white_fraction": raw_fraction,
                    "inverted_white_fraction": inverted_fraction,
                    "clipped_mask_white_fraction": clipped_fraction,
                    "clipped_inverted_white_fraction": clipped_inverted_fraction,
                    "raw_mask_path": str(raw_path.resolve()),
                    "inverted_mask_path": str(inverted_path.resolve()),
                    "clipped_mask_path": str(clipped_path.resolve()),
                    "clipped_inverted_path": str(clipped_inverted_path.resolve()),
                    "status": "success"
                })

                total_candidates += 1

            # ----------------------------------------------------
            # SELECT TOP CANDIDATE FOR DIAGNOSTIC OVERLAY
            # ----------------------------------------------------

            # This is only a ranking heuristic, not a quality metric.
            best_candidate = max(
                candidates,
                key=lambda c: c["score"] * c["box_iou"]
            )

            best_mask = best_candidate["mask"]

            overlay = make_overlay(
                overlay,
                best_mask,
                color
            )

            print(
                f"\nSelected candidate: {best_candidate['index']} | "
                f"Confidence: {best_candidate['score']:.4f} | "
                f"Box IoU: {best_candidate['box_iou']:.4f}"
            )

        except Exception as error:

            failed_annotations += 1

            print(
                f"ERROR on annotation {ann_id}: {error}"
            )

    # ========================================================
    # SAVE OVERLAY
    # ========================================================

    Image.fromarray(overlay).save(overlay_path)

    # ========================================================
    # SIDE-BY-SIDE COMPARISON
    # ========================================================

    comparison = Image.new(
        "RGB",
        (width * 2, height),
        "white"
    )

    comparison.paste(original_panel.convert("RGB"), (0, 0))
    comparison.paste(Image.fromarray(overlay), (width, 0))

    draw = ImageDraw.Draw(comparison)

    draw.text(
        (10, 10),
        "ORIGINAL + COCO BOXES",
        fill=(0, 100, 255)
    )

    draw.text(
        (width + 10, 10),
        "SAM3 PREDICTIONS",
        fill=(255, 140, 0)
    )

    comparison.save(comparison_path)

    print("\nSAVED INPUT:", image_path.resolve())
    print("SAVED OVERLAY:", overlay_path.resolve())
    print("SAVED COMPARISON:", comparison_path.resolve())


# ============================================================
# 10. SAVE CSV REPORT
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
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SAM3 DIAGNOSTIC RUN COMPLETE")
print("=" * 70)

print("Device:", DEVICE)
print("Images processed:", len(image_ids))
print("Candidates saved:", total_candidates)
print("Failed annotations:", failed_annotations)

print("\nOUTPUT DIRECTORIES:")

print("Raw masks:", MASK_DIR.resolve())
print("Inverted masks:", INVERTED_DIR.resolve())
print("Clipped masks:", CLIPPED_DIR.resolve())
print("Overlays:", OVERLAY_DIR.resolve())
print("Comparisons:", COMPARISON_DIR.resolve())
print("CSV report:", REPORT_FILE.resolve())

print("\nDone.")
