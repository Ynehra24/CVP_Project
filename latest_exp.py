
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
    "/Users/yatharthnehva/Downloads/sam3_prompt_experiment"
)

# Three experiment folders
EXPERIMENTS = {
    "A_box_only": OUTPUT_DIR / "A_box_only",
    "B_text_box": OUTPUT_DIR / "B_text_box",
    "C_text_box_negative": OUTPUT_DIR / "C_text_box_negative"
}

COMPARISON_DIR = OUTPUT_DIR / "comparisons"
REPORT_FILE = OUTPUT_DIR / "experiment_report.csv"

# Test one image first. Set to None for all images.
MAX_IMAGES = 1

TEXT_PROMPT = "tea leaf"

SCORE_THRESHOLD = 0.05
MASK_THRESHOLD = 0.5

# Negative corner box size as a fraction of the original box.
# These are experimental background prompts, not ground truth.
NEGATIVE_CORNER_FRACTION = 0.12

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
print("SAM3 THREE-WAY PROMPT EXPERIMENT")
print("=" * 75)

print("Device:", DEVICE)
print("Python:", os.sys.executable)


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

print("\nDataset:")
print("Images:", len(images))
print("Images with annotations:", len(annotations_by_image))

for class_name in sorted(VALID_CLASSES):
    count = sum(
        1 for ann in coco["annotations"]
        if categories.get(ann["category_id"]) == class_name
    )
    print(f"{class_name}: {count}")


# ============================================================
# 5. CREATE OUTPUT DIRECTORIES
# ============================================================

for directory in EXPERIMENTS.values():
    (directory / "masks").mkdir(parents=True, exist_ok=True)
    (directory / "overlays").mkdir(parents=True, exist_ok=True)

COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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


def create_negative_corner_boxes(box):

    """
    Generate four small negative boxes at the corners
    of the positive COCO bounding box.

    WARNING:
    These may overlap the actual object.
    Inspect experiment C before trusting it.
    """

    x1, y1, x2, y2 = box

    box_width = x2 - x1
    box_height = y2 - y1

    dx = box_width * NEGATIVE_CORNER_FRACTION
    dy = box_height * NEGATIVE_CORNER_FRACTION

    return [
        # Top-left
        [x1, y1, x1 + dx, y1 + dy],

        # Top-right
        [x2 - dx, y1, x2, y1 + dy],

        # Bottom-left
        [x1, y2 - dy, x1 + dx, y2],

        # Bottom-right
        [x2 - dx, y2 - dy, x2, y2]
    ]


# ============================================================
# 7. SAM3 INFERENCE
# ============================================================

def run_sam3(image, positive_box, experiment):

    """
    A: Positive box only.
    B: Text + positive box.
    C: Text + positive box + negative corner boxes.
    """

    if experiment == "A_box_only":

        inputs = processor(
            images=image,
            input_boxes=[[positive_box]],
            input_boxes_labels=[[1]],
            return_tensors="pt"
        ).to(DEVICE)

    elif experiment == "B_text_box":

        inputs = processor(
            images=image,
            text=TEXT_PROMPT,
            input_boxes=[[positive_box]],
            input_boxes_labels=[[1]],
            return_tensors="pt"
        ).to(DEVICE)

    elif experiment == "C_text_box_negative":

        negative_boxes = create_negative_corner_boxes(
            positive_box
        )

        all_boxes = [positive_box] + negative_boxes

        # 1 = positive, 0 = negative
        labels = [1, 0, 0, 0, 0]

        inputs = processor(
            images=image,
            text=TEXT_PROMPT,
            input_boxes=[all_boxes],
            input_boxes_labels=[labels],
            return_tensors="pt"
        ).to(DEVICE)

    else:
        raise ValueError(f"Unknown experiment: {experiment}")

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

    for i in range(len(masks)):

        mask = masks[i]

        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()

        mask = np.squeeze(mask).astype(bool)

        pred_box = predicted_boxes[i].tolist()

        iou = box_iou(pred_box, positive_box)

        candidates.append({
            "index": i,
            "mask": mask,
            "score": float(scores[i]),
            "predicted_box": pred_box,
            "box_iou": float(iou)
        })

    return candidates


# ============================================================
# 8. SELECT CANDIDATE
# ============================================================

def select_best_candidate(candidates):

    if not candidates:
        return None

    # Ranking heuristic only. Not a segmentation-quality metric.
    return max(
        candidates,
        key=lambda c: c["score"] * c["box_iou"]
    )


# ============================================================
# 9. SAVE MASKS AND OVERLAYS
# ============================================================

def save_experiment_result(
    image_array,
    candidates,
    ann_id,
    class_name,
    experiment
):

    mask_directory = EXPERIMENTS[experiment] / "masks"

    overlay_directory = EXPERIMENTS[experiment] / "overlays"

    saved_paths = []

    # Save every candidate.
    for candidate in candidates:

        filename = (
            f"{ann_id}_candidate{candidate['index']}_{class_name}.png"
        )

        mask_path = mask_directory / filename

        Image.fromarray(
            (candidate["mask"] * 255).astype(np.uint8)
        ).save(mask_path)

        saved_paths.append(str(mask_path.resolve()))

    best = select_best_candidate(candidates)

    if best is None:
        return None, saved_paths

    # Diagnostic overlay uses the selected candidate.
    overlay = image_array.copy()

    mask = best["mask"]

    color = np.array(
        CLASS_COLORS[class_name],
        dtype=np.float32
    )

    overlay[mask] = (
        (1 - ALPHA) * overlay[mask] +
        ALPHA * color
    ).astype(np.uint8)

    return {
        "overlay": overlay,
        "best": best,
        "candidate_count": len(candidates),
        "mask_paths": saved_paths
    }, saved_paths


# ============================================================
# 10. PROCESS IMAGES
# ============================================================

image_ids = sorted(annotations_by_image.keys())

if MAX_IMAGES is not None:
    image_ids = image_ids[:MAX_IMAGES]

report_rows = []

failed_annotations = 0

for image_id in tqdm(image_ids, desc="SAM3 experiments"):

    image_info = images[image_id]

    image_path = IMAGE_DIR / image_info["file_name"]

    print("\n" + "=" * 75)
    print("IMAGE ID:", image_id)
    print("INPUT IMAGE:", image_path.resolve())

    if not image_path.is_file():
        print("Missing image. Skipping.")
        continue

    image = Image.open(image_path).convert("RGB")

    image_array = np.array(image)

    height, width = image_array.shape[:2]

    # Separate overlays for each experiment.
    experiment_overlays = {
        name: image_array.copy()
        for name in EXPERIMENTS
    }

    # Original image with ground-truth boxes.
    original_panel = image.copy()

    original_draw = ImageDraw.Draw(original_panel)

    annotations = annotations_by_image[image_id]

    for ann in annotations:

        ann_id = ann["id"]

        class_name = categories[ann["category_id"]]

        positive_box = coco_to_xyxy(
            ann["bbox"],
            image.size
        )

        color = CLASS_COLORS[class_name]

        original_draw.rectangle(
            positive_box,
            outline=(0, 100, 255),
            width=2
        )

        original_draw.text(
            (
                int(positive_box[0]),
                max(0, int(positive_box[1]) - 12)
            ),
            f"{class_name} | ID {ann_id}",
            fill=(0, 100, 255)
        )

        # Draw the proposed negative regions for C.
        negative_boxes = create_negative_corner_boxes(
            positive_box
        )

        for negative_box in negative_boxes:

            original_draw.rectangle(
                negative_box,
                outline=(255, 0, 255),
                width=1
            )

        try:

            for experiment in EXPERIMENTS:

                print(
                    f"\nAnnotation {ann_id} | "
                    f"Class {class_name} | "
                    f"Experiment {experiment}"
                )

                candidates = run_sam3(
                    image,
                    positive_box,
                    experiment
                )

                result, mask_paths = save_experiment_result(
                    image_array,
                    candidates,
                    ann_id,
                    class_name,
                    experiment
                )

                if result is None:

                    print("No candidates returned.")

                    report_rows.append({
                        "image_id": image_id,
                        "image_path": str(image_path.resolve()),
                        "annotation_id": ann_id,
                        "class": class_name,
                        "experiment": experiment,
                        "candidate_count": 0,
                        "best_candidate": "",
                        "confidence": "",
                        "box_iou": "",
                        "mask_area_fraction": "",
                        "status": "no_candidates"
                    })

                    continue

                best = result["best"]

                experiment_overlays[experiment] = np.where(
                    result["overlay"] != image_array,
                    result["overlay"],
                    experiment_overlays[experiment]
                )

                # Print candidate information.
                print("Candidates:", len(candidates))
                print("Best candidate:", best["index"])
                print("Confidence:", round(best["score"], 4))
                print("Box IoU:", round(best["box_iou"], 4))
                print(
                    "Mask area fraction:",
                    round(float(best["mask"].mean()), 4)
                )

                report_rows.append({
                    "image_id": image_id,
                    "image_path": str(image_path.resolve()),
                    "annotation_id": ann_id,
                    "class": class_name,
                    "experiment": experiment,
                    "candidate_count": len(candidates),
                    "best_candidate": best["index"],
                    "confidence": best["score"],
                    "box_iou": best["box_iou"],
                    "mask_area_fraction": float(best["mask"].mean()),
                    "mask_paths": ";".join(mask_paths),
                    "status": "success"
                })

        except Exception as error:

            failed_annotations += 1

            print(
                f"ERROR annotation {ann_id}: {error}"
            )

    # ========================================================
    # SAVE EACH EXPERIMENT OVERLAY
    # ========================================================

    for experiment, overlay in experiment_overlays.items():

        overlay_path = (
            EXPERIMENTS[experiment] /
            "overlays" /
            f"{image_id}_{experiment}.png"
        )

        Image.fromarray(overlay).save(overlay_path)

        print(
            f"SAVED {experiment}: {overlay_path.resolve()}"
        )

    # ========================================================
    # CREATE FOUR-PANEL COMPARISON
    # ========================================================

    panels = [
        original_panel.convert("RGB"),
        Image.fromarray(experiment_overlays["A_box_only"]),
        Image.fromarray(experiment_overlays["B_text_box"]),
        Image.fromarray(experiment_overlays["C_text_box_negative"])
    ]

    comparison = Image.new(
        "RGB",
        (width * 4, height),
        "white"
    )

    for i, panel in enumerate(panels):
        comparison.paste(panel, (width * i, 0))

    draw = ImageDraw.Draw(comparison)

    titles = [
        "ORIGINAL + COCO BOXES",
        "A: BOX ONLY",
        "B: TEXT + BOX",
        "C: TEXT + BOX + NEGATIVE BOXES"
    ]

    for i, title in enumerate(titles):

        draw.text(
            (width * i + 10, 10),
            title,
            fill=(0, 0, 0)
        )

    comparison_path = (
        COMPARISON_DIR /
        f"{image_id}_four_way_comparison.png"
    )

    comparison.save(comparison_path)

    print("\nSOURCE:", image_path.resolve())
    print("COMPARISON:", comparison_path.resolve())


# ============================================================
# 11. SAVE CSV REPORT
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
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("SAM3 EXPERIMENTS COMPLETE")
print("=" * 75)

print("Device:", DEVICE)
print("Images processed:", len(image_ids))
print("Failed annotations:", failed_annotations)

print("\nOUTPUT DIRECTORIES:")

for name, directory in EXPERIMENTS.items():
    print(f"{name}: {directory.resolve()}")

print("Comparisons:", COMPARISON_DIR.resolve())
print("CSV report:", REPORT_FILE.resolve())

print("\nDone.")
