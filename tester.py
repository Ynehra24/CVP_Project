import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sam2.sam2_image_predictor import SAM2ImagePredictor

# --------------------------------------------------
# 1. IMAGE PATH
# --------------------------------------------------

image_path = (
    "/Users/yatharthnehva/Desktop/CVP_Project/data/"
    "tea_shoots_with_boxes/train/"
    "WhatsApp_Image_2026-09-23_at_1-45-30_PM__1__jpeg.rf."
    "1323c493e95d86a44d28c0207f27e6a9.jpg"
)

image = np.array(Image.open(image_path).convert("RGB"))
height, width = image.shape[:2]

# --------------------------------------------------
# 2. DETECT COLOURED RECTANGULAR BOXES
# --------------------------------------------------

# Convert RGB to HSV for colour detection
hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

# Colours of the bounding boxes in your example:
# Pink/red and orange.
colour_ranges = [
    # Pink/red
    (
        np.array([165, 60, 100]),
        np.array([179, 255, 255])
    ),
    (
        np.array([0, 60, 100]),
        np.array([10, 255, 255])
    ),
    # Orange
    (
        np.array([5, 80, 100]),
        np.array([25, 255, 255])
    ),
]

combined_mask = np.zeros((height, width), dtype=np.uint8)

for lower, upper in colour_ranges:
    colour_mask = cv2.inRange(hsv, lower, upper)
    combined_mask = cv2.bitwise_or(combined_mask, colour_mask)

# Find contours of coloured regions
contours, _ = cv2.findContours(
    combined_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

candidate_boxes = []

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)

    # Discard tiny regions such as text fragments
    if w > 80 and h > 100:
        candidate_boxes.append((x, y, x + w, y + h))

# Remove duplicate/contained boxes caused by text and outlines
candidate_boxes = sorted(
    candidate_boxes,
    key=lambda b: (b[0], b[1], -(b[2] - b[0]) * (b[3] - b[1]))
)

boxes = []

for box in candidate_boxes:
    x1, y1, x2, y2 = box

    duplicate = False

    for existing in boxes:
        ex1, ey1, ex2, ey2 = existing

        intersection_w = max(0, min(x2, ex2) - max(x1, ex1))
        intersection_h = max(0, min(y2, ey2) - max(y1, ey1))
        intersection = intersection_w * intersection_h

        area1 = (x2 - x1) * (y2 - y1)
        area2 = (ex2 - ex1) * (ey2 - ey1)

        if intersection / max(1, min(area1, area2)) > 0.8:
            duplicate = True
            break

    if not duplicate:
        boxes.append(box)

print(f"Detected {len(boxes)} candidate bounding boxes.")

if not boxes:
    raise RuntimeError(
        "No bounding boxes detected. The box outlines may need "
        "different colour thresholds or a contour-based approach."
    )

# --------------------------------------------------
# 3. SELECT DEVICE
# --------------------------------------------------

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

# --------------------------------------------------
# 4. LOAD SAM 2.1
# --------------------------------------------------

predictor = SAM2ImagePredictor.from_pretrained(
    "facebook/sam2.1-hiera-small",
    device=device
)

# --------------------------------------------------
# 5. GENERATE MASKS FOR EACH BOX
# --------------------------------------------------

all_masks = []

with torch.inference_mode():
    predictor.set_image(image)

    for i, box in enumerate(boxes):
        box = np.array(box, dtype=np.float32)

        masks, scores, logits = predictor.predict(
            box=box,
            multimask_output=True
        )

        best_index = np.argmax(scores)
        best_mask = masks[best_index].astype(bool)

        all_masks.append({
            "box": box,
            "mask": best_mask,
            "score": float(scores[best_index])
        })

        print(
            f"Box {i + 1}: "
            f"score={scores[best_index]:.3f}"
        )

# --------------------------------------------------
# 6. VISUALIZE RESULTS
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

axes[0].imshow(image)
axes[0].set_title("Detected YOLO Bounding Boxes")

for result in all_masks:
    x1, y1, x2, y2 = result["box"]

    axes[0].add_patch(
        plt.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            edgecolor="yellow",
            facecolor="none",
            linewidth=2
        )
    )

axes[0].axis("off")

axes[1].imshow(image)
axes[1].set_title("SAM 2.1 Segmentation")

rng = np.random.default_rng(42)

for result in all_masks:
    mask = result["mask"]
    colour = rng.random(3)

    overlay = np.zeros((height, width, 4), dtype=np.float32)
    overlay[mask] = [*colour, 0.5]

    axes[1].imshow(overlay)

axes[1].axis("off")

plt.tight_layout()
plt.show()

# --------------------------------------------------
# 7. SAVE INDIVIDUAL MASKS
# --------------------------------------------------

output_dir = image_path.rsplit("/", 1)[0]

for i, result in enumerate(all_masks):
    mask_path = f"{output_dir}/sam_mask_{i + 1}.png"

    Image.fromarray(
        result["mask"].astype(np.uint8) * 255
    ).save(mask_path)

    print(f"Saved: {mask_path}")

print("Segmentation complete.")
