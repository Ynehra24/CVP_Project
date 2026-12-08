import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sam2.sam2_image_predictor import SAM2ImagePredictor

# 1. Load your image and its YOLO annotation
image_path = "/Users/yatharthnehva/Desktop/CVP_Project/data/tealeafagequality/train/images/20231224_160737_jpg.rf.2c0af32c9d33356372d48ce1fc2503e4.jpg"  # Change to your image path
annotation_path = "/Users/yatharthnehva/Desktop/CVP_Project/data/tealeafagequality/train/labels/20231224_160737_jpg.rf.2c0af32c9d33356372d48ce1fc2503e4.txt"  # Change to your .txt path

image = np.array(Image.open(image_path).convert("RGB"))
height, width = image.shape[:2]

# 2. Read the YOLO annotation
# Format: class_id x_center y_center box_width box_height
with open(annotation_path, "r") as f:
    values = list(map(float, f.readline().split()))

class_id, x_center, y_center, box_width, box_height = values

# 3. Convert normalised coordinates to pixel coordinates (XYXY)
x_center *= width
y_center *= height
box_width *= width
box_height *= height

box = np.array([
    x_center - box_width / 2,  # x_min
    y_center - box_height / 2, # y_min
    x_center + box_width / 2,  # x_max
    y_center + box_height / 2  # y_max
])

print("Bounding box:", box)

# 4. Load pretrained SAM 2.1
device = "cuda" if torch.cuda.is_available() else "cpu"

predictor = SAM2ImagePredictor.from_pretrained(
    "facebook/sam2.1-hiera-large",
    device=device
)

# 5. Generate segmentation masks using the bounding box
with torch.inference_mode():
    if device == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(image)
            masks, scores, logits = predictor.predict(
                box=box,
                multimask_output=True
            )
    else:
        predictor.set_image(image)
        masks, scores, logits = predictor.predict(
            box=box,
            multimask_output=True
        )

# 6. Select the highest-scoring mask
best_mask = masks[np.argmax(scores)]

# 7. Display the original image, bounding box, and segmentation
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(image)
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(image)
axes[1].add_patch(
    plt.Rectangle(
        (box[0], box[1]),
        box[2] - box[0],
        box[3] - box[1],
        fill=False,
        edgecolor="red",
        linewidth=2
    )
)
axes[1].set_title("YOLO Bounding Box")
axes[1].axis("off")

axes[2].imshow(image)
axes[2].imshow(best_mask, alpha=0.5)
axes[2].set_title(f"SAM 2 Segmentation (Score: {scores[np.argmax(scores)]:.3f})")
axes[2].axis("off")

plt.tight_layout()
plt.show()

# 8. Save the binary segmentation mask
mask_image = (best_mask.astype(np.uint8) * 255)
Image.fromarray(mask_image).save("/Users/yatharthnehva/Desktop/CVP_Project")

print("Saved mask to /Desktop/CVP_Project/tea_leaf_mask.png")
