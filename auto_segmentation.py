import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.sam2_image_predictor import SAM2ImagePredictor

# Load an unannotated image
image_path = "/Users/yatharthnehva/Desktop/CVP_Project/CamelliaOfSylhet/20250808_122633_003.jpg"
image = np.array(Image.open(image_path).convert("RGB"))

# Select the best available device: CUDA, Apple Silicon MPS, or CPU
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

# Load pretrained SAM 2.1
predictor = SAM2ImagePredictor.from_pretrained(
    "facebook/sam2.1-hiera-small",
    device=device
)

# Create automatic mask generator
mask_generator = SAM2AutomaticMaskGenerator(
    model=predictor.model,
    points_per_side=16,
    points_per_batch=8,
    pred_iou_thresh=0.7,
    stability_score_thresh=0.85,
    min_mask_region_area=50,
)

# Generate masks without annotations or prompts
# Avoid CUDA-specific autocast on MPS and CPU
with torch.inference_mode():
    if device == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            masks = mask_generator.generate(image)
    else:
        masks = mask_generator.generate(image)

print(f"Generated {len(masks)} candidate masks.")

# Visualize the original image and generated masks
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

axes[0].imshow(image)
axes[0].set_title("Original Image")
axes[0].axis("off")

# Overlay all generated masks in different random colors
overlay = image.copy()
rng = np.random.default_rng(42)

for mask_data in masks:
    segmentation = mask_data["segmentation"]
    color = rng.integers(0, 256, size=3, dtype=np.uint8)

    overlay[segmentation] = (
        0.5 * overlay[segmentation] + 0.5 * color
    ).astype(np.uint8)

axes[1].imshow(overlay)
axes[1].set_title(f"SAM 2.1 Segmentation ({len(masks)} masks)")
axes[1].axis("off")

plt.tight_layout()
plt.show()
