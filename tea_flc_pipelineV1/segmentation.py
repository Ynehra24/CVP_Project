"""SAM3 box-prompted instance segmentation."""

from typing import Any
import numpy as np
import torch
from PIL import Image

from preprocessing import coco_bbox_to_xyxy, scale_box


class SAM3Segmenter:
    """
    Loads SAM3 once and segments individual COCO annotations.

    The model is prompted with the image, the text phrase and one positive
    bounding box. Candidate selection uses confidence and predicted-box IoU
    as a practical heuristic; it is not a true mask-accuracy measurement.
    """

    def __init__(
        self,
        model_id: str = "facebook/sam3",
        text_prompt: str = "tea leaf",
        device: str | None = None,
        box_scale: float = 1.0,
        score_threshold: float = 0.05,
        mask_threshold: float = 0.5,
        candidate_iou_weight: float = 1.0,
        min_mask_pixels: int = 8,
        use_mps_fallback: bool = True,
    ):
        if use_mps_fallback:
            import os
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        self.model_id = model_id
        self.text_prompt = text_prompt
        self.box_scale = float(box_scale)
        self.score_threshold = float(score_threshold)
        self.mask_threshold = float(mask_threshold)
        self.candidate_iou_weight = float(candidate_iou_weight)
        self.min_mask_pixels = int(min_mask_pixels)

        if device:
            self.device = torch.device(device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        print(f"[SAM3] Loading {model_id} on {self.device} ...")

        from transformers import Sam3Model, Sam3Processor

        self.processor = Sam3Processor.from_pretrained(model_id)
        self.model = Sam3Model.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        ).to(self.device)
        self.model.eval()

        print("[SAM3] Model loaded.")

    @staticmethod
    def _box_iou(a, b) -> float:
        ax1, ay1, ax2, ay2 = map(float, a)
        bx1, by1, bx2, by2 = map(float, b)

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)

        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection

        return float(intersection / union) if union > 0 else 0.0

    def segment(self, image: Image.Image, coco_bbox) -> dict[str, Any] | None:
        """Return the selected binary mask and diagnostics, or None."""
        image = image.convert("RGB")
        original_box = coco_bbox_to_xyxy(coco_bbox, image.size)
        prompt_box = scale_box(original_box, self.box_scale, image.size)

        inputs = self.processor(
            images=image,
            text=self.text_prompt,
            input_boxes=[[prompt_box]],
            input_boxes_labels=[[1]],
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model(**inputs)

        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.score_threshold,
            mask_threshold=self.mask_threshold,
            target_sizes=inputs["original_sizes"].tolist(),
        )[0]

        masks = results.get("masks")
        scores = results.get("scores")
        boxes = results.get("boxes")

        if masks is None or len(masks) == 0:
            return None

        scores_np = scores.detach().cpu().numpy()
        boxes_np = boxes.detach().cpu().numpy()

        candidates = []
        expected_shape = (image.height, image.width)

        for idx in range(len(masks)):
            mask = masks[idx]
            if isinstance(mask, torch.Tensor):
                mask = mask.detach().cpu().numpy()

            mask = np.squeeze(mask).astype(bool)

            if mask.shape != expected_shape:
                continue

            area = int(mask.sum())
            if area < self.min_mask_pixels:
                continue

            predicted_box = boxes_np[idx].tolist()
            iou = self._box_iou(predicted_box, prompt_box)

            # Ranking is a heuristic: confidence is primary, box overlap
            # helps avoid candidates unrelated to the supplied annotation.
            rank_score = float(scores_np[idx]) * (
                max(iou, 1e-6) ** self.candidate_iou_weight
            )

            candidates.append({
                "mask": mask,
                "confidence": float(scores_np[idx]),
                "predicted_box": predicted_box,
                "prompt_box": prompt_box,
                "box_iou": float(iou),
                "rank_score": float(rank_score),
                "candidate_index": idx,
                "candidate_count": len(masks),
                "mask_area_pixels": area,
            })

        if not candidates:
            return None

        return max(candidates, key=lambda item: item["rank_score"])


def refine_mask(mask: np.ndarray, min_component_pixels: int = 8,
                fill_holes: bool = True) -> np.ndarray:
    """
    Optional lightweight mask cleanup using OpenCV if installed.

    Removes tiny connected components and optionally fills small holes.
    If OpenCV is unavailable, returns the original mask unchanged.
    """
    mask_u8 = mask.astype(np.uint8)

    try:
        import cv2
    except ImportError:
        return mask.astype(bool)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )

    cleaned = np.zeros_like(mask_u8)
    for component_id in range(1, count):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area >= min_component_pixels:
            cleaned[labels == component_id] = 1

    if fill_holes and cleaned.any():
        h, w = cleaned.shape
        flood = cleaned.copy()
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, flood_mask, (0, 0), 1)
        holes = (flood == 0)
        cleaned[holes] = 1

    return cleaned.astype(bool)
