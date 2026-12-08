"""SAM3 model wrapper used by the reproducible experiment runner."""

from __future__ import annotations

import os

# This must be set before importing torch to enable CPU fallbacks for MPS ops.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image

from .preprocessing import bbox_area_xyxy, clip_coco_bbox, scale_box


class SAM3ImageSession:
    """One image's cached SAM3 vision features and its box-prompt operations.

    V2 repeated the complete image encoder for every COCO annotation. V3
    performs that expensive, image-invariant step once, then retains the
    existing one-box-at-a-time prompt/candidate-selection procedure.
    """

    def __init__(self, segmenter: "SAM3Segmenter", image: Image.Image) -> None:
        self.segmenter = segmenter
        self.image = image.convert("RGB")
        image_inputs = segmenter.processor(images=self.image, return_tensors="pt").to(segmenter.device)
        self.target_sizes = image_inputs["original_sizes"].detach().cpu().tolist()
        # perf_counter is used because MPS and CPU both need to be supported.
        import time
        started_at = time.perf_counter()
        with torch.inference_mode():
            self.vision_embeds = segmenter.model.get_vision_features(pixel_values=image_inputs["pixel_values"])
        self.vision_seconds = time.perf_counter() - started_at

    def segment_all_thresholds(
        self,
        coco_bbox: Any,
        thresholds: Iterable[float],
    ) -> tuple[tuple[float, float, float, float], dict[float, dict[str, Any]]]:
        return self.segmenter.segment_all_thresholds_from_vision(
            image_size=self.image.size,
            target_sizes=self.target_sizes,
            vision_embeds=self.vision_embeds,
            coco_bbox=coco_bbox,
            thresholds=thresholds,
        )

    def release(self) -> None:
        """Release the per-image cache before proceeding to the next image."""
        del self.vision_embeds


class SAM3Segmenter:
    """Load SAM3 once and produce one selected candidate per threshold.

    A single forward pass is reused for every requested mask threshold. The
    processor's threshold-dependent post-processing is then applied to that
    unchanged output. This preserves an identical model output, text prompt,
    box prompt, and candidate ranking rule across T1--T5.
    """

    def __init__(
        self,
        *,
        model_id: str,
        text_prompt: str,
        box_scale: float,
        score_threshold: float,
        candidate_iou_weight: float,
        min_mask_pixels: int,
        requested_device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.text_prompt = text_prompt
        self.box_scale = float(box_scale)
        self.score_threshold = float(score_threshold)
        self.candidate_iou_weight = float(candidate_iou_weight)
        self.min_mask_pixels = int(min_mask_pixels)
        self.device = self._select_device(requested_device)
        self.requested_device = requested_device

        from transformers import Sam3Model, Sam3Processor

        print(f"[SAM3] Loading {model_id} on {self.device} ...", flush=True)
        self.processor = Sam3Processor.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = Sam3Model.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()
        text_inputs = self.processor(text=self.text_prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            self.text_features = self.model.get_text_features(
                input_ids=text_inputs["input_ids"],
                attention_mask=text_inputs.get("attention_mask"),
                return_dict=True,
            )
        self.text_attention_mask = text_inputs.get("attention_mask")
        print("[SAM3] Model loaded.", flush=True)

    @staticmethod
    def _select_device(requested_device: str) -> torch.device:
        requested_device = requested_device.lower()
        available = {
            "mps": bool(torch.backends.mps.is_available()),
            "cuda": bool(torch.cuda.is_available()),
            "cpu": True,
        }
        if requested_device != "auto":
            if requested_device not in available:
                raise ValueError("device must be auto, mps, cuda, or cpu")
            if not available[requested_device]:
                raise RuntimeError(f"Requested device '{requested_device}' is unavailable")
            return torch.device(requested_device)
        if available["mps"]:
            return torch.device("mps")
        if available["cuda"]:
            return torch.device("cuda")
        return torch.device("cpu")

    @staticmethod
    def _box_iou(first: Iterable[float], second: Iterable[float]) -> float:
        ax1, ay1, ax2, ay2 = (float(value) for value in first)
        bx1, by1, bx2, by2 = (float(value) for value in second)
        intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
        intersection = intersection_width * intersection_height
        union = bbox_area_xyxy((ax1, ay1, ax2, ay2)) + bbox_area_xyxy((bx1, by1, bx2, by2)) - intersection
        return float(intersection / union) if union > 0.0 else 0.0

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def _select_candidate(self, result: dict[str, Any], prompt_box: tuple[float, float, float, float], expected_shape: tuple[int, int]) -> dict[str, Any]:
        masks = result.get("masks")
        scores = result.get("scores")
        boxes = result.get("boxes")
        if masks is None or len(masks) == 0:
            return {"status": "no_mask_returned", "candidate_count": 0}
        if scores is None or boxes is None:
            return {"status": "invalid_model_result", "candidate_count": len(masks)}

        score_values = self._to_numpy(scores).reshape(-1)
        box_values = self._to_numpy(boxes)
        candidates: list[dict[str, Any]] = []
        rejected_shape = 0
        rejected_tiny = 0
        for index in range(min(len(masks), len(score_values), len(box_values))):
            mask = self._to_numpy(masks[index]).squeeze().astype(bool)
            if mask.shape != expected_shape:
                rejected_shape += 1
                continue
            mask_area = int(mask.sum())
            if mask_area < self.min_mask_pixels:
                rejected_tiny += 1
                continue
            predicted_box = [float(value) for value in np.asarray(box_values[index]).reshape(-1).tolist()]
            if len(predicted_box) != 4:
                rejected_shape += 1
                continue
            box_iou = self._box_iou(predicted_box, prompt_box)
            confidence = float(score_values[index])
            rank_score = confidence * max(box_iou, 1e-6) ** self.candidate_iou_weight
            candidates.append(
                {
                    "status": "success",
                    "mask": mask,
                    "confidence": confidence,
                    "predicted_box": predicted_box,
                    "prompt_box": list(prompt_box),
                    "predicted_box_iou": box_iou,
                    "candidate_rank_score": rank_score,
                    "candidate_index": index,
                    "candidate_count": len(masks),
                    "raw_mask_area_pixels": mask_area,
                }
            )
        if not candidates:
            return {
                "status": "no_valid_candidate",
                "candidate_count": len(masks),
                "rejected_shape_count": rejected_shape,
                "rejected_tiny_count": rejected_tiny,
            }
        return max(candidates, key=lambda candidate: candidate["candidate_rank_score"])

    def prepare_image(self, image: Image.Image) -> SAM3ImageSession:
        """Encode one image once for repeated box prompts."""
        return SAM3ImageSession(self, image)

    def segment_all_thresholds_from_vision(
        self,
        *,
        image_size: tuple[int, int],
        target_sizes: list[list[int]],
        vision_embeds: Any,
        coco_bbox: Any,
        thresholds: Iterable[float],
    ) -> tuple[tuple[float, float, float, float], dict[float, dict[str, Any]]]:
        """Prompt cached image features with one box and process all thresholds."""
        original_box = clip_coco_bbox(coco_bbox, image_size)
        if bbox_area_xyxy(original_box) <= 0:
            return original_box, {
                float(threshold): {"status": "invalid_or_zero_area_bbox", "candidate_count": 0}
                for threshold in thresholds
            }
        prompt_box = scale_box(original_box, self.box_scale, image_size)
        if bbox_area_xyxy(prompt_box) <= 0:
            return original_box, {
                float(threshold): {"status": "invalid_scaled_prompt_bbox", "candidate_count": 0}
                for threshold in thresholds
            }

        box_inputs = self.processor(
            original_sizes=target_sizes,
            input_boxes=[[list(prompt_box)]],
            input_boxes_labels=[[1]],
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model(
                vision_embeds=vision_embeds,
                text_embeds=self.text_features,
                attention_mask=self.text_attention_mask,
                input_boxes=box_inputs["input_boxes"],
                input_boxes_labels=box_inputs["input_boxes_labels"],
            )
        predictions: dict[float, dict[str, Any]] = {}
        for threshold in thresholds:
            threshold = float(threshold)
            processed = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=self.score_threshold,
                mask_threshold=threshold,
                target_sizes=target_sizes,
            )[0]
            predictions[threshold] = self._select_candidate(
                processed,
                prompt_box,
                expected_shape=(image_size[1], image_size[0]),
            )
        return original_box, predictions

    def segment_all_thresholds(
        self,
        image: Image.Image,
        coco_bbox: Any,
        thresholds: Iterable[float],
    ) -> tuple[tuple[float, float, float, float], dict[float, dict[str, Any]]]:
        """Compatibility convenience wrapper; V3's runner reuses sessions."""
        session = self.prepare_image(image)
        try:
            return session.segment_all_thresholds(coco_bbox, thresholds)
        finally:
            session.release()

    def environment_info(self) -> dict[str, Any]:
        """Return the device/model state needed for a reproducibility record."""
        import transformers

        return {
            "model_id": self.model_id,
            "device_requested": self.requested_device,
            "device_used": str(self.device),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "mps_built": bool(torch.backends.mps.is_built()),
            "cuda_available": bool(torch.cuda.is_available()),
            "pytorch_enable_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        }
