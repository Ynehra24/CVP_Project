"""Optimized SAM3 model wrapper with consistent single-candidate multi-thresholding."""

from __future__ import annotations

import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .preprocessing import bbox_area_xyxy, clip_coco_bbox, scale_box


def _sync_device(device: torch.device) -> None:
    """Synchronize asynchronous accelerators so stage timings are accurate."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _scale_boxes_xyxy(boxes: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
    """Scale normalised [0, 1] XYXY boxes to pixel coordinates ``(height, width)``."""
    height, width = target_size
    scale = boxes.new_tensor([width, height, width, height])
    return boxes * scale


class SAM3ImageSession:
    """One image's cached SAM3 vision features and its box-prompt operations."""

    def __init__(self, segmenter: "SAM3Segmenter", image: Image.Image) -> None:
        self.segmenter = segmenter
        self.image = image.convert("RGB")
        image_inputs = segmenter.processor(images=self.image, return_tensors="pt").to(segmenter.device)
        self.target_sizes = image_inputs["original_sizes"].detach().cpu().tolist()
        pixel_values = image_inputs["pixel_values"].to(dtype=segmenter.dtype)
        _sync_device(segmenter.device)
        started_at = time.perf_counter()
        with torch.inference_mode():
            self.vision_embeds = segmenter.model.get_vision_features(pixel_values=pixel_values)
        _sync_device(segmenter.device)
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
    """Load SAM3 once and select one consistent candidate across all thresholds.

    V4 improvements over V3:
    1. Ranks surviving candidates once by ``confidence * max(box_iou, 1e-6) ** w``
       and interpolates only the chosen candidate's probability mask once (instead
       of interpolating ~102 masks × 5 thresholds per box).
    2. Locks ``candidate_index`` across all thresholds (evaluated for
       ``min_mask_pixels`` at the lowest threshold once), eliminating V3's
       cross-threshold candidate-switching bug.
    3. Synchronizes MPS/CUDA around vision encoding and box decoding for true
       stage-level timing.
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
        dtype_name: str = "float32",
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
        self.dtype_name = dtype_name
        self.dtype = {"float32": torch.float32, "float16": torch.float16}[dtype_name]

        from transformers import Sam3Model, Sam3Processor

        print(f"[SAM3] Loading {model_id} ({dtype_name}) on {self.device} ...", flush=True)
        self.processor = Sam3Processor.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = Sam3Model.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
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

    def prepare_image(self, image: Image.Image) -> SAM3ImageSession:
        """Encode one image once for repeated box prompts."""
        return SAM3ImageSession(self, image)

    def _select_and_threshold_once(
        self,
        outputs: Any,
        prompt_box: tuple[float, float, float, float],
        target_size: tuple[int, int],
        thresholds: list[float],
    ) -> dict[float, dict[str, Any]]:
        """Rank surviving queries once, interpolate the winner once, then sweep thresholds."""
        scores_t = outputs.pred_logits[0].float().sigmoid()
        if getattr(outputs, "presence_logits", None) is not None:
            scores_t = scores_t * outputs.presence_logits[0].float().sigmoid()

        keep_indices = torch.nonzero(scores_t > self.score_threshold, as_tuple=False).squeeze(-1)
        candidate_count = int(keep_indices.numel())
        if candidate_count == 0:
            return {thr: {"status": "no_mask_returned", "candidate_count": 0} for thr in thresholds}

        kept_scores = scores_t[keep_indices].detach().cpu().tolist()
        kept_boxes_t = _scale_boxes_xyxy(outputs.pred_boxes[0, keep_indices].float(), target_size)
        kept_boxes = kept_boxes_t.detach().cpu().tolist()

        ranked: list[tuple[float, int, int, float, float, list[float]]] = []
        for candidate_idx, (orig_idx, score_val, pred_box) in enumerate(
            zip(keep_indices.detach().cpu().tolist(), kept_scores, kept_boxes)
        ):
            if len(pred_box) != 4:
                continue
            box_iou = self._box_iou(pred_box, prompt_box)
            rank_score = float(score_val) * max(box_iou, 1e-6) ** self.candidate_iou_weight
            ranked.append((rank_score, candidate_idx, int(orig_idx), float(score_val), box_iou, [float(v) for v in pred_box]))

        if not ranked:
            return {thr: {"status": "invalid_model_result", "candidate_count": candidate_count} for thr in thresholds}

        ranked.sort(key=lambda item: item[0], reverse=True)
        lowest_threshold = min(thresholds)
        expected_h, expected_w = int(target_size[0]), int(target_size[1])

        chosen: tuple[float, int, int, float, float, list[float]] | None = None
        chosen_prob_map: np.ndarray | None = None
        rejected_tiny = 0

        for entry in ranked:
            _, _, orig_idx, _, _, _ = entry
            prob_low = outputs.pred_masks[0, orig_idx].float().sigmoid()
            prob_full = F.interpolate(
                prob_low.unsqueeze(0).unsqueeze(0),
                size=(expected_h, expected_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            prob_np = prob_full.detach().cpu().numpy()
            if int((prob_np > lowest_threshold).sum()) < self.min_mask_pixels:
                rejected_tiny += 1
                continue
            chosen = entry
            chosen_prob_map = prob_np
            break

        if chosen is None or chosen_prob_map is None:
            return {
                thr: {
                    "status": "no_valid_candidate",
                    "candidate_count": candidate_count,
                    "rejected_tiny_count": rejected_tiny,
                }
                for thr in thresholds
            }

        rank_score, candidate_idx, _, confidence, box_iou, predicted_box = chosen
        predictions: dict[float, dict[str, Any]] = {}
        for threshold in thresholds:
            mask = chosen_prob_map > threshold
            mask_area = int(mask.sum())
            if mask_area < self.min_mask_pixels:
                predictions[threshold] = {
                    "status": "empty_after_refinement",
                    "confidence": confidence,
                    "predicted_box": predicted_box,
                    "prompt_box": list(prompt_box),
                    "predicted_box_iou": box_iou,
                    "candidate_rank_score": rank_score,
                    "candidate_index": candidate_idx,
                    "candidate_count": candidate_count,
                    "raw_mask_area_pixels": mask_area,
                }
            else:
                predictions[threshold] = {
                    "status": "success",
                    "mask": mask,
                    "confidence": confidence,
                    "predicted_box": predicted_box,
                    "prompt_box": list(prompt_box),
                    "predicted_box_iou": box_iou,
                    "candidate_rank_score": rank_score,
                    "candidate_index": candidate_idx,
                    "candidate_count": candidate_count,
                    "raw_mask_area_pixels": mask_area,
                }
        return predictions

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
        threshold_list = [float(t) for t in thresholds]
        original_box = clip_coco_bbox(coco_bbox, image_size)
        if bbox_area_xyxy(original_box) <= 0:
            return original_box, {
                threshold: {"status": "invalid_or_zero_area_bbox", "candidate_count": 0}
                for threshold in threshold_list
            }
        prompt_box = scale_box(original_box, self.box_scale, image_size)
        if bbox_area_xyxy(prompt_box) <= 0:
            return original_box, {
                threshold: {"status": "invalid_scaled_prompt_bbox", "candidate_count": 0}
                for threshold in threshold_list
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
                input_boxes=box_inputs["input_boxes"].to(dtype=self.dtype),
                input_boxes_labels=box_inputs["input_boxes_labels"],
            )
        _sync_device(self.device)
        target_h, target_w = int(target_sizes[0][0]), int(target_sizes[0][1])
        predictions = self._select_and_threshold_once(
            outputs,
            prompt_box,
            (target_h, target_w),
            threshold_list,
        )
        return original_box, predictions

    def segment_all_thresholds(
        self,
        image: Image.Image,
        coco_bbox: Any,
        thresholds: Iterable[float],
    ) -> tuple[tuple[float, float, float, float], dict[float, dict[str, Any]]]:
        """Compatibility convenience wrapper; V4's runner reuses sessions."""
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
            "dtype": self.dtype_name,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "mps_built": bool(torch.backends.mps.is_built()),
            "cuda_available": bool(torch.cuda.is_available()),
            "pytorch_enable_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        }
