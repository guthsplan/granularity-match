import torch
import torch.nn as nn


class IGRModule(nn.Module):
    """
    Lightweight inference-time refinement / re-prompt controller.

    This file intentionally separates the decision logic from the actual SAM2
    invocation. If a SAM2-style predictor is provided, it can be used to generate
    a refined mask. Otherwise the module still returns stable metadata and keeps
    the original match unchanged.
    """

    def __init__(
        self,
        sam_predictor=None,
        area_percentile_threshold=0.9,
        confidence_threshold=0.35,
    ):
        super().__init__()
        self.sam_predictor = sam_predictor
        self.area_percentile_threshold = float(area_percentile_threshold)
        self.confidence_threshold = float(confidence_threshold)

    @staticmethod
    def _mask_area(mask):
        if mask is None:
            return 0.0
        return float(mask.float().sum().item())

    def area_percentile(self, matched_mask, candidate_masks):
        if matched_mask is None or len(candidate_masks) == 0:
            return 1.0

        matched_area = self._mask_area(matched_mask)
        candidate_areas = matched_mask.new_tensor(
            [self._mask_area(mask) for mask in candidate_masks]
        )
        return float((matched_area >= candidate_areas).float().mean().item())

    def should_reprompt(self, matched_mask, candidate_masks, is_dustbin, confidence):
        if is_dustbin:
            return True, "dustbin"

        percentile = self.area_percentile(matched_mask, candidate_masks)
        if percentile >= self.area_percentile_threshold:
            return True, "large-area-percentile"

        if confidence < self.confidence_threshold:
            return True, "low-confidence"

        return False, "accepted"

    def _run_sam_refine(self, image, prompt_mask):
        if self.sam_predictor is None or prompt_mask is None:
            return prompt_mask

        predictor = self.sam_predictor
        if hasattr(predictor, "set_image"):
            predictor.set_image(image)

        if hasattr(predictor, "predict"):
            prediction = predictor.predict(mask_input=prompt_mask.float().cpu().numpy())
            if isinstance(prediction, (tuple, list)) and len(prediction) > 0:
                first = prediction[0]
                if isinstance(first, torch.Tensor):
                    return first
                return torch.as_tensor(first, device=prompt_mask.device)
        return prompt_mask

    def forward(
        self,
        image,
        target_mask,
        matched_mask,
        candidate_masks,
        is_dustbin=False,
        confidence=0.0,
    ):
        triggered, reason = self.should_reprompt(
            matched_mask=matched_mask,
            candidate_masks=candidate_masks,
            is_dustbin=is_dustbin,
            confidence=confidence,
        )

        refined_mask = matched_mask
        if triggered and matched_mask is not None:
            refined_mask = self._run_sam_refine(image, matched_mask)

        meta = {
            "triggered": triggered,
            "reason": reason,
            "area_percentile": self.area_percentile(matched_mask, candidate_masks)
            if matched_mask is not None
            else 1.0,
        }
        return refined_mask, meta
