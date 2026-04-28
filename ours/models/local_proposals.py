"""
LocalProposalAugmentor

Given a heatmap and the query image, finds the heatmap's peak region and
runs FastSAM on a cropped version of that region to generate fine-grained
local masks that global segmentation often misses (e.g. bottle caps, handles).

The local masks are placed back into full-image coordinates, then merged
with the existing global proposals with IoU-based deduplication.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class LocalProposalAugmentor:
    """
    Args:
        segmentor:      SegmentationPipeline instance (same one used for global masks)
        peak_radius:    radius of the crop window around the heatmap peak pixel,
                        expressed as a fraction of min(H, W).  Default 0.25 → 25%.
        padding_ratio:  extra fractional padding beyond peak_radius.
        min_crop_px:    skip augmentation if the crop side is smaller than this (px).
        iou_dedup:      IoU threshold above which a local mask is considered duplicate.
        imgsz:          FastSAM inference size for the crop.
    """

    def __init__(
        self,
        segmentor,
        peak_radius: float = 0.25,
        padding_ratio: float = 0.10,
        hotspot_threshold: float = 0.5,
        min_crop_px: int = 32,
        iou_dedup: float = 0.75,
        imgsz: int = 512,
        max_component_area_ratio: float = 0.60,
    ):
        self.segmentor = segmentor
        self.peak_radius = peak_radius
        self.padding_ratio = padding_ratio
        self.hotspot_threshold = hotspot_threshold
        self.min_crop_px = min_crop_px
        self.iou_dedup = iou_dedup
        self.imgsz = imgsz
        self.max_component_area_ratio = max_component_area_ratio

    # ------------------------------------------------------------------
    # Peak region extraction
    # ------------------------------------------------------------------

    def _radius_bbox(self, sim_full: torch.Tensor, ix: int, iy: int):
        H, W = sim_full.shape
        radius = max(int(min(H, W) * self.peak_radius), self.min_crop_px)
        pad = max(int(radius * self.padding_ratio), 4)
        r = radius + pad

        x0 = max(0, ix - r)
        x1 = min(W - 1, ix + r)
        y0 = max(0, iy - r)
        y1 = min(H - 1, iy + r)
        return self._ensure_min_size((x0, y0, x1, y1), H, W)

    def _ensure_min_size(self, bbox, H: int, W: int):
        x0, y0, x1, y1 = map(int, bbox)
        min_side = self.min_crop_px

        if (x1 - x0) < min_side:
            need = min_side - (x1 - x0)
            shift_l = need // 2
            shift_r = need - shift_l
            x0 = max(0, x0 - shift_l)
            x1 = min(W - 1, x1 + shift_r)
            if (x1 - x0) < min_side:
                if x0 == 0:
                    x1 = min(W - 1, x0 + min_side)
                elif x1 == W - 1:
                    x0 = max(0, x1 - min_side)

        if (y1 - y0) < min_side:
            need = min_side - (y1 - y0)
            shift_t = need // 2
            shift_b = need - shift_t
            y0 = max(0, y0 - shift_t)
            y1 = min(H - 1, y1 + shift_b)
            if (y1 - y0) < min_side:
                if y0 == 0:
                    y1 = min(H - 1, y0 + min_side)
                elif y1 == H - 1:
                    y0 = max(0, y1 - min_side)

        return int(x0), int(y0), int(x1), int(y1)

    def _peak_bbox(self, sim_full: torch.Tensor):
        """
        Return (x0, y0, x1, y1) crop guided by the heatmap hotspot.

        Preferred behaviour:
        1. Threshold the heatmap at hotspot_threshold * peak.
        2. Find the connected component that contains the global peak.
        3. Use that component's bbox (+ padding) as the local crop.

        Fallback:
        If the hotspot component is missing / too small / too large, fall back
        to a fixed-radius crop around the global peak pixel.

        Returns None if the resulting crop is too small.
        """
        H, W = sim_full.shape
        sim_np = sim_full.detach().cpu().numpy()

        # Global peak pixel
        iy, ix = np.unravel_index(np.argmax(sim_np), sim_np.shape)

        peak_val = float(sim_np[iy, ix])
        hot = (sim_np >= (self.hotspot_threshold * peak_val)).astype(np.uint8)

        bbox = None
        if hot.any():
            n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
            peak_label = int(labels[iy, ix])
            if peak_label > 0:
                x, y, w, h, area = stats[peak_label]
                area_ratio = float(area) / float(H * W)
                if area >= self.min_crop_px and area_ratio <= self.max_component_area_ratio:
                    pad_x = max(int(w * self.padding_ratio), 4)
                    pad_y = max(int(h * self.padding_ratio), 4)
                    x0 = max(0, x - pad_x)
                    y0 = max(0, y - pad_y)
                    x1 = min(W - 1, x + w - 1 + pad_x)
                    y1 = min(H - 1, y + h - 1 + pad_y)
                    bbox = self._ensure_min_size((x0, y0, x1, y1), H, W)

        if bbox is None:
            bbox = self._radius_bbox(sim_full, ix, iy)

        x0, y0, x1, y1 = bbox

        if (x1 - x0) < self.min_crop_px or (y1 - y0) < self.min_crop_px:
            return None
        return int(x0), int(y0), int(x1), int(y1)

    # ------------------------------------------------------------------
    # Segmentation on crop → full-image masks
    # ------------------------------------------------------------------

    def _segment_crop(self, image_np: np.ndarray, bbox):
        from ours.experiments.common import segment_image

        x0, y0, x1, y1 = bbox
        crop = image_np[y0 : y1 + 1, x0 : x1 + 1].copy()
        H_full, W_full = image_np.shape[:2]

        local_masks = segment_image(self.segmentor, crop, imgsz=self.imgsz)
        if len(local_masks) == 0:
            return torch.zeros((0, H_full, W_full), dtype=torch.uint8)

        full_masks = []
        cH, cW = crop.shape[:2]
        for mask in local_masks:
            m_np = mask.cpu().numpy().astype(np.uint8)
            # resize from FastSAM output size → actual crop size
            m_crop = cv2.resize(m_np, (cW, cH), interpolation=cv2.INTER_NEAREST)
            full = np.zeros((H_full, W_full), dtype=np.uint8)
            full[y0 : y1 + 1, x0 : x1 + 1] = m_crop
            full_masks.append(torch.from_numpy(full))

        return torch.stack(full_masks).to(torch.uint8)

    # ------------------------------------------------------------------
    # IoU deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _iou(a: torch.Tensor, b: torch.Tensor) -> float:
        a_f = a.float().cpu()
        b_f = b.float().cpu()
        inter = (a_f * b_f).sum()
        union = (a_f + b_f).clamp(max=1).sum()
        return float(inter / union.clamp_min(1e-6))

    def _dedup(self, global_masks, local_masks):
        """Return only local masks that are not near-duplicates of any global mask."""
        novel = []
        novel_indices = []
        for i, lm in enumerate(local_masks):
            dup = any(
                self._iou(lm, gm) > self.iou_dedup for gm in global_masks
            )
            if not dup:
                novel.append(lm)
                novel_indices.append(i)
        return novel, novel_indices

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def augment(self, image_np: np.ndarray, sim_full: torch.Tensor):
        """
        Args:
            image_np:  (H, W, 3) uint8 RGB, already at full inference resolution.
            sim_full:  (H, W) cosine-similarity heatmap (same spatial size as image_np).
        Returns:
            local_masks: list of (H, W) uint8 tensors (novel proposals only)
            bbox:        (x0, y0, x1, y1) or None
        """
        bbox = self._peak_bbox(sim_full)
        if bbox is None:
            return [], None

        raw_local = self._segment_crop(image_np, bbox)
        if len(raw_local) == 0:
            return [], bbox

        # Convert to list for dedup (no global masks available here —
        # caller should pass global_masks to merge_with())
        return list(raw_local), bbox

    def merge_with(self, global_masks, image_np: np.ndarray, sim_full: torch.Tensor):
        """
        Convenience: augment + dedup + merge in one call.

        Returns:
            merged_masks:   list of (H, W) uint8 tensors (global + novel local)
            n_global:       number of global masks in merged list
            n_local_novel:  number of novel local masks added
            bbox:           peak bbox used for local segmentation (or None)
        """
        local_masks, bbox = self.augment(image_np, sim_full)
        novel, _ = self._dedup(global_masks, local_masks)

        merged = list(global_masks) + novel
        return merged, len(global_masks), len(novel), bbox
