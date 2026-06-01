import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapFilter(nn.Module):
    """
    Filter query-side candidate masks using a target-conditioned similarity heatmap.

    This module is intentionally parameter-free. It is meant to be dropped in front
    of the existing matcher to reduce the candidate set size before more expensive
    matching logic runs.

    Scoring modes
    -------------
    "mean"    : mean cosine-similarity inside the mask (used for threshold filtering).
    "density" : hotspot-precision score.
                  hot_fraction = fraction of mask pixels above 50% of heatmap peak.
                  score = 0.5 * mean_energy + 0.5 * hot_fraction
                This rewards small, tight masks and is used for re-ranking within
                the filtered set (not for the threshold gate itself).
    """

    def __init__(self, threshold_ratio=0.1, min_candidates=3, scoring="mean",
                 hotspot_threshold=0.5):
        super().__init__()
        self.threshold_ratio = float(threshold_ratio)
        self.min_candidates = int(min_candidates)
        assert scoring in ("mean", "density", "hotspot_f1", "scale_aware"), \
            f"Unknown scoring mode: {scoring}"
        self.scoring = scoring
        self.hotspot_threshold = float(hotspot_threshold)
        # target_area_ratio is set externally before filter_candidates when
        # scoring=="scale_aware". Storing it on self avoids changing all call sites.
        self._target_area_ratio: float = 0.0

    @staticmethod
    def _resize_mask(mask, size):
        return F.interpolate(
            mask.float().unsqueeze(0).unsqueeze(0),
            size=size,
            mode="nearest",
        ).squeeze(0).squeeze(0)

    @staticmethod
    def expand_mask_to_context_box(mask, expand_ratio=0.0, min_pad_px=8):
        """
        Expand a binary mask to a rectangular context box around it.

        This is a lightweight O-MaMa-style context trick: instead of encoding
        only the object pixels, we include a padded box around the target so
        Sinkhorn / patch-level matching can also use nearby scene structure.

        Args:
            mask:         (H, W) binary tensor
            expand_ratio: fractional padding relative to bbox size
            min_pad_px:   minimum absolute padding on each side
        Returns:
            (H, W) float mask covering the expanded bbox
        """
        if expand_ratio <= 0:
            return mask.float()

        ys, xs = torch.where(mask > 0)
        if len(xs) == 0:
            return mask.float()

        H, W = mask.shape[-2:]
        x0 = int(xs.min().item())
        x1 = int(xs.max().item())
        y0 = int(ys.min().item())
        y1 = int(ys.max().item())

        box_w = max(1, x1 - x0 + 1)
        box_h = max(1, y1 - y0 + 1)
        pad_x = max(int(round(box_w * expand_ratio)), int(min_pad_px))
        pad_y = max(int(round(box_h * expand_ratio)), int(min_pad_px))

        x0 = max(0, x0 - pad_x)
        x1 = min(W - 1, x1 + pad_x)
        y0 = max(0, y0 - pad_y)
        y1 = min(H - 1, y1 + pad_y)

        ctx = torch.zeros_like(mask, dtype=torch.float32)
        ctx[y0:y1 + 1, x0:x1 + 1] = 1.0
        return ctx

    @staticmethod
    def context_ring_mask(mask, expand_ratio=0.0, min_pad_px=8):
        """
        Return expanded context box minus the original mask.

        This isolates nearby scene context rather than re-feeding the object
        pixels themselves into the "context" branch.
        """
        box = HeatmapFilter.expand_mask_to_context_box(
            mask, expand_ratio=expand_ratio, min_pad_px=min_pad_px
        )
        ring = (box - mask.float()).clamp(min=0.0, max=1.0)
        if float(ring.sum()) < 1.0:
            return box
        return ring

    def compute_target_feature(self, ref_feat_map, target_mask):
        """
        Args:
            ref_feat_map: (Hf, Wf, C) feature map from image 1
            target_mask: (H, W) binary mask for the selected target
        Returns:
            (C,) L2-normalized target descriptor
        """
        if ref_feat_map.ndim != 3:
            raise ValueError(f"Expected ref_feat_map as (Hf, Wf, C), got {ref_feat_map.shape}")

        h_feat, w_feat, channels = ref_feat_map.shape
        mask_feat = self._resize_mask(target_mask, (h_feat, w_feat))
        mask_flat = mask_feat.reshape(-1)
        feat_flat = ref_feat_map.reshape(-1, channels)

        pooled = (feat_flat * mask_flat.unsqueeze(-1)).sum(dim=0)
        pooled = pooled / mask_flat.sum().clamp_min(1e-6)
        return F.normalize(pooled, dim=0)

    def compute_target_patches(self, ref_feat_map, target_mask):
        """
        Extract L2-normalised per-patch features inside target mask.

        Returns:
            patches: (K, C) — one row per feature-map patch covered by the mask.
                     K can be 0 if the mask covers no feature patches.
        """
        h_feat, w_feat, C = ref_feat_map.shape
        mask_feat = self._resize_mask(target_mask, (h_feat, w_feat))
        flat_mask = mask_feat.reshape(-1).bool()
        flat_feat = ref_feat_map.reshape(-1, C)
        patches = flat_feat[flat_mask]
        if patches.numel() == 0:
            return patches
        return F.normalize(patches, dim=-1)

    def compute_heatmap_patch_max(self, query_feat_map, target_patches):
        """
        Patch-consensus heatmap: each image1 patch gets the score of its
        best-matching target patch (max over K target patches).

        This avoids the information loss of mean-pooling and handles scale
        changes more gracefully — different target patches can win at different
        locations even when object size changes between views.

        Args:
            query_feat_map: (Hf, Wf, C)
            target_patches: (K, C) L2-normalised
        Returns:
            (Hf, Wf) heatmap
        """
        h_feat, w_feat, C = query_feat_map.shape
        query_flat = F.normalize(query_feat_map.reshape(-1, C), dim=-1)  # (Hf*Wf, C)
        sims = torch.mm(target_patches, query_flat.T)                    # (K, Hf*Wf)
        return sims.max(dim=0).values.view(h_feat, w_feat)

    @staticmethod
    def compute_patch_distinctiveness(target_patches, context_patches=None):
        """
        Weight target patches by how different they are from nearby context.

        A patch that also looks like the surrounding ring is less useful for
        part-level localization, especially with repeated texture. Returned
        weights are normalized to [0, 1].
        """
        if target_patches.numel() == 0:
            return target_patches.new_empty((0,))
        if context_patches is None or context_patches.numel() == 0:
            return target_patches.new_ones((target_patches.shape[0],))

        target_patches = F.normalize(target_patches, dim=-1)
        context_patches = F.normalize(context_patches, dim=-1)
        ctx_sim = torch.mm(target_patches, context_patches.T).max(dim=1).values
        weights = (1.0 - ctx_sim).clamp(min=0.0)
        max_w = weights.max().clamp_min(1e-6)
        return weights / max_w

    def compute_heatmap_distinctive_patch_max(
        self,
        query_feat_map,
        target_patches,
        context_patches=None,
        context_suppression=0.35,
    ):
        """
        Context-contrastive patch-max heatmap.

        This keeps patch-max's recall, but downweights target patches that also
        match nearby context and subtracts query locations that look more like
        context than the selected target part.
        """
        h_feat, w_feat, C = query_feat_map.shape
        query_flat = F.normalize(query_feat_map.reshape(-1, C), dim=-1)
        target_patches = F.normalize(target_patches, dim=-1)

        weights = self.compute_patch_distinctiveness(target_patches, context_patches)
        target_sims = torch.mm(target_patches, query_flat.T) * weights.unsqueeze(1)
        sim = target_sims.max(dim=0).values

        if context_patches is not None and context_patches.numel() > 0:
            context_patches = F.normalize(context_patches, dim=-1)
            ctx_sim = torch.mm(context_patches, query_flat.T).max(dim=0).values
            sim = sim - float(context_suppression) * ctx_sim

        return sim.view(h_feat, w_feat), weights

    def compute_heatmap_sinkhorn(self, query_feat_map, target_patches, sinkhorn_module):
        """
        Sinkhorn-assignment heatmap: run optimal transport between K target
        patches and all Hf*Wf image1 patches, then sum assignment probability
        flowing to each image1 patch over all K target patches.

        This preserves the full patch-to-patch matching structure computed by
        MASt3R — no mean pooling, no loss of cross-image conditioning.

        Args:
            query_feat_map:   (Hf, Wf, C)
            target_patches:   (K, C) L2-normalised
            sinkhorn_module:  featureMatcher / sinkhorn instance with forward(dsc0, dsc1)
        Returns:
            (Hf, Wf) heatmap  (non-negative, higher = better match)
        """
        h_feat, w_feat, C = query_feat_map.shape
        query_flat = query_feat_map.reshape(-1, C)  # (Hf*Wf, C)

        # featureMatcher expects (B, C, M) / (B, C, N)
        dsc0 = target_patches.T.unsqueeze(0)   # (1, C, K)
        dsc1 = query_flat.T.unsqueeze(0)        # (1, C, Hf*Wf)

        with torch.no_grad():
            log_P = sinkhorn_module(dsc0, dsc1)  # (1, K+1, Hf*Wf+1)

        K = target_patches.shape[0]
        Hfw = h_feat * w_feat
        # Sum match probability from each target patch to each image1 patch
        # exp(log_P[:, :K, :Hfw]) shape: (1, K, Hfw)
        match_prob = torch.exp(log_P[:, :K, :Hfw]).sum(dim=1)  # (1, Hfw)
        return match_prob.squeeze(0).view(h_feat, w_feat)

    def compute_heatmap(self, query_feat_map, target_feature):
        """
        Args:
            query_feat_map: (Hf, Wf, C)
            target_feature: (C,)
        Returns:
            (Hf, Wf) cosine-similarity heatmap
        """
        if query_feat_map.ndim != 3:
            raise ValueError(f"Expected query_feat_map as (Hf, Wf, C), got {query_feat_map.shape}")

        h_feat, w_feat, channels = query_feat_map.shape
        query_flat = F.normalize(query_feat_map.reshape(-1, channels), dim=-1)
        sim_flat = torch.mv(query_flat, target_feature)
        return sim_flat.view(h_feat, w_feat)

    def _mean_energy(self, sim_full: torch.Tensor, mask_float: torch.Tensor) -> torch.Tensor:
        return (sim_full * mask_float).sum() / mask_float.sum().clamp_min(1e-6)

    def _hotspot_f1(self, sim_full: torch.Tensor, mask_float: torch.Tensor) -> torch.Tensor:
        """
        F1 between candidate mask and heatmap hotspot.

        hotspot = binary map of pixels above (hotspot_threshold * peak).

        precision = |mask ∩ hotspot| / |mask|
            → penalises masks larger than the hotspot (over-segmentation)
        recall    = |mask ∩ hotspot| / |hotspot|
            → penalises masks that miss part of the hotspot (under-coverage)
        F1        = harmonic mean → rewards masks whose extent matches hotspot.

        Cross-view robustness: the hotspot is defined in image1 coordinates so
        it automatically reflects the target's apparent size from that viewpoint.
        """
        hotspot = (sim_full >= self.hotspot_threshold * sim_full.max()).float()
        hotspot_area = hotspot.sum().clamp_min(1.0)
        mask_area    = mask_float.sum().clamp_min(1.0)
        overlap      = (hotspot * mask_float).sum()
        precision    = overlap / mask_area
        recall       = overlap / hotspot_area
        return 2.0 * precision * recall / (precision + recall + 1e-6)

    def _compute_energy(self, sim_full: torch.Tensor, mask_float: torch.Tensor) -> torch.Tensor:
        if self.scoring == "mean":
            return self._mean_energy(sim_full, mask_float)

        if self.scoring == "density":
            mean_e = self._mean_energy(sim_full, mask_float)
            hot_pixels = (sim_full >= sim_full.max() * 0.5).float()
            hot_fraction = (hot_pixels * mask_float).sum() / mask_float.sum().clamp_min(1e-6)
            return 0.5 * mean_e + 0.5 * hot_fraction

        if self.scoring == "hotspot_f1":
            return self._hotspot_f1(sim_full, mask_float)

        # scale_aware: 0.5 * relu(mean_e) + 0.5 * scale_consistency
        # scale_consistency = exp(-0.5 * log(cand_ratio/target_ratio)^2)
        # Rewards masks whose apparent size matches the target's relative size in image0.
        # Log-Gaussian shape: 2x difference → 0.78, 5x → 0.29, 10x → 0.01.
        n_pixels = float(sim_full.numel())
        cand_ratio = mask_float.sum() / n_pixels
        t_ratio = max(self._target_area_ratio, 1e-6)
        log_scale = torch.log((cand_ratio / t_ratio).clamp(1e-3, 1e3))
        scale_consistency = torch.exp(-0.5 * log_scale ** 2)
        return 0.5 * self._mean_energy(sim_full, mask_float).clamp(min=0) + 0.5 * scale_consistency

    def filter_candidates(self, sim_map, candidate_masks, image_size):
        """
        Args:
            sim_map: (Hf, Wf) patch-level similarity map
            candidate_masks: iterable of (H, W) binary masks
            image_size: tuple[int, int], full-resolution size
        Returns:
            filtered_masks, filtered_indices, energies, sim_full
        """
        if len(candidate_masks) == 0:
            return [], [], torch.empty(0, device=sim_map.device), torch.empty(0, device=sim_map.device)

        height, width = image_size
        sim_full = F.interpolate(
            sim_map.unsqueeze(0).unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        # hotspot_f1 / scale_aware scores live in [0,1] → use threshold_ratio as
        # an absolute floor.  mean / density stay relative to sim_full.max().
        if self.scoring in ("hotspot_f1", "scale_aware"):
            threshold = self.threshold_ratio
        else:
            threshold = self.threshold_ratio * sim_full.max()

        energies = []
        for mask in candidate_masks:
            mask_float = mask.float().to(sim_full.device)
            energy = self._compute_energy(sim_full, mask_float)
            energies.append(energy)

        energies = torch.stack(energies)
        keep = energies > threshold

        if keep.sum().item() < min(self.min_candidates, len(candidate_masks)):
            topk = energies.topk(k=min(self.min_candidates, len(candidate_masks))).indices
            keep = torch.zeros_like(energies, dtype=torch.bool)
            keep[topk] = True

        kept_indices = torch.where(keep)[0].tolist()
        kept_masks = [candidate_masks[idx] for idx in kept_indices]
        return kept_masks, kept_indices, energies, sim_full

    def forward(self, ref_feat_map, query_feat_map, target_mask, candidate_masks):
        target_feature = self.compute_target_feature(ref_feat_map, target_mask)
        sim_map = self.compute_heatmap(query_feat_map, target_feature)
        image_size = tuple(target_mask.shape[-2:])
        if self.scoring == "scale_aware":
            self._target_area_ratio = float(
                target_mask.float().sum() / (image_size[0] * image_size[1])
            )
        filtered_masks, indices, energies, sim_full = self.filter_candidates(
            sim_map,
            candidate_masks,
            image_size,
        )
        meta = {
            "target_feature": target_feature,
            "sim_map": sim_map,
            "sim_full": sim_full,
            "candidate_energies": energies,
            "num_kept": len(filtered_masks),
        }
        return filtered_masks, indices, meta
