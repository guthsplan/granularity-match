import torch
import torch.nn as nn

from .models import AdaptiveRouter, DualStreamHead, HeatmapFilter, IGRModule, TargetMatcher


class FARmatchPipeline(nn.Module):
    """
    End-to-end research pipeline for target-conditioned matching.

    Design goals:
    - keep the existing SegMASt3R/FARmatch path untouched
    - accept externally computed feature maps from the current codebase
    - stay usable before full training code is wired
    """

    def __init__(
        self,
        geo_feature_extractor=None,
        sem_feature_extractor=None,
        sam_predictor=None,
        cfg=None,
    ):
        super().__init__()
        cfg = cfg or {}

        self.geo_feature_extractor = geo_feature_extractor
        self.sem_feature_extractor = sem_feature_extractor

        self.heatmap_filter = HeatmapFilter(
            threshold_ratio=cfg.get("THRESHOLD_RATIO", 0.1),
            min_candidates=cfg.get("MIN_CANDIDATES", 3),
        )
        self.dual_head = DualStreamHead(
            geo_dim=cfg.get("GEO_DIM", 24),
            sem_dim=cfg.get("SEM_DIM", 768),
            out_dim=cfg.get("FEAT_DIM", 64),
            dino_backbone=sem_feature_extractor,
            dino_model_name=cfg.get("DINO_MODEL_NAME", "dinov2_vitb14"),
            load_dino_from_hub=cfg.get("LOAD_DINO_FROM_HUB", False),
        )
        self.router = AdaptiveRouter(
            temperature=cfg.get("ROUTER_TEMPERATURE", 0.07),
        )
        self.matcher = TargetMatcher(
            dustbin_score_init=cfg.get("DUSTBIN_SCORE_INIT", 0.0),
            temperature_init=cfg.get("MATCH_TEMPERATURE_INIT", 0.1353),
        )
        self.igr = IGRModule(
            sam_predictor=sam_predictor,
            area_percentile_threshold=cfg.get("AREA_PERCENTILE_THRESHOLD", 0.9),
            confidence_threshold=cfg.get("IGR_CONFIDENCE_THRESHOLD", 0.35),
        )

    @staticmethod
    def _to_hwc(feat_map):
        if feat_map.ndim != 3:
            raise ValueError(f"Expected feature map with 3 dims, got {feat_map.shape}")
        if feat_map.shape[0] <= 64:
            return feat_map.permute(1, 2, 0).contiguous()
        return feat_map

    def _extract_geo_features(self, image_ref, image_query, geo_ref, geo_query):
        if geo_ref is not None and geo_query is not None:
            return geo_ref, geo_query

        if self.geo_feature_extractor is None:
            raise ValueError(
                "Geometry features were not provided and no geo_feature_extractor is attached."
            )
        return self.geo_feature_extractor(image_ref, image_query)

    def _extract_sem_features(self, image_ref, image_query, sem_ref, sem_query):
        if sem_ref is not None and sem_query is not None:
            return sem_ref, sem_query

        if self.sem_feature_extractor is None and not self.dual_head.load_dino_from_hub:
            return None, None

        if self.sem_feature_extractor is not None and callable(self.sem_feature_extractor):
            return self.sem_feature_extractor(image_ref, image_query)

        return None, None

    def forward(
        self,
        image_ref,
        image_query,
        target_mask,
        candidate_masks,
        geo_ref=None,
        geo_query=None,
        sem_ref=None,
        sem_query=None,
        use_igr=False,
    ):
        geo_ref, geo_query = self._extract_geo_features(
            image_ref=image_ref,
            image_query=image_query,
            geo_ref=geo_ref,
            geo_query=geo_query,
        )
        sem_ref, sem_query = self._extract_sem_features(
            image_ref=image_ref,
            image_query=image_query,
            sem_ref=sem_ref,
            sem_query=sem_query,
        )

        geo_ref_hwc = self._to_hwc(geo_ref.squeeze(0) if geo_ref.ndim == 4 else geo_ref)
        geo_query_hwc = self._to_hwc(geo_query.squeeze(0) if geo_query.ndim == 4 else geo_query)

        filtered_masks, filtered_indices, heatmap_meta = self.heatmap_filter(
            geo_ref_hwc,
            geo_query_hwc,
            target_mask,
            list(candidate_masks),
        )

        if len(filtered_masks) == 0:
            return None, {
                "K": 0,
                "filtered_indices": [],
                "occluded": True,
                "heatmap": heatmap_meta,
            }

        filtered_masks_tensor = torch.stack(filtered_masks, dim=0).to(target_mask.device)

        if sem_ref is not None:
            sem_ref = sem_ref.squeeze(0) if sem_ref.ndim == 4 else sem_ref
        if sem_query is not None:
            sem_query = sem_query.squeeze(0) if sem_query.ndim == 4 else sem_query

        stream_out = self.dual_head(
            geo_ref=geo_ref_hwc,
            geo_query=geo_query_hwc,
            target_mask=target_mask,
            candidate_masks=filtered_masks_tensor,
            sem_ref=sem_ref,
            sem_query=sem_query,
            image_ref=image_ref,
            image_query=image_query,
        )
        router_out = self.router(
            geo_target=stream_out["geo_target"],
            geo_cands=stream_out["geo_cands"],
            sem_target=stream_out["sem_target"],
            sem_cands=stream_out["sem_cands"],
        )
        probabilities = self.matcher(router_out["s_final"])
        matched_mask, confidence, is_dustbin, pred_idx = self.matcher.predict(
            probabilities,
            filtered_masks,
        )

        meta = {
            "K": len(filtered_masks),
            "N": len(candidate_masks),
            "filtered_indices": filtered_indices,
            "pred_idx_in_filtered": pred_idx,
            "pred_idx_in_original": None if is_dustbin else filtered_indices[pred_idx],
            "confidence": confidence,
            "is_dustbin": is_dustbin,
            "w_geo": float(router_out["w_geo"].item()),
            "w_sem": float(router_out["w_sem"].item()),
            "s_geo": router_out["s_geo"].detach(),
            "s_sem": router_out["s_sem"].detach(),
            "router_input": router_out["router_input"].detach(),
            "heatmap": heatmap_meta,
        }

        if use_igr and not self.training:
            refined_mask, igr_meta = self.igr(
                image=image_query,
                target_mask=target_mask,
                matched_mask=matched_mask,
                candidate_masks=filtered_masks,
                is_dustbin=is_dustbin,
                confidence=confidence,
            )
            meta["igr"] = igr_meta
            meta["refined_mask"] = refined_mask

        return probabilities, meta
