import torch
import torch.nn as nn
import torch.nn.functional as F


class DualStreamHead(nn.Module):
    """
    Geometry + semantics projection heads.

    The module is wiring-friendly:
    - geometry features are expected to come from the existing MASt3R pipeline
    - semantic features can be injected directly, or lazily loaded from DINOv2
    """

    def __init__(
        self,
        geo_dim=24,
        sem_dim=768,
        out_dim=64,
        dino_backbone=None,
        dino_model_name="dinov2_vitb14",
        load_dino_from_hub=False,
    ):
        super().__init__()
        self.geo_dim = int(geo_dim)
        self.sem_dim = int(sem_dim)
        self.out_dim = int(out_dim)
        self.dino = dino_backbone
        self.dino_model_name = dino_model_name
        self.load_dino_from_hub = bool(load_dino_from_hub)

        self.geo_head = nn.Sequential(
            nn.LayerNorm(self.geo_dim),
            nn.Linear(self.geo_dim, 256),
            nn.GELU(),
            nn.Linear(256, self.out_dim),
        )
        self.sem_head = nn.Sequential(
            nn.LayerNorm(self.sem_dim),
            nn.Linear(self.sem_dim, 256),
            nn.GELU(),
            nn.Linear(256, self.out_dim),
        )

    def _ensure_dino(self):
        if self.dino is None and self.load_dino_from_hub:
            self.dino = torch.hub.load("facebookresearch/dinov2", self.dino_model_name)
            self.dino.eval()
            for param in self.dino.parameters():
                param.requires_grad = False
        return self.dino

    @staticmethod
    def masked_pool(feat_map, masks):
        """
        Args:
            feat_map: (Hf, Wf, C)
            masks: (K, H, W) or (K, Hf, Wf)
        Returns:
            (K, C)
        """
        if feat_map.ndim != 3:
            raise ValueError(f"Expected feat_map as (Hf, Wf, C), got {feat_map.shape}")

        if masks.ndim != 3:
            raise ValueError(f"Expected masks as (K, H, W), got {masks.shape}")

        h_feat, w_feat, channels = feat_map.shape
        if tuple(masks.shape[-2:]) != (h_feat, w_feat):
            masks = F.interpolate(
                masks.float().unsqueeze(1),
                size=(h_feat, w_feat),
                mode="nearest",
            ).squeeze(1)
        else:
            masks = masks.float()

        feat_flat = feat_map.reshape(-1, channels)
        masks_flat = masks.reshape(masks.shape[0], -1)
        pooled = torch.mm(masks_flat, feat_flat)
        pooled = pooled / masks_flat.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return pooled

    def get_dino_features(self, image):
        """
        Args:
            image: (B, 3, H, W)
        Returns:
            (B, Hp, Wp, C) dense DINO patch features
        """
        dino = self._ensure_dino()
        if dino is None:
            raise RuntimeError(
                "No semantic backbone is attached. Pass precomputed semantic features "
                "or initialize DualStreamHead with load_dino_from_hub=True / dino_backbone=..."
            )

        with torch.no_grad():
            out = dino.forward_features(image)
            patch_tokens = out["x_norm_patchtokens"]
            batch, tokens, channels = patch_tokens.shape
            h_patch = image.shape[-2] // 14
            w_patch = image.shape[-1] // 14
            return patch_tokens.view(batch, h_patch, w_patch, channels)

    def forward(
        self,
        geo_ref,
        geo_query,
        target_mask,
        candidate_masks,
        sem_ref=None,
        sem_query=None,
        image_ref=None,
        image_query=None,
    ):
        if sem_ref is None or sem_query is None:
            if image_ref is None or image_query is None:
                raise ValueError(
                    "Either semantic feature maps or source images must be provided for the semantic stream."
                )
            sem_ref = self.get_dino_features(image_ref).squeeze(0)
            sem_query = self.get_dino_features(image_query).squeeze(0)

        target_mask = target_mask.unsqueeze(0).float()
        candidate_masks = candidate_masks.float()

        raw_geo_target = self.masked_pool(geo_ref, target_mask)
        raw_geo_cands = self.masked_pool(geo_query, candidate_masks)
        raw_sem_target = self.masked_pool(sem_ref, target_mask)
        raw_sem_cands = self.masked_pool(sem_query, candidate_masks)

        geo_target = F.normalize(self.geo_head(raw_geo_target), dim=-1)
        geo_cands = F.normalize(self.geo_head(raw_geo_cands), dim=-1)
        sem_target = F.normalize(self.sem_head(raw_sem_target), dim=-1)
        sem_cands = F.normalize(self.sem_head(raw_sem_cands), dim=-1)

        return {
            "geo_target": geo_target,
            "geo_cands": geo_cands,
            "sem_target": sem_target,
            "sem_cands": sem_cands,
            "raw_geo_target": raw_geo_target,
            "raw_geo_cands": raw_geo_cands,
            "raw_sem_target": raw_sem_target,
            "raw_sem_cands": raw_sem_cands,
        }
