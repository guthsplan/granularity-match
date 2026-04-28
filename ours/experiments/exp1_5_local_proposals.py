"""
exp1_5_local_proposals.py

Test heatmap-guided local proposal augmentation with configurable guidance heatmaps.

Compares three configurations for a single (image0, image1, target-index) triple:
  A) global-only  + mean scoring                 (baseline mean heatmap)
  B) global+local + mean scoring                 (chosen guidance heatmap)
  C) global+local + configurable re-ranking      (same guidance heatmap)

Outputs (saved to vis/heatmaps/<pair>/):
  <stem>_target<N>_A_global_mean.png
  <stem>_target<N>_B_local_mean.png
  <stem>_target<N>_C_local_<rank>.png
  <stem>_target<N>_local_region.png      ← crop bbox overlaid on image1

Each output image shows:
  left  — image0 with target mask outline (red)
  mid   — image1 heatmap overlay
  right — image1 with top-3 candidate outlines + index labels

Usage:
  python -m ours.experiments.exp1_5_local_proposals \
    --image0 data/pilot_pairs/messydesk/image0.jpg \
    --image1 data/pilot_pairs/messydesk/image1.jpg \
    --target-index 2 \
    --gt-query-index 42 \          # optional: GT index in image1
    --heatmap-mode sinkhorn \
    --rank-scoring hotspot_f1 \
    --model-ckpt  checkpoints/segmast3r_spp.ckpt \
    --fastsam-ckpt checkpoints/ultralytics/FastSAM-x.pt
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ours.models.heatmap_filter import HeatmapFilter
from ours.models.local_proposals import LocalProposalAugmentor
from ours.experiments.common import (
    build_model,
    build_segmentor,
    draw_labeled_masks,
    draw_mask_outline,
    get_device,
    image_to_tensor,
    load_rgb_image,
    overlay_heatmap,
    resize_square,
    segment_image,
)

TOPK = 3


def run_config(filter_module, sim_map, candidate_masks, image_hw, label):
    if filter_module.scoring == "scale_aware":
        filter_module._target_area_ratio = filter_module._target_area_ratio
    _, indices, energies, sim_full = filter_module.filter_candidates(
        sim_map, list(candidate_masks), image_hw
    )
    kept = len(indices)
    n = len(candidate_masks)
    top_indices = energies.topk(k=min(TOPK, len(candidate_masks))).indices.tolist()

    print(f"  [{label}]  N={n}  kept={kept}  top3={top_indices}")
    return list(candidate_masks), indices, {
        "candidate_energies": energies,
        "sim_full": sim_full,
    }, top_indices


def compute_guidance_heatmap(
    heatmap_mode,
    filter_module,
    model,
    ref_feat,
    qry_feat,
    target_mask,
    context_mask,
    feat_scale,
    max_target_patches,
):
    def _norm_map(sim_map):
        sim_min = sim_map.min()
        sim_max = sim_map.max()
        if float(sim_max - sim_min) < 1e-6:
            return torch.zeros_like(sim_map)
        return (sim_map - sim_min) / (sim_max - sim_min)

    components = {}

    def _single(mask, name):
        if heatmap_mode == "mean":
            target_feat = filter_module.compute_target_feature(ref_feat, mask)
            sim_map = filter_module.compute_heatmap(qry_feat, target_feat)
            components[name] = sim_map
            return sim_map, qry_feat.shape[:2]

        h_feat, w_feat, channels = ref_feat.shape
        ds_h = max(1, h_feat // feat_scale)
        ds_w = max(1, w_feat // feat_scale)

        def _ds_feat(feat_map):
            return torch.nn.functional.interpolate(
                feat_map.permute(2, 0, 1).unsqueeze(0).float(),
                size=(ds_h, ds_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).permute(1, 2, 0)

        ref_ds = _ds_feat(ref_feat)
        qry_ds = _ds_feat(qry_feat)
        target_patches = filter_module.compute_target_patches(ref_ds, mask)
        if target_patches.numel() == 0:
            target_feat = filter_module.compute_target_feature(ref_feat, mask)
            sim_map = filter_module.compute_heatmap(qry_feat, target_feat)
            components[name] = sim_map
            return sim_map, qry_feat.shape[:2]

        if target_patches.shape[0] > max_target_patches:
            idx_sample = torch.randperm(target_patches.shape[0], device=target_patches.device)[:max_target_patches]
            target_patches = target_patches[idx_sample]

        if heatmap_mode == "patchmax":
            sim_map = filter_module.compute_heatmap_patch_max(qry_ds, target_patches)
            components[name] = sim_map
            return sim_map, qry_ds.shape[:2]

        sim_map = filter_module.compute_heatmap_sinkhorn(
            qry_ds, target_patches, sinkhorn_module=model.feature_matcher
        )
        components[name] = sim_map
        return sim_map, qry_ds.shape[:2]

    sim_obj, feat_hw = _single(target_mask, "object")
    if context_mask is None or torch.equal(context_mask, target_mask):
        return sim_obj, feat_hw, components

    sim_ctx, _ = _single(context_mask, "context")
    obj_n = _norm_map(sim_obj)
    ctx_n = _norm_map(sim_ctx)
    joint = torch.sqrt((obj_n + 1e-6) * (ctx_n + 1e-6))
    components["joint"] = joint
    return joint, feat_hw, components


def run_config_legacy(filter_module, global_masks, extra_masks, desc0, desc1, target_mask, label):
    all_masks = list(global_masks) + list(extra_masks)
    _, indices, meta = filter_module(
        desc0.squeeze(0),
        desc1.squeeze(0),
        target_mask,
        all_masks,
    )
    kept = len(indices)
    n = len(all_masks)
    n_global = len(global_masks)
    n_local = len(extra_masks)
    energies = meta["candidate_energies"]
    top_indices = energies.topk(k=min(TOPK, len(all_masks))).indices.tolist()

    print(
        f"  [{label}]  N={n} (global={n_global}, local={n_local})  "
        f"kept={kept}  top3={top_indices}"
    )
    return all_masks, indices, meta, top_indices


def _mask_bbox(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def make_panel(image0_np, image1_np, target_mask, heatmap, top_masks, top_indices, guidance_mask=None):
    H, W = image1_np.shape[:2]

    # left: image0 with target outline
    left = draw_mask_outline(image0_np, target_mask, color=(220, 40, 40), thickness=2)
    if guidance_mask is not None:
        gbox = _mask_bbox(guidance_mask.cpu().numpy() if torch.is_tensor(guidance_mask) else guidance_mask)
        if gbox is not None:
            x0, y0, x1, y1 = gbox
            cv2.rectangle(left, (x0, y0), (x1, y1), (0, 220, 255), 2)
            cv2.putText(left, "context", (x0, max(y0 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)

    # mid: heatmap overlay on image1
    mid = overlay_heatmap(image1_np, heatmap)

    # right: top-k candidate outlines on image1
    right = draw_labeled_masks(image1_np, top_masks, list(range(len(top_indices))))

    panel = np.concatenate([left, mid, right], axis=1)
    return panel


def draw_bbox_overlay(image_np, bbox, color=(0, 220, 255), thickness=2):
    if bbox is None:
        return image_np.copy()
    out = image_np.copy()
    x0, y0, x1, y1 = bbox
    cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)
    cv2.putText(out, "peak region", (x0, max(y0 - 6, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return out


def save_panel(panel, path, title=""):
    fig, ax = plt.subplots(figsize=(panel.shape[1] / 80, panel.shape[0] / 80 + 0.4))
    ax.imshow(panel)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def load_dino_model(device):
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    dino = dino.to(device)
    dino.eval()
    for param in dino.parameters():
        param.requires_grad = False
    return dino


def get_dino_feat_map(image_np, dino, device):
    tensor = image_to_tensor(image_np).to(device)
    tensor = F.interpolate(
        tensor,
        size=(518, 518),
        mode="bilinear",
        align_corners=False,
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std
    with torch.no_grad():
        out = dino.forward_features(tensor)
        tokens = out["x_norm_patchtokens"]
    _, n_tok, channels = tokens.shape
    hp = int(round(n_tok ** 0.5))
    wp = n_tok // hp
    return tokens.view(hp, wp, channels).squeeze(0)


def masked_pool_single(feat_map, mask):
    h_feat, w_feat, channels = feat_map.shape
    mask = F.interpolate(
        mask.float().unsqueeze(0).unsqueeze(0),
        size=(h_feat, w_feat),
        mode="nearest",
    ).squeeze(0).squeeze(0).to(feat_map.device)
    feat_flat = feat_map.reshape(-1, channels)
    mask_flat = mask.reshape(-1, 1)
    pooled = (feat_flat * mask_flat).sum(dim=0)
    pooled = pooled / mask_flat.sum().clamp_min(1e-6)
    return F.normalize(pooled, dim=0)


def context_rerank(
    ref_geo,
    qry_geo,
    ref_sem,
    qry_sem,
    target_mask,
    candidate_masks,
    filtered_indices,
    context_expand=0.5,
    w_geo=0.45,
    w_sem=0.35,
    w_ctx=0.20,
):
    target_geo = masked_pool_single(ref_geo, target_mask)
    target_sem = masked_pool_single(ref_sem, target_mask)
    target_ctx_mask = HeatmapFilter.context_ring_mask(target_mask, expand_ratio=context_expand)
    target_ctx_sem = masked_pool_single(ref_sem, target_ctx_mask)

    scores = []
    kept_masks = [candidate_masks[i] for i in filtered_indices]
    for mask in kept_masks:
        cand_geo = masked_pool_single(qry_geo, mask)
        cand_sem = masked_pool_single(qry_sem, mask)
        cand_ctx_mask = HeatmapFilter.context_ring_mask(mask.float(), expand_ratio=context_expand)
        cand_ctx_sem = masked_pool_single(qry_sem, cand_ctx_mask)

        s_geo = torch.dot(target_geo, cand_geo)
        s_sem = torch.dot(target_sem, cand_sem)
        s_ctx = torch.dot(target_ctx_sem, cand_ctx_sem)
        score = w_geo * s_geo + w_sem * s_sem + w_ctx * s_ctx
        scores.append(score)

    if not scores:
        return [], torch.empty(0)

    scores = torch.stack(scores)
    order = scores.topk(k=min(TOPK, len(kept_masks))).indices.tolist()
    reranked_global_indices = [filtered_indices[i] for i in order]
    return reranked_global_indices, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image0", type=Path, required=True)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--gt-query-index", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.10)
    parser.add_argument("--min-candidates", type=int, default=3)
    parser.add_argument("--peak-radius", type=float, default=0.25,
                        help="Crop radius around heatmap peak as fraction of min(H,W) (default 0.25)")
    parser.add_argument("--padding-ratio", type=float, default=0.20)
    parser.add_argument("--heatmap-mode", type=str, default="sinkhorn",
                        choices=["mean", "patchmax", "sinkhorn"])
    parser.add_argument("--rank-scoring", type=str, default="hotspot_f1",
                        choices=["mean", "density", "hotspot_f1", "scale_aware"])
    parser.add_argument("--feat-scale", type=int, default=8)
    parser.add_argument("--max-target-patches", type=int, default=128)
    parser.add_argument("--hotspot-threshold", type=float, default=0.5)
    parser.add_argument("--context-expand", type=float, default=0.0,
                        help="Expand image0 target to a padded context box before computing the guidance heatmap")
    parser.add_argument("--use-dino-rerank", action="store_true",
                        help="After heatmap/local filtering, rerank filtered candidates with frozen MASt3R+DINO mask/context features")
    parser.add_argument("--model-ckpt", type=Path, default=Path("./checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("./checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--imgsz", type=int, default=768)
    args = parser.parse_args()

    pair_name = args.image0.parent.name
    stem = f"image0_{args.image1.stem}_target{args.target_index}"
    save_dir = Path("vis/heatmaps") / pair_name
    save_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    # ----- load -----
    image0 = resize_square(load_rgb_image(args.image0))
    image1 = resize_square(load_rgb_image(args.image1))

    segmentor = build_segmentor(args.fastsam_ckpt)
    masks0 = segment_image(segmentor, image0, imgsz=args.imgsz)
    global_masks1 = segment_image(segmentor, image1, imgsz=args.imgsz)

    if args.target_index >= len(masks0):
        raise IndexError(f"target-index {args.target_index} >= {len(masks0)}")

    model = build_model(args.model_ckpt, device)
    desc0, desc1 = model.extract_dense_descriptors(
        image_to_tensor(image0), image_to_tensor(image1), channels_first=False
    )
    dino_ref = dino_qry = None
    if args.use_dino_rerank:
        dino = load_dino_model(device)
        dino_ref = get_dino_feat_map(image0, dino, device)
        dino_qry = get_dino_feat_map(image1, dino, device)
    target_mask = masks0[args.target_index].float()
    context_box_mask = HeatmapFilter.expand_mask_to_context_box(
        target_mask, expand_ratio=args.context_expand
    )
    guidance_mask = HeatmapFilter.context_ring_mask(
        target_mask, expand_ratio=args.context_expand
    ) if args.context_expand > 0 else target_mask

    print(f"\n[{pair_name}] target={args.target_index}  "
      f"image0 masks={len(masks0)}  image1 global masks={len(global_masks1)}  "
          f"heatmap={args.heatmap_mode}  rerank={args.rank_scoring}  "
          f"context_expand={args.context_expand}")
    if args.gt_query_index is not None:
        print(f"  GT query index = {args.gt_query_index}")

    # ----- compute baseline mean heatmap (A) -----
    filt_base = HeatmapFilter(threshold_ratio=args.threshold,
                              min_candidates=args.min_candidates, scoring="mean")
    target_feat = filt_base.compute_target_feature(desc0.squeeze(0), target_mask)
    sim_map_A = filt_base.compute_heatmap(desc1.squeeze(0), target_feat)
    sim_full_A = torch.nn.functional.interpolate(
        sim_map_A.unsqueeze(0).unsqueeze(0),
        size=image1.shape[:2],
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    # ----- compute guidance heatmap (used for local proposals and B/C ranking) -----
    sim_map_guidance, feat_hw, guidance_parts = compute_guidance_heatmap(
        args.heatmap_mode,
        filt_base,
        model,
        desc0.squeeze(0),
        desc1.squeeze(0),
        target_mask,
        guidance_mask if args.context_expand > 0 else None,
        args.feat_scale,
        args.max_target_patches,
    )
    sim_full_guidance = torch.nn.functional.interpolate(
        sim_map_guidance.unsqueeze(0).unsqueeze(0),
        size=image1.shape[:2],
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    # ----- local proposal augmentation -----
    augmentor = LocalProposalAugmentor(
        segmentor=segmentor,
        peak_radius=args.peak_radius,
        padding_ratio=args.padding_ratio,
        hotspot_threshold=args.hotspot_threshold,
        imgsz=args.imgsz,
    )
    merged_masks, n_global, n_local, bbox = augmentor.merge_with(
        global_masks1, image1, sim_full_guidance
    )
    print(f"  Local augmentation: +{n_local} novel masks  (bbox={bbox})")

    # ----- run three configs -----
    # A uses the original mean heatmap and global proposals only.
    # B/C use the selected guidance heatmap on the merged proposal set.
    filt_mean = HeatmapFilter(args.threshold, args.min_candidates, scoring="mean")
    filt_rank = HeatmapFilter(
        args.threshold,
        args.min_candidates,
        scoring=args.rank_scoring,
        hotspot_threshold=args.hotspot_threshold,
    )
    if args.rank_scoring == "scale_aware":
        filt_rank._target_area_ratio = float(target_mask.sum() / (image1.shape[0] * image1.shape[1]))

    print("\nResults:")
    all_A, idx_A, meta_A, top_A = run_config(
        filt_mean, sim_map_A, global_masks1, image1.shape[:2], "A global+mean      "
    )
    all_B, idx_B, meta_B, top_B = run_config(
        filt_mean, sim_map_guidance, merged_masks, image1.shape[:2],
        f"B local+mean ({args.heatmap_mode:<8})"
    )
    all_C, idx_C, meta_C, top_C = run_config(
        filt_rank, sim_map_guidance, merged_masks, image1.shape[:2],
        f"C local+{args.rank_scoring:<9}"
    )

    top_D = None
    dino_scores = None
    if args.use_dino_rerank:
        top_D, dino_scores = context_rerank(
            desc0.squeeze(0),
            desc1.squeeze(0),
            dino_ref,
            dino_qry,
            target_mask,
            merged_masks,
            idx_C,
            context_expand=max(args.context_expand, 0.5),
        )
        print(f"  [D frozen_context ]  pool={len(idx_C)}  top3={top_D}")

    # GT survival check
    if args.gt_query_index is not None:
        gt = args.gt_query_index
        print(f"\nGT (idx={gt}) survival:")
        print(f"  A filtered set: {gt in idx_A}   top3: {gt in top_A}")
        print(f"  B filtered set: {gt in idx_B}   top3: {gt in top_B}")
        print(f"  C filtered set: {gt in idx_C}   top3: {gt in top_C}")

    # ----- visualise -----
    for label, all_masks, top_indices, suffix in [
        ("A: global-only  + mean", all_A, top_A, "A_global_mean"),
        (f"B: local+global + mean ({args.heatmap_mode})", all_B, top_B, "B_local_mean"),
        (f"C: local+global + {args.rank_scoring}", all_C, top_C, f"C_local_{args.rank_scoring}"),
    ]:
        top_masks = [all_masks[i] for i in top_indices]
        heatmap_vis = meta_A["sim_full"] if suffix == "A_global_mean" else meta_C["sim_full"] if suffix.endswith(args.rank_scoring) else meta_B["sim_full"]
        panel = make_panel(
            image0, image1, target_mask, heatmap_vis, top_masks, top_indices,
            guidance_mask=context_box_mask if args.context_expand > 0 else None,
        )
        path = save_dir / f"{stem}_{suffix}.png"
        save_panel(panel, path, title=f"{pair_name} | {label} | tau={args.threshold}")
        print(f"  Saved {path}")

    if args.use_dino_rerank and top_D is not None:
        top_masks = [merged_masks[i] for i in top_D]
        panel = make_panel(
            image0, image1, target_mask, meta_C["sim_full"], top_masks, top_D,
            guidance_mask=context_box_mask if args.context_expand > 0 else None,
        )
        path = save_dir / f"{stem}_D_frozen_context.png"
        save_panel(panel, path, title=f"{pair_name} | D: frozen context rerank | tau={args.threshold}")
        print(f"  Saved {path}")

    # local region overlay
    bbox_vis = draw_bbox_overlay(image1, bbox)
    if bbox is not None:
        # also show local masks in the crop region
        for lm in merged_masks[n_global:]:
            lm_np = lm.cpu().numpy().astype(np.uint8)
            contours, _ = cv2.findContours(lm_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(bbox_vis, contours, -1, (255, 160, 0), 1)
    region_path = save_dir / f"{stem}_local_region.png"
    cv2.imwrite(str(region_path), cv2.cvtColor(bbox_vis, cv2.COLOR_RGB2BGR))
    print(f"  Saved {region_path}")

    if args.context_expand > 0 and len(guidance_parts) > 1:
        for part_name, part_map in guidance_parts.items():
            part_full = torch.nn.functional.interpolate(
                part_map.unsqueeze(0).unsqueeze(0),
                size=image1.shape[:2],
                mode="bilinear",
                align_corners=False,
            ).squeeze()
            overlay = overlay_heatmap(image1, part_full)
            out_path = save_dir / f"{stem}_guidance_{part_name}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            print(f"  Saved {out_path}")


if __name__ == "__main__":
    main()
