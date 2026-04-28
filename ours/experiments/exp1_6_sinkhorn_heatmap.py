"""
exp1_6_sinkhorn_heatmap.py

Compare three heatmap strategies on the same (image0, image1, target) triple:

  A) Mean-pool  : pool target patches → 1 vector → cosine similarity   (current baseline)
  B) Patch-max  : per-patch cosine similarity, max over K target patches
  C) Sinkhorn   : optimal transport between K target patches and all
                  image1 patches, aggregate assignment probability

For each strategy the script shows:
  left  — image0 with target mask outline
  mid   — image1 heatmap overlay
  right — image1 with top-3 candidate mask outlines (from global FastSAM proposals)

Output files saved to vis/heatmaps/<pair>/:
  <stem>_target<N>_hm_A_mean.png
  <stem>_target<N>_hm_B_patchmax.png
  <stem>_target<N>_hm_C_sinkhorn.png

Usage:
  python -m ours.experiments.exp1_6_sinkhorn_heatmap \\
    --image0 data/pilot_pairs/messydesk/image0.jpg \\
    --image1 data/pilot_pairs/messydesk/image1.jpg \\
    --target-index 3 \\
    --model-ckpt  checkpoints/segmast3r_spp.ckpt \\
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


def upsample_heatmap(sim_map, image_hw):
    return F.interpolate(
        sim_map.unsqueeze(0).unsqueeze(0),
        size=image_hw,
        mode="bilinear",
        align_corners=False,
    ).squeeze()


def make_panel(image0_np, image1_np, target_mask, sim_full, top_masks, top_indices, title):
    left  = draw_mask_outline(image0_np, target_mask, color=(220, 40, 40), thickness=2)
    mid   = overlay_heatmap(image1_np, sim_full)
    right = draw_labeled_masks(image1_np, top_masks, list(range(len(top_indices))))

    panel = np.concatenate([left, mid, right], axis=1)

    fig, ax = plt.subplots(figsize=(panel.shape[1] / 80, panel.shape[0] / 80 + 0.5))
    ax.imshow(panel)
    ax.axis("off")
    ax.set_title(title, fontsize=9)
    fig.tight_layout(pad=0.2)
    return fig


def top_k_candidates(energies, candidate_masks, k):
    indices = energies.topk(k=min(k, len(candidate_masks))).indices.tolist()
    return [candidate_masks[i] for i in indices], indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image0",       type=Path, required=True)
    parser.add_argument("--image1",       type=Path, required=True)
    parser.add_argument("--target-index", type=int,  required=True)
    parser.add_argument("--gt-query-index", type=int, default=None,
                        help="GT candidate index in image1 (optional, for survival check)")
    parser.add_argument("--threshold",    type=float, default=0.10)
    parser.add_argument("--min-candidates", type=int, default=3)
    parser.add_argument("--feat-scale", type=int, default=8,
                        help="Downsample feature map by this factor before patch-level ops "
                             "(512→64 at default 8). Reduces memory from O(K*H*W) to O(K*(H/s)*(W/s)).")
    parser.add_argument("--max-target-patches", type=int, default=128,
                        help="Max target patches to use for Sinkhorn (randomly subsampled).")
    parser.add_argument("--model-ckpt",   type=Path, default=Path("./checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("./checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--imgsz",        type=int,  default=768)
    args = parser.parse_args()

    pair_name = args.image0.parent.name
    stem      = f"image0_{args.image1.stem}_target{args.target_index}"
    save_dir  = Path("vis/heatmaps") / pair_name
    save_dir.mkdir(parents=True, exist_ok=True)
    device    = get_device()

    # ---------- load ----------
    image0 = resize_square(load_rgb_image(args.image0))
    image1 = resize_square(load_rgb_image(args.image1))

    segmentor = build_segmentor(args.fastsam_ckpt)
    masks0    = segment_image(segmentor, image0, imgsz=args.imgsz)
    masks1    = segment_image(segmentor, image1, imgsz=args.imgsz)

    if args.target_index >= len(masks0):
        raise IndexError(f"target-index {args.target_index} >= {len(masks0)}")

    model = build_model(args.model_ckpt, device)
    desc0, desc1 = model.extract_dense_descriptors(
        image_to_tensor(image0), image_to_tensor(image1), channels_first=False
    )
    # desc0/desc1: (1, Hf, Wf, C)
    ref_feat  = desc0.squeeze(0)   # (Hf, Wf, C)
    qry_feat  = desc1.squeeze(0)   # (Hf, Wf, C)
    Hf, Wf, C = ref_feat.shape
    H, W      = image0.shape[:2]

    target_mask = masks0[args.target_index].float()
    filt = HeatmapFilter(threshold_ratio=args.threshold,
                         min_candidates=args.min_candidates, scoring="mean")

    print(f"\n[{pair_name}]  target={args.target_index}  "
          f"feat_map=({Hf},{Wf},{C})  N(image1)={len(masks1)}")
    if args.gt_query_index is not None:
        print(f"  GT query index = {args.gt_query_index}")

    # ---------- A: mean-pool (baseline, full feature resolution) ----------
    target_feat = filt.compute_target_feature(ref_feat, target_mask)
    sim_A       = filt.compute_heatmap(qry_feat, target_feat)
    full_A      = upsample_heatmap(sim_A, (H, W))
    _, idx_A, meta_A = filt(ref_feat, qry_feat, target_mask, list(masks1))
    top_masks_A, top_idx_A = top_k_candidates(meta_A["candidate_energies"], list(masks1), TOPK)

    # ---------- Downscale feature maps for patch-level methods ----------
    # 512×512 → 64×64 by default (factor 8). Reduces memory 64× while
    # retaining spatial structure sufficient for patch consensus / Sinkhorn.
    s = args.feat_scale
    def _ds_feat(f):
        # f: (Hf, Wf, C) → permute → interpolate → permute back
        return F.interpolate(
            f.permute(2, 0, 1).unsqueeze(0).float(),
            size=(max(1, Hf // s), max(1, Wf // s)),
            mode="bilinear", align_corners=False,
        ).squeeze(0).permute(1, 2, 0)

    ref_ds = _ds_feat(ref_feat)
    qry_ds = _ds_feat(qry_feat)
    Hds, Wds = ref_ds.shape[:2]
    print(f"  Downscaled feat_map=({Hds},{Wds},{C})  scale={s}×")

    # ---------- B: patch-max (downscaled) ----------
    target_patches = filt.compute_target_patches(ref_ds, target_mask)
    K = target_patches.shape[0]
    print(f"  Target patch count K = {K}")

    if K == 0:
        print("  [WARN] No patches inside target mask — falling back to mean for B and C.")
        sim_B = sim_A; full_B = full_A
        idx_B = idx_A; top_idx_B = top_idx_A; top_masks_B = top_masks_A
        sim_C = sim_A; full_C = full_A
        idx_C = idx_A; top_idx_C = top_idx_A; top_masks_C = top_masks_A
    else:
        sim_B = filt.compute_heatmap_patch_max(qry_ds, target_patches)
        filt_B = HeatmapFilter(args.threshold, args.min_candidates, scoring="mean")
        _, idx_B, energies_B, _ = filt_B.filter_candidates(sim_B, list(masks1), (H, W))
        full_B = upsample_heatmap(sim_B, (H, W))
        top_masks_B, top_idx_B = top_k_candidates(energies_B, list(masks1), TOPK)

        # ---------- C: sinkhorn (downscaled + subsampled target patches) ----------
        if K > args.max_target_patches:
            idx_sample = torch.randperm(K, device=target_patches.device)[:args.max_target_patches]
            patches_for_sink = target_patches[idx_sample]
            print(f"  Subsampled K {K}→{args.max_target_patches} for Sinkhorn")
        else:
            patches_for_sink = target_patches

        sim_C = filt.compute_heatmap_sinkhorn(qry_ds, patches_for_sink,
                                              sinkhorn_module=model.feature_matcher)
        filt_C = HeatmapFilter(args.threshold, args.min_candidates, scoring="mean")
        _, idx_C, energies_C, _ = filt_C.filter_candidates(sim_C, list(masks1), (H, W))
        full_C = upsample_heatmap(sim_C, (H, W))
        top_masks_C, top_idx_C = top_k_candidates(energies_C, list(masks1), TOPK)

        # ---------- D: sinkhorn heatmap + hotspot_f1 scoring ----------
        # (kept for reference)
        # Uses sinkhorn heatmap (sim_C) for localization, but ranks candidates
        # by F1 between each mask and the sinkhorn hotspot → scale-aware.
        filt_D = HeatmapFilter(args.threshold, args.min_candidates,
                               scoring="hotspot_f1", hotspot_threshold=0.5)
        _, idx_D, energies_D, _ = filt_D.filter_candidates(sim_C, list(masks1), (H, W))
        top_masks_D, top_idx_D = top_k_candidates(energies_D, list(masks1), TOPK)
        full_D = full_C

        # ---------- E: sinkhorn heatmap + scale_aware scoring ----------
        # score = 0.5 * relu(mean_e) + 0.5 * scale_consistency
        # scale_consistency = exp(-0.5 * log(cand_area/target_area)^2)
        # Rewards masks whose apparent size matches the target's relative area in image0.
        filt_E = HeatmapFilter(args.threshold, args.min_candidates, scoring="scale_aware")
        filt_E._target_area_ratio = float(
            target_mask.sum() / (H * W)
        )
        _, idx_E, energies_E, _ = filt_E.filter_candidates(sim_C, list(masks1), (H, W))
        top_masks_E, top_idx_E = top_k_candidates(energies_E, list(masks1), TOPK)
        full_E = full_C
        target_pct = filt_E._target_area_ratio * 100
        print(f"  target_area_ratio={filt_E._target_area_ratio:.4f} ({target_pct:.1f}% of image)")

    # ---------- report ----------
    def _gt(kept_idx):
        if args.gt_query_index is None:
            return ""
        return f"  GT survives={'✓' if args.gt_query_index in kept_idx else '✗'}"

    print(f"\n  A mean-pool        kept={len(idx_A):3d}  top3={top_idx_A}{_gt(idx_A)}")
    if K > 0:
        print(f"  B patch-max        kept={len(idx_B):3d}  top3={top_idx_B}{_gt(idx_B)}")
        print(f"  C sinkhorn+mean    kept={len(idx_C):3d}  top3={top_idx_C}{_gt(idx_C)}")
        print(f"  D sinkhorn+F1      kept={len(idx_D):3d}  top3={top_idx_D}{_gt(idx_D)}")
        print(f"  E sinkhorn+scale   kept={len(idx_E):3d}  top3={top_idx_E}{_gt(idx_E)}")

    # ---------- save ----------
    configs = [
        ("A: mean-pool (baseline)",       full_A, top_masks_A, top_idx_A, "hm_A_mean"),
    ]
    if K > 0:
        configs += [
            ("B: patch-max",               full_B, top_masks_B, top_idx_B, "hm_B_patchmax"),
            ("C: sinkhorn + mean score",   full_C, top_masks_C, top_idx_C, "hm_C_sinkhorn"),
            ("D: sinkhorn + hotspot-F1",   full_D, top_masks_D, top_idx_D, "hm_D_sinkhorn_f1"),
            ("E: sinkhorn + scale-aware",  full_E, top_masks_E, top_idx_E, "hm_E_sinkhorn_scale"),
        ]

    for title, sim_full, top_masks, top_indices, suffix in configs:
        fig = make_panel(
            image0, image1, target_mask, sim_full,
            top_masks, top_indices,
            title=f"{pair_name} | {title} | tau={args.threshold}"
        )
        path = save_dir / f"{stem}_{suffix}.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {path}")


if __name__ == "__main__":
    main()
