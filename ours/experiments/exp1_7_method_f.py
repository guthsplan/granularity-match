"""
exp1_7_method_f.py

Method F: distinctive consensus + local proposal merge.

The method is designed for the failure mode where:
- patch-max has high recall but diffuse heatmaps,
- sinkhorn is sharper but can lock onto the wrong repeated local pattern,
- local over-segmentation creates useful tiny masks, but the desired part may
  require merging several tiny masks.

F builds a context-contrastive heatmap, fuses it with Sinkhorn, generates local
crop proposals around the heatmap hotspot, then ranks both single masks and
small merged masks.
"""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from ours.models.heatmap_filter import HeatmapFilter
from ours.models.local_proposals import LocalProposalAugmentor

TOPK = 3


def _norm_map(sim_map):
    sim_min = sim_map.min()
    sim_max = sim_map.max()
    if float(sim_max - sim_min) < 1e-6:
        return torch.zeros_like(sim_map)
    return (sim_map - sim_min) / (sim_max - sim_min)


def _upsample(sim_map, image_hw):
    return F.interpolate(
        sim_map.unsqueeze(0).unsqueeze(0),
        size=image_hw,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)


def _downsample_feat(feat_map, feat_scale):
    h_feat, w_feat, _ = feat_map.shape
    return F.interpolate(
        feat_map.permute(2, 0, 1).unsqueeze(0).float(),
        size=(max(1, h_feat // feat_scale), max(1, w_feat // feat_scale)),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).permute(1, 2, 0)


def _mask_iou(a, b):
    # Ensure both masks are on CPU to avoid device-mismatch during pairwise ops
    a = a.detach().to("cpu").float()
    b = b.detach().to("cpu").float()
    inter = (a * b).sum()
    union = (a + b).clamp(max=1).sum()
    return float(inter / union.clamp_min(1e-6))


def _mask_bbox(mask):
    ys, xs = torch.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _bbox_gap(a, b):
    ba = _mask_bbox(a)
    bb = _mask_bbox(b)
    if ba is None or bb is None:
        return 10**9
    ax0, ay0, ax1, ay1 = ba
    bx0, by0, bx1, by1 = bb
    dx = max(bx0 - ax1, ax0 - bx1, 0)
    dy = max(by0 - ay1, ay0 - by1, 0)
    return max(dx, dy)


def _f1_with_hotspot(mask, hotspot):
    mask = mask.float()
    hotspot = hotspot.float()
    overlap = (mask * hotspot).sum()
    precision = overlap / mask.sum().clamp_min(1.0)
    recall = overlap / hotspot.sum().clamp_min(1.0)
    return 2.0 * precision * recall / (precision + recall + 1e-6)


def _hotspot_precision_recall(mask, hotspot):
    mask = mask.float()
    hotspot = hotspot.float()
    overlap = (mask * hotspot).sum()
    precision = overlap / mask.sum().clamp_min(1.0)
    recall = overlap / hotspot.sum().clamp_min(1.0)
    return precision, recall


def _compactness(mask):
    bbox = _mask_bbox(mask)
    if bbox is None:
        return mask.new_tensor(0.0)
    x0, y0, x1, y1 = bbox
    box_area = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
    return (mask.float().sum() / float(box_area)).clamp(max=1.0)


def _score_mask(mask, sim_full, hotspot, target_area_ratio):
    mask = mask.float().to(sim_full.device)
    mean_e = (sim_full * mask).sum() / mask.sum().clamp_min(1.0)
    hotspot_precision, hotspot_recall = _hotspot_precision_recall(mask, hotspot)
    cand_ratio = mask.sum() / float(sim_full.numel())
    log_scale = torch.log((cand_ratio / max(target_area_ratio, 1e-6)).clamp(1e-3, 1e3))
    scale = torch.exp(-0.35 * log_scale ** 2)
    compact = _compactness(mask)
    return (
        0.25 * mean_e.clamp(min=0.0)
        + 0.25 * hotspot_recall
        + 0.30 * scale
        + 0.10 * compact
        + 0.10 * hotspot_precision
    )


def _mask_stats(mask, sim_full, hotspot, target_area_ratio):
    mask = mask.float().to(sim_full.device)
    mean_e = (sim_full * mask).sum() / mask.sum().clamp_min(1.0)
    hotspot_f1 = _f1_with_hotspot(mask, hotspot)
    hotspot_precision, hotspot_recall = _hotspot_precision_recall(mask, hotspot)
    cand_ratio = mask.sum() / float(sim_full.numel())
    log_scale = torch.log((cand_ratio / max(target_area_ratio, 1e-6)).clamp(1e-3, 1e3))
    scale = torch.exp(-0.35 * log_scale ** 2)
    compact = _compactness(mask)
    score = (
        0.25 * mean_e.clamp(min=0.0)
        + 0.25 * hotspot_recall
        + 0.30 * scale
        + 0.10 * compact
        + 0.10 * hotspot_precision
    )
    return {
        "score": float(score),
        "mean_e": float(mean_e),
        "hotspot_f1": float(hotspot_f1),
        "hotspot_precision": float(hotspot_precision),
        "hotspot_recall": float(hotspot_recall),
        "scale": float(scale),
        "compact": float(compact),
        "area": float(mask.sum()),
    }


def _containment(child, parent):
    child = child.detach().to("cpu").float()
    parent = parent.detach().to("cpu").float()
    inter = (child * parent).sum()
    return float(inter / child.sum().clamp_min(1.0))


def promote_containing_masks(scored, sim_full, hotspot, target_area_ratio, max_promote_from=8):
    """
    Prefer a plausible parent mask when a tiny high-heat mask is contained in it.

    This addresses the common FastSAM granularity issue: a small face/edge of an
    object gets the highest heatmap density, while a larger mask better matches
    the source target's granularity.
    """
    stats = {
        label: _mask_stats(mask, sim_full, hotspot, target_area_ratio)
        for _, label, mask in scored
    }
    adjusted = []
    for rank, (score, label, mask) in enumerate(scored):
        stat = stats[label]
        bonus = 0.0
        for _, child_label, child_mask in scored[:max_promote_from]:
            if child_label == label:
                continue
            child_stat = stats[child_label]
            if stat["area"] <= child_stat["area"]:
                continue
            if _containment(child_mask, mask) < 0.85:
                continue
            if stat["scale"] <= child_stat["scale"]:
                continue
            if stat["hotspot_recall"] < 0.65 * child_stat["hotspot_recall"]:
                continue
            bonus = max(bonus, 0.08 * stat["scale"] + 0.04 * stat["hotspot_recall"])
        adjusted.append((score + bonus, label, mask))
    adjusted.sort(reverse=True, key=lambda x: x[0])
    return adjusted


def build_merge_candidates(
    masks,
    sim_full,
    hotspot_threshold=0.55,
    max_merge_masks=10,
    max_merge_size=3,
    adjacency_px=8,
    merge_margin=0.08,
    min_added_hotspot_precision=0.08,
    max_area_growth=2.20,
    target_area_ratio=0.0,
):
    peak = sim_full.max().clamp_min(1e-6)
    hotspot = sim_full >= (hotspot_threshold * peak)

    # Work with CPU copies of masks to avoid device-mismatch during merging
    single = [m.detach().to("cpu") for m in masks]
    scored = []
    for i, mask in enumerate(single):
        overlap = (mask.float().to(sim_full.device) * hotspot.float()).sum()
        if float(overlap) > 0:
            scored.append((float(overlap), i))
    scored.sort(reverse=True)
    seed_indices = [i for _, i in scored[:max_merge_masks]]

    candidates = [(f"m{i}", single[i]) for i in range(len(single))]
    single_stats = {
        i: _mask_stats(single[i], sim_full, hotspot, target_area_ratio)
        for i in range(len(single))
    }
    seen = {tuple(mask.cpu().numpy().astype(np.uint8).reshape(-1).tolist()) for _, mask in candidates}

    for size in range(2, max_merge_size + 1):
        for combo in combinations(seed_indices, size):
            ok = True
            for a, b in combinations(combo, 2):
                if _mask_iou(single[a], single[b]) <= 0 and _bbox_gap(single[a], single[b]) > adjacency_px:
                    ok = False
                    break
            if not ok:
                continue
            merged = torch.zeros_like(single[combo[0]], dtype=torch.float32)
            for idx in combo:
                merged = torch.maximum(merged, single[idx].float())
            merged_stats = _mask_stats(merged, sim_full, hotspot, target_area_ratio)
            child_scores = [single_stats[idx]["score"] for idx in combo]
            child_areas = [single_stats[idx]["area"] for idx in combo]
            child_hot_precision = [single_stats[idx]["hotspot_precision"] for idx in combo]
            if merged_stats["score"] < max(child_scores) + merge_margin:
                continue
            if min(child_hot_precision) < min_added_hotspot_precision:
                continue
            if merged_stats["area"] > max(child_areas) * max_area_growth:
                continue
            key = tuple(merged.cpu().numpy().astype(np.uint8).reshape(-1).tolist())
            if key in seen:
                continue
            seen.add(key)
            candidates.append(("m" + "+".join(str(i) for i in combo), merged.to(single[combo[0]].device)))

    return candidates, hotspot


def save_panel(image0, image1, target_mask, heatmap, masks, labels, path, title):
    left = draw_mask_outline(image0, target_mask, color=(220, 40, 40), thickness=2)
    mid = overlay_heatmap(image1, heatmap)
    right = draw_named_masks(image1, masks, labels)
    panel = np.concatenate([left, mid, right], axis=1)

    fig, ax = plt.subplots(figsize=(panel.shape[1] / 80, panel.shape[0] / 80 + 0.4))
    ax.imshow(panel)
    ax.axis("off")
    ax.set_title(title, fontsize=9)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def draw_named_masks(image_np, masks, labels, thickness=2):
    output = image_np.copy()
    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 128, 255),
        (255, 255, 0),
        (255, 0, 255),
    ]

    for rank, (mask, label) in enumerate(zip(masks, labels)):
        color = colors[rank % len(colors)]
        mask_np = mask.detach().cpu().numpy().astype(np.uint8)
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, color, thickness)
        ys, xs = np.where(mask_np > 0)
        if len(xs) == 0:
            continue
        cv2.putText(
            output,
            f"#{rank + 1}: {label}",
            (int(xs.mean()), int(ys.mean())),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image0", type=Path, required=True)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--gt-query-index", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.10)
    parser.add_argument("--min-candidates", type=int, default=3)
    parser.add_argument("--feat-scale", type=int, default=8)
    parser.add_argument("--max-target-patches", type=int, default=128)
    parser.add_argument("--context-expand", type=float, default=0.6)
    parser.add_argument("--context-suppression", type=float, default=0.35)
    parser.add_argument("--fusion-alpha", type=float, default=0.55,
                        help="Weight for distinctive patch-max; remaining weight is Sinkhorn.")
    parser.add_argument("--peak-radius", type=float, default=0.25)
    parser.add_argument("--padding-ratio", type=float, default=0.20)
    parser.add_argument("--hotspot-threshold", type=float, default=0.55)
    parser.add_argument("--max-merge-masks", type=int, default=10)
    parser.add_argument("--max-merge-size", type=int, default=3)
    parser.add_argument("--adjacency-px", type=int, default=8)
    parser.add_argument("--merge-margin", type=float, default=0.08)
    parser.add_argument("--min-added-hotspot-precision", type=float, default=0.08)
    parser.add_argument("--max-area-growth", type=float, default=2.20)
    parser.add_argument("--model-ckpt", type=Path, default=Path("./checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("./checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--imgsz", type=int, default=768)
    args = parser.parse_args()

    image0 = resize_square(load_rgb_image(args.image0))
    image1 = resize_square(load_rgb_image(args.image1))
    pair_name = args.image0.parent.name
    stem = f"image0_{args.image1.stem}_target{args.target_index}"
    save_dir = Path("vis/heatmaps") / pair_name
    save_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    segmentor = build_segmentor(args.fastsam_ckpt)
    masks0 = segment_image(segmentor, image0, imgsz=args.imgsz)
    global_masks1 = segment_image(segmentor, image1, imgsz=args.imgsz)
    if args.target_index >= len(masks0):
        raise IndexError(f"target-index {args.target_index} >= {len(masks0)}")

    model = build_model(args.model_ckpt, device)
    desc0, desc1 = model.extract_dense_descriptors(
        image_to_tensor(image0), image_to_tensor(image1), channels_first=False
    )
    ref_feat = desc0.squeeze(0)
    qry_feat = desc1.squeeze(0)
    target_mask = masks0[args.target_index].float()
    H, W = image1.shape[:2]

    filt = HeatmapFilter(args.threshold, args.min_candidates, scoring="mean")
    ref_ds = _downsample_feat(ref_feat, args.feat_scale)
    qry_ds = _downsample_feat(qry_feat, args.feat_scale)
    target_patches = filt.compute_target_patches(ref_ds, target_mask)
    context_mask = HeatmapFilter.context_ring_mask(
        target_mask,
        expand_ratio=args.context_expand,
    )
    context_patches = filt.compute_target_patches(ref_ds, context_mask)

    if target_patches.numel() == 0:
        raise RuntimeError("No target patches were found. Use a larger target mask or lower feat-scale.")

    sim_disc, weights = filt.compute_heatmap_distinctive_patch_max(
        qry_ds,
        target_patches,
        context_patches,
        context_suppression=args.context_suppression,
    )

    sink_patches = target_patches
    if sink_patches.shape[0] > args.max_target_patches:
        keep = weights.topk(k=args.max_target_patches).indices
        sink_patches = target_patches[keep]
    sim_sink = filt.compute_heatmap_sinkhorn(qry_ds, sink_patches, model.feature_matcher)
    sim_f = args.fusion_alpha * _norm_map(sim_disc) + (1.0 - args.fusion_alpha) * _norm_map(sim_sink)
    sim_full_f = _upsample(sim_f, (H, W))

    augmentor = LocalProposalAugmentor(
        segmentor=segmentor,
        peak_radius=args.peak_radius,
        padding_ratio=args.padding_ratio,
        hotspot_threshold=args.hotspot_threshold,
        imgsz=args.imgsz,
    )
    merged_masks, n_global, n_local, bbox = augmentor.merge_with(global_masks1, image1, sim_full_f)
    target_area_ratio = float(target_mask.sum() / (target_mask.numel()))
    candidate_pairs, hotspot = build_merge_candidates(
        merged_masks,
        sim_full_f,
        hotspot_threshold=args.hotspot_threshold,
        max_merge_masks=args.max_merge_masks,
        max_merge_size=args.max_merge_size,
        adjacency_px=args.adjacency_px,
        merge_margin=args.merge_margin,
        min_added_hotspot_precision=args.min_added_hotspot_precision,
        max_area_growth=args.max_area_growth,
        target_area_ratio=target_area_ratio,
    )

    scored = []
    for label, mask in candidate_pairs:
        score = _score_mask(mask, sim_full_f, hotspot, target_area_ratio)
        scored.append((float(score), label, mask))
    scored.sort(reverse=True, key=lambda x: x[0])
    scored = promote_containing_masks(scored, sim_full_f, hotspot, target_area_ratio)
    top = scored[:TOPK]

    print(f"\n[{pair_name}] Method F target={args.target_index}")
    print(f"  global masks={len(global_masks1)}  local novel={n_local}  bbox={bbox}")
    print(f"  target patches={target_patches.shape[0]}  context patches={context_patches.shape[0]}")
    print(f"  merge candidates={len(candidate_pairs)}")
    print("  top3=" + ", ".join(f"{label}:{score:.4f}" for score, label, _ in top))
    if args.gt_query_index is not None:
        print(f"  GT global index {args.gt_query_index} in raw global top3: "
              f"{any(label == f'm{args.gt_query_index}' for _, label, _ in top)}")

    out_path = save_dir / f"{stem}_hm_F_distinctive_merge.png"
    save_panel(
        image0,
        image1,
        target_mask,
        sim_full_f,
        [mask for _, _, mask in top],
        [label for _, label, _ in top],
        out_path,
        f"{pair_name} | F: distinctive consensus + local merge",
    )
    print(f"  Saved {out_path}")

    if bbox is not None:
        bbox_vis = image1.copy()
        x0, y0, x1, y1 = bbox
        cv2.rectangle(bbox_vis, (x0, y0), (x1, y1), (0, 220, 255), 2)
        local_path = save_dir / f"{stem}_F_local_region.png"
        cv2.imwrite(str(local_path), cv2.cvtColor(bbox_vis, cv2.COLOR_RGB2BGR))
        print(f"  Saved {local_path}")


if __name__ == "__main__":
    main()
