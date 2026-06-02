import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ours.experiments.common import build_model, get_device, image_to_tensor, load_rgb_image, resize_square
from ours.models.heatmap_filter import HeatmapFilter


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return torch.from_numpy(mask > 0)


def resize_mask(mask, size_hw):
    return F.interpolate(
        mask.float().unsqueeze(0).unsqueeze(0),
        size=size_hw,
        mode="nearest",
    ).squeeze(0).squeeze(0).bool()


def upsample_heatmap(sim_map, image_hw):
    return F.interpolate(
        sim_map.unsqueeze(0).unsqueeze(0),
        size=image_hw,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)


def downsample_feature(feat, scale):
    h_feat, w_feat, _ = feat.shape
    return F.interpolate(
        feat.permute(2, 0, 1).unsqueeze(0).float(),
        size=(max(1, h_feat // scale), max(1, w_feat // scale)),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).permute(1, 2, 0)


def pooled_feature(feat_map, mask):
    h_feat, w_feat, channels = feat_map.shape
    mask_feat = resize_mask(mask, (h_feat, w_feat)).float().reshape(-1)
    feat_flat = feat_map.reshape(-1, channels)
    pooled = (feat_flat * mask_feat[:, None]).sum(dim=0) / mask_feat.sum().clamp_min(1.0)
    return F.normalize(pooled, dim=0)


def hotspot_f1(heatmap, mask, threshold):
    heat = heatmap.float()
    hot = heat >= (float(heat.max()) * threshold)
    mask = mask.bool()
    overlap = torch.logical_and(hot, mask).sum().float()
    precision = overlap / mask.sum().float().clamp_min(1.0)
    recall = overlap / hot.sum().float().clamp_min(1.0)
    return float((2.0 * precision * recall / (precision + recall + 1e-6)).item())


def mean_inside(heatmap, mask):
    mask = mask.bool()
    if int(mask.sum()) == 0:
        return 0.0
    return float(heatmap[mask].mean().item())


def minmax(values):
    values = np.asarray(values, dtype=np.float32)
    if len(values) == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-6:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def compute_sample_context(row, model, filt, args):
    source_image = resize_square(load_rgb_image(row["source_image"]))
    target_image = resize_square(load_rgb_image(row["target_image"]))
    source_mask = load_mask(row["source_mask"]).float()

    with torch.no_grad():
        desc0, desc1 = model.extract_dense_descriptors(
            image_to_tensor(source_image),
            image_to_tensor(target_image),
            channels_first=False,
        )
    ref_feat = desc0.squeeze(0)
    qry_feat = desc1.squeeze(0)

    ref_ds = downsample_feature(ref_feat, args.feat_scale)
    qry_ds = downsample_feature(qry_feat, args.feat_scale)
    target_patches = filt.compute_target_patches(ref_ds, source_mask)
    if target_patches.shape[0] > args.max_target_patches:
        target_patches = target_patches[: args.max_target_patches]
    if target_patches.numel() == 0:
        target_feat = filt.compute_target_feature(ref_feat, source_mask)
        sim = filt.compute_heatmap(qry_feat, target_feat)
    else:
        sim = filt.compute_heatmap_sinkhorn(qry_ds, target_patches, model.feature_matcher)

    return {
        "source_vec": pooled_feature(ref_feat, source_mask.bool()),
        "target_feat": qry_feat,
        "sinkhorn": upsample_heatmap(sim, target_image.shape[:2]).detach().cpu(),
    }


def candidate_features(context, candidate_paths, candidate_scores, args):
    cos_vals = []
    f1_vals = []
    heat_vals = []
    score_vals = []
    masks = []
    for idx, mask_path in enumerate(candidate_paths):
        mask = load_mask(mask_path)
        if tuple(mask.shape) != tuple(context["sinkhorn"].shape):
            mask = resize_mask(mask, context["sinkhorn"].shape)
        masks.append(mask)
        cand_vec = pooled_feature(context["target_feat"], mask)
        cos_vals.append(float(torch.dot(context["source_vec"], cand_vec).item()))
        f1_vals.append(hotspot_f1(context["sinkhorn"], mask, args.hotspot_threshold))
        heat_vals.append(mean_inside(context["sinkhorn"], mask))
        score_vals.append(float(candidate_scores[idx]) if idx < len(candidate_scores) else 0.0)
    return cos_vals, f1_vals, heat_vals, score_vals


def evaluate(groups, pair_rows, model, args):
    filt = HeatmapFilter()
    selected = []
    oracle = []
    context_cache = {}

    for sample_id, rows in sorted(groups.items()):
        pair = pair_rows[sample_id]
        if sample_id not in context_cache:
            context_cache[sample_id] = compute_sample_context(pair, model, filt, args)
        context = context_cache[sample_id]

        all_ious = []
        all_scores = []
        for row in rows:
            ious = row.get("candidate_ious") or []
            if not ious:
                continue
            cos_vals, f1_vals, heat_vals, sam_scores = candidate_features(
                context,
                row["candidate_masks"],
                row.get("candidate_scores") or [],
                args,
            )
            cos_n = minmax(cos_vals)
            f1_n = minmax(f1_vals)
            heat_n = minmax(heat_vals)
            sam_n = minmax(sam_scores)
            scores = (
                args.w_cos * cos_n
                + args.w_f1 * f1_n
                + args.w_heat * heat_n
                + args.w_sam * sam_n
            )
            all_ious.extend(ious)
            all_scores.extend(scores.tolist())

        if not all_ious:
            continue
        all_ious_np = np.asarray(all_ious, dtype=np.float32)
        all_scores_np = np.asarray(all_scores, dtype=np.float32)
        oracle.append(float(all_ious_np.max()))
        selected.append(float(all_ious_np[int(all_scores_np.argmax())]))

    oracle_np = np.asarray(oracle, dtype=np.float32)
    selected_np = np.asarray(selected, dtype=np.float32)
    return {
        "n": int(len(selected_np)),
        "oracle_iou": float(oracle_np.mean()) if len(oracle_np) else 0.0,
        "top1_iou": float(selected_np.mean()) if len(selected_np) else 0.0,
        "success50_oracle": float((oracle_np >= 0.5).mean()) if len(oracle_np) else 0.0,
        "success70_oracle": float((oracle_np >= 0.7).mean()) if len(oracle_np) else 0.0,
        "success50_top1": float((selected_np >= 0.5).mean()) if len(selected_np) else 0.0,
        "success70_top1": float((selected_np >= 0.7).mean()) if len(selected_np) else 0.0,
        "oracle_top1_gap": float((oracle_np - selected_np).mean()) if len(oracle_np) else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a rule-based candidate ranker.")
    parser.add_argument("--pairs", type=Path, default=Path("data/manual_gt/pairs_manual_gt.jsonl"))
    parser.add_argument("--candidate-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--model-ckpt", type=Path, default=Path("checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--feat-scale", type=int, default=8)
    parser.add_argument("--max-target-patches", type=int, default=128)
    parser.add_argument("--hotspot-threshold", type=float, default=0.5)
    parser.add_argument("--w-cos", type=float, default=1.0)
    parser.add_argument("--w-f1", type=float, default=1.0)
    parser.add_argument("--w-heat", type=float, default=0.5)
    parser.add_argument("--w-sam", type=float, default=0.2)
    args = parser.parse_args()

    pair_rows = {
        row["sample_id"]: row
        for row in load_jsonl(args.pairs)
        if row.get("target_mask") and not row.get("target_missing")
    }
    groups = defaultdict(list)
    for manifest in args.candidate_manifests:
        for row in load_jsonl(manifest):
            if row.get("sample_id") in pair_rows and row.get("candidate_ious"):
                groups[row["sample_id"]].append(row)

    model = build_model(args.model_ckpt, get_device())
    metrics = evaluate(groups, pair_rows, model, args)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
