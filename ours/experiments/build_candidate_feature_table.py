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

DINO_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DINO_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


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


def hotspot_stats(heatmap, mask, threshold):
    heat = heatmap.float()
    hot = heat >= (float(heat.max()) * threshold)
    mask = mask.bool()
    overlap = torch.logical_and(hot, mask).sum().float()
    precision = overlap / mask.sum().float().clamp_min(1.0)
    recall = overlap / hot.sum().float().clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-6)
    mean_heat = heat[mask].mean() if int(mask.sum()) else torch.tensor(0.0)
    max_heat = heat[mask].max() if int(mask.sum()) else torch.tensor(0.0)
    return {
        "heat_mean": float(mean_heat.item()),
        "heat_max": float(max_heat.item()),
        "hotspot_precision": float(precision.item()),
        "hotspot_recall": float(recall.item()),
        "hotspot_f1": float(f1.item()),
    }


def mask_geometry(mask):
    mask_np = mask.detach().cpu().numpy().astype(bool)
    area = int(mask_np.sum())
    height, width = mask_np.shape
    if area == 0:
        return {
            "area": 0,
            "area_ratio": 0.0,
            "bbox_area_ratio": 0.0,
            "aspect_ratio": 0.0,
            "compactness": 0.0,
        }
    ys, xs = np.where(mask_np)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    bbox_area = max(1, bw * bh)
    return {
        "area": area,
        "area_ratio": float(area / (height * width)),
        "bbox_area_ratio": float(bbox_area / (height * width)),
        "aspect_ratio": float(bw / max(1, bh)),
        "compactness": float(area / bbox_area),
    }


def dino_tensor(image_np, device):
    tensor = torch.from_numpy(image_np).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return ((tensor - DINO_MEAN) / DINO_STD).to(device)


def resize_rgb_square(image_np, target_size):
    return cv2.resize(image_np, (target_size, target_size), interpolation=cv2.INTER_LINEAR)


def extract_dino_feat(dino_model, image_np, device):
    with torch.no_grad():
        feat = dino_model.get_intermediate_layers(
            dino_tensor(image_np, device),
            n=1,
            reshape=True,
        )[0]
    return feat.squeeze(0).permute(1, 2, 0).detach().cpu()


def sample_context(pair, mast3r_model, dino_model, args, device):
    filt = HeatmapFilter()
    source_image = resize_square(load_rgb_image(pair["source_image"]))
    target_image = resize_square(load_rgb_image(pair["target_image"]))
    source_mask = load_mask(pair["source_mask"]).float()

    with torch.no_grad():
        desc0, desc1 = mast3r_model.extract_dense_descriptors(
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
        sim = filt.compute_heatmap_sinkhorn(qry_ds, target_patches, mast3r_model.feature_matcher)

    context = {
        "source_area_ratio": float(source_mask.sum().item() / source_mask.numel()),
        "mast3r_source_vec": pooled_feature(ref_feat, source_mask.bool()),
        "mast3r_target_feat": qry_feat,
        "sinkhorn": upsample_heatmap(sim, target_image.shape[:2]).detach().cpu(),
    }

    if dino_model is not None:
        source_dino = resize_rgb_square(source_image, args.dino_size)
        target_dino = resize_rgb_square(target_image, args.dino_size)
        dino_ref = extract_dino_feat(dino_model, source_dino, device)
        dino_qry = extract_dino_feat(dino_model, target_dino, device)
        context["dino_source_vec"] = pooled_feature(dino_ref, source_mask.bool())
        context["dino_target_feat"] = dino_qry
    return context


def parse_component_rank(prompt_source):
    for piece in prompt_source.split("_"):
        if len(piece) == 3 and piece.startswith("c") and piece[1:].isdigit():
            return int(piece[1:])
    return -1


def build_features(pair_rows, candidate_rows, args):
    device = get_device()
    mast3r_model = build_model(args.model_ckpt, device)
    dino_model = None
    if args.include_dino:
        dino_model = torch.hub.load("facebookresearch/dinov2", args.dino_model).eval().to(device)

    context_cache = {}
    output_rows = []
    for row in candidate_rows:
        sample_id = row["sample_id"]
        if sample_id not in pair_rows:
            continue
        if sample_id not in context_cache:
            context_cache[sample_id] = sample_context(pair_rows[sample_id], mast3r_model, dino_model, args, device)
        context = context_cache[sample_id]
        prompt_source = row.get("prompt_source", "unknown")
        ious = row.get("candidate_ious") or []
        scores = row.get("candidate_scores") or []

        for idx, mask_path in enumerate(row["candidate_masks"]):
            mask = load_mask(mask_path)
            if tuple(mask.shape) != tuple(context["sinkhorn"].shape):
                mask = resize_mask(mask, context["sinkhorn"].shape)
            mast3r_vec = pooled_feature(context["mast3r_target_feat"], mask)
            features = {
                "sample_id": sample_id,
                "candidate_path": mask_path,
                "candidate_index": idx,
                "prompt_source": prompt_source,
                "component_rank": parse_component_rank(prompt_source),
                "target_iou": float(ious[idx]) if idx < len(ious) else None,
                "candidate_score": float(scores[idx]) if idx < len(scores) else 0.0,
                "mast3r_cos": float(torch.dot(context["mast3r_source_vec"], mast3r_vec).item()),
                "log_area_to_source": float(np.log((mask.float().mean().item() + 1e-6) / (context["source_area_ratio"] + 1e-6))),
            }
            features.update(hotspot_stats(context["sinkhorn"], mask, args.hotspot_threshold))
            features.update(mask_geometry(mask))

            if args.include_dino:
                dino_vec = pooled_feature(context["dino_target_feat"], mask)
                features["dino_cos"] = float(torch.dot(context["dino_source_vec"], dino_vec).item())

            output_rows.append(features)
        print(f"features {sample_id} {prompt_source}: {len(row['candidate_masks'])}")
    return output_rows


def main():
    parser = argparse.ArgumentParser(description="Build cached per-candidate feature table for ranker training/eval.")
    parser.add_argument("--pairs", type=Path, default=Path("data/manual_gt/pairs_manual_gt.jsonl"))
    parser.add_argument("--candidate-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-ckpt", type=Path, default=Path("checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--feat-scale", type=int, default=8)
    parser.add_argument("--max-target-patches", type=int, default=128)
    parser.add_argument("--hotspot-threshold", type=float, default=0.5)
    parser.add_argument("--include-dino", action="store_true")
    parser.add_argument("--dino-model", default="dinov2_vits14")
    parser.add_argument("--dino-size", type=int, default=518)
    args = parser.parse_args()

    pair_rows = {
        row["sample_id"]: row
        for row in load_jsonl(args.pairs)
        if row.get("target_mask") and not row.get("target_missing")
    }
    candidate_rows = []
    for manifest in args.candidate_manifests:
        candidate_rows.extend(load_jsonl(manifest))

    rows = build_features(pair_rows, candidate_rows, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} candidate feature rows to {args.output}")


if __name__ == "__main__":
    main()
