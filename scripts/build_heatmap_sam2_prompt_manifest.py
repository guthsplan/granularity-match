import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ours.experiments.common import (
    build_model,
    get_device,
    image_to_tensor,
    load_rgb_image,
    resize_square,
)
from ours.models.heatmap_filter import HeatmapFilter

DINO_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DINO_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_rows(path):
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
    return torch.from_numpy(mask > 0).float()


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


def normalize_map(heatmap):
    heatmap = heatmap.detach().float().cpu()
    heatmap = heatmap - heatmap.min()
    denom = float(heatmap.max())
    if denom < 1e-6:
        return torch.zeros_like(heatmap)
    return heatmap / denom


def resize_rgb_square(image_np, target_size):
    return cv2.resize(image_np, (target_size, target_size), interpolation=cv2.INTER_LINEAR)


def component_bbox(binary, peak_xy):
    mask = binary.astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(mask, connectivity=8)
    x_peak, y_peak = peak_xy
    if num_labels <= 1:
        return None
    label = labels[y_peak, x_peak]
    if label == 0:
        ys, xs = np.where(mask > 0)
    else:
        ys, xs = np.where(labels == label)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def expand_box(box, image_hw, expand_ratio, min_size):
    height, width = image_hw
    x0, y0, x1, y1 = box
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = max(float(x1 - x0 + 1), float(min_size))
    bh = max(float(y1 - y0 + 1), float(min_size))
    bw *= expand_ratio
    bh *= expand_ratio
    x0 = int(round(cx - bw / 2))
    x1 = int(round(cx + bw / 2))
    y0 = int(round(cy - bh / 2))
    y1 = int(round(cy + bh / 2))
    return [
        max(0, min(width - 1, x0)),
        max(0, min(height - 1, y0)),
        max(0, min(width - 1, x1)),
        max(0, min(height - 1, y1)),
    ]


def sample_negative_points(heatmap, box, num_negatives, min_dist):
    if num_negatives <= 0:
        return []

    heat_np = heatmap.numpy()
    height, width = heat_np.shape
    x0, y0, x1, y1 = box

    blocked = np.zeros((height, width), dtype=bool)
    bx0 = max(0, x0 - min_dist)
    bx1 = min(width - 1, x1 + min_dist)
    by0 = max(0, y0 - min_dist)
    by1 = min(height - 1, y1 + min_dist)
    blocked[by0:by1 + 1, bx0:bx1 + 1] = True

    flat_order = np.argsort(heat_np.reshape(-1))
    points = []
    for flat_idx in flat_order:
        y = int(flat_idx // width)
        x = int(flat_idx % width)
        if blocked[y, x]:
            continue
        too_close = any((x - px) ** 2 + (y - py) ** 2 < min_dist ** 2 for px, py in points)
        if too_close:
            continue
        points.append([x, y])
        if len(points) >= num_negatives:
            break
    return points


def prompt_from_component(heat, component_mask, box_expand, min_box_size, num_negatives):
    height, width = heat.shape
    masked = heat.clone()
    masked[~torch.from_numpy(component_mask.astype(bool))] = -1.0
    flat_idx = int(torch.argmax(masked).item())
    y_peak = flat_idx // width
    x_peak = flat_idx % width

    box = component_bbox(component_mask.astype(np.uint8), (x_peak, y_peak))
    if box is None:
        half = max(min_box_size // 2, 1)
        box = (x_peak - half, y_peak - half, x_peak + half, y_peak + half)
    box = expand_box(box, (height, width), box_expand, min_box_size)

    point_coords = [[int(x_peak), int(y_peak)]]
    point_labels = [1]
    negatives = sample_negative_points(heat, box, num_negatives, min_dist=max(8, min_box_size // 2))
    point_coords.extend(negatives)
    point_labels.extend([0] * len(negatives))

    return {
        "point_coords": point_coords,
        "point_labels": point_labels,
        "box": box,
        "peak_xy": [int(x_peak), int(y_peak)],
        "num_negative_points": len(negatives),
    }


def heatmap_to_prompts(heatmap, threshold, box_expand, min_box_size, num_negatives, components_per_method):
    heat = normalize_map(heatmap)
    binary = (heat.numpy() >= threshold).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(binary, connectivity=8)

    components = []
    for label in range(1, num_labels):
        component = labels == label
        if component.sum() == 0:
            continue
        score = float(heat.numpy()[component].max())
        area = int(component.sum())
        components.append((score, area, component))

    components.sort(key=lambda item: (item[0], item[1]), reverse=True)
    components = components[:components_per_method]

    if not components:
        height, width = heat.shape
        component = np.zeros((height, width), dtype=bool)
        flat_idx = int(torch.argmax(heat).item())
        y_peak = flat_idx // width
        x_peak = flat_idx % width
        component[y_peak, x_peak] = True
        components = [(float(heat.max()), 1, component)]

    return [
        prompt_from_component(heat, component, box_expand, min_box_size, num_negatives)
        for _, _, component in components
    ]


def compute_heatmaps(model, filt, source_image, target_image, source_mask, feat_scale, max_target_patches):
    with torch.no_grad():
        desc0, desc1 = model.extract_dense_descriptors(
            image_to_tensor(source_image),
            image_to_tensor(target_image),
            channels_first=False,
        )

    ref_feat = desc0.squeeze(0)
    qry_feat = desc1.squeeze(0)
    image_hw = target_image.shape[:2]

    target_feat = filt.compute_target_feature(ref_feat, source_mask)
    sim_mean = filt.compute_heatmap(qry_feat, target_feat)

    ref_ds = downsample_feature(ref_feat, feat_scale)
    qry_ds = downsample_feature(qry_feat, feat_scale)
    target_patches = filt.compute_target_patches(ref_ds, source_mask)

    heatmaps = {
        "mean": upsample_heatmap(sim_mean, image_hw),
    }
    if target_patches.numel() == 0:
        heatmaps["patchmax"] = heatmaps["mean"]
        heatmaps["sinkhorn"] = heatmaps["mean"]
        return heatmaps

    sim_patchmax = filt.compute_heatmap_patch_max(qry_ds, target_patches)
    heatmaps["patchmax"] = upsample_heatmap(sim_patchmax, image_hw)

    if target_patches.shape[0] > max_target_patches:
        target_patches = target_patches[:max_target_patches]
    sim_sinkhorn = filt.compute_heatmap_sinkhorn(
        qry_ds,
        target_patches,
        sinkhorn_module=model.feature_matcher,
    )
    heatmaps["sinkhorn"] = upsample_heatmap(sim_sinkhorn, image_hw)
    return heatmaps


def build_dino_model(model_name, device):
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model.eval().to(device)
    return model


def dino_tensor(image_np, device):
    tensor = torch.from_numpy(image_np).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return ((tensor - DINO_MEAN) / DINO_STD).to(device)


def extract_dino_feat(dino_model, image_np, device):
    with torch.no_grad():
        feat = dino_model.get_intermediate_layers(
            dino_tensor(image_np, device),
            n=1,
            reshape=True,
        )[0]
    return feat.squeeze(0).permute(1, 2, 0).detach().cpu()


def compute_dino_heatmap(dino_model, filt, source_image, target_image, source_mask, output_hw, dino_size, device):
    source_dino = resize_rgb_square(source_image, dino_size)
    target_dino = resize_rgb_square(target_image, dino_size)
    ref_feat = extract_dino_feat(dino_model, source_dino, device)
    qry_feat = extract_dino_feat(dino_model, target_dino, device)
    target_feat = filt.compute_target_feature(ref_feat, source_mask)
    sim = filt.compute_heatmap(qry_feat, target_feat)
    return upsample_heatmap(sim, output_hw)


def main():
    parser = argparse.ArgumentParser(
        description="Build SAM2 prompt manifest from source-mask-conditioned MASt3R heatmaps."
    )
    parser.add_argument("--pairs", type=Path, default=Path("data/manual_gt/pairs_manual_gt.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-ckpt", type=Path, default=Path("checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--methods", nargs="+", default=["mean", "patchmax", "sinkhorn"],
                        choices=["mean", "patchmax", "sinkhorn", "dino", "sinkhorn_dino_product"])
    parser.add_argument("--heat-threshold", type=float, default=0.55)
    parser.add_argument("--box-expand", type=float, default=1.35)
    parser.add_argument("--min-box-size", type=int, default=32)
    parser.add_argument("--num-negatives", type=int, default=0)
    parser.add_argument("--components-per-method", type=int, default=1)
    parser.add_argument("--feat-scale", type=int, default=8)
    parser.add_argument("--max-target-patches", type=int, default=128)
    parser.add_argument("--dino-model", default="dinov2_vits14")
    parser.add_argument("--dino-size", type=int, default=518,
                        help="DINOv2 ViT-S/14 needs a multiple of patch size 14; 518=37*14.")
    parser.add_argument("--include-missing", action="store_true")
    args = parser.parse_args()

    rows = load_rows(args.pairs)
    if not args.include_missing:
        rows = [row for row in rows if not row.get("target_missing", False) and row.get("target_mask")]

    device = get_device()
    model = build_model(args.model_ckpt, device)
    needs_dino = any(method in {"dino", "sinkhorn_dino_product"} for method in args.methods)
    dino_model = build_dino_model(args.dino_model, device) if needs_dino else None
    filt = HeatmapFilter()

    cache = {}
    output_rows = []
    for row in rows:
        pair_key = (row["source_image"], row["target_image"], row["source_mask"])
        if pair_key not in cache:
            source_image = resize_square(load_rgb_image(row["source_image"]))
            target_image = resize_square(load_rgb_image(row["target_image"]))
            source_mask = load_mask(row["source_mask"])
            heatmaps = compute_heatmaps(
                model,
                filt,
                source_image,
                target_image,
                source_mask,
                feat_scale=args.feat_scale,
                max_target_patches=args.max_target_patches,
            )
            if dino_model is not None:
                dino_heatmap = compute_dino_heatmap(
                    dino_model,
                    filt,
                    source_image,
                    target_image,
                    source_mask,
                    output_hw=target_image.shape[:2],
                    dino_size=args.dino_size,
                    device=device,
                )
                heatmaps["dino"] = dino_heatmap
                if "sinkhorn" in heatmaps:
                    heatmaps["sinkhorn_dino_product"] = (
                        normalize_map(heatmaps["sinkhorn"]) * normalize_map(dino_heatmap)
                    )
            cache[pair_key] = heatmaps

        heatmaps = cache[pair_key]
        for method in args.methods:
            prompts = heatmap_to_prompts(
                heatmaps[method],
                threshold=args.heat_threshold,
                box_expand=args.box_expand,
                min_box_size=args.min_box_size,
                num_negatives=args.num_negatives,
                components_per_method=args.components_per_method,
            )
            for component_idx, prompt in enumerate(prompts):
                prompt_source = f"{method}_posbox"
                if args.components_per_method > 1:
                    prompt_source = f"{prompt_source}_c{component_idx:02d}"
                if args.num_negatives > 0:
                    prompt_source = f"{prompt_source}_neg{args.num_negatives}"

                out_row = {
                    "sample_id": row["sample_id"],
                    "scene_id": row.get("scene_id"),
                    "case_type": row.get("case_type", "unknown"),
                    "prompt_source": prompt_source,
                    "source_image": row["source_image"],
                    "source_mask": row["source_mask"],
                    "target_image": row["target_image"],
                    "target_missing": row.get("target_missing", False),
                    "point_coords": prompt["point_coords"],
                    "point_labels": prompt["point_labels"],
                    "box": prompt["box"],
                    "peak_xy": prompt["peak_xy"],
                }
                if row.get("target_mask"):
                    out_row["target_mask"] = row["target_mask"]
                output_rows.append(out_row)
        print(f"Prepared {row['sample_id']}: {', '.join(args.methods)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row) + "\n")
    print(f"Wrote {len(output_rows)} prompt rows to {args.output}")


if __name__ == "__main__":
    main()
