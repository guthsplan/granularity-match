"""
Inspect vanilla SegMASt3R segment matching for one source target mask.

Example:
  python -m ours.experiments.vanilla_match_debug \
    --image0 data/pilot_pairs/messydesk/image0.jpg \
    --image1 data/pilot_pairs/messydesk/image1.jpg \
    --target-index 3
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ours.experiments.common import (
    build_model,
    build_segmentor,
    draw_mask_outline,
    get_device,
    image_to_tensor,
    load_rgb_image,
    mask_to_outline,
    resize_square,
    segment_image,
)


def _label_mask(image_np, mask, label, color):
    out = draw_mask_outline(image_np, mask, color=color, thickness=2)
    mask_np = mask.detach().cpu().numpy().astype(np.uint8)
    ys, xs = np.where(mask_np > 0)
    if len(xs) == 0:
        return out
    cx, cy = int(xs.mean()), int(ys.mean())
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.55, 2
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thick)
    cv2.rectangle(out, (cx - 3, cy - th - 5), (cx + tw + 3, cy + baseline + 3), (0, 0, 0), -1)
    cv2.putText(out, label, (cx, cy), font, scale, color, thick, cv2.LINE_AA)
    return out


def _draw_all_masks(image_np, masks, highlight_idx=None):
    out = image_np.copy()
    for idx, mask in enumerate(masks):
        color = (255, 180, 0) if idx == highlight_idx else (80, 220, 80)
        thickness = 3 if idx == highlight_idx else 1
        contours = mask_to_outline(mask)
        cv2.drawContours(out, contours, -1, color, thickness)

        mask_np = mask.detach().cpu().numpy().astype(np.uint8)
        ys, xs = np.where(mask_np > 0)
        if len(xs) == 0:
            continue
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.putText(out, str(idx), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    return out


def _compute_scores(model, img0_t, img1_t, masks0, masks1):
    from src.models.mast3r_segfeat.diff_masked_pooling import masked_average_pooling

    desc0, desc1 = model.extract_dense_descriptors(img0_t, img1_t, channels_first=True)
    agg0 = masked_average_pooling(desc0, masks0)
    agg1 = masked_average_pooling(desc1, masks1)
    log_p = model.feature_matcher(agg0, agg1)
    return torch.exp(log_p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image0", type=Path, required=True)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--model-ckpt", type=Path, default=Path("./checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("./checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--out-dir", type=Path, default=Path("./vis/vanilla_match"))
    args = parser.parse_args()

    device = get_device()
    pair_name = args.image0.parent.name
    stem = f"{pair_name}_{args.image1.stem}_target{args.target_index}"
    save_dir = args.out_dir / pair_name
    save_dir.mkdir(parents=True, exist_ok=True)

    image0 = resize_square(load_rgb_image(args.image0))
    image1 = resize_square(load_rgb_image(args.image1))

    segmentor = build_segmentor(args.fastsam_ckpt)
    masks0 = segment_image(segmentor, image0, imgsz=args.imgsz)
    masks1 = segment_image(segmentor, image1, imgsz=args.imgsz)
    if args.target_index >= len(masks0):
        raise IndexError(f"target-index {args.target_index} >= {len(masks0)}")

    model = build_model(args.model_ckpt, device)
    img0_t = image_to_tensor(image0)
    img1_t = image_to_tensor(image1)
    masks0_b = masks0.unsqueeze(0).to(device)
    masks1_b = masks1.unsqueeze(0).to(device)

    with torch.no_grad():
        match_result = model.infer_pair(img0_t, img1_t, masks0_b, masks1_b).cpu()[0]
        scores = _compute_scores(model, img0_t, img1_t, masks0_b, masks1_b).cpu()[0]

    n_target = len(masks1)
    row_scores = scores[args.target_index, :n_target]
    topk = torch.topk(row_scores, k=min(5, n_target))
    mutual_idx = int(match_result[args.target_index].item())
    row_argmax_idx = int(topk.indices[0].item())

    print(f"[{pair_name}] image0 masks={len(masks0)} image1 masks={len(masks1)}")
    print(f"target{args.target_index} vanilla mutual match: {mutual_idx}")
    print("row-wise top candidates:")
    for rank, (idx, score) in enumerate(zip(topk.indices.tolist(), topk.values.tolist()), start=1):
        print(f"  {rank}. mask {idx}: score={score:.6f}")

    target_vis = _label_mask(image0, masks0[args.target_index], f"source target{args.target_index}", (255, 60, 60))
    all_vis = _draw_all_masks(image1, masks1, highlight_idx=mutual_idx if mutual_idx >= 0 else row_argmax_idx)

    if mutual_idx >= 0:
        match_vis = _label_mask(image1, masks1[mutual_idx], f"vanilla match {mutual_idx}", (255, 180, 0))
    else:
        match_vis = _label_mask(image1, masks1[row_argmax_idx], f"row argmax {row_argmax_idx}", (255, 180, 0))

    panel = np.concatenate([target_vis, match_vis, all_vis], axis=1)
    panel_path = save_dir / f"{stem}_panel.png"
    all_path = save_dir / f"{stem}_image1_all.png"
    cv2.imwrite(str(panel_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(all_path), cv2.cvtColor(all_vis, cv2.COLOR_RGB2BGR))
    print(f"saved panel: {panel_path}")
    print(f"saved all masks: {all_path}")


if __name__ == "__main__":
    main()
