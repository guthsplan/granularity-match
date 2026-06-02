import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from ours.experiments.common import (
    build_segmentor,
    load_rgb_image,
    resize_masks,
    resize_square,
    segment_image,
)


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
    return mask > 0


def save_mask(mask, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))


def mask_iou(mask, gt):
    mask = mask.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(mask, gt).sum()
    union = np.logical_or(mask, gt).sum()
    return float(inter / union) if union else 0.0


def load_rgb_resized_to_gt(row):
    image = load_rgb_image(row["target_image"])
    if row.get("target_mask"):
        gt = load_mask(row["target_mask"])
        if image.shape[:2] != gt.shape:
            image = cv2.resize(image, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        return image, gt
    return resize_square(image), None


def fastsam_candidates(row, segmentor, args):
    image, gt = load_rgb_resized_to_gt(row)
    masks = segment_image(segmentor, image, conf=args.fastsam_conf, iou=args.fastsam_iou, imgsz=args.imgsz)
    masks_np = [mask.detach().cpu().numpy().astype(bool) for mask in masks]
    scores = [1.0] * len(masks_np)
    return image, gt, masks_np, scores


def sam2_amg_candidates(row, mask_generator):
    image, gt = load_rgb_resized_to_gt(row)
    anns = mask_generator.generate(image)
    masks = [ann["segmentation"].astype(bool) for ann in anns]
    scores = [
        float(ann.get("predicted_iou", 0.0)) * float(ann.get("stability_score", 1.0))
        for ann in anns
    ]
    return image, gt, masks, scores


def write_results(rows, args, source_name, generator_fn):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for row in rows:
            if row.get("target_missing") and not args.include_missing:
                continue
            image, gt, masks, scores = generator_fn(row)
            candidate_paths = []
            candidate_ious = []
            sample_id = row["sample_id"]
            for idx, mask in enumerate(masks):
                mask_path = args.mask_root / sample_id / source_name / f"cand_{idx:03d}.png"
                save_mask(mask, mask_path)
                candidate_paths.append(str(mask_path))
                if gt is not None:
                    candidate_ious.append(mask_iou(mask, gt))

            result = {
                "sample_id": sample_id,
                "case_type": row.get("case_type", "unknown"),
                "prompt_source": source_name,
                "target_image": row["target_image"],
                "candidate_masks": candidate_paths,
                "candidate_scores": scores,
            }
            if row.get("target_mask") and gt is not None:
                result["target_mask"] = row["target_mask"]
                result["candidate_ious"] = candidate_ious
            out.write(json.dumps(result) + "\n")
            print(f"Wrote {sample_id} {source_name}: {len(candidate_paths)} candidates")


def main():
    parser = argparse.ArgumentParser(description="Generate global target-image candidate masks.")
    parser.add_argument("--pairs", type=Path, default=Path("data/manual_gt/pairs_manual_gt.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--source", choices=["fastsam", "sam2_amg"], required=True)
    parser.add_argument("--include-missing", action="store_true")

    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--fastsam-conf", type=float, default=0.3)
    parser.add_argument("--fastsam-iou", type=float, default=0.4)
    parser.add_argument("--imgsz", type=int, default=768)

    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    parser.add_argument("--sam2-checkpoint", type=Path, default=Path("checkpoints/sam2/sam2.1_hiera_tiny.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--points-per-side", type=int, default=16)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.75)
    parser.add_argument("--stability-score-thresh", type=float, default=0.85)
    parser.add_argument("--box-nms-thresh", type=float, default=0.7)
    parser.add_argument("--crop-n-layers", type=int, default=0)
    args = parser.parse_args()

    rows = load_rows(args.pairs)

    if args.source == "fastsam":
        segmentor = build_segmentor(args.fastsam_ckpt)
        write_results(
            rows,
            args,
            "fastsam_global",
            lambda row: fastsam_candidates(row, segmentor, args),
        )
        return

    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    sam2 = build_sam2(args.sam2_config, str(args.sam2_checkpoint), device=args.device)
    mask_generator = SAM2AutomaticMaskGenerator(
        sam2,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        box_nms_thresh=args.box_nms_thresh,
        crop_n_layers=args.crop_n_layers,
        output_mode="binary_mask",
    )
    source_name = f"sam2_amg_p{args.points_per_side}"
    write_results(rows, args, source_name, lambda row: sam2_amg_candidates(row, mask_generator))


if __name__ == "__main__":
    main()
