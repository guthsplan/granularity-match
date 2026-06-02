"""
Generate SAM2 candidate masks from prompt JSONL.

The prompt manifest is deliberately simple so heatmap-based prompt extraction can
be implemented separately and fed into this script.

Input JSONL row:
{
  "sample_id": "manual_000001",
  "case_type": "desk_clutter",
  "prompt_source": "F",
  "target_image": "data/pilot_pairs/desk/desk2.jpg",
  "target_mask": "data/manual/masks/desk2_part.png",
  "point_coords": [[120, 80], [200, 160]],
  "point_labels": [1, 0],
  "box": [90, 50, 260, 220]
}

Output JSONL row includes candidate mask paths, SAM2 scores, and optional IoUs.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def load_rows(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask > 0


def resize_rgb(image, size_hw):
    height, width = size_hw
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def mask_iou(mask, gt):
    mask = mask.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(mask, gt).sum()
    union = np.logical_or(mask, gt).sum()
    if union == 0:
        return 0.0
    return float(inter / union)


def row_prompts(row, image_shape, default_center_point=False):
    point_coords = row.get("point_coords")
    point_labels = row.get("point_labels")
    box = row.get("box")

    if point_coords is None and box is None and default_center_point:
        height, width = image_shape[:2]
        point_coords = [[width // 2, height // 2]]
        point_labels = [1]

    if point_coords is not None:
        point_coords = np.asarray(point_coords, dtype=np.float32)
        point_labels = np.asarray(point_labels, dtype=np.int32)
        if len(point_coords) != len(point_labels):
            raise ValueError("point_coords and point_labels must have the same length")
    if box is not None:
        box = np.asarray(box, dtype=np.float32)
    return point_coords, point_labels, box


def save_mask(mask, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))


def main():
    parser = argparse.ArgumentParser(description="Generate SAM2 candidates from prompt JSONL.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    parser.add_argument("--sam2-checkpoint", type=Path, default=Path("checkpoints/sam2/sam2.1_hiera_tiny.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--default-center-point", action="store_true")
    parser.add_argument("--resize-to-target-mask", action="store_true",
                        help="Resize target image to target_mask size before SAM2. Use for GT-derived prompts.")
    args = parser.parse_args()

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(args.sam2_config, str(args.sam2_checkpoint), device=args.device)
    predictor = SAM2ImagePredictor(model)

    rows = load_rows(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for row in rows:
            image_path = Path(row["target_image"])
            image = load_rgb(image_path)
            target_mask_path = row.get("target_mask")
            gt = None
            if target_mask_path:
                gt = load_mask(Path(target_mask_path))
                if args.resize_to_target_mask and image.shape[:2] != gt.shape:
                    image = resize_rgb(image, gt.shape)
            point_coords, point_labels, box = row_prompts(
                row, image.shape, default_center_point=args.default_center_point
            )
            if point_coords is None and box is None:
                print(f"Skipping {row.get('sample_id', image_path.stem)}: no prompts")
                continue

            predictor.set_image(image)
            masks, scores, logits = predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                multimask_output=True,
            )

            sample_id = row.get("sample_id", image_path.stem)
            prompt_source = row.get("prompt_source", "unknown")
            candidate_paths = []
            for idx, mask in enumerate(masks):
                mask_path = args.mask_root / sample_id / prompt_source / f"cand_{idx:02d}.png"
                save_mask(mask, mask_path)
                candidate_paths.append(str(mask_path))

            candidate_ious = None
            if gt is not None:
                candidate_ious = [mask_iou(mask, gt) for mask in masks]

            result = {
                "sample_id": sample_id,
                "case_type": row.get("case_type", "unknown"),
                "prompt_source": prompt_source,
                "target_image": str(image_path),
                "candidate_masks": candidate_paths,
                "candidate_scores": [float(score) for score in scores.tolist()],
            }
            if target_mask_path:
                result["target_mask"] = target_mask_path
                result["candidate_ious"] = candidate_ious
            out.write(json.dumps(result) + "\n")
            print(f"Wrote {sample_id} {prompt_source}: {len(candidate_paths)} candidates")


if __name__ == "__main__":
    main()
