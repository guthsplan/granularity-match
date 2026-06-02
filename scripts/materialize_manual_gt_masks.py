"""
Materialize manual FastSAM index annotations into binary mask PNGs and JSONL.

Reads data/pilot_pairs/manual_gt_indices.yaml and writes:
- source/target mask PNGs under data/manual_gt/masks
- a JSONL manifest for downstream SAM2 candidate generation / oracle eval
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ours.experiments.common import build_segmentor, load_rgb_image, resize_square, segment_image


def union_masks(masks, indices):
    out = torch.zeros_like(masks[0], dtype=torch.uint8)
    for idx in indices:
        out = torch.maximum(out, masks[int(idx)].to(torch.uint8))
    return out


def save_mask(mask, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_np = mask.detach().cpu().numpy().astype("uint8") * 255
    cv2.imwrite(str(path), mask_np)


def get_masks(cache, segmentor, image_path, imgsz):
    image_path = str(image_path)
    if image_path not in cache:
        image = resize_square(load_rgb_image(Path(image_path)))
        cache[image_path] = segment_image(segmentor, image, imgsz=imgsz)
    return cache[image_path]


def main():
    parser = argparse.ArgumentParser(description="Materialize manual GT index annotations.")
    parser.add_argument("--annotations", type=Path, default=Path("data/pilot_pairs/manual_gt_indices.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/manual_gt/pairs_manual_gt.jsonl"))
    parser.add_argument("--mask-root", type=Path, default=Path("data/manual_gt/masks"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--imgsz", type=int, default=768)
    args = parser.parse_args()

    data = yaml.safe_load(args.annotations.read_text(encoding="utf-8"))
    rows = data.get("pairs", [])
    segmentor = build_segmentor(args.fastsam_ckpt)
    cache = {}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            sample_id = row["sample_id"]
            source_masks = get_masks(cache, segmentor, row["source_image"], args.imgsz)
            source_idx = int(row["source_index"])
            if source_idx >= len(source_masks):
                raise IndexError(f"{sample_id}: source_index {source_idx} >= {len(source_masks)}")
            source_mask = source_masks[source_idx].to(torch.uint8)
            source_path = args.mask_root / sample_id / "source.png"
            save_mask(source_mask, source_path)

            out = {
                "sample_id": sample_id,
                "scene_id": row.get("scene_id", "unknown"),
                "case_type": row.get("case_type", "unknown"),
                "source_image": row["source_image"],
                "target_image": row["target_image"],
                "source_index": source_idx,
                "source_mask": str(source_path),
                "target_missing": bool(row.get("target_missing", False)),
                "notes": row.get("notes"),
            }

            target_indices = None
            if row.get("target_index") is not None:
                target_indices = [int(row["target_index"])]
            elif row.get("target_indices"):
                target_indices = [int(idx) for idx in row["target_indices"]]

            if target_indices is not None:
                target_masks = get_masks(cache, segmentor, row["target_image"], args.imgsz)
                if max(target_indices) >= len(target_masks):
                    raise IndexError(
                        f"{sample_id}: target index {max(target_indices)} >= {len(target_masks)}"
                    )
                target_mask = union_masks(target_masks, target_indices)
                target_path = args.mask_root / sample_id / "target.png"
                save_mask(target_mask, target_path)
                out["target_indices"] = target_indices
                out["target_mask"] = str(target_path)

            handle.write(json.dumps(out) + "\n")
            status = "missing" if out["target_missing"] else "ok"
            print(f"{sample_id}: source={source_idx} target={target_indices} {status}")

    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
