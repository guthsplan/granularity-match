"""
Build SAM2 prompt JSONL from materialized target GT masks.

This is an upper-bound/sanity prompt manifest: it uses target GT masks to create
positive point + box prompts. It should not be reported as the real method, but
it answers whether SAM2 can reproduce the annotated boundary when prompted well.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask > 0


def mask_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def positive_point(mask):
    mask_u8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(dist.argmax()), dist.shape)
    return [int(x), int(y)]


def main():
    parser = argparse.ArgumentParser(description="Build GT-derived SAM2 prompt manifest.")
    parser.add_argument("--pairs", type=Path, default=Path("data/manual_gt/pairs_manual_gt.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/manual_gt/sam2_gt_prompts.jsonl"))
    parser.add_argument("--include-missing-with-approx", action="store_true",
                        help="Include rows marked target_missing if they still have target_mask.")
    args = parser.parse_args()

    rows_out = []
    for line in args.pairs.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "target_mask" not in row:
            continue
        if row.get("target_missing", False) and not args.include_missing_with_approx:
            continue
        mask = load_mask(Path(row["target_mask"]))
        box = mask_bbox(mask)
        if box is None:
            continue
        point = positive_point(mask)
        rows_out.append({
            "sample_id": row["sample_id"],
            "scene_id": row.get("scene_id", "unknown"),
            "case_type": row.get("case_type", "unknown"),
            "prompt_source": "gt_box_point",
            "target_image": row["target_image"],
            "target_mask": row["target_mask"],
            "point_coords": [point],
            "point_labels": [1],
            "box": box,
            "source_image": row["source_image"],
            "source_mask": row["source_mask"],
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows_out)} rows to {args.output}")


if __name__ == "__main__":
    main()
