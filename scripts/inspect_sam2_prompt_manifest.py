import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def load_rows(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_rgb(path, size_hw=None):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if size_hw is not None and image.shape[:2] != tuple(size_hw):
        height, width = size_hw
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return image


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask > 0


def box_mask(box, shape):
    height, width = shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0 = max(0, min(width - 1, x0))
    x1 = max(0, min(width - 1, x1))
    y0 = max(0, min(height - 1, y0))
    y1 = max(0, min(height - 1, y1))
    mask = np.zeros((height, width), dtype=bool)
    mask[y0:y1 + 1, x0:x1 + 1] = True
    return mask


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def point_inside(mask, point):
    x, y = [int(round(v)) for v in point]
    height, width = mask.shape
    if x < 0 or x >= width or y < 0 or y >= height:
        return False
    return bool(mask[y, x])


def draw_overlay(row, output_dir):
    gt = load_mask(row["target_mask"])
    image = load_rgb(row["target_image"], size_hw=gt.shape)
    output = image.copy()

    gt_u8 = gt.astype(np.uint8)
    contours, _ = cv2.findContours(gt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (0, 255, 0), 2)

    if row.get("box") is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in row["box"]]
        cv2.rectangle(output, (x0, y0), (x1, y1), (255, 80, 40), 2)

    for point, label in zip(row.get("point_coords", []), row.get("point_labels", [])):
        x, y = [int(round(v)) for v in point]
        color = (255, 0, 0) if int(label) == 1 else (0, 0, 255)
        cv2.circle(output, (x, y), 5, color, -1)
        cv2.circle(output, (x, y), 8, (255, 255, 255), 1)

    text = f"{row['sample_id']} {row.get('prompt_source', '')}"
    cv2.putText(output, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3)
    cv2.putText(output, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

    out_path = output_dir / f"{row['sample_id']}_{row.get('prompt_source', 'unknown')}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
    return out_path


def summarize(rows):
    buckets = defaultdict(list)
    for row in rows:
        if not row.get("target_mask"):
            continue
        gt = load_mask(row["target_mask"])
        pos_points = [p for p, label in zip(row.get("point_coords", []), row.get("point_labels", [])) if int(label) == 1]
        neg_points = [p for p, label in zip(row.get("point_coords", []), row.get("point_labels", [])) if int(label) == 0]
        pos_inside = any(point_inside(gt, p) for p in pos_points)
        neg_inside_rate = (
            sum(point_inside(gt, p) for p in neg_points) / len(neg_points)
            if neg_points else 0.0
        )
        b_iou = iou(box_mask(row["box"], gt.shape), gt) if row.get("box") else 0.0
        buckets[row.get("prompt_source", "unknown")].append((pos_inside, neg_inside_rate, b_iou))

    for name in sorted(buckets):
        values = buckets[name]
        pos_rate = np.mean([v[0] for v in values])
        neg_rate = np.mean([v[1] for v in values])
        box_mean = np.mean([v[2] for v in values])
        print(
            f"{name}: n={len(values)} "
            f"pos_inside_gt={pos_rate:.3f} "
            f"neg_inside_gt={neg_rate:.3f} "
            f"box_iou_gt={box_mean:.3f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-visuals", type=int, default=0)
    args = parser.parse_args()

    rows = load_rows(args.manifest)
    summarize(rows)

    if args.output_dir is not None and args.max_visuals > 0:
        for row in rows[:args.max_visuals]:
            if row.get("target_mask"):
                path = draw_overlay(row, args.output_dir)
                print(f"wrote {path}")


if __name__ == "__main__":
    main()
