import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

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
from ours.experiments.exp0_annotate import draw_all_masks, draw_mask_grid
from ours.models.heatmap_filter import HeatmapFilter


def resolve_pair(args):
    if args.pair_dir is not None:
        image0 = args.pair_dir / args.image0_name
        image1 = args.pair_dir / args.image1_name
    else:
        image0 = args.image0
        image1 = args.image1
    if image0 is None or image1 is None:
        raise ValueError("Provide either --pair-dir or both --image0 and --image1.")
    return image0, image1


def save_annotations(save_dir, stem, image_np, masks, grid_cols):
    save_dir.mkdir(parents=True, exist_ok=True)
    all_vis = draw_all_masks(image_np, masks)
    grid_vis = draw_mask_grid(image_np, masks, ncols=grid_cols)

    all_path = save_dir / f"{stem}_all.png"
    grid_path = save_dir / f"{stem}_grid.png"
    cv2.imwrite(str(all_path), cv2.cvtColor(all_vis, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(grid_path), cv2.cvtColor(grid_vis, cv2.COLOR_RGB2BGR))
    return {"all": str(all_path), "grid": str(grid_path)}


def main():
    parser = argparse.ArgumentParser(
        description="Run the granularity-match single-pair pipeline."
    )
    parser.add_argument("--pair-dir", type=Path, default=None)
    parser.add_argument("--image0", type=Path, default=None)
    parser.add_argument("--image1", type=Path, default=None)
    parser.add_argument("--image0-name", default="image0.jpg")
    parser.add_argument("--image1-name", default="image1.jpg")
    parser.add_argument("--target-index", type=int, default=None)
    parser.add_argument("--gt-query-index", type=int, default=None)
    parser.add_argument("--model-ckpt", type=Path, default=Path("./checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("./checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--threshold-ratio", type=float, default=0.1)
    parser.add_argument("--min-candidates", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--grid-cols", type=int, default=8)
    parser.add_argument("--save-root", type=Path, default=Path("./vis/pipeline"))
    parser.add_argument("--save-topk", type=int, default=5)
    parser.add_argument("--skip-annotations", action="store_true")
    args = parser.parse_args()

    image0_path, image1_path = resolve_pair(args)
    pair_name = image0_path.parent.name
    save_dir = args.save_root / pair_name
    ann_dir = save_dir / "annotations"
    save_dir.mkdir(parents=True, exist_ok=True)

    image0 = resize_square(load_rgb_image(image0_path))
    image1 = resize_square(load_rgb_image(image1_path))

    segmentor = build_segmentor(args.fastsam_ckpt)
    masks0 = segment_image(segmentor, image0, imgsz=args.imgsz)
    masks1 = segment_image(segmentor, image1, imgsz=args.imgsz)
    if len(masks0) == 0 or len(masks1) == 0:
        raise RuntimeError("FastSAM did not return masks for one of the images.")

    annotation_paths = {}
    if not args.skip_annotations:
        annotation_paths["image0"] = save_annotations(
            ann_dir, image0_path.stem, image0, masks0, args.grid_cols
        )
        annotation_paths["image1"] = save_annotations(
            ann_dir, image1_path.stem, image1, masks1, args.grid_cols
        )

    if args.target_index is None:
        summary = {
            "pair": pair_name,
            "image0": str(image0_path),
            "image1": str(image1_path),
            "num_masks0": len(masks0),
            "num_masks1": len(masks1),
            "annotation_paths": annotation_paths,
            "next_step": "Choose --target-index from image0 annotations, then rerun.",
        }
        summary_path = save_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved annotations to {ann_dir}")
        print(f"Saved summary to {summary_path}")
        print("Choose --target-index from image0 annotations, then rerun.")
        return

    if args.target_index >= len(masks0):
        raise IndexError(f"target-index={args.target_index} but image0 only has {len(masks0)} masks")
    if args.gt_query_index is not None and args.gt_query_index >= len(masks1):
        raise IndexError(f"gt-query-index={args.gt_query_index} but image1 only has {len(masks1)} masks")

    device = get_device()
    model = build_model(args.model_ckpt, device)
    img0_t = image_to_tensor(image0)
    img1_t = image_to_tensor(image1)
    desc0, desc1 = model.extract_dense_descriptors(img0_t, img1_t, channels_first=False)

    filter_module = HeatmapFilter(
        threshold_ratio=args.threshold_ratio,
        min_candidates=args.min_candidates,
    )
    target_mask = masks0[args.target_index].float()
    filtered_masks, filtered_indices, meta = filter_module(
        desc0.squeeze(0),
        desc1.squeeze(0),
        target_mask,
        list(masks1),
    )

    energies = meta["candidate_energies"].detach().cpu()
    sim_full = meta["sim_full"]
    topk = min(max(args.save_topk, 1), len(energies))
    top_values, top_indices = energies.topk(topk)

    heatmap_overlay = overlay_heatmap(image1, sim_full)
    if args.gt_query_index is not None:
        heatmap_overlay = draw_mask_outline(
            heatmap_overlay, masks1[args.gt_query_index], color=(0, 255, 0)
        )
    target_vis = draw_mask_outline(image0, target_mask, color=(255, 0, 0))
    top_masks_vis = draw_labeled_masks(image1, masks1, top_indices.tolist())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(target_vis)
    axes[0].set_title(f"image0 target idx={args.target_index}")
    axes[0].axis("off")
    axes[1].imshow(heatmap_overlay)
    axes[1].set_title("image1 heatmap")
    axes[1].axis("off")
    axes[2].bar(range(topk), top_values.numpy())
    axes[2].set_xticks(range(topk))
    axes[2].set_xticklabels([str(int(idx)) for idx in top_indices.numpy()], rotation=45)
    axes[2].set_title("top candidate energies")
    fig.tight_layout()

    heatmap_path = save_dir / f"{image0_path.stem}_{image1_path.stem}_target{args.target_index}.png"
    topk_path = save_dir / f"{image0_path.stem}_{image1_path.stem}_target{args.target_index}_top{topk}.png"
    summary_path = save_dir / "summary.json"
    fig.savefig(heatmap_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    Image.fromarray(top_masks_vis).save(topk_path)

    summary = {
        "pair": pair_name,
        "image0": str(image0_path),
        "image1": str(image1_path),
        "target_index": args.target_index,
        "gt_query_index": args.gt_query_index,
        "num_masks0": len(masks0),
        "num_masks1": len(masks1),
        "kept_indices": filtered_indices,
        "top_indices": [int(idx) for idx in top_indices.tolist()],
        "top_values": [float(value) for value in top_values.tolist()],
        "heatmap": str(heatmap_path),
        "topk": str(topk_path),
        "annotation_paths": annotation_paths,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved heatmap to {heatmap_path}")
    print(f"Saved top-{topk} overlay to {topk_path}")
    print(f"Saved summary to {summary_path}")
    print(f"Kept candidates: {len(filtered_masks)} / {len(masks1)}")
    print(f"Kept indices: {filtered_indices}")


if __name__ == "__main__":
    main()
