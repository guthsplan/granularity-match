import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ours.models.heatmap_filter import HeatmapFilter
from ours.experiments.common import (
    build_model,
    build_segmentor,
    get_device,
    image_to_tensor,
    load_rgb_image,
    resize_square,
    segment_image,
)


def main():
    parser = argparse.ArgumentParser(description="Threshold sweep for Goal 1 candidate filtering.")
    parser.add_argument("--image0", type=Path, required=True)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--gt-query-index", type=int, default=None)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25])
    parser.add_argument("--min-candidates", type=int, default=3)
    parser.add_argument("--model-ckpt", type=Path, default=Path("./checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("./checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--save-curve", type=Path, default=Path("./vis/recall/recall_vs_k.png"))
    args = parser.parse_args()

    pair_name = args.image0.parent.name
    save_dir = args.save_curve.parent / pair_name
    save_dir.mkdir(parents=True, exist_ok=True)
    save_curve = save_dir / args.save_curve.name
    device = get_device()

    image0 = resize_square(load_rgb_image(args.image0))
    image1 = resize_square(load_rgb_image(args.image1))

    segmentor = build_segmentor(args.fastsam_ckpt)
    masks0 = segment_image(segmentor, image0, imgsz=args.imgsz)
    masks1 = segment_image(segmentor, image1, imgsz=args.imgsz)
    if len(masks0) == 0 or len(masks1) == 0:
        raise RuntimeError("FastSAM did not return masks for one of the images.")
    if args.target_index >= len(masks0):
        raise IndexError(f"target-index={args.target_index} but image0 only has {len(masks0)} masks")

    model = build_model(args.model_ckpt, device)
    img0_t = image_to_tensor(image0)
    img1_t = image_to_tensor(image1)
    desc0, desc1 = model.extract_dense_descriptors(img0_t, img1_t, channels_first=False)
    target_mask = masks0[args.target_index].float()

    rows = []
    for threshold in args.thresholds:
        filter_module = HeatmapFilter(
            threshold_ratio=threshold,
            min_candidates=args.min_candidates,
        )
        _, filtered_indices, meta = filter_module(
            desc0.squeeze(0),
            desc1.squeeze(0),
            target_mask,
            list(masks1),
        )
        kept = len(filtered_indices)
        kept_ratio = kept / max(len(masks1), 1)
        gt_survives = None
        if args.gt_query_index is not None:
            gt_survives = args.gt_query_index in filtered_indices
        rows.append(
            {
                "threshold": threshold,
                "kept": kept,
                "kept_ratio": kept_ratio,
                "gt_survives": gt_survives,
                "max_energy": float(meta["candidate_energies"].max().item()),
            }
        )

    fig, ax1 = plt.subplots(figsize=(8, 5))
    thresholds = [row["threshold"] for row in rows]
    kept_ratios = [row["kept_ratio"] for row in rows]
    ax1.plot(thresholds, kept_ratios, marker="o", label="K/N")
    ax1.set_xlabel("threshold ratio")
    ax1.set_ylabel("K/N")
    ax1.set_ylim(0, 1.05)

    if args.gt_query_index is not None:
        ax2 = ax1.twinx()
        recall = [1.0 if row["gt_survives"] else 0.0 for row in rows]
        ax2.plot(thresholds, recall, marker="s", linestyle="--", color="tab:green", label="GT survives")
        ax2.set_ylabel("GT survives")
        ax2.set_ylim(-0.05, 1.05)

    fig.tight_layout()
    fig.savefig(save_curve, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved threshold curve to {save_curve}")
    print(f"Image1 candidate count N = {len(masks1)}")
    for row in rows:
        survive_str = (
            f", gt_survives={row['gt_survives']}"
            if row["gt_survives"] is not None
            else ""
        )
        print(
            f"threshold={row['threshold']:.3f}, K={row['kept']}, K/N={row['kept_ratio']:.3f}{survive_str}"
        )


if __name__ == "__main__":
    main()
