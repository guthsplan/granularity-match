import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ours.models.heatmap_filter import HeatmapFilter
from ours.experiments.common import (
    build_model,
    build_segmentor,
    draw_mask_outline,
    draw_labeled_masks,
    get_device,
    image_to_tensor,
    load_rgb_image,
    overlay_heatmap,
    resize_masks,
    resize_square,
    segment_image,
)


def main():
    parser = argparse.ArgumentParser(description="Heatmap visualization for a single FARmatch pair.")
    parser.add_argument("--image0", type=Path, required=True)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument("--target-index", type=int, required=True)
    parser.add_argument("--gt-query-index", type=int, default=None)
    parser.add_argument("--model-ckpt", type=Path, default=Path("./checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("./checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--threshold-ratio", type=float, default=0.1)
    parser.add_argument("--min-candidates", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--save-vis", type=Path, default=Path("./vis/heatmaps"))
    parser.add_argument("--save-topk", type=int, default=3)
    args = parser.parse_args()

    pair_name = args.image0.parent.name
    save_dir = args.save_vis / pair_name
    save_dir.mkdir(parents=True, exist_ok=True)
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
    target_energy = None
    snr = None
    if args.gt_query_index is not None:
        if args.gt_query_index >= len(masks1):
            raise IndexError(
                f"gt-query-index={args.gt_query_index} but image1 only has {len(masks1)} masks"
            )
        target_energy = float(energies[args.gt_query_index].item())
        other_mask = torch.ones_like(masks1, dtype=torch.bool)
        other_mask[args.gt_query_index] = False
        other_energy = float(energies[other_mask].mean().item()) if other_mask.any() else 1e-6
        snr = target_energy / max(other_energy, 1e-6)

    heatmap_overlay = overlay_heatmap(image1, sim_full)
    target_vis = draw_mask_outline(image0, target_mask, color=(255, 0, 0))
    if args.gt_query_index is not None:
        heatmap_overlay = draw_mask_outline(
            heatmap_overlay, masks1[args.gt_query_index], color=(0, 255, 0)
        )

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(target_vis)
    axes[0].set_title(f"Image0 target idx={args.target_index}")
    axes[0].axis("off")
    axes[1].imshow(heatmap_overlay)
    axes[1].set_title("Image1 heatmap overlay")
    axes[1].axis("off")

    topk = min(10, len(energies))
    top_values, top_indices = energies.topk(topk)
    axes[2].bar(range(topk), top_values.numpy())
    axes[2].set_xticks(range(topk))
    axes[2].set_xticklabels([str(int(idx)) for idx in top_indices.numpy()], rotation=45)
    axes[2].set_title("Top candidate energies")
    axes[2].set_ylabel("energy")

    out_path = save_dir / f"{args.image0.stem}_{args.image1.stem}_target{args.target_index}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved visualization to {out_path}")
    print(f"Image0 masks: {len(masks0)} | Image1 masks: {len(masks1)}")
    print(
        f"Threshold: {filter_module.threshold_ratio:.3f} * max(sim) = "
        f"{float(filter_module.threshold_ratio * sim_full.max().item()):.6f}"
    )
    print(f"Kept candidates: {len(filtered_masks)} / {len(masks1)}")
    print(f"Kept indices: {filtered_indices}")
    topk = min(10, len(energies))
    print("Top candidate energies:")
    for rank, (idx, value) in enumerate(
        zip(top_indices.tolist(), top_values.tolist()), start=1
    ):
        print(f"  rank {rank}: idx={idx}, energy={value:.6f}")

    topk_vis = min(args.save_topk, len(top_indices))
    top_indices_vis = top_indices[:topk_vis].tolist()
    top_masks_vis = draw_labeled_masks(image1, masks1, top_indices_vis)
    top_mask_path = save_dir / f"{args.image0.stem}_{args.image1.stem}_target{args.target_index}_top{topk_vis}.png"
    Image.fromarray(top_masks_vis).save(top_mask_path)
    print(f"Saved top-{topk_vis} candidate overlay to {top_mask_path}")
    if snr is not None:
        print(f"GT query index: {args.gt_query_index}")
        print(f"GT energy: {target_energy:.6f}")
        print(f"SNR (GT energy / non-GT mean energy): {snr:.4f}")


if __name__ == "__main__":
    main()
