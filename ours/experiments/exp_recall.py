"""
exp_recall.py

Batch recall measurement across all annotated (pair, image1, target) entries
in gt_annotations.yaml.

For each annotated entry, runs the HeatmapFilter threshold sweep and reports:
  - K / N  at each threshold
  - whether the GT candidate survives (recall = 1 or 0)

Outputs:
  vis/recall/<pair>/recall_table.txt   - per-entry table
  vis/recall/summary.png               - recall@K curve aggregated across all entries

Usage:
  python -m ours.experiments.exp_recall \
    --annotations data/pilot_pairs/gt_annotations.yaml \
    --pairs-dir   data/pilot_pairs \
    --model-ckpt  checkpoints/segmast3r_spp.ckpt \
    --fastsam-ckpt checkpoints/ultralytics/FastSAM-x.pt
"""
import argparse
from pathlib import Path
import sys
from collections import defaultdict

import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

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

DEFAULT_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25]


def load_annotations(path):
    with open(path) as f:
        return yaml.safe_load(f)


def run_sweep(model, segmentor, image0_path, image1_path, target_index, gt_index,
              thresholds, min_candidates, imgsz, device):
    image0 = resize_square(load_rgb_image(image0_path))
    image1 = resize_square(load_rgb_image(image1_path))

    masks0 = segment_image(segmentor, image0, imgsz=imgsz)
    masks1 = segment_image(segmentor, image1, imgsz=imgsz)

    if target_index >= len(masks0):
        return None, f"target_index={target_index} out of range (image0 has {len(masks0)} masks)"

    img0_t = image_to_tensor(image0)
    img1_t = image_to_tensor(image1)
    desc0, desc1 = model.extract_dense_descriptors(img0_t, img1_t, channels_first=False)
    target_mask = masks0[target_index].float()

    rows = []
    for tau in thresholds:
        filt = HeatmapFilter(threshold_ratio=tau, min_candidates=min_candidates)
        _, filtered_indices, meta = filt(
            desc0.squeeze(0), desc1.squeeze(0), target_mask, list(masks1)
        )
        kept = len(filtered_indices)
        n = len(masks1)
        gt_survives = (gt_index in filtered_indices) if gt_index is not None else None
        rows.append({
            "tau": tau,
            "K": kept,
            "N": n,
            "K_ratio": kept / max(n, 1),
            "gt_survives": gt_survives,
            "max_energy": float(meta["candidate_energies"].max().item()),
        })
    return rows, None


def print_table(rows, pair, image1_stem, target_key, gt_index):
    gt_str = str(gt_index) if gt_index is not None else "N/A (absent)"
    print(f"\n=== {pair} / {image1_stem} / {target_key}  (GT index: {gt_str}) ===")
    header = f"{'tau':>6}  {'K':>4}  {'N':>4}  {'K/N':>5}  {'GT survives':>11}"
    print(header)
    for r in rows:
        surv = str(r["gt_survives"]) if r["gt_survives"] is not None else "—"
        print(f"{r['tau']:>6.3f}  {r['K']:>4}  {r['N']:>4}  {r['K_ratio']:>5.3f}  {surv:>11}")


def main():
    parser = argparse.ArgumentParser(description="Batch recall sweep using gt_annotations.yaml")
    parser.add_argument("--annotations", type=Path, default=Path("data/pilot_pairs/gt_annotations.yaml"))
    parser.add_argument("--pairs-dir", type=Path, default=Path("data/pilot_pairs"))
    parser.add_argument("--model-ckpt", type=Path, default=Path("./checkpoints/segmast3r_spp.ckpt"))
    parser.add_argument("--fastsam-ckpt", type=Path, default=Path("./checkpoints/ultralytics/FastSAM-x.pt"))
    parser.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--min-candidates", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--out-dir", type=Path, default=Path("./vis/recall"))
    args = parser.parse_args()

    annotations = load_annotations(args.annotations)
    device = get_device()

    # Filter to only entries that have at least one non-null GT annotation
    tasks = []
    for pair, images in annotations.items():
        if not isinstance(images, dict):
            continue
        for image1_stem, targets in images.items():
            if not isinstance(targets, dict):
                continue
            for target_key, gt_index in targets.items():
                if gt_index is None:
                    continue  # not yet annotated
                target_index = int(target_key.replace("target", ""))
                tasks.append({
                    "pair": pair,
                    "image1_stem": image1_stem,
                    "target_key": target_key,
                    "target_index": target_index,
                    "gt_index": gt_index,
                })

    if not tasks:
        print("No annotated GT entries found in", args.annotations)
        print("Fill in gt_annotations.yaml after running exp0_annotate, then re-run.")
        return

    print(f"Found {len(tasks)} annotated (pair, image1, target) entries.")
    print("Loading model and segmentor...")
    model = build_model(args.model_ckpt, device)
    segmentor = build_segmentor(args.fastsam_ckpt)

    # Aggregate results: tau -> list of (K_ratio, gt_survives)
    agg = defaultdict(list)
    all_results = []

    for task in tasks:
        pair = task["pair"]
        image1_stem = task["image1_stem"]
        image0_path = args.pairs_dir / pair / "image0.jpg"
        image1_path = args.pairs_dir / pair / f"{image1_stem}.jpg"

        if not image0_path.exists():
            print(f"[SKIP] image0 not found: {image0_path}")
            continue
        if not image1_path.exists():
            print(f"[SKIP] image1 not found: {image1_path}")
            continue

        rows, err = run_sweep(
            model=model,
            segmentor=segmentor,
            image0_path=image0_path,
            image1_path=image1_path,
            target_index=task["target_index"],
            gt_index=task["gt_index"],
            thresholds=args.thresholds,
            min_candidates=args.min_candidates,
            imgsz=args.imgsz,
            device=device,
        )
        if rows is None:
            print(f"[ERROR] {pair}/{image1_stem}/{task['target_key']}: {err}")
            continue

        print_table(rows, pair, image1_stem, task["target_key"], task["gt_index"])

        # Save per-pair text table
        pair_out = args.out_dir / pair
        pair_out.mkdir(parents=True, exist_ok=True)
        table_path = pair_out / "recall_table.txt"
        with open(table_path, "a") as f:
            f.write(f"\n{pair}/{image1_stem}/{task['target_key']}  GT={task['gt_index']}\n")
            for r in rows:
                surv = str(r["gt_survives"]) if r["gt_survives"] is not None else "—"
                f.write(f"  tau={r['tau']:.3f}  K={r['K']}  N={r['N']}  K/N={r['K_ratio']:.3f}  GT_survives={surv}\n")

        for r in rows:
            agg[r["tau"]].append({
                "K_ratio": r["K_ratio"],
                "gt_survives": r["gt_survives"],
            })
        all_results.append({"task": task, "rows": rows})

    if not all_results:
        print("No results to plot.")
        return

    # --- Summary plot ---
    taus = sorted(agg.keys())
    mean_k_ratio = [np.mean([x["K_ratio"] for x in agg[t]]) for t in taus]
    recall_at_tau = [
        np.mean([x["gt_survives"] for x in agg[t] if x["gt_survives"] is not None])
        if any(x["gt_survives"] is not None for x in agg[t]) else float("nan")
        for t in taus
    ]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(taus, mean_k_ratio, marker="o", label="mean K/N", color="tab:blue")
    ax1.set_xlabel("threshold ratio τ")
    ax1.set_ylabel("mean K/N (lower = better filtering)")
    ax1.set_ylim(0, 1.05)
    ax1.set_title(f"Recall vs K/N sweep  (n={len(all_results)} entries)")

    if any(not np.isnan(r) for r in recall_at_tau):
        ax2 = ax1.twinx()
        ax2.plot(taus, recall_at_tau, marker="s", linestyle="--", color="tab:green", label="recall (GT survives)")
        ax2.set_ylabel("recall @ τ")
        ax2.set_ylim(-0.05, 1.05)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    else:
        ax1.legend()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    summary_path = args.out_dir / "summary.png"
    fig.savefig(summary_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved summary plot -> {summary_path}")


if __name__ == "__main__":
    main()
