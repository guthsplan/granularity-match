"""
Evaluate candidate-mask oracle quality from a JSONL manifest.

This script is intentionally independent of SAM2. It consumes precomputed
candidate IoUs and optional selector scores, then reports whether candidate
generation is the bottleneck or selection is the bottleneck.

Expected JSONL row:
{
  "sample_id": "manual_000001",
  "case_type": "desk_clutter",
  "prompt_source": "F",
  "candidate_ious": [0.04, 0.68, 0.22],
  "candidate_scores": [0.71, 0.63, 0.52]
}
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_rows(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "candidate_ious" not in row:
                raise ValueError(f"{path}:{line_no} missing candidate_ious")
            if not row["candidate_ious"]:
                row["candidate_ious"] = [0.0]
            rows.append(row)
    return rows


def top1_iou(row):
    ious = np.asarray(row["candidate_ious"], dtype=np.float32)
    scores = row.get("candidate_scores")
    if scores is None:
        return float(ious[0])
    scores = np.asarray(scores, dtype=np.float32)
    if len(scores) != len(ious):
        raise ValueError(
            f"{row.get('sample_id', '<unknown>')} has {len(ious)} IoUs but {len(scores)} scores"
        )
    return float(ious[int(scores.argmax())])


def oracle_iou(row, k=None):
    ious = np.asarray(row["candidate_ious"], dtype=np.float32)
    if k is not None:
        ious = ious[:k]
    return float(ious.max(initial=0.0))


def summarize(rows, oracle_k=None):
    if not rows:
        return {
            "n": 0,
            "oracle_iou": 0.0,
            "top1_iou": 0.0,
            "success50_oracle": 0.0,
            "success70_oracle": 0.0,
            "success50_top1": 0.0,
            "success70_top1": 0.0,
            "oracle_top1_gap": 0.0,
        }

    oracle = np.asarray([oracle_iou(row, oracle_k) for row in rows], dtype=np.float32)
    top1 = np.asarray([top1_iou(row) for row in rows], dtype=np.float32)
    return {
        "n": int(len(rows)),
        "oracle_iou": float(oracle.mean()),
        "top1_iou": float(top1.mean()),
        "success50_oracle": float((oracle >= 0.5).mean()),
        "success70_oracle": float((oracle >= 0.7).mean()),
        "success50_top1": float((top1 >= 0.5).mean()),
        "success70_top1": float((top1 >= 0.7).mean()),
        "oracle_top1_gap": float((oracle - top1).mean()),
    }


def grouped(rows, key):
    buckets = defaultdict(list)
    for row in rows:
        buckets[str(row.get(key, "unknown"))].append(row)
    return dict(sorted(buckets.items()))


def flatten_metrics(prefix, metrics):
    return {f"{prefix}/{key}": value for key, value in metrics.items()}


def maybe_log_wandb(args, metrics):
    if not args.wandb:
        return
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "wandb is not installed. Install it or rerun without --wandb."
        ) from exc

    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        config={
            "manifest": str(args.manifest),
            "oracle_k": args.oracle_k,
        },
    )
    wandb.log(metrics)
    wandb.finish()


def print_metrics(title, metrics):
    print(title)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate candidate oracle and selector metrics.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--oracle-k", type=int, default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="granularity-match-cpfn")
    parser.add_argument("--wandb-run-name", default=None)
    args = parser.parse_args()

    rows = load_rows(args.manifest)
    all_metrics = summarize(rows, args.oracle_k)
    print_metrics("All", all_metrics)

    flat = flatten_metrics("all", all_metrics)
    for key in ("case_type", "prompt_source"):
        for name, bucket in grouped(rows, key).items():
            metrics = summarize(bucket, args.oracle_k)
            print_metrics(f"{key}={name}", metrics)
            flat.update(flatten_metrics(f"{key}/{name}", metrics))

    maybe_log_wandb(args, flat)


if __name__ == "__main__":
    main()
