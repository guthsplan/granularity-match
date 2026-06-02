import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_rows(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def minmax(values):
    values = np.asarray(values, dtype=np.float32)
    if len(values) == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-6:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def source_filter(row, pool):
    source = row.get("prompt_source", "")
    if pool == "all":
        return True
    if pool == "amg":
        return source.startswith("sam2_amg")
    if pool == "heatmap":
        return not source.startswith("sam2_amg")
    if pool == "dino":
        return "dino" in source
    if pool == "mast3r_prompt":
        return "dino" not in source and not source.startswith("sam2_amg")
    raise ValueError(f"Unknown pool: {pool}")


def evaluate(rows, pool, rule):
    grouped = defaultdict(list)
    for row in rows:
        if row.get("target_iou") is None:
            continue
        if source_filter(row, pool):
            grouped[row["sample_id"]].append(row)

    selected = []
    oracle = []
    selected_sources = defaultdict(int)
    for sample_id, group in sorted(grouped.items()):
        if not group:
            continue
        dino = minmax([row.get("dino_cos", 0.0) for row in group])
        mast3r = minmax([row.get("mast3r_cos", 0.0) for row in group])
        heat = minmax([row.get("heat_mean", 0.0) for row in group])
        heat_f1 = minmax([row.get("hotspot_f1", 0.0) for row in group])
        sam = minmax([row.get("candidate_score", 0.0) for row in group])
        area = np.asarray([row.get("log_area_to_source", 0.0) for row in group], dtype=np.float32)
        area_score = np.exp(-0.5 * np.clip(area, -6.0, 6.0) ** 2)
        compact = minmax([row.get("compactness", 0.0) for row in group])

        if rule == "dino":
            scores = dino
        elif rule == "mast3r":
            scores = mast3r
        elif rule == "avg_dino_mast3r":
            scores = 0.5 * dino + 0.5 * mast3r
        elif rule == "product_dino_mast3r":
            scores = dino * mast3r
        elif rule == "dino_area":
            scores = dino + 0.3 * area_score
        elif rule == "dino_mast3r_area":
            scores = dino + 0.5 * mast3r + 0.3 * area_score
        elif rule == "dino_mast3r_heat":
            scores = dino + 0.3 * mast3r + 0.2 * heat
        elif rule == "dino_mast3r_f1":
            scores = dino + 0.3 * mast3r + 0.2 * heat_f1
        elif rule == "full":
            scores = dino + 0.5 * mast3r + 0.3 * area_score + 0.2 * heat_f1 + 0.1 * sam
        elif rule == "full_no_heat":
            scores = dino + 0.5 * mast3r + 0.3 * area_score + 0.1 * sam
        elif rule == "dino_area_compact":
            scores = dino + 0.3 * area_score + 0.1 * compact
        else:
            raise ValueError(f"Unknown rule: {rule}")

        ious = np.asarray([row["target_iou"] for row in group], dtype=np.float32)
        pick = int(np.argmax(scores))
        selected.append(float(ious[pick]))
        oracle.append(float(ious.max()))
        selected_sources[group[pick].get("prompt_source", "unknown")] += 1

    selected_np = np.asarray(selected, dtype=np.float32)
    oracle_np = np.asarray(oracle, dtype=np.float32)
    return {
        "pool": pool,
        "rule": rule,
        "n": int(len(selected_np)),
        "oracle_iou": float(oracle_np.mean()) if len(oracle_np) else 0.0,
        "top1_iou": float(selected_np.mean()) if len(selected_np) else 0.0,
        "success50_top1": float((selected_np >= 0.5).mean()) if len(selected_np) else 0.0,
        "success70_top1": float((selected_np >= 0.7).mean()) if len(selected_np) else 0.0,
        "oracle_top1_gap": float((oracle_np - selected_np).mean()) if len(selected_np) else 0.0,
        "selected_sources": dict(sorted(selected_sources.items())),
    }


def main():
    parser = argparse.ArgumentParser(description="Sweep rule-based rankers over cached candidate features.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--pools", nargs="+", default=["amg", "all"])
    parser.add_argument("--rules", nargs="+", default=[
        "dino",
        "mast3r",
        "avg_dino_mast3r",
        "product_dino_mast3r",
        "dino_area",
        "dino_mast3r_area",
        "dino_mast3r_heat",
        "dino_mast3r_f1",
        "full_no_heat",
        "full",
    ])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = load_rows(args.features)
    results = []
    for pool in args.pools:
        for rule in args.rules:
            results.append(evaluate(rows, pool, rule))

    if args.json:
        for result in results:
            print(json.dumps(result))
        return

    for result in results:
        print(
            f"{result['pool']:8s} {result['rule']:22s} "
            f"n={result['n']:2d} "
            f"oracle={result['oracle_iou']:.4f} "
            f"top1={result['top1_iou']:.4f} "
            f"s50={result['success50_top1']:.4f} "
            f"s70={result['success70_top1']:.4f} "
            f"gap={result['oracle_top1_gap']:.4f}"
        )


if __name__ == "__main__":
    main()
