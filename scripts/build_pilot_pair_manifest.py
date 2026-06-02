"""
Build a JSONL manifest from data/pilot_pairs.

This creates candidate source/target image pairs for manual GT annotation and
SAM2 candidate generation. It does not require masks or annotations yet.

Example:
  python scripts/build_pilot_pair_manifest.py \
    --pairs-root data/pilot_pairs \
    --output data/pilot_pairs/pairs_for_annotation.jsonl
"""
import argparse
import json
from itertools import combinations
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(pair_dir):
    return sorted(
        path for path in pair_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def case_type_from_name(name):
    lowered = name.lower()
    if "ramen" in lowered:
        return "repeated_object"
    if "desk" in lowered:
        return "desk_clutter"
    if "heart" in lowered or "statue" in lowered:
        return "parent_ambiguity"
    if "tooth" in lowered or "bottle" in lowered or "wallet" in lowered:
        return "small_part"
    return "unknown"


def build_rows(pairs_root, max_pairs_per_scene=None, bidirectional=False):
    rows = []
    for pair_dir in sorted(path for path in pairs_root.iterdir() if path.is_dir()):
        images = list_images(pair_dir)
        combos = list(combinations(images, 2))
        if max_pairs_per_scene is not None:
            combos = combos[:max_pairs_per_scene]

        for source, target in combos:
            rows.append({
                "sample_id": f"{pair_dir.name}_{source.stem}_to_{target.stem}",
                "scene_id": pair_dir.name,
                "case_type": case_type_from_name(pair_dir.name),
                "source_image": str(source),
                "target_image": str(target),
                "source_mask": None,
                "target_mask": None,
                "notes": "Fill source_mask and target_mask after manual annotation.",
            })
            if bidirectional:
                rows.append({
                    "sample_id": f"{pair_dir.name}_{target.stem}_to_{source.stem}",
                    "scene_id": pair_dir.name,
                    "case_type": case_type_from_name(pair_dir.name),
                    "source_image": str(target),
                    "target_image": str(source),
                    "source_mask": None,
                    "target_mask": None,
                    "notes": "Fill source_mask and target_mask after manual annotation.",
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Build a pilot pair JSONL manifest.")
    parser.add_argument("--pairs-root", type=Path, default=Path("data/pilot_pairs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pairs-per-scene", type=int, default=None)
    parser.add_argument("--bidirectional", action="store_true")
    args = parser.parse_args()

    rows = build_rows(
        args.pairs_root,
        max_pairs_per_scene=args.max_pairs_per_scene,
        bidirectional=args.bidirectional,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
