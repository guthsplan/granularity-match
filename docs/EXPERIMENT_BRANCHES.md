# Experiment Branch Layout

This repository is the renamed server copy of the local FARmatch project.
The code may still use `farmatch` names for environment and module history,
while the repository and experiment name are now `granularity-match`.

## Branches

- `exp-granularity-match`: current granularity-match/FARmatch implementation.
- `baseline-segmast3r`: SegMASt3R baseline before the FARmatch additions.
- `exp-scale-aware-finetune`: scale-aware finetuning branch, starting from the granularity-match code.

## Local Artifacts

These directories are intentionally ignored by Git and should stay shared
across branches in the same working tree:

- `checkpoints/`
- `data/`
- `results/`
- `vis/`

## Environments

- `environment.farmatch.yml`: current granularity-match/FARmatch environment.
- `environment.segmast3r.yml`: baseline SegMASt3R environment.
- `environment.scale_aware.yml`: scale-aware contrastive learning environment.

The iPhone preprocessing path is handled by `scripts/preprocess_pilot_images.py`.
It supports `.heic` and `.heif` when `pillow-heif` is installed, applies EXIF
orientation, converts to RGB JPEG, and resizes by longest side.

## Checkpoints

Run:

```bash
bash download_checkpoints.sh
```

This creates:

```text
checkpoints/
  segmast3r_spp.ckpt
  ultralytics/FastSAM-x.pt
```

## Scale-Aware Finetuning Notes

The scale-aware branch should treat SAGA scale as a scalar granularity input.
For each SAM mask, compute raw 3D physical mask scale by lifting mask pixels
with rendered depth and camera intrinsics/extrinsics:

```text
s_M = 2 * sqrt(std(X(P))^2 + std(Y(P))^2 + std(Z(P))^2)
```

The practical training path is:

1. Extract multi-granularity 2D masks.
2. Render or estimate depth for each view.
3. Lift mask pixels to 3D and compute `s_M`.
4. Normalize scale values per scene, preferably with log scaling.
5. Build scale-aware pixel identity vectors.
6. Train scale-gated affinity features with contrastive correspondence loss.
