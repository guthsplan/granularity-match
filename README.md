<div align="center">
<h1>granularity-match</h1>
</div>

## Experiment Branch

This branch, `exp/granularity-match`, is based on `v1.1`. It keeps the original SegMASt3R path available and organizes the granularity-match/FARmatch research path around a reproducible image-pair pipeline.

Recommended pair layout:

```text
data/pilot_pairs/<pair_name>/
├── image0.jpg   # reference image / target mask source
└── image1.jpg   # query image / candidate mask source
```

## Pipeline

The current implementation focuses on:

- target-conditioned heatmap filtering before expensive matching
- geometry and semantic dual-stream descriptors
- adaptive routing between geometry and semantics
- a learnable dustbin option for absent or occluded targets
- inference-time refinement / re-prompt decision logic
- pilot preprocessing and experiment scripts for ablations and visualization

## Quick Start

Activate the environment:

```bash
conda activate segmast3r
```

For RTX 5090, this environment should use a PyTorch build with `sm_120` support:

```bash
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda)
print(torch._C._cuda_getArchFlags())
PY
```

Expected on the current server:

```text
2.8.0+cu128 12.8
... sm_120
```

Run the original interactive SegMASt3R/FastSAM demo:

```bash
GRADIO_TEMP_DIR=/tmp/mmai_intern2_gradio \
MPLCONFIGDIR=/tmp/mmai_intern2_mplconfig \
GRADIO_SERVER_PORT=17860 \
python gradio_app_rr.py
```

## Image-Pair Pipeline

If your input images are iPhone/HEIC or need normalization, preprocess them first:

```bash
python scripts/preprocess_pilot_images.py \
  --input-dir /path/to/raw_images \
  --output-dir data/pilot_pairs/<pair_name> \
  --flat
```

Then make sure the pair is named:

```text
data/pilot_pairs/<pair_name>/image0.jpg
data/pilot_pairs/<pair_name>/image1.jpg
```

Step 1: generate mask-index annotations for both images:

```bash
python -m ours.experiments.run_pair_pipeline \
  --pair-dir data/pilot_pairs/<pair_name>
```

Outputs:

```text
vis/pipeline/<pair_name>/annotations/
vis/pipeline/<pair_name>/summary.json
```

Open the annotation overlays/grids, choose the target mask index in `image0`, then run:

```bash
python -m ours.experiments.run_pair_pipeline \
  --pair-dir data/pilot_pairs/<pair_name> \
  --target-index <image0_mask_index>
```

Optional, if you know the matching mask index in `image1`:

```bash
python -m ours.experiments.run_pair_pipeline \
  --pair-dir data/pilot_pairs/<pair_name> \
  --target-index <image0_mask_index> \
  --gt-query-index <image1_mask_index>
```

Outputs:

```text
vis/pipeline/<pair_name>/<image0>_<image1>_target<T>.png
vis/pipeline/<pair_name>/<image0>_<image1>_target<T>_top<K>.png
vis/pipeline/<pair_name>/summary.json
```

## FARmatch Code Map

- `ours/runtime.py`: shared device selection, including RTX 5090 / `sm_120` compatibility checks.
- `ours/pipeline.py`: end-to-end FARmatch module that wires filtering, dual-stream scoring, routing, matching, and optional refinement.
- `ours/models/heatmap_filter.py`: target-conditioned similarity heatmap, patch-consensus / Sinkhorn helpers, candidate filtering, and scoring variants.
- `ours/models/dual_stream_head.py`: geometry and DINO-style semantic projection heads with masked pooling.
- `ours/models/adaptive_router.py`: small MLP router using entropy and score margins to blend geometry and semantic scores.
- `ours/models/target_matcher.py`: softmax matcher over candidates plus a learnable dustbin score.
- `ours/models/igr.py`: lightweight inference-time refinement trigger for dustbin, large masks, and low-confidence matches.
- `ours/losses/matching_loss.py`: matching loss and filtered-candidate ground-truth index helper.
- `ours/experiments/`: standalone experiment scripts for annotation, heatmap SNR, local proposals, Sinkhorn heatmaps, thresholding, routing visualization, IGR, and recall.
- `ours/experiments/run_pair_pipeline.py`: single-pair pipeline entrypoint for annotation, heatmap filtering, top-k visualization, and JSON summary.
- `configs/ours.yaml`: FARmatch configuration knobs.
- `train_ours.py` / `eval_ours.py`: entry scaffolds for training and evaluation integration.

## Repository Hygiene

Large or generated artifacts are intentionally excluded from Git:

- `checkpoints/`
- `data/`
- `results/`
- `vis/`
- `.codex/`
- Python cache files

Only source code, configuration, environment metadata, and documentation should be pushed.

## Table of Contents

- [What We Added](#what-we-added)
- [Quick Start](#quick-start)
- [FARmatch Code Map](#farmatch-code-map)
- [Repository Hygiene](#repository-hygiene)
- [Installation](#installation)
- [Checkpoints](#checkpoints)
- [License](#license)


## Installation

Adapted from [MASt3R](https://github.com/naver/mast3r/blob/main/README.md)

1. Clone this repo.
```bash
git clone https://github.com/SegMASt3R/segmast3r.git
cd segmast3r
```

2. Create the environment.
```bash
conda create -n segmast3r python=3.11 cmake=3.14.0
conda activate segmast3r 
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia  # use the correct version of cuda for your system
pip install -r mast3r_src/dust3r/requirements.txt
# Optional: you can also install additional packages to:
# - add support for HEIC images
# - add required packages for visloc.py
pip install -r mast3r_src/dust3r/requirements_optional.txt

# Install Segmentor (Ultralytics FastSAM OR SAM2)
pip install -U ultralytics
# OR
cd ..
git clone https://github.com/facebookresearch/sam2.git && cd sam2
pip install -e .

# Install visualization packages
pip install gradio rerun-sdk
```

3. Optional, compile the cuda kernels for RoPE (as in CroCo v2). Make sure to edit `all_cuda_archs` in `mast3r_src/dust3r/croco/models/curope/setup.py` to match your GPU compute capability.

```bash
# DUST3R relies on RoPE positional embeddings for which you can compile some cuda kernels for faster runtime.
# 
cd mast3r_src/dust3r/croco/models/curope/
python setup.py build_ext --inplace
cd ../../../../../
```

## Checkpoints

Download the pre-trained model checkpoint from Hugging Face:

```bash
mkdir -p checkpoints
wget https://huggingface.co/rjayanti/segmast3r/resolve/main/segmast3r_spp.ckpt -O checkpoints/segmast3r_spp.ckpt
```

## License

This code is licensed under **CC BY-NC 4.0 (Non-Commercial)**. The pre-trained model checkpoints inherit the licenses of the underlying training datasets and pre-trained models (MASt3R, DUSt3R) and as a result, may not be used for commercial purposes. Please refer to the respective dataset and model licenses for more details.

## Citation

If you find our repository useful, please consider giving it a star ⭐ and citing our paper in your work:

```bibtex
@article{Jayanti2025SegMASt3R,
  author    = {Rohit Jayanti and
               Swayam Agrawal and
               Vansh Garg and
               Siddharth Tourani and
               Muhammad Haris Khan and
               Sourav Garg and
               Madhava Krishna},
  title     = {SegMASt3R: Geometry Grounded Segment Matching},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025},
  volume    = {38},
  url       = {https://neurips.cc/virtual/2025/loc/san-diego/poster/119228},
}
``` 
