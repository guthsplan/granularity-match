<div align="center">
<h1>FARmatch</h1>

Target-conditioned matching experiments built on top of SegMASt3R.

⭐ **NeurIPS 2025 Spotlight** ⭐

<a href="https://arxiv.org/abs/2510.05051"><img src="https://img.shields.io/badge/arXiv-2510.05051-b31b1b" alt="arXiv"></a>
<a href="https://openreview.net/pdf/dfdd2dc2708abda7439bc296d4e865d6f76924e8.pdf"><img src="https://img.shields.io/badge/OpenReview-PDF-blue" alt="OpenReview PDF"></a>
<a href="https://segmast3r.github.io/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>

</div>

<p align="center">
    <img src="assets/overview.png" alt="overview" width=80%>
    <br>
    <em>SegMASt3R provides geometry-grounded matching for instance-level segmentation and correspondence.</em>
</p>

## What We Added

This fork keeps the original SegMASt3R inference path intact and adds a research scaffold for FARmatch, a target-conditioned object matching pipeline for hard viewpoint, scale, and occlusion cases.

The current implementation focuses on:

- target-conditioned heatmap filtering before expensive matching
- geometry and semantic dual-stream descriptors
- adaptive routing between geometry and semantics
- a learnable dustbin option for absent or occluded targets
- inference-time refinement / re-prompt decision logic
- pilot preprocessing and experiment scripts for ablations and visualization

## Quick Start

Create the FARmatch environment:

```bash
conda env create -f environment.farmatch.yml
conda activate farmatch
```

Download the SegMASt3R checkpoint:

```bash
mkdir -p checkpoints
wget https://huggingface.co/rjayanti/segmast3r/resolve/main/segmast3r_spp.ckpt -O checkpoints/segmast3r_spp.ckpt
```

Run the FARmatch scaffolds:

```bash
python train_ours.py --config configs/ours.yaml
python eval_ours.py --config configs/ours.yaml
```

Preprocess pilot images:

```bash
python scripts/preprocess_pilot_images.py --input-dir /path/to/images --output-dir data/pilot_pairs
```

Try the original interactive SegMASt3R demo:

```bash
gradio gradio_app_rr.py
```

## FARmatch Code Map

- `ours/pipeline.py`: end-to-end FARmatch module that wires filtering, dual-stream scoring, routing, matching, and optional refinement.
- `ours/models/heatmap_filter.py`: target-conditioned similarity heatmap, patch-consensus / Sinkhorn helpers, candidate filtering, and scoring variants.
- `ours/models/dual_stream_head.py`: geometry and DINO-style semantic projection heads with masked pooling.
- `ours/models/adaptive_router.py`: small MLP router using entropy and score margins to blend geometry and semantic scores.
- `ours/models/target_matcher.py`: softmax matcher over candidates plus a learnable dustbin score.
- `ours/models/igr.py`: lightweight inference-time refinement trigger for dustbin, large masks, and low-confidence matches.
- `ours/losses/matching_loss.py`: matching loss and filtered-candidate ground-truth index helper.
- `ours/experiments/`: standalone experiment scripts for annotation, heatmap SNR, local proposals, Sinkhorn heatmaps, thresholding, routing visualization, IGR, and recall.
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
