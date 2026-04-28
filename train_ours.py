import argparse

import torch

from configs.default import cfg
from ours import FARmatchPipeline


def build_optimizer(model):
    trainable_params = [
        {"params": model.dual_head.geo_head.parameters(), "lr": 1e-4},
        {"params": model.dual_head.sem_head.parameters(), "lr": 1e-4},
        {"params": model.router.parameters(), "lr": 1e-4},
        {"params": model.matcher.parameters(), "lr": 1e-4},
    ]
    return torch.optim.AdamW(trainable_params, weight_decay=1e-4)


def main():
    parser = argparse.ArgumentParser(description="Training entry scaffold for FARmatch research modules.")
    parser.add_argument("--config", type=str, default="configs/ours.yaml")
    args = parser.parse_args()

    cfg_local = cfg.clone()
    cfg_local.merge_from_file(args.config)
    pipeline = FARmatchPipeline(cfg=cfg_local.OURS)
    optimizer = build_optimizer(pipeline)

    print("train_ours.py scaffold is ready.")
    print(f"Loaded config from {args.config}")
    print(f"Trainable parameters: {sum(p.numel() for p in pipeline.parameters() if p.requires_grad)}")
    print(f"Optimizer param groups: {len(optimizer.param_groups)}")
    print("Next step: connect a single-target dataset and the actual MASt3R/DINO feature extractors.")


if __name__ == "__main__":
    main()
