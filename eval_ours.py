import argparse

from configs.default import cfg
from ours import FARmatchPipeline


def main():
    parser = argparse.ArgumentParser(description="Evaluation entry scaffold for FARmatch research modules.")
    parser.add_argument("--config", type=str, default="configs/ours.yaml")
    args = parser.parse_args()

    cfg_local = cfg.clone()
    cfg_local.merge_from_file(args.config)
    pipeline = FARmatchPipeline(cfg=cfg_local.OURS)

    print("eval_ours.py scaffold is ready.")
    print(f"Loaded config from {args.config}")
    print(f"OURS enabled: {cfg_local.OURS.ENABLED}")
    print(f"Pipeline class: {pipeline.__class__.__name__}")
    print("Next step: wire this to the current inference path and add target-level metrics.")


if __name__ == "__main__":
    main()
