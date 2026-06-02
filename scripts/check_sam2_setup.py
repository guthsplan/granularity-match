"""
Check whether a local SAM2 checkout is usable from the current environment.

Example:
  PYTHONPATH=/home/mmai_intern2/MonoTracker/third_party/sam2 \
  python scripts/check_sam2_setup.py \
    --sam2-root /home/mmai_intern2/MonoTracker/third_party/sam2 \
    --checkpoint checkpoints/sam2/sam2.1_hiera_tiny.pt \
    --config sam2.1/sam2.1_hiera_t.yaml
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Check SAM2 import/config/checkpoint readiness.")
    parser.add_argument("--sam2-root", type=Path, default=Path("/home/mmai_intern2/MonoTracker/third_party/sam2"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    args = parser.parse_args()

    print(f"sam2_root: {args.sam2_root}")
    print(f"sam2_root_exists: {args.sam2_root.exists()}")

    try:
        import sam2
        from sam2.build_sam import build_sam2
    except Exception as exc:
        print(f"sam2_import_ok: false")
        print(f"sam2_import_error: {type(exc).__name__}: {exc}")
        return

    print("sam2_import_ok: true")
    print(f"sam2_module: {Path(sam2.__file__).resolve()}")

    rel_config = args.config
    if rel_config.startswith("configs/"):
        rel_config = rel_config[len("configs/"):]
    config_path = args.sam2_root / "sam2" / "configs" / rel_config
    print(f"config: {args.config}")
    print(f"config_exists: {config_path.exists()}")

    if args.checkpoint is None:
        print("checkpoint: <not provided>")
        print("checkpoint_exists: false")
        print("build_check: skipped")
        return

    print(f"checkpoint: {args.checkpoint}")
    print(f"checkpoint_exists: {args.checkpoint.exists()}")
    if not args.checkpoint.exists() or not config_path.exists():
        print("build_check: skipped")
        return

    try:
        _ = build_sam2(args.config, str(args.checkpoint), device="cpu")
    except Exception as exc:
        print("build_check: false")
        print(f"build_error: {type(exc).__name__}: {exc}")
        return

    print("build_check: true")


if __name__ == "__main__":
    main()
