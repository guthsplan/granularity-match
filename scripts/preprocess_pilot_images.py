import argparse
from pathlib import Path

from PIL import Image
from PIL.ImageOps import exif_transpose

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_ENABLED = True
except Exception:
    HEIF_ENABLED = False


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def resize_longest_side(image, longest_side):
    width, height = image.size
    scale = min(1.0, float(longest_side) / max(width, height))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    if (new_width, new_height) == (width, height):
        return image
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def iter_images(input_dir):
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            yield path


def convert_image(src_path, dst_path, longest_side, quality):
    with Image.open(src_path) as image:
        image = exif_transpose(image).convert("RGB")
        image = resize_longest_side(image, longest_side)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(dst_path, format="JPEG", quality=quality, optimize=True)
        return image.size


def build_output_path(src_path, input_root, output_root):
    relative = src_path.relative_to(input_root)
    return (output_root / relative).with_suffix(".jpg")


def main():
    parser = argparse.ArgumentParser(
        description="Resize and normalize pilot images for FARmatch experiments."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/pilot_pairs"))
    parser.add_argument("--longest-side", type=int, default=1600)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Write all outputs directly to output-dir instead of preserving subfolders.",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    images = list(iter_images(args.input_dir))
    if not images:
        raise RuntimeError(
            "No supported images found. Supported extensions: "
            + ", ".join(sorted(VALID_EXTENSIONS))
        )

    if any(path.suffix.lower() in {".heic", ".heif"} for path in images) and not HEIF_ENABLED:
        raise RuntimeError(
            "HEIC/HEIF files detected, but pillow-heif is not installed. "
            "Install `pillow-heif` or export the photos as JPEG first."
        )

    print(f"Found {len(images)} images")
    print(f"Writing resized JPEGs to: {args.output_dir}")

    for index, src_path in enumerate(images, start=1):
        if args.flat:
            dst_path = args.output_dir / f"{src_path.stem}.jpg"
        else:
            dst_path = build_output_path(src_path, args.input_dir, args.output_dir)
        new_size = convert_image(
            src_path=src_path,
            dst_path=dst_path,
            longest_side=args.longest_side,
            quality=args.quality,
        )
        print(f"[{index}/{len(images)}] {src_path} -> {dst_path} | size={new_size}")


if __name__ == "__main__":
    main()
