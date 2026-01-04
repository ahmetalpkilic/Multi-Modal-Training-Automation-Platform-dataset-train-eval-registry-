"""Generate a tiny image classification dataset for quick tests."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def _draw_pattern(path: Path, label: int, size: int) -> None:
    image = Image.new("RGB", (size, size), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    if label == 0:
        for x in range(0, size, 4):
            draw.line([(x, 0), (x, size)], fill=(255, 0, 0), width=2)
    else:
        for y in range(0, size, 4):
            draw.line([(0, y), (size, y)], fill=(0, 0, 255), width=2)
    image.save(path)


def _populate(split_dir: Path, count: int, size: int) -> None:
    for label in (0, 1):
        class_dir = split_dir / f"class{label}"
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            filename = class_dir / f"{label}_{idx}.png"
            _draw_pattern(filename, label, size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a tiny image dataset.")
    parser.add_argument("--out", required=True, help="Output root folder.")
    parser.add_argument("--train", type=int, default=20, help="Train images per class.")
    parser.add_argument("--val", type=int, default=5, help="Val images per class.")
    parser.add_argument("--test", type=int, default=5, help="Test images per class.")
    parser.add_argument("--size", type=int, default=64, help="Image size in pixels.")
    args = parser.parse_args()

    root = Path(args.out).expanduser().resolve()
    for split, count in (("train", args.train), ("val", args.val), ("test", args.test)):
        _populate(root / split, count=count, size=args.size)

    print(f"Tiny dataset written to {root}")


if __name__ == "__main__":
    main()
