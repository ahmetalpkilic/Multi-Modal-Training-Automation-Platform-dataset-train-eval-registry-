"""Generate a tiny video classification dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np


def _make_video(path: Path, label: int, frames: int, size: int) -> None:
    video = []
    for idx in range(frames):
        if label == 0:
            frame = np.zeros((size, size, 3), dtype=np.uint8)
            frame[:, ::4, 0] = 255
            frame[:, :, 1] = idx * 10 % 255
        else:
            frame = np.zeros((size, size, 3), dtype=np.uint8)
            frame[::4, :, 2] = 255
            frame[:, :, 1] = idx * 10 % 255
        video.append(frame)
    iio.imwrite(path, video, fps=4)


def _populate(split_dir: Path, count: int, frames: int, size: int) -> None:
    for label in (0, 1):
        class_dir = split_dir / f"class{label}"
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            filename = class_dir / f"{label}_{idx}.mp4"
            _make_video(filename, label, frames=frames, size=size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a tiny video dataset.")
    parser.add_argument("--out", required=True, help="Output root folder.")
    parser.add_argument("--train", type=int, default=4, help="Train videos per class.")
    parser.add_argument("--val", type=int, default=2, help="Val videos per class.")
    parser.add_argument("--test", type=int, default=2, help="Test videos per class.")
    parser.add_argument("--frames", type=int, default=12, help="Frames per video.")
    parser.add_argument("--size", type=int, default=64, help="Frame size in pixels.")
    args = parser.parse_args()

    root = Path(args.out).expanduser().resolve()
    for split, count in (("train", args.train), ("val", args.val), ("test", args.test)):
        _populate(root / split, count=count, frames=args.frames, size=args.size)

    print(f"Tiny video dataset written to {root}")


if __name__ == "__main__":
    main()
