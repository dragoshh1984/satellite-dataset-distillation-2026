"""Write a copy of a candidate set with every image's contrast scaled (PIL ImageEnhance.Contrast).

  apply_contrast.py --candidate <dir with *.png + labels.csv> --out <dir> [--factor 0.95]

One deterministic transform per image, no mixing between images. The submitted `*_contrast95` sets are the
final sets passed through this with factor 0.95.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image, ImageEnhance


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--factor", type=float, default=0.95, help="1.0 = unchanged, < 1 = lower contrast")
    args = p.parse_args()
    images = sorted(args.candidate.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"no PNG images in {args.candidate}")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in images:
        ImageEnhance.Contrast(Image.open(path).convert("RGB")).enhance(args.factor).save(args.out / path.name)
    shutil.copy(args.candidate / "labels.csv", args.out / "labels.csv")
    print(f"{len(images)} images × contrast {args.factor} → {args.out}")


if __name__ == "__main__":
    main()
