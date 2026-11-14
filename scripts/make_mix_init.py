"""Blend a real init set with a noise init set: x = alpha * real + (1 - alpha) * noise, per pixel in [0, 1].

  make_mix_init.py --real outputs/runs/bellingham_v4/selection/images \
                   --noise outputs/init_sets/gaussian_n20_s0_p0/images --alpha 0.5 --out outputs/init_sets/mix50_n20_s0

Images are paired in class-major file order (what load_candidate expects); both sets must have the same labels in the
same order. alpha = 1 reproduces the real set, alpha = 0 the noise set. A point on the straight real↔noise path, i.e. the
flow-matching interpolant x_t at t = alpha. Writes PNG + labels.csv + meta.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", type=Path, required=True)
    p.add_argument("--noise", type=Path, required=True)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError(f"--alpha must be in [0, 1], got {args.alpha}")
    real = pd.read_csv(args.real / "labels.csv", dtype=str)
    noise = pd.read_csv(args.noise / "labels.csv", dtype=str)
    if list(real["label"]) != list(noise["label"]):
        raise ValueError("real and noise sets must have the same labels in the same order")
    out = args.out / "images"
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (fr, fn, lab) in enumerate(zip(real["filename"], noise["filename"], real["label"])):
        xr = np.asarray(Image.open(args.real / fr).convert("RGB"), dtype=np.float32) / 255
        xn = np.asarray(Image.open(args.noise / fn).convert("RGB"), dtype=np.float32) / 255
        if xr.shape != xn.shape:
            raise ValueError(f"shape mismatch {fr} {xr.shape} vs {fn} {xn.shape}")
        x = args.alpha * xr + (1 - args.alpha) * xn
        name = f"mix_{i:03d}_{lab}.png"
        Image.fromarray(np.clip(np.round(x * 255), 0, 255).astype(np.uint8)).save(out / name)
        rows.append((name, lab))
    pd.DataFrame(rows, columns=["filename", "label"]).to_csv(out / "labels.csv", index=False)
    (args.out / "meta.json").write_text(json.dumps(
        {"real": str(args.real), "noise": str(args.noise), "alpha": args.alpha, "n": len(rows)}, indent=1))
    print(f"wrote {len(rows)} images to {out}")


if __name__ == "__main__":
    main()
