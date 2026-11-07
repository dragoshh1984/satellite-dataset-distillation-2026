"""Build a class-free initial image set for the distiller's --init-from (class-free-init campaign).

  make_init_set.py --dist gaussian|covgauss|spectrum|lowres|deadleaves --n 10 --seed 0 --perm-seed 0 --out DIR
  make_init_set.py --from-candidate outputs/runs/haaland/selection/images --perm-seed 0 --out DIR   # shuffled-real control

The images carry no class information; --perm-seed draws the random permutation that assigns them to classes
(n / 10 images per class). Files are written in class-major order (what load_candidate expects) as PNG + labels.csv,
plus meta.json (distribution, seeds, permutation). Distributions are described in docs/research/init_distributions.md.
Statistics used (per-channel mean/std, 3×3 channel covariance, average amplitude spectrum, a bank of real pixel
colours) come from train/ only and are cached in outputs/init_stats/train_stats.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover.evalset import REPO, data_root  # noqa: E402

SIZE = 64
DISTS = ("gaussian", "covgauss", "spectrum", "lowres", "deadleaves")
STATS = REPO / "outputs" / "init_stats" / "train_stats.pt"


def train_stats(root: Path, colour_bank: int = 200_000) -> dict[str, torch.Tensor]:
    """Aggregate pixel statistics of train/ (cached). No image is kept, only moments, spectrum and single colours."""
    if STATS.exists():
        return torch.load(STATS)
    df = pd.read_csv(root / "train.csv", dtype=str)
    x = torch.from_numpy(np.stack([np.asarray(Image.open(root / "train" / f).convert("RGB")) for f in df["filename"]]))
    x = x.permute(0, 3, 1, 2).double() / 255  # (N, 3, 64, 64)
    mean = x.mean(dim=(0, 2, 3))
    std = x.std(dim=(0, 2, 3))
    pix = x.permute(0, 2, 3, 1).reshape(-1, 3)
    cov = torch.cov(pix.T)
    centred = x - mean.view(1, 3, 1, 1)
    amp = torch.fft.fft2(centred).abs().mean(dim=0)  # (3, 64, 64) average amplitude spectrum
    gen = torch.Generator().manual_seed(0)
    bank = pix[torch.randperm(len(pix), generator=gen)[:colour_bank]]
    stats = {"mean": mean, "std": std, "cov": cov, "amp": amp, "colours": bank, "n_images": torch.tensor(len(x))}
    STATS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, STATS)
    return stats


def gen_gaussian(n: int, st: dict, gen: torch.Generator) -> torch.Tensor:
    z = torch.randn(n, 3, SIZE, SIZE, generator=gen, dtype=torch.float64)
    return st["mean"].view(1, 3, 1, 1) + st["std"].view(1, 3, 1, 1) * z


def gen_covgauss(n: int, st: dict, gen: torch.Generator) -> torch.Tensor:
    L = torch.linalg.cholesky(st["cov"])
    z = torch.randn(n, SIZE, SIZE, 3, generator=gen, dtype=torch.float64)
    return (z @ L.T).permute(0, 3, 1, 2) + st["mean"].view(1, 3, 1, 1)


def gen_spectrum(n: int, st: dict, gen: torch.Generator) -> torch.Tensor:
    """White noise, colour-mixed with the real channel covariance (so the channels correlate like real images), then
    each channel re-shaped to the train set's average amplitude spectrum."""
    L = torch.linalg.cholesky(st["cov"])
    w = torch.randn(n, SIZE, SIZE, 3, generator=gen, dtype=torch.float64)
    w = (w @ L.T).permute(0, 3, 1, 2)
    W = torch.fft.fft2(w)
    X = st["amp"].unsqueeze(0) * W / W.abs().clamp_min(1e-12)
    x = torch.fft.ifft2(X).real
    return x + st["mean"].view(1, 3, 1, 1)


def gen_lowres(n: int, st: dict, gen: torch.Generator, low: int = 8) -> torch.Tensor:
    z = torch.randn(n, 3, low, low, generator=gen, dtype=torch.float64)
    z = F.interpolate(z, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    z = z / z.std(dim=(2, 3), keepdim=True)  # upsampling shrinks the variance; restore the per-channel std
    return st["mean"].view(1, 3, 1, 1) + st["std"].view(1, 3, 1, 1) * z


def gen_deadleaves(n: int, st: dict, gen: torch.Generator, leaves: int = 300, r_min: float = 2.0,
                   r_max: float = 32.0) -> torch.Tensor:
    """Occluding ellipses with power-law radii (p(r) ∝ r^-3) and real pixel colours, painted back to front."""
    yy, xx = torch.meshgrid(torch.arange(SIZE, dtype=torch.float64), torch.arange(SIZE, dtype=torch.float64),
                            indexing="ij")
    out = st["mean"].view(1, 3, 1, 1).repeat(n, 1, SIZE, SIZE).clone()
    colours = st["colours"]
    for i in range(n):
        u = torch.rand(leaves, generator=gen, dtype=torch.float64)
        # inverse CDF of p(r) ∝ r^-3 on [r_min, r_max]
        r = (r_min ** -2 - u * (r_min ** -2 - r_max ** -2)) ** -0.5
        cx = torch.rand(leaves, generator=gen, dtype=torch.float64) * (SIZE + 2 * r_max) - r_max
        cy = torch.rand(leaves, generator=gen, dtype=torch.float64) * (SIZE + 2 * r_max) - r_max
        aspect = 0.5 + torch.rand(leaves, generator=gen, dtype=torch.float64)
        ang = torch.rand(leaves, generator=gen, dtype=torch.float64) * math.pi
        col = colours[torch.randint(len(colours), (leaves,), generator=gen)]
        for k in range(leaves):
            dx, dy = xx - cx[k], yy - cy[k]
            ex = dx * math.cos(ang[k]) + dy * math.sin(ang[k])
            ey = -dx * math.sin(ang[k]) + dy * math.cos(ang[k])
            mask = (ex / r[k]) ** 2 + (ey / (r[k] * aspect[k])) ** 2 <= 1
            out[i][:, mask] = col[k].view(3, 1)
    return out


GENERATORS = {"gaussian": gen_gaussian, "covgauss": gen_covgauss, "spectrum": gen_spectrum, "lowres": gen_lowres,
              "deadleaves": gen_deadleaves}


def write_set(out: Path, images01: torch.Tensor, perm: torch.Tensor, classes: list[str], meta: dict) -> None:
    """images01[perm[j]] becomes the j-th image in class-major order (n / C images per class)."""
    n = len(images01)
    per_class = n // len(classes)
    img_dir = out / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)
    rows = []
    u8 = (images01.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    for j, src in enumerate(perm.tolist()):
        cls = classes[j // per_class]
        name = f"init_{j:03d}_{cls}.png"
        Image.fromarray(u8[src]).save(img_dir / name)
        rows.append((name, cls))
    pd.DataFrame(rows, columns=["filename", "label"]).to_csv(img_dir / "labels.csv", index=False)
    (out / "meta.json").write_text(json.dumps({**meta, "perm": perm.tolist()}, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dist", choices=DISTS)
    src.add_argument("--from-candidate", type=Path, help="real images of an existing candidate dir, labels re-drawn")
    p.add_argument("--n", type=int, default=10, help="number of images (multiple of the class count)")
    p.add_argument("--seed", type=int, default=0, help="noise seed")
    p.add_argument("--perm-seed", type=int, default=0, help="class-assignment permutation seed")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    if args.from_candidate is not None:
        df = pd.read_csv(args.from_candidate / "labels.csv", dtype=str)
        images = torch.from_numpy(np.stack([np.asarray(Image.open(args.from_candidate / f).convert("RGB"))
                                            for f in df["filename"]])).permute(0, 3, 1, 2).double() / 255
        meta = {"source": str(args.from_candidate), "source_labels": df["label"].tolist()}
    else:
        if args.n % len(classes):
            p.error(f"--n must be a multiple of {len(classes)}")
        st = train_stats(root)
        images = GENERATORS[args.dist](args.n, st, torch.Generator().manual_seed(args.seed))
        meta = {"dist": args.dist, "seed": args.seed}
    perm = torch.randperm(len(images), generator=torch.Generator().manual_seed(args.perm_seed))
    write_set(args.out, images, perm, classes, {**meta, "perm_seed": args.perm_seed, "n": len(images)})
    clipped = ((images < 0) | (images > 1)).double().mean().item()
    print(json.dumps({"out": str(args.out), "n": len(images), "clipped_frac": round(clipped, 4), **meta}))


if __name__ == "__main__":
    main()
