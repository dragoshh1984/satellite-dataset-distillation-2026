"""Does "looking like real data" (in DINOv2 feature space) predict robustness? Free check before a DINO prior.

For every set in outputs/cross_arch/sets.tsv: DINOv2-B/14 (reg4, ImageNet-style preprocessing, 64→224 bilinear) CLS
features of its train images, compared with the real train images of the same class:
  nn   = mean over images of the cosine distance to the nearest same-class real image   (option 1, nearest neighbour)
  cent = mean cosine distance to the same-class real centroid                           (the "cluster" pull)
  mmd  = per-class RBF-MMD² between the set's and real features, mean over classes       (option 3, distribution)
Then Spearman rank correlation of each with ViT / panel / RN50 / aug means from docs/LEADERBOARD.md's source files,
over all sets and over noise-init sets only (init is a confounder: real-init sets are close to real by construction).

  uv run python scripts/dino_realism.py   → outputs/dino_realism/table.csv + printed summary
Real features are cached in outputs/dino_realism/cache/. Uses train/ only (never test).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from landcover.evalset import data_root  # noqa: E402

import build_leaderboard as lb  # noqa: E402

OUT = REPO / "outputs" / "dino_realism"
HUB = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_dir(root: Path, split: str, classes: list[str]) -> tuple[torch.Tensor, np.ndarray]:
    df = pd.read_csv(root / f"{split}.csv", dtype=str)
    x = np.stack([np.asarray(Image.open(root / split / f).convert("RGB")) for f in df["filename"]])
    if x.shape[1:] != (64, 64, 3):
        raise ValueError(f"{root}/{split}: unexpected shape {x.shape}")
    return torch.from_numpy(x).permute(0, 3, 1, 2), np.array([classes.index(c) for c in df["label"]])


@torch.no_grad()
def features(model: torch.nn.Module, u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = []
    for i in range(0, len(u8), 256):
        x = u8[i:i + 256].float().div(255)
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False, antialias=True)
        out.append(F.normalize(model(((x - MEAN) / STD).to(device)).float(), dim=1).cpu())
    return torch.cat(out)


def mmd2(a: torch.Tensor, b: torch.Tensor) -> float:
    """Biased RBF-MMD² with the median-heuristic bandwidth on the pooled sample."""
    z = torch.cat([a, b])
    d = torch.cdist(z, z).pow(2)
    sigma2 = d[d > 0].median()
    k = torch.exp(-d / sigma2)
    n = len(a)
    return float(k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean())


def main() -> None:
    device = torch.device("cuda")
    model = torch.hub.load(str(HUB), "dinov2_vitb14_reg", source="local").to(device).eval()
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "cache" / "train_dinov2_vitb14_reg.pt"
    if cache.exists():
        real_f, real_y = torch.load(cache)
    else:
        u8, y = load_dir(root, "train", classes)
        real_f, real_y = features(model, u8, device), torch.from_numpy(y)
        cache.parent.mkdir(exist_ok=True)
        torch.save((real_f, real_y), cache)
    centroids = F.normalize(torch.stack([real_f[real_y == c].mean(0) for c in range(len(classes))]), dim=1)
    gen = torch.Generator().manual_seed(0)
    real_sub = {c: real_f[real_y == c][torch.randperm(int((real_y == c).sum()), generator=gen)[:500]]
                for c in range(len(classes))}
    rows = []
    for line in lb.SETS_TSV.read_text().splitlines():
        name, path = line.split("\t")
        u8, y = load_dir(REPO / path, "train", classes)
        f = features(model, u8, device)
        nn_d = np.mean([1 - (real_f[real_y == c] @ f[i]).max().item() for i, c in enumerate(y)])
        cent_d = np.mean([1 - (centroids[c] @ f[i]).item() for i, c in enumerate(y)])
        mmd = np.mean([mmd2(f[y == c], real_sub[c]) for c in np.unique(y)])
        r = lb.row(name)
        rows.append({"set": name, "noise_init": ("noise" in name or "gauss" in name or name in
                                                 ("gvardiol_v11",)), "n_images": len(y), "nn": nn_d,
                     "cent": cent_d, "mmd": mmd, **{k: r[k] for k in ("vit", "panel", "resnet50", "aug")}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "table.csv", index=False)
    print(df.round(3).to_string(index=False))
    for subset, d in (("all sets", df), ("noise-init only", df[df.noise_init])):
        d = d.dropna(subset=["panel"])
        print(f"\nSpearman ρ, {subset} (n = {len(d)}); negative = closer to real ⇒ higher score")
        for m in ("nn", "cent", "mmd"):
            cells = []
            for y in ("vit", "panel", "resnet50", "aug"):
                res = spearmanr(d[m], d[y])
                cells.append(f"{y} {res.statistic:+.2f} (p {res.pvalue:.2f})")
            print(f"  {m:5s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
