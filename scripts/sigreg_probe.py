"""Does the feature-space spread of a distilled set predict its robustness to the evaluator seed? (CPU diagnostic)

For every run with a seed sweep (eval_seed{0,1,2}/history.json), embed its scored images (`<run>/images`) with the
pretrained evaluator backbone θ0 under --augs random train-view crops/flips, L2-normalise, ZCA-whiten with the
real-train statistics, and compute:
  sigreg      — SIGReg distance of the whole set to N(0, I) (isotropic spread in the real-whitened space)
  d_real      — sliced CF distance between the set and all of train (does the set cover the real distribution?)
  d_class     — mean over classes of the sliced CF distance between that class's images and its real images
  mean_cos    — mean off-diagonal cosine between the set's class means (raw features; lower = more separated)
  nc_acc      — nearest real-class-centre accuracy of the augmented views (are the images recognisable at θ0?)
Then Spearman rank correlation of each against the seed-0–2 mean and the seed-42 score.

Real features come from the overview cache (torchvision eval transform at θ0); the set's features use
dd2018.train_view — a small preprocessing mismatch, identical for every set, so it does not affect the ranking.
Train images only; no validation/test pixels are read. Writes --out (JSON) and prints a table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover import dd2018, selection, sigreg  # noqa: E402
from landcover.evalset import REPO, data_root  # noqa: E402

RUNS = REPO / "outputs" / "runs"


def spearman(a: list[float], b: list[float], n_perm: int = 10000) -> tuple[float, float]:
    """Spearman ρ (Pearson on ranks, no ties expected) and a two-sided permutation p-value."""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    rng = np.random.default_rng(0)
    null = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(n_perm)])
    return rho, float((np.abs(null) >= abs(rho)).mean())


def best_val(history: Path) -> float:
    return max(e["validation_accuracy"] for e in json.loads(history.read_text())) * 100


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--augs", type=int, default=16, help="random train-view draws per image")
    p.add_argument("--proj", type=int, default=512, help="random projection directions")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out", type=Path, default=REPO / "outputs" / "sigreg_probe" / "probe.json")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_y = torch.tensor([classes.index(c) for c in pd.read_csv(root / "train.csv", dtype=str)["label"]])
    real = torch.from_numpy(selection.train_embeddings(root))  # (N, 768), L2-normalised θ0 CLS
    whiten = sigreg.Whitener(real)
    real_w = whiten(real)
    centres = F.normalize(torch.stack([real[train_y == c].mean(0) for c in range(len(classes))]), dim=1)
    gen = torch.Generator().manual_seed(0)
    dirs = sigreg.random_directions(real.shape[1], args.proj, gen, torch.device("cpu"))
    real_sub = real_w[torch.randperm(len(real_w), generator=gen)[:4000]]

    model = dd2018.evaluator_init(len(classes)).eval()
    feats: dict[str, torch.Tensor] = {}
    model.heads.register_forward_hook(lambda m, i, o: feats.__setitem__("f", i[0]))

    rows = []
    names = sorted(d.parent.parent.name for d in RUNS.glob("*/eval_seed2/history.json"))
    for name in names:
        run = RUNS / name
        df = pd.read_csv(run / "images" / "labels.csv", dtype=str)
        x01 = torch.from_numpy(np.stack([np.asarray(Image.open(run / "images" / f).convert("RGB"))
                                         for f in df["filename"]])).permute(0, 3, 1, 2).float() / 255
        y = torch.tensor([classes.index(c) for c in df["label"]])
        xs = x01.repeat(args.augs, 1, 1, 1)
        ys = y.repeat(args.augs)
        with torch.no_grad():
            f = []
            for i in range(0, len(xs), 32):
                model(dd2018.train_view(xs[i:i + 32], dd2018.sample_aug(len(xs[i:i + 32]), gen)))
                f.append(feats["f"])
            f = F.normalize(torch.cat(f), dim=1)
        fw = whiten(f)
        means = F.normalize(torch.stack([f[ys == c].mean(0) for c in range(len(classes))]), dim=1)
        cos = means @ means.T
        seeds = [best_val(run / f"eval_seed{s}" / "history.json") for s in (0, 1, 2)]
        s42 = run / "eval" / "history.json"
        row = {"run": name, "n": len(y),
               "sigreg": sigreg.sigreg(fw, dirs).item(),
               "d_real": sigreg.sliced_cf_distance(fw, real_sub, dirs).item(),
               "d_class": float(np.mean([sigreg.sliced_cf_distance(fw[ys == c], real_w[train_y == c][:2000], dirs).item()
                                         for c in range(len(classes))])),
               "mean_cos": ((cos.sum() - cos.diagonal().sum()) / (len(classes) * (len(classes) - 1))).item(),
               "nc_acc": ((f @ centres.T).argmax(1) == ys).float().mean().item() * 100,
               "seed42": best_val(s42) if s42.exists() else float("nan"),
               "seeds012": float(np.mean(seeds)), "seeds": seeds}
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    metrics = ["sigreg", "d_real", "d_class", "mean_cos", "nc_acc"]
    corr = {}
    for target in ("seeds012", "seed42"):
        ok = [r for r in rows if np.isfinite(r[target])]
        corr[target] = {}
        for m in metrics:
            rho, pval = spearman([r[m] for r in ok], [r[target] for r in ok])
            corr[target][m] = {"rho": round(rho, 3), "p": round(pval, 3), "n": len(ok)}
    print(json.dumps(corr, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "spearman": corr, "augs": args.augs, "proj": args.proj}, indent=1) + "\n")


if __name__ == "__main__":
    main()
