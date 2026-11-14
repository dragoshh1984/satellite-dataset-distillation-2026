"""Fidelity of the distiller's simulated CNN evaluator (`--bpool-arch`) against the real one.

For each set: validation accuracy of the simulated run (src/landcover/cnn_branch.py, K draws of head + crops) next to
the real recipe (scripts/eval_cross_arch.py --archs <arch>, seeds 0–2, best and last epoch). If the simulator ranks sets
like the real evaluator, its image gradient points somewhere the real evaluator cares about.

  uv run python scripts/bpool_fidelity.py --arch resnet34 --lr 1e-3 --sets none__real10 gvardiol_v11 ...
Real results are read from outputs/cross_arch_bpool/<set>_<arch>_lr<lr>/ (run eval_cross_arch.py first; see --print-cmds).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from landcover import cnn_branch, dd2018  # noqa: E402

OUT = REPO / "outputs" / "cross_arch_bpool"


def eval_data(name: str) -> Path:
    for line in (REPO / "outputs/cross_arch/sets.tsv").read_text().splitlines():
        n, path = line.split("\t")
        if n == name:
            return REPO / path
    raise KeyError(f"{name} not in outputs/cross_arch/sets.tsv")


def load(root: Path, split: str, classes: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    df = pd.read_csv(root / f"{split}.csv", dtype=str)
    x = np.stack([np.asarray(Image.open(root / split / f).convert("RGB")) for f in df["filename"]])
    if x.shape[1:] != (64, 64, 3):
        raise ValueError(f"{root}/{split}: unexpected image shape {x.shape}")
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.tensor([classes.index(c) for c in df["label"]])


def real_scores(name: str, arch: str, lr: str) -> tuple[list[float], list[float]]:
    best, last = [], []
    for s in range(3):
        f = OUT / f"{name}_{arch}_lr{lr}" / f"{arch}_s{s}.json"
        if not f.exists():
            return [], []
        h = json.loads(f.read_text())["history"]
        best.append(max(e["validation_accuracy"] for e in h) * 100)
        last.append(h[-1]["validation_accuracy"] * 100)
    return best, last


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", default="resnet34")
    p.add_argument("--lr", default="1e-3")
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--print-cmds", action="store_true", help="print the eval_cross_arch commands for the real side")
    args = p.parse_args()
    if args.print_cmds:
        for n in args.sets:
            print(f"uv run python scripts/eval_cross_arch.py --data {eval_data(n).relative_to(REPO)} "
                  f"--name {n}_{args.arch}_lr{args.lr} --archs {args.arch} --lr-override {args.arch}={args.lr} "
                  f"--out-root {OUT.relative_to(REPO)}")
        return
    device = torch.device("cuda")
    rows = []
    for n in args.sets:
        root = eval_data(n)
        classes = json.loads((root / "classes.json").read_text())
        tr_x, tr_y = load(root, "train", classes)
        va_x, va_y = load(root, "validation", classes)
        imgs, labs = (tr_x.float() / 255).to(device), tr_y.to(device)
        branch = cnn_branch.CNNBranch(args.arch, len(classes), float(args.lr), device, seed=0)
        gen = torch.Generator(device=device).manual_seed(0)
        batches = dd2018.evaluator_batches(len(labs))
        sim = [branch.sim_accuracy(imgs, labs, batches, gen, va_x.to(device), va_y.to(device)) * 100
               for _ in range(args.draws)]
        best, last = real_scores(n, args.arch, args.lr)
        rows.append((n, np.mean(sim), np.std(sim), np.mean(best) if best else np.nan, np.mean(last) if last else np.nan))
        print(f"{n}: sim {np.mean(sim):.1f} ± {np.std(sim):.1f} | real best {rows[-1][3]:.1f} last {rows[-1][4]:.1f}",
              flush=True)
    r = np.array([x[1:] for x in rows], dtype=float)
    ok = ~np.isnan(r[:, 2])
    if ok.sum() >= 3:
        from scipy.stats import spearmanr
        print(f"Spearman sim vs real-best: {spearmanr(r[ok, 0], r[ok, 2]).statistic:.2f}, "
              f"sim vs real-last: {spearmanr(r[ok, 0], r[ok, 3]).statistic:.2f} (n = {ok.sum()})")


if __name__ == "__main__":
    main()
