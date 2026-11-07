"""Distillation Correlation Score (DCS; "Hard Truths about Soft Labels", arXiv 2604.18811, Sec. 4) on our own sets.

DCS(L) = Spearman ρ between a distillation objective L(S) and the generalisation error of a model trained on S,
over a library of sets that differ in quality. Here the library is every 10-image snapshot the official
watcher scored (outputs/runs/*/snapshots/iter_k/images, error = 1 − official val acc), minus `dias`
(half of validation in its real pool, so its val acc is contaminated). ρ > 0 means a lower objective goes
with a better set, i.e. the objective is worth optimising.

Objectives (all on the evaluator's eval view of the 10 images, no augmentation):
- vit_stat: SRe2L's statistic-matching loss transplanted to the evaluator's own θ0 ViT-B/16 (no BatchNorm, so
  the per-channel mean / variance of every LayerNorm input over the set's tokens vs. the same statistics over
  --real-sample random train images; first LayerNorm × 10 as SRe2L's first BN). Σ_l ‖σ²_l − σ²_l,real‖₂ + ‖μ_l − μ_l,real‖₂.
- obs_ce: mean cross-entropy of the full-data observer (`saola`) on the true class — RDED's patch score.
- rn_ce, rn_bn, rn_sre2l: SRe2L's own recover objective (CE, BN term, CE + 1·BN) under a squeezed ResNet-18
  from sre2l.py (--rn-ckpt), on the 64×64 images.
Reported: ρ over all sets (with a 1,000-shuffle permutation p-value), and the mean within-run ρ over runs
with ≥ 5 snapshots (removes between-run differences such as recipe and step count).

Writes to --out: rows.csv (one row per set), dcs.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill_dd2018 import load_split  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import REPO, data_root  # noqa: E402
from sre2l import BNFeatureHook, tiny_resnet18  # noqa: E402

EXCLUDE = {"dias"}


class LNStats:
    """Per-channel mean / variance (over batch and tokens) of every LayerNorm input of a torchvision ViT."""

    def __init__(self, model: torch.nn.Module):
        self.lns = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
        self.stats: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.hooks = [m.register_forward_hook(self._hook) for m in self.lns]

    def _hook(self, module, inputs, output):
        x = inputs[0].float().flatten(0, 1)  # (batch·tokens, channels)
        self.stats.append((x.mean(0), x.var(0, unbiased=False)))

    def collect(self, model, x) -> list[tuple[torch.Tensor, torch.Tensor]]:
        self.stats = []
        with torch.no_grad():
            model(x)
        return self.stats


def library(min_n: int = 10) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(str(REPO / "outputs" / "runs" / "*" / "official.jsonl"))):
        run = Path(f).parent.name
        if run in EXCLUDE:
            continue
        for rec in (json.loads(line) for line in open(f) if line.strip()):
            snap = Path(f).parent / "snapshots" / f"iter_{rec['iter']:04d}" / "images"
            if rec.get("n") == min_n and (snap / "labels.csv").exists():
                rows.append({"run": run, "iter": rec["iter"], "val_acc": rec["val_acc"], "path": snap})
    return rows


def load_set(path: Path, classes: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    df = pd.read_csv(path / "labels.csv", dtype=str)
    x = np.stack([np.asarray(Image.open(path / f).convert("RGB")) for f in df["filename"]])
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255, torch.tensor([classes.index(c) for c in df["label"]])


def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--observer", type=Path, default=REPO / "outputs" / "runs" / "saola" / "best.pt")
    p.add_argument("--rn-ckpt", type=Path, default=None, help="squeeze/model.pt from sre2l.py")
    p.add_argument("--real-sample", type=int, default=4096)
    p.add_argument("--first-multiplier", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-sets", type=int, default=0, help="smoke tests only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                       for k, v in vars(args).items()}, indent=2) + "\n")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    sets = library()
    if args.limit_sets:
        sets = sets[:args.limit_sets]
    print(f"{len(sets)} sets from {len({s['run'] for s in sets})} runs", flush=True)

    vit = dd2018.evaluator_init(len(classes)).to(device).eval()
    ln = LNStats(vit)
    train_u8, train_y, _ = load_split(root, "train", classes)
    pick = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(args.seed))[:args.real_sample]
    sums = None
    for i in range(0, len(pick), 256):  # exact pooled mean / var over all sampled tokens
        x = dd2018.eval_view(train_u8[pick[i:i + 256]].float().to(device) / 255)
        st = ln.collect(vit, x)
        w = len(x)
        part = [(m * w, (v + m * m) * w) for m, v in st]
        sums = part if sums is None else [(a + c, b + d) for (a, b), (c, d) in zip(sums, part)]
    real = [(s1 / len(pick), s2 / len(pick) - (s1 / len(pick)) ** 2) for s1, s2 in sums]

    ckpt = torch.load(args.observer, map_location="cpu", weights_only=True)
    observer = dd2018.evaluator_init(len(classes)).to(device).eval()
    observer.load_state_dict(ckpt["model_state"])
    rn = None
    if args.rn_ckpt is not None:
        rck = torch.load(args.rn_ckpt, map_location="cpu", weights_only=True)
        rn = tiny_resnet18(len(classes))
        rn.load_state_dict(rck["model"])
        rn = rn.to(device).eval()
        rn_mean, rn_std = rck["mean"].to(device), rck["std"].to(device)
        bn_hooks = [BNFeatureHook(m) for m in rn.modules() if isinstance(m, torch.nn.BatchNorm2d)]

    rows = []
    for k, s in enumerate(sets):
        x01, y = load_set(s["path"], classes)
        x01, y = x01.to(device), y.to(device)
        view = dd2018.eval_view(x01)
        st = ln.collect(vit, view)
        w = [args.first_multiplier] + [1.0] * (len(st) - 1)
        vit_stat = sum(wi * (torch.norm(v - rv) + torch.norm(m - rm)) for wi, (m, v), (rm, rv) in zip(w, st, real))
        with torch.no_grad():
            obs_ce = F.cross_entropy(observer(view), y).item()
        row = {"run": s["run"], "iter": s["iter"], "val_acc": s["val_acc"], "vit_stat": vit_stat.item(), "obs_ce": obs_ce}
        if rn is not None:
            with torch.no_grad():
                logits = rn((x01 - rn_mean) / rn_std)
            bn = sum(h.r_feature * r for h, r in zip(bn_hooks, [10.0] + [1.0] * (len(bn_hooks) - 1))).item()
            ce = F.cross_entropy(logits, y).item()
            row.update({"rn_ce": ce, "rn_bn": bn, "rn_sre2l": ce + bn})
        rows.append(row)
        if k % 200 == 0:
            print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "rows.csv", index=False)

    err = 1 - df["val_acc"]
    rng = np.random.default_rng(args.seed)
    result = {"n_sets": len(df), "n_runs": int(df["run"].nunique()), "objectives": {}}
    for col in [c for c in df.columns if c not in ("run", "iter", "val_acc")]:
        rho = spearman(df[col], err)
        null = [spearman(pd.Series(rng.permutation(df[col].to_numpy())), err) for _ in range(1000)]
        within = [spearman(g[col], 1 - g["val_acc"]) for _, g in df.groupby("run") if len(g) >= 5]
        within = [r for r in within if not np.isnan(r)]
        result["objectives"][col] = {
            "dcs_all": round(rho, 4), "perm_p": float(np.mean(np.abs(null) >= abs(rho))),
            "dcs_within_run_mean": round(float(np.mean(within)), 4), "within_runs": len(within),
            "within_run_positive_frac": round(float(np.mean(np.array(within) > 0)), 3)}
    (args.out / "dcs.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
