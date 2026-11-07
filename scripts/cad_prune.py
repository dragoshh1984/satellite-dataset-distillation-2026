"""CAD-Prune: compute-aware difficulty scores and the coreset they select ("Rethinking Dataset Distillation:
Hard Truths about Soft Labels", Dey, Sahdev et al., CVPR 2026, arXiv 2604.18811, Sec. 5, Eqs. 1–2).

Paper: train on the full dataset with the downstream compute budget and the same LR schedule; at every epoch
k score each sample with EL2N S(y|x, θ^k) = ‖softmax(f(x; θ^k)) − onehot(y)‖₂; U_k(x) = sample std of S over
J consecutive epochs k … k+J−1; CAD(x) = mean of U_k over the W windows k = K−J−W … K−J−1 (K = epochs).
Samples are ranked by CAD (highest = still being learned at that budget) and kept class-balanced.

Mapping onto the competition evaluator (downstream budget = baseline.py on n = 10 images: 5 epochs × one
AdamW step, batch 10, per-epoch cosine LR, from the fixed seed-42 θ0):
- compute-matched full-data run = that exact procedure, but each step's batch is 10 images drawn uniformly
  from the whole train split; train augmentation = the evaluator's (crop 0.75–1 + h/v flips);
- "epoch" k = state after k optimizer steps (θ0 … θ5), EL2N on the evaluator's eval view;
- J and W are scaled down from the paper's IN-1K values (J = 6, W = 2) because K = 5 here; defaults J = 3,
  W = 2 → windows {θ0, θ1, θ2} and {θ1, θ2, θ3};
- one run is very noisy (10 random images per step), so --runs independent runs are averaged (the paper uses
  one run; R = 1 is recoverable from scores.pt).

Writes to --out: scores.pt (el2n (runs, K+1, N) float16, cad (N,), filenames), log.jsonl,
selection/images + labels.csv (top --ipc per class by CAD; the coreset to evaluate), config.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill_dd2018 import load_split, save_candidate  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import data_root  # noqa: E402


@torch.no_grad()
def el2n(model, params: dict[str, torch.Tensor], u8: torch.Tensor, y: torch.Tensor, num_classes: int,
         device, bs: int = 512) -> torch.Tensor:
    out = []
    for i in range(0, len(y), bs):
        x = dd2018.eval_view(u8[i:i + bs].to(device).float() / 255)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = functional_call(model, params, (x,))
        p = F.softmax(logits.float(), dim=1)
        out.append((p - F.one_hot(y[i:i + bs].to(device), num_classes)).norm(dim=1).cpu())
    return torch.cat(out)


def compute_matched_runs(model, names: list[str], theta0: list[torch.Tensor], train_u8: torch.Tensor,
                         train_y: torch.Tensor, runs: int, batch: int, seed: int, chunk: int, device):
    """Yield (run, k, params) for θ0 … θK of each compute-matched run: the evaluator's K AdamW steps from θ0, each
    on --batch images drawn uniformly from the train split, with the evaluator's train augmentation."""
    lrs = dd2018.inner_lrs()
    gen = torch.Generator().manual_seed(seed)
    aug_gen = torch.Generator(device=device).manual_seed(seed)
    for r in range(runs):
        draw = torch.randint(len(train_y), (dd2018.EPOCHS * batch,), generator=gen)
        imgs01 = (train_u8[draw].float() / 255).to(device)
        labs = train_y[draw].to(device)
        state = (theta0, [torch.zeros_like(p) for p in theta0], [torch.zeros_like(p) for p in theta0])
        yield r, 0, dict(zip(names, state[0]))
        for e in range(dd2018.EPOCHS):
            idx = torch.arange(e * batch, (e + 1) * batch, device=device)
            aug = dd2018.sample_aug(len(idx), aug_gen)
            grads = dd2018.batch_grad(model, names, state[0], imgs01, labs, idx, aug, chunk)
            with torch.no_grad():
                state = dd2018.adamw_update(state, grads, e + 1, lrs[e])
            yield r, e + 1, dict(zip(names, state[0]))


def cad_from_el2n(el2n_scores: torch.Tensor, J: int, W: int) -> torch.Tensor:
    """el2n (runs, K+1, N) for checkpoints θ0…θK → CAD (N,), averaged over runs (paper Eqs. 1–2)."""
    K = el2n_scores.shape[1] - 1
    ks = range(K - J - W, K - J)
    if min(ks) < 0:
        raise ValueError(f"K = {K} checkpoints cannot hold W = {W} windows of J = {J}")
    u = torch.stack([el2n_scores[:, k:k + J].float().std(dim=1, unbiased=True) for k in ks])  # (W, runs, N)
    return u.mean(0).mean(0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("--batch", type=int, default=10, help="images per step of the compute-matched run (n of the set)")
    p.add_argument("--J", type=int, default=3)
    p.add_argument("--W", type=int, default=2)
    p.add_argument("--ipc", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--limit-train", type=int, default=0, help="smoke tests only: score the first N train images")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                       for k, v in vars(args).items()}, indent=2) + "\n")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, names_ = load_split(root, "train", classes)
    if args.limit_train:
        train_u8, train_y, names_ = train_u8[:args.limit_train], train_y[:args.limit_train], names_[:args.limit_train]
    n_cls = len(classes)

    model = dd2018.evaluator_init(n_cls).to(device)
    model.requires_grad_(False)
    names = [k for k, _ in model.named_parameters()]
    theta0 = [p.detach().clone() for _, p in model.named_parameters()]
    scores = torch.empty(args.runs, dd2018.EPOCHS + 1, len(train_y), dtype=torch.float16)
    log = (args.out / "log.jsonl").open("w")
    t0 = time.time()
    for r, k, params in compute_matched_runs(model, names, theta0, train_u8, train_y, args.runs, args.batch,
                                             args.seed, args.chunk, device):
        scores[r, k] = el2n(model, params, train_u8, train_y, n_cls, device).half()
        if k < dd2018.EPOCHS:
            continue
        rec = {"run": r, "mean_el2n": [round(scores[r, k].float().mean().item(), 4) for k in range(scores.shape[1])],
               "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        t0 = time.time()

    cad = cad_from_el2n(scores, args.J, args.W)
    torch.save({"el2n": scores, "cad": cad, "filenames": names_, "labels": train_y}, args.out / "scores.pt")
    picks = torch.cat([torch.nonzero(train_y == c).flatten()[cad[train_y == c].argsort(descending=True)[:args.ipc]]
                       for c in range(n_cls)])
    save_candidate(args.out / "selection", train_u8[picks].float() / 255, train_y[picks], classes)
    sel = {"picked": [names_[i] for i in picks.tolist()], "cad": [round(cad[i].item(), 5) for i in picks.tolist()],
           "cad_class_median": [round(cad[train_y == c].median().item(), 5) for c in range(n_cls)]}
    (args.out / "selection.json").write_text(json.dumps(sel, indent=2) + "\n")
    print(json.dumps(sel), flush=True)


if __name__ == "__main__":
    main()
