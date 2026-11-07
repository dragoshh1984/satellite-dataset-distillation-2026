"""Best weights the evaluator's 5 steps can reach, found directly (box oracle).

Under the evaluator's schedule AdamW moves each weight at most about B = Σ_t lr_t from θ0 (the
`tm_ceiling.py` probe measured our distilled sets at that limit on ~46% of weights). This script skips
images entirely: it optimises θ = θ0 + δ with |δ| ≤ mult·B per weight to minimise real-train
cross-entropy (train augmentation), projecting after every step, and reports train/val accuracy.

It is an approximate upper bound on any 5-step synthetic set: real AdamW trajectories cannot reach
every point of the box, and the optimiser here may not find the box optimum. The result is saved in
baseline.py checkpoint format so `distill_dd2018.py --tm-expert` can use it as a reachable target.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill_dd2018 import load_split  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import data_root  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="directory: log.jsonl + box_oracle.pt")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--box-mult", type=float, default=1.0)
    p.add_argument("--lr-frac", type=float, default=0.05, help="Adam LR on δ as a fraction of the box radius")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, _ = load_split(root, "train", classes)
    val_u8, val_y, _ = load_split(root, "validation", classes)
    val_u8, val_y = val_u8.to(device), val_y.to(device)
    probe = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(args.seed + 1))[:4096]
    probe_u8, probe_y = train_u8[probe].to(device), train_y[probe].to(device)

    model = dd2018.evaluator_init(len(classes)).to(device)
    model.requires_grad_(False)
    names = [k for k, _ in model.named_parameters()]
    theta0 = {k: v.detach().clone() for k, v in model.named_parameters()}
    radius = args.box_mult * sum(dd2018.inner_lrs())
    delta = {k: torch.zeros_like(v, requires_grad=True) for k, v in theta0.items()}
    opt = torch.optim.Adam(delta.values(), lr=args.lr_frac * radius)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    cpu_gen = torch.Generator().manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.jsonl").open("w")
    params = lambda: {k: theta0[k] + delta[k] for k in names}
    best = (-1.0, None)

    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            with torch.no_grad():
                cur = {k: v.detach() for k, v in params().items()}
                row = {"step": step, "train_acc": dd2018.accuracy(model, cur, probe_u8, probe_y),
                       "val_acc": dd2018.accuracy(model, cur, val_u8, val_y),
                       "frac_at_box": (torch.cat([d.detach().abs().flatten() for d in delta.values()])
                                       > 0.9 * radius).float().mean().item()}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if row["train_acc"] > best[0]:  # select on train, never on validation
                best = (row["train_acc"], {k: v.cpu() for k, v in cur.items()})
        if step == args.steps:
            break
        idx = torch.randint(len(train_y), (args.batch,), generator=cpu_gen)
        opt.zero_grad(set_to_none=True)
        for chunk in idx.split(args.chunk):  # gradient accumulation keeps activations to one chunk
            x = dd2018.train_view(train_u8[chunk].to(device).float() / 255, dd2018.sample_aug(len(chunk), gen))
            (F.cross_entropy(functional_call(model, params(), (x,)), train_y[chunk].to(device), reduction="sum")
             / len(idx)).backward()
        opt.step()
        with torch.no_grad():
            for d in delta.values():
                d.clamp_(-radius, radius)

    torch.save({"model_state": best[1], "classes": classes, "box_mult": args.box_mult, "train_acc": best[0]},
               args.out / "box_oracle.pt")


if __name__ == "__main__":
    main()
