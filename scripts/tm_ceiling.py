"""How much could trajectory matching gain at most? (ceiling probe, `palmer` gate)

Trajectory matching (MTT, Cazenavette et al. 2022) trains the synthetic set so that the evaluator's
weights after its 5 AdamW steps, θ_5, land close to an "expert" θ* reached by training on real data.
Under the evaluator's schedule each weight can move at most about B = Σ_t lr_t from θ0 (Adam's
per-step update is ≈ lr·sign(·) in magnitude), so the best any synthetic set can do on the matching
loss is the box projection θ0 + clip(θ* − θ0, −B, B). This script scores that projection on
validation for several experts:

- `real_M`: M AdamW steps (lr 3e-5, wd 0.05, batch 32, train augmentation) on real train images from
  the evaluator's exact init; within the first epoch the evaluator's LR is constant.
- `saola`: the full-data run (5 epochs through baseline.py, 98.7% val).

If the projections score well above our distilled 72.2%, matching a trajectory points the 5 steps
somewhere better than our current outer loss reaches; if they score below it, the matching target is
worse than what we already optimise. Also reports, for a distilled set, how its own θ_5 relates to
each expert (cosine of the displacement, matching loss).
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
from distill_dd2018 import load_candidate, load_split  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import data_root  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="JSONL of results")
    p.add_argument("--expert-steps", type=int, nargs="+", default=[5, 10, 25, 50, 100, 250, 591])
    p.add_argument("--saola", type=Path, default=Path("outputs/runs/saola/best.pt"))
    p.add_argument("--images", type=Path, default=Path("outputs/runs/odegaard_v3/images"),
                   help="distilled set whose θ_5 is compared with the experts")
    p.add_argument("--box-mult", type=float, nargs="+", default=[1.0, 2.0])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, _ = load_split(root, "train", classes)
    val_u8, val_y, _ = load_split(root, "validation", classes)
    val_u8, val_y = val_u8.to(device), val_y.to(device)

    model = dd2018.evaluator_init(len(classes)).to(device)
    names = [k for k, _ in model.named_parameters()]
    theta0 = {k: v.detach().clone() for k, v in model.named_parameters()}
    box = sum(dd2018.inner_lrs())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = args.out.open("w")

    def emit(row: dict) -> None:
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    emit({"what": "setup", "box_B": box, "lrs": dd2018.inner_lrs()})

    # Experts on real data, from the evaluator's init.
    experts: dict[str, dict[str, torch.Tensor]] = {}
    opt = torch.optim.AdamW(model.parameters(), lr=dd2018.BASE_LR, betas=dd2018.BETAS, eps=dd2018.EPS,
                            weight_decay=dd2018.WEIGHT_DECAY)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(args.seed))
    model.train()
    for step in range(1, max(args.expert_steps) + 1):
        idx = order[(step - 1) * 32:step * 32]
        x = dd2018.train_view(train_u8[idx].to(device).float() / 255, dd2018.sample_aug(len(idx), gen))
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), train_y[idx].to(device)).backward()
        opt.step()
        if step in args.expert_steps:
            experts[f"real_{step}"] = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    state = torch.load(args.saola, map_location="cpu", weights_only=True)["model_state"]
    experts["saola"] = {k: state[k].float() for k in names}

    # The distilled set's own θ_5 (exact evaluator ε, one augmentation draw).
    labels = torch.arange(len(classes), device=device)
    images = load_candidate(args.images, classes, labels.cpu()).to(device)
    model.requires_grad_(False)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        theta5, _ = dd2018.train_forward(model, theta0, images, labels, gen, dd2018.evaluator_batches(len(labels)),
                                         store=None)
    theta5 = dict(zip(names, theta5))
    d5 = torch.cat([(theta5[k] - theta0[k]).flatten() for k in names])
    emit({"what": "distilled", "images": str(args.images),
          "val_acc": dd2018.accuracy(model, theta5, val_u8, val_y),
          "frac_at_box": (d5.abs() > 0.9 * box).float().mean().item(), "max_abs_disp": d5.abs().max().item()})

    for name, ex in experts.items():
        de = torch.cat([(ex[k].to(device) - theta0[k]).flatten() for k in names])
        row = {"what": "expert", "expert": name,
               "val_acc": dd2018.accuracy(model, {k: ex[k].to(device) for k in names}, val_u8, val_y),
               "frac_beyond_box": (de.abs() > box).float().mean().item(),
               "cos_distilled": F.cosine_similarity(d5, de, dim=0).item(),
               "sign_agree_distilled": ((d5.sign() == de.sign()) & (de != 0)).float().mean().item(),
               "tm_loss_distilled": ((d5 - de).pow(2).sum() / de.pow(2).sum()).item()}
        for mult in args.box_mult:
            proj = {k: theta0[k] + (ex[k].to(device) - theta0[k]).clamp(-mult * box, mult * box) for k in names}
            row[f"proj_acc_x{mult:g}"] = dd2018.accuracy(model, proj, val_u8, val_y)
            dp = torch.cat([(proj[k] - theta0[k]).flatten() for k in names])
            row[f"proj_tm_loss_x{mult:g}"] = ((dp - de).pow(2).sum() / de.pow(2).sum()).item()
        emit(row)
    log.close()


if __name__ == "__main__":
    main()
