"""Distil by matching the *sign pattern* of the evaluator's update to the one real data would produce.

The evaluator trains with AdamW for 5 steps at lr ≤ 3e-5; Adam's first step is lr·sign(g) per parameter and the
weights barely move, so what the synthetic set controls is (to first order) which sign each parameter's update
takes. Each outer step: pick a point θ_t on the synthetic set's own simulated trajectory (refreshed every
--traj-every steps), compute the real-data gradient g_r on a batch of real train images and the synthetic
gradient g_s (graph kept), and maximise the |g_r|-weighted agreement Σ w·tanh(g_s/τ)·sign(g_r), with τ a
fraction of each tensor's rms(g_s) so tanh ≈ sign but stays differentiable.

Same outputs as distill_dd2018.py (config.json, log.jsonl with sim_val_acc every --eval-every, images/, eval/),
so scripts/watch_official_eval.py works unchanged.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distill_dd2018 import init_images, load_candidate, load_split, save_candidate  # noqa: E402
from landcover import dd2018, selection  # noqa: E402
from landcover.evalset import data_root, evaluate_candidate  # noqa: E402


def real_grad(model, names, theta, x_u8, y, gen, chunk: int) -> list[torch.Tensor]:
    """Mean-CE gradient on real images under the evaluator's train augmentation."""
    leaf = [p.detach().requires_grad_(True) for p in theta]
    total = [torch.zeros_like(p) for p in theta]
    for pos in torch.arange(len(y), device=y.device).split(chunk):
        x = dd2018.train_view(x_u8[pos].float() / 255, dd2018.sample_aug(len(pos), gen))
        loss = F.cross_entropy(functional_call(model, dict(zip(names, leaf)), (x,)), y[pos], reduction="sum") / len(y)
        for acc, g in zip(total, torch.autograd.grad(loss, leaf)):
            acc += g
    return total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ipc", type=int, default=1)
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.01, help="Adam LR on pixels in [0, 1]")
    p.add_argument("--real-batch", type=int, default=256)
    p.add_argument("--real-chunk", type=int, default=64)
    p.add_argument("--tau-frac", type=float, default=0.5, help="τ = tau_frac · rms(g_s) per tensor")
    p.add_argument("--traj-every", type=int, default=10, help="refresh the synthetic trajectory every k steps")
    p.add_argument("--init", choices=["noise", "real", "typical"], default="typical")
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--no-final-eval", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2) + "\n")
    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, _ = load_split(root, "train", classes)
    val_u8, val_y, _ = load_split(root, "validation", classes)

    labels = torch.arange(len(classes)).repeat_interleave(args.ipc)
    gen = torch.Generator().manual_seed(args.seed)
    if args.init_from is not None:
        init01 = load_candidate(args.init_from, classes, labels)
    else:
        emb = selection.train_embeddings(root) if args.init == "typical" else None
        init01 = init_images(args, train_u8, train_y, len(classes), gen, emb)
    train_u8, train_y, val_u8, val_y, labels = (t.to(device) for t in (train_u8, train_y, val_u8, val_y, labels))
    images = init01.to(device).requires_grad_(True)

    model = dd2018.evaluator_init(len(classes)).to(device)
    model.requires_grad_(False)
    theta0 = {k: v.detach() for k, v in model.named_parameters()}
    names = list(theta0)
    batches = dd2018.evaluator_batches(len(labels))
    flat_steps = [idx for epoch in batches for idx in epoch]

    opt = torch.optim.Adam([images], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)
    aug_gen = torch.Generator(device=device).manual_seed(args.seed)
    real_gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    pick = random.Random(args.seed)
    log = (args.out / "log.jsonl").open("a")
    traj = None

    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):  # double backward support
        for it in range(args.iters + 1):
            record: dict = {"iter": it}
            if it % args.eval_every == 0 or it == args.iters:
                theta_T, _ = dd2018.train_forward(model, theta0, images.detach(), labels, aug_gen, batches, store=None)
                record["sim_val_acc"] = dd2018.accuracy(model, dict(zip(names, theta_T)), val_u8, val_y)
            if it % args.save_every == 0 or it == args.iters:
                save_candidate(args.out, images.detach(), labels.cpu(), classes, None)
            if it == args.iters:
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
                break

            t0 = time.time()
            if traj is None or it % args.traj_every == 0:
                _, traj = dd2018.train_forward(model, theta0, images.detach(), labels, aug_gen, batches, store="cpu")
            t = pick.randrange(len(flat_steps))
            theta_t = [x.to(device) for x in traj.states[t][0]]
            idx = traj.steps[t][2].to(device)

            real_idx = torch.randint(len(train_y), (args.real_batch,), device=device, generator=real_gen)
            g_r = real_grad(model, names, theta_t, train_u8[real_idx], train_y[real_idx], real_gen, args.real_chunk)
            leaf = [p.detach().requires_grad_(True) for p in theta_t]
            x = dd2018.train_view(images[idx], dd2018.sample_aug(len(idx), aug_gen))
            syn_loss = F.cross_entropy(functional_call(model, dict(zip(names, leaf)), (x,)), labels[idx])
            g_s = torch.autograd.grad(syn_loss, leaf, create_graph=True)

            w_total = sum(g.abs().sum() for g in g_r)
            match, agree = 0.0, 0.0
            for gs, gr in zip(g_s, g_r):
                tau = args.tau_frac * gs.detach().pow(2).mean().sqrt().clamp_min(1e-20)
                w = gr.abs() / w_total
                match = match + (w * torch.tanh(gs / tau) * gr.sign()).sum()
                agree += (w * (gs.detach().sign() == gr.sign())).sum().item()
            opt.zero_grad(set_to_none=True)
            (-match).backward()
            grad_norm = images.grad.norm().item()
            if not np.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite image gradient at iter {it}")
            opt.step()
            sched.step()
            with torch.no_grad():
                images.clamp_(0, 1)
            del g_s, leaf, theta_t, g_r
            record |= {"match": round(match.item(), 5), "sign_agree_w": round(agree, 5), "t": t,
                       "grad_norm": grad_norm, "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 2),
                       "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if it % 10 == 0:
                print(json.dumps(record), flush=True)

    if not args.no_final_eval:
        result = evaluate_candidate(args.out / "images", args.out / "eval")
        print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
