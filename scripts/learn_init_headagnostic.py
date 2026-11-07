"""Head-agnostic init (old arm 3): pretrain an init set so the backbone change it induces does not depend on which
random classifier head the evaluator starts from, nor on which class each image is labelled with.

  learn_init_headagnostic.py --init DIR --out DIR [--iters 300 --draws 2 --probe 128 --lr 0.01 --device cuda]

Per outer step, for d = 1 … D: draw a fresh head h_d (nn.Linear default init, `dd2018.random_head`) and a random class
permutation π_d; run the evaluator's 5-step AdamW training (`dd2018.train_forward`, n ≤ 32 → one batch per epoch) on
the init images with labels π_d(slot class) → θ_T^d. Feature shift on a fixed probe of real TRAIN images (eval view,
pre-head features): Δf_d = f(θ_T^d) − f(θ0). Loss = (1/D) Σ_d ‖Δf_d − mean_d Δf‖² / (‖mean_d Δf‖² + ε): the share of
the shift that depends on (head, labels), scale-free so "no shift at all" is not a minimum. Gradients: dL/dΔf_d in
closed form via autograd on the small feature tensors, pulled into θ_T^d by a chunked VJP through the backbone, then
into the pixels by `dd2018.train_backward`. Inner AdamW ε anneals 1e-3 → 1e-8 over 90 % of --iters (as the distiller).
Labels are not used for the objective beyond the random permutations; the saved set keeps the --init class-major
labels.csv unchanged. No validation or test data is touched. Logged: loss, mean pairwise cosine between the draws'
shifts (1 = identical shift for every head/permutation), mean shift norm.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover import dd2018  # noqa: E402
from landcover.evalset import data_root  # noqa: E402


def features(model, names, theta, probe01, feats, chunk, grad: bool) -> torch.Tensor:
    out = []
    for x in probe01.split(chunk):
        with torch.set_grad_enabled(grad):
            functional_call(model, dict(zip(names, theta)), (dd2018.eval_view(x),))
        out.append(feats["f"])
    return torch.cat(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", type=Path, required=True, help="start set dir (images/labels.csv + PNGs)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--draws", type=int, default=2, help="(head, permutation) draws per outer step, D ≥ 2")
    p.add_argument("--probe", type=int, default=128, help="real train images in the fixed feature probe")
    p.add_argument("--lr", type=float, default=0.01, help="Adam step in [0, 1] pixel units")
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.draws < 2:
        p.error("--draws must be ≥ 2 (the loss is a variance across draws)")

    device = torch.device(args.device)
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    img_dir = args.init / "images" if (args.init / "images").exists() else args.init
    df = pd.read_csv(img_dir / "labels.csv", dtype=str)
    x0 = torch.from_numpy(np.stack([np.asarray(Image.open(img_dir / f).convert("RGB")) for f in df["filename"]]))
    x0 = (x0.permute(0, 3, 1, 2).float() / 255).to(device)
    slot = torch.tensor([classes.index(c) for c in df["label"]], device=device)
    n = len(x0)
    if n > 32:
        raise ValueError(f"{n} images: the one-batch-per-epoch unroll assumes n ≤ 32")

    gen = torch.Generator().manual_seed(args.seed)
    train = pd.read_csv(root / "train.csv", dtype=str)
    pick = torch.randperm(len(train), generator=gen)[:args.probe].tolist()
    probe = torch.from_numpy(np.stack([np.asarray(Image.open(root / "train" / train["filename"][i]).convert("RGB"))
                                       for i in pick])).permute(0, 3, 1, 2).float().div(255).to(device)

    model = dd2018.evaluator_init(len(classes)).to(device)
    model.requires_grad_(False)
    names = [k for k, _ in model.named_parameters()]
    theta0 = {k: v.detach() for k, v in model.named_parameters()}
    feats: dict[str, torch.Tensor] = {}
    model.heads.register_forward_hook(lambda m, i, o: feats.__setitem__("f", i[0]))
    f0 = features(model, names, [theta0[k] for k in names], probe, feats, args.chunk, grad=False).detach()
    batches = dd2018.evaluator_batches(n)

    torch.backends.cuda.enable_flash_sdp(False)  # the unroll's backward is a double backward: math SDPA only,
    torch.backends.cuda.enable_mem_efficient_sdp(False)  # as the distiller's sdpa_kernel(SDPBackend.MATH)
    pixels = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([pixels], lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "log.jsonl", "w")
    t0 = time.time()
    rec: dict = {}
    anneal = max(1, int(0.9 * args.iters))
    for it in range(args.iters + 1):
        eps = math.exp(math.log(1e-3) + min(it / anneal, 1.0) * (math.log(dd2018.EPS) - math.log(1e-3)))
        x = dd2018.quantize_ste(pixels.clamp(0, 1)).detach()
        runs = []
        for _ in range(args.draws):
            head = dd2018.random_head(theta0["heads.head.weight"].shape, gen, device)
            perm = torch.randperm(len(classes), generator=gen).to(device)
            labels = perm[slot]
            augs = torch.stack([dd2018.sample_aug(n, gen) for _ in range(dd2018.EPOCHS)])  # fresh crops/flips per draw
            theta_T, traj = dd2018.train_forward(model, theta0 | head, x, labels, gen, batches, chunk=args.chunk,
                                                 store="cpu", eps=eps, aug_table=augs)
            df_d = features(model, names, theta_T, probe, feats, args.chunk, grad=False).detach() - f0
            runs.append((labels, theta_T, traj, df_d))
        shifts = [r[3].requires_grad_(True) for r in runs]
        mean = torch.stack(shifts).mean(0)
        spread = sum((s - mean).pow(2).sum() for s in shifts) / args.draws
        loss = spread / (mean.pow(2).sum() + 1e-12)
        cot = torch.autograd.grad(loss, shifts)
        if it % args.log_every == 0 or it == args.iters:
            with torch.no_grad():
                flat = [s.flatten() for s in shifts]
                cos = [F.cosine_similarity(flat[i], flat[j], dim=0).item()
                       for i in range(len(flat)) for j in range(i + 1, len(flat))]
            rec = {"iter": it, "loss": round(loss.item(), 5), "mean_pair_cos": round(float(np.mean(cos)), 4),
                   "shift_norm": round(float(np.mean([s.norm().item() / math.sqrt(args.probe) for s in shifts])), 5),
                   "eps": eps, "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if it == args.iters:
            break
        dpix = torch.zeros_like(pixels)
        for (labels, theta_T, traj, _), g in zip(runs, cot):
            leaf = [t.detach().requires_grad_(True) for t in theta_T]
            dtheta = [torch.zeros_like(t) for t in leaf]
            for xs, gs in zip(probe.split(args.chunk), g.split(args.chunk)):
                functional_call(model, dict(zip(names, leaf)), (dd2018.eval_view(xs),))
                for acc, d in zip(dtheta, torch.autograd.grad(feats["f"], leaf, gs, allow_unused=True)):
                    if d is not None:
                        acc += d
            dimg, _ = dd2018.train_backward(model, traj, x, labels, dtheta, chunk=args.chunk)
            dpix += dimg
            del traj, leaf, dtheta
        opt.zero_grad()
        pixels.grad = dpix  # straight-through: the quantised view's gradient is applied to the float pixels
        opt.step()
        with torch.no_grad():
            pixels.clamp_(0, 1)

    out_img = args.out / "images"
    if out_img.exists():
        shutil.rmtree(out_img)
    out_img.mkdir(parents=True)
    u8 = (pixels.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    for name, img in zip(df["filename"], u8):
        Image.fromarray(img).save(out_img / name)
    shutil.copy(img_dir / "labels.csv", out_img / "labels.csv")
    meta_src = args.init / "meta.json"
    meta = json.loads(meta_src.read_text()) if meta_src.exists() else {}
    meta["headagnostic"] = vars(args) | {"init": str(args.init), "out": str(args.out), "final": rec}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(json.dumps({"out": str(args.out), **rec,
                      "pixel_change_l2": (pixels.detach() - x0).pow(2).mean().sqrt().item()}))


if __name__ == "__main__":
    main()
