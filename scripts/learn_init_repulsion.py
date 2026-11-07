"""Arm 2 of the class-free-init campaign: make the images of an init set mutually distinct ("repulsion only").

  learn_init_repulsion.py --init DIR --out DIR [--iters 300 --lr 0.01 --views 2 --tau 0.1]

NT-Xent (SimCLR) loss on the frozen evaluator backbone's pre-head features (ViT-B/16 IMAGENET1K_V1, θ0): for each
image, --views random train-view crops/flips are the positives; every view of every other image is a negative. No
labels and no real images are used; the class assignment (labels.csv) is copied from --init unchanged. Pixels are
optimised in [0, 1] with Adam and quantised to uint8 levels through a straight-through estimator so the saved PNGs are
what was optimised. Logs loss and the mean off-diagonal cosine between per-image mean features to log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover import dd2018  # noqa: E402


def nt_xent(f: torch.Tensor, image_id: torch.Tensor, tau: float) -> torch.Tensor:
    """f: (V, D) L2-normalised view features; image_id: (V,) which image each view came from."""
    sim = f @ f.T / tau
    same_view = torch.eye(len(f), dtype=torch.bool, device=f.device)
    sim = sim.masked_fill(same_view, float("-inf"))
    pos = (image_id[:, None] == image_id[None, :]) & ~same_view
    log_den = torch.logsumexp(sim, dim=1, keepdim=True)
    return -((sim - log_den)[pos]).mean()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", type=Path, required=True, help="init set dir (images/labels.csv + PNGs, or the images dir)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.01, help="Adam step in [0, 1] pixel units")
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    img_dir = args.init / "images" if (args.init / "images").exists() else args.init
    df = pd.read_csv(img_dir / "labels.csv", dtype=str)
    x0 = torch.from_numpy(np.stack([np.asarray(Image.open(img_dir / f).convert("RGB")) for f in df["filename"]]))
    x0 = x0.permute(0, 3, 1, 2).float() / 255
    n = len(x0)
    device = torch.device(args.device)

    model = dd2018.evaluator_init(len(set(df["label"]))).to(device).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    feats: dict[str, torch.Tensor] = {}
    model.heads.register_forward_hook(lambda m, i, o: feats.__setitem__("f", i[0]))

    pixels = x0.clone().to(device).requires_grad_(True)
    opt = torch.optim.Adam([pixels], lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)
    image_id = torch.arange(n, device=device).repeat(args.views)

    out_img = args.out / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "log.jsonl", "w")
    t0 = time.time()
    for it in range(args.iters + 1):
        x = dd2018.quantize_ste(pixels.clamp(0, 1))
        views = dd2018.train_view(x.repeat(args.views, 1, 1, 1), dd2018.sample_aug(n * args.views, gen).to(device))
        model(views)
        f = F.normalize(feats["f"], dim=1)
        loss = nt_xent(f, image_id, args.tau)
        with torch.no_grad():
            means = F.normalize(torch.stack([f[image_id == i].mean(0) for i in range(n)]), dim=1)
            cos = means @ means.T
            mean_cos = ((cos.sum() - cos.diagonal().sum()) / (n * (n - 1))).item()
        rec = {"iter": it, "loss": round(loss.item(), 4), "mean_cos": round(mean_cos, 4), "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if it % 50 == 0 or it == args.iters:
            print(json.dumps(rec), flush=True)
        if it == args.iters:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            pixels.clamp_(0, 1)

    u8 = (pixels.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    for name, img in zip(df["filename"], u8):
        Image.fromarray(img).save(out_img / name)
    shutil.copy(img_dir / "labels.csv", out_img / "labels.csv")
    meta_src = args.init / "meta.json"
    meta = json.loads(meta_src.read_text()) if meta_src.exists() else {}
    (args.out / "meta.json").write_text(json.dumps({**meta, "repulsion": vars(args) | {"init": str(args.init), "out": str(args.out)}},
                                                   indent=1, default=str) + "\n")
    print(json.dumps({"out": str(args.out), "final_loss": rec["loss"], "final_mean_cos": rec["mean_cos"],
                      "pixel_change_l2": (pixels.detach().cpu() - x0).pow(2).mean().sqrt().item()}))


if __name__ == "__main__":
    main()
