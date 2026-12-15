"""Pure-generative baseline (no distillation): one class prototype per class decoded by the frozen flow prior.

D4M / D³HR-style: map every train image of a class into the prior's latent space (Euler inversion to time
--t-start), take the class mean as that class's prototype, and decode it back to an image. --norm-match rescales the
mean to the class's average per-sample latent norm (averaging near-Gaussian latents shrinks their norm, and a
low-norm latent decodes to a bland image). --mode gauss instead draws --candidates states per class from the class's
diagonal Gaussian N(μ_c, σ_c²) at --t-start (D³HR-style: sample the class distribution, do not decode its mean),
decodes them, and keeps the candidate whose frozen ImageNet ViT-B/16 CLS embedding has the largest margin
cos(own class mean) − max cos(other class means), class means taken over the cached train embeddings
(MGD³ / herding-style representativeness). --mode pool skips the inversion: it decodes --candidates unconditional
samples z ~ N(0, I) (the prior's own sample distribution) and gives each class the pooled sample with the largest
margin for that class (generate-then-select). Uses train/ only.

  generative_baseline.py --flow-ckpt outputs/flow_prior/w64/ckpt.pt --steps 32 --t-start 0 --norm-match \
      --out outputs/runs/genproto__flow-t0-nm

Writes <out>/candidate/ (10 PNGs + labels.csv, baseline.py input via eval_set.py) and <out>/prototypes.pt.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover import flow_prior  # noqa: E402
from landcover.evalset import data_root  # noqa: E402


def class_mean_embeddings(classes: list[str], device: torch.device) -> torch.Tensor:
    """L2-normalised mean ViT-B/16 CLS embedding per class over the train rows of the overview cache."""
    root = data_root()
    train = pd.read_csv(root / "train.csv", dtype=str)
    emb_file = Path(__file__).resolve().parents[1] / "outputs" / "dataset_overview" / "cache" / "vit_emb.npy"
    emb = torch.from_numpy(np.load(emb_file)[: len(train)].astype(np.float32)).to(device)  # train rows come first
    y = torch.tensor([classes.index(c) for c in train["label"]], device=device)
    means = torch.stack([emb[y == c].mean(0) for c in range(len(classes))])
    return torch.nn.functional.normalize(means, dim=1)


@torch.no_grad()
def select_gauss(net: torch.nn.Module, mu: torch.Tensor, std: torch.Tensor, args: argparse.Namespace,
                 classes: list[str], device: torch.device, margins: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Per class: draw states ~ N(μ_c, σ_c²), decode, keep the most class-typical decode (ViT embedding margin)."""
    from torchvision import models

    vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    vit.heads = torch.nn.Identity()
    vit.eval().to(device)
    tf = models.ViT_B_16_Weights.IMAGENET1K_V1.transforms()
    class_emb = class_mean_embeddings(classes, device)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    best_imgs, best_states = [], []
    for c in range(len(classes)):
        eps = torch.randn((args.candidates, *mu.shape[1:]), generator=gen, device=device)
        states = mu[c] + std[c] * eps
        imgs = flow_prior.sample(net, states, args.steps, args.t_start)
        imgs = (imgs * 255).round() / 255  # score exactly what the PNG will hold
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats = vit(tf(imgs))
        cos = torch.nn.functional.normalize(feats.float(), dim=1) @ class_emb.T
        others = cos.clone()
        others[:, c] = -2
        margin = cos[:, c] - others.max(1).values
        k = int(margin.argmax())
        margins.append(float(margin[k]))
        print(f"{classes[c]}: margin best {margin[k]:.4f}, median {margin.median():.4f}", flush=True)
        best_imgs.append(imgs[k])
        best_states.append(states[k])
    return torch.stack(best_imgs), torch.stack(best_states)


def margins_vs_classes(imgs01: torch.Tensor, class_emb: torch.Tensor, device: torch.device) -> torch.Tensor:
    """(N, C) margin cos(class c) − max cos(other classes) of ImageNet ViT-B/16 CLS embeddings."""
    from torchvision import models

    vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    vit.heads = torch.nn.Identity()
    vit.eval().to(device)
    tf = models.ViT_B_16_Weights.IMAGENET1K_V1.transforms()
    out = []
    with torch.no_grad():
        for chunk in imgs01.split(256):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                feats = vit(tf(chunk))
            out.append(torch.nn.functional.normalize(feats.float(), dim=1) @ class_emb.T)
    cos = torch.cat(out)
    margin = torch.empty_like(cos)
    for c in range(cos.shape[1]):
        others = cos.clone()
        others[:, c] = -2
        margin[:, c] = cos[:, c] - others.max(1).values
    return margin


@torch.no_grad()
def run_pool(net: torch.nn.Module, args: argparse.Namespace, classes: list[str], device: torch.device) -> None:
    gen = torch.Generator(device=device).manual_seed(args.seed)
    states, imgs = [], []
    for start in range(0, args.candidates, args.batch):
        z = torch.randn((min(args.batch, args.candidates - start), 3, 64, 64), generator=gen, device=device)
        states.append(z)
        imgs.append((flow_prior.sample(net, z, args.steps) * 255).round() / 255)
    states_t, imgs_t = torch.cat(states), torch.cat(imgs)
    margin = margins_vs_classes(imgs_t, class_mean_embeddings(classes, device), device)
    picks: list[int] = []
    labels: list[int] = []
    for c in range(len(classes)):
        top = margin[:, c].topk(args.per_class).indices.tolist()  # margins > 0 for at most one class, so no reuse
        if min(float(margin[k, c]) for k in top) <= 0:
            raise ValueError(f"{classes[c]}: fewer than {args.per_class} samples with positive margin")
        picks += top
        labels += [c] * len(top)
        n_won = int((margin.argmax(1) == c).sum())
        print(f"{classes[c]}: margins {[round(float(margin[k, c]), 4) for k in top]}, samples assigned {n_won}",
              flush=True)
    write_set(args, classes, imgs_t[picks], states_t[picks], {
        "selected_margin": [float(margin[k, c]) for k, c in zip(picks, labels)],
        "assigned": [int((margin.argmax(1) == c).sum()) for c in range(len(classes))]}, labels)


def write_set(args: argparse.Namespace, classes: list[str], imgs: torch.Tensor, states: torch.Tensor, extra: dict,
              labels: list[int] | None = None) -> None:
    cand = args.out / "candidate"
    cand.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(classes))) if labels is None else labels
    names = [f"dd2018_{i:03d}_{classes[c]}.png" for i, c in enumerate(labels)]
    for name, img in zip(names, imgs):
        arr = (img.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        Image.fromarray(arr).save(cand / name)
    pd.DataFrame({"filename": names, "label": [classes[c] for c in labels]}).to_csv(cand / "labels.csv", index=False)
    torch.save({"prototypes": states.float().cpu(), "args": {k: str(v) for k, v in vars(args).items()}},
               args.out / "prototypes.pt")
    (args.out / "config.json").write_text(json.dumps({**extra, **{k: str(v) for k, v in vars(args).items()}}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flow-ckpt", type=Path, required=True)
    p.add_argument("--steps", type=int, default=32, help="Euler steps between --t-start and 1 (inversion and decode)")
    p.add_argument("--t-start", type=float, default=0.0, help="time of the latent state the prototype is taken at")
    p.add_argument("--norm-match", action="store_true", help="--mode mean: rescale each prototype to the mean latent norm")
    p.add_argument("--mode", choices=["mean", "gauss", "pool"], default="mean")
    p.add_argument("--candidates", type=int, default=64,
                   help="--mode gauss: samples drawn per class; --mode pool: total unconditional samples")
    p.add_argument("--seed", type=int, default=0, help="--mode gauss / pool: sampling seed")
    p.add_argument("--per-class", type=int, default=1,
                   help="--mode pool: images per class (top margins, class-major order; the first of each class is "
                        "the most typical, so it is the nested ipc-1 image)")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train = pd.read_csv(root / "train.csv", dtype=str)
    net = flow_prior.load_prior(args.flow_ckpt, device)
    if args.mode == "pool":
        if args.t_start != 0:
            raise SystemExit("--mode pool samples from N(0, I), i.e. --t-start 0")
        run_pool(net, args, classes, device)
        return

    sums = torch.zeros(len(classes), 3, 64, 64, device=device, dtype=torch.float64)
    sq_sums = torch.zeros_like(sums)
    norm_sums = torch.zeros(len(classes), device=device, dtype=torch.float64)
    counts = torch.zeros(len(classes), device=device, dtype=torch.float64)
    for start in range(0, len(train), args.batch):
        rows = train.iloc[start:start + args.batch]
        arrs = np.stack([np.asarray(Image.open(root / "train" / f).convert("RGB")) for f in rows["filename"]])
        x01 = torch.from_numpy(arrs).to(device).permute(0, 3, 1, 2).float() / 255
        y = torch.tensor([classes.index(c) for c in rows["label"]], device=device)
        z = flow_prior.invert(net, x01, args.steps, args.t_start).double()
        sums.index_add_(0, y, z)
        sq_sums.index_add_(0, y, z * z)
        norm_sums.index_add_(0, y, z.flatten(1).norm(dim=1))
        counts.index_add_(0, y, torch.ones_like(y, dtype=torch.float64))
        print(f"inverted {start + len(rows)}/{len(train)}", flush=True)
    if (counts == 0).any():
        raise ValueError(f"class without train images: {counts.tolist()}")
    protos = sums / counts[:, None, None, None]
    proto_norm = protos.flatten(1).norm(dim=1)
    mean_norm = norm_sums / counts
    if args.norm_match:
        protos = protos * (mean_norm / proto_norm)[:, None, None, None]
    margins: list[float] = []
    if args.mode == "mean":
        with torch.no_grad():
            imgs = flow_prior.sample(net, protos.float(), args.steps, args.t_start)
    else:
        std = (sq_sums / counts[:, None, None, None] - protos * protos).clamp_min(0).sqrt()
        imgs, protos = select_gauss(net, protos.float(), std.float(), args, classes, device, margins)

    cand = args.out / "candidate"
    cand.mkdir(parents=True, exist_ok=True)
    names = [f"genproto_{i:03d}_{c}.png" for i, c in enumerate(classes)]
    for name, img in zip(names, imgs):
        arr = (img.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        Image.fromarray(arr).save(cand / name)
    pd.DataFrame({"filename": names, "label": classes}).to_csv(cand / "labels.csv", index=False)
    torch.save({"prototypes": protos.float().cpu(), "args": {k: str(v) for k, v in vars(args).items()}},
               args.out / "prototypes.pt")
    summary = {"n_per_class": counts.tolist(), "selected_margin": margins, "proto_norm": proto_norm.tolist(), "mean_sample_norm": mean_norm.tolist(),
               **{k: str(v) for k, v in vars(args).items()}}
    (args.out / "config.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"proto_norm_mean": proto_norm.mean().item(), "sample_norm_mean": mean_norm.mean().item()}))


if __name__ == "__main__":
    main()
