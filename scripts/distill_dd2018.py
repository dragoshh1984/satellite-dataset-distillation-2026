"""Distil the training set with Dataset Distillation (Wang et al. 2018), then score it with baseline.py.

Writes to --out: config.json, log.jsonl (per outer step), images/ + labels.csv (the candidate set,
refreshed every --save-every steps), eval/ (official baseline run on the final images).
See src/landcover/dd2018.py for the method and its mapping onto the evaluator.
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
from landcover import cnn_branch, dd2018, flow_prior, selection, sigreg, trajectory  # noqa: E402
from landcover.evalset import data_root, evaluate_candidate  # noqa: E402


def load_split(root: Path, split: str, classes: list[str]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    df = pd.read_csv(root / f"{split}.csv", dtype=str)
    images = np.stack([np.asarray(Image.open(root / split / f).convert("RGB")) for f in df["filename"]])
    if images.shape[1:] != (64, 64, 3):
        raise ValueError(f"unexpected image shape {images.shape}")
    labels = torch.tensor([classes.index(c) for c in df["label"]])
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous(), labels, list(df["filename"])


def init_images(args, train_u8, train_y, num_classes: int, gen: torch.Generator, emb=None) -> torch.Tensor:
    labels = torch.arange(num_classes).repeat_interleave(args.ipc)
    if args.init == "noise":  # paper: N(0, 1) in normalised input space
        z = torch.randn(len(labels), 3, 64, 64, generator=gen)
        return (dd2018.MEAN + dd2018.STD * z).clamp(0, 1)
    if args.init == "typical":  # most typical train images per class (TypiClust typicality on ViT CLS)
        idx = torch.from_numpy(selection.most_typical(emb, train_y.numpy(), args.ipc))
        return train_u8[idx].float() / 255
    picks = [torch.nonzero(train_y == c).flatten() for c in range(num_classes)]
    idx = torch.cat([p[torch.randperm(len(p), generator=gen)[:args.ipc]] for p in picks])
    return train_u8[idx].float() / 255


def eigen_init(start01: torch.Tensor, labels: torch.Tensor, train_u8: torch.Tensor, train_y: torch.Tensor,
               k: int) -> torch.Tensor:
    """Express each start image in its class's eigen-image basis (PCA of that class's train pixels, as in
    eigenfaces): class mean + projection onto the top-k principal components. k = 0 gives the class mean."""
    out = torch.empty_like(start01)
    for i, c in enumerate(labels.tolist()):
        x = train_u8[train_y == c].flatten(1).float() / 255
        mean = x.mean(0)
        img = mean
        if k > 0:
            _, _, v = torch.pca_lowrank(x - mean, q=k, center=False, niter=4)  # v: (pixels, k), orthonormal
            img = mean + ((start01[i].flatten().cpu() - mean) @ v) @ v.T
        out[i] = img.view(start01.shape[1:]).clamp(0, 1).to(start01.device)
    return out


def lbp_codes(x01: torch.Tensor) -> torch.Tensor:
    """8-neighbour, radius-1 local binary pattern of each channel: bit j is 1 where neighbour j ≥ centre.
    Returns codes in [0, 255] (same shape as the input), edges replicate-padded."""
    pad = F.pad(x01, (1, 1, 1, 1), mode="replicate")
    h, w = x01.shape[-2:]
    offsets = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]  # clockwise from top-left
    codes = torch.zeros_like(x01)
    for bit, (dy, dx) in enumerate(offsets):
        codes += (pad[..., dy:dy + h, dx:dx + w] >= x01).float() * 2 ** bit
    return codes


def lbp_init(start01: torch.Tensor, mode: str, amp: float) -> torch.Tensor:
    """Local-binary-pattern start, from each start image alone (no blending across images).

    'codes': the per-channel LBP code map scaled to [0, 1] — texture only, colour and brightness discarded.
    'colour': the image's own mean colour + amp·(grey LBP/255 − 0.5) — its texture pattern on its flat colour."""
    if mode == "codes":
        return lbp_codes(start01) / 255
    grey = start01.mean(1, keepdim=True)
    colour = start01.mean((2, 3), keepdim=True)
    return (colour + amp * (lbp_codes(grey) / 255 - 0.5)).clamp(0, 1).expand_as(start01).contiguous()


def load_candidate(cand: Path, classes: list[str], labels: torch.Tensor) -> torch.Tensor:
    """Images of an existing candidate dir (labels.csv + PNGs) as floats in [0, 1]; label order must match.

    Rows whose class is absent from `labels` are dropped first (lets a 10-class init seed a class-subset run)."""
    df = pd.read_csv(cand / "labels.csv", dtype=str)
    df = df[df["label"].isin({classes[c] for c in labels.tolist()})]
    if [classes.index(c) for c in df["label"]] != labels.tolist():
        raise ValueError(f"{cand}/labels.csv label order does not match the expected class-major order")
    arrs = [np.asarray(Image.open(cand / f).convert("RGB")) for f in df["filename"]]
    return torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float() / 255


def save_candidate(out: Path, images01: torch.Tensor, labels: torch.Tensor, classes: list[str],
                   soft: torch.Tensor | None = None) -> None:
    """Write the baseline.py candidate (hard labels); soft labels, if any, go to soft_labels.csv beside it."""
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (x, y) in enumerate(zip(images01, labels)):
        name = f"dd2018_{i:03d}_{classes[y]}.png"
        arr = (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(arr).save(img_dir / name)
        rows.append((name, classes[y]))
    pd.DataFrame(rows, columns=["filename", "label"]).to_csv(img_dir / "labels.csv", index=False)
    if soft is not None:
        probs = pd.DataFrame(soft.detach().cpu().numpy(), columns=classes)
        probs.insert(0, "filename", [r[0] for r in rows])
        probs.to_csv(out / "soft_labels.csv", index=False, float_format="%.4f")


def dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Orthonormal DCT-II matrix M (n×n): coefficients C = M X Mᵀ, inverse X = Mᵀ C M."""
    k = torch.arange(n, dtype=torch.float32)[:, None]
    i = torch.arange(n, dtype=torch.float32)[None, :]
    m = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2 / n)
    m[0] /= math.sqrt(2)
    return m.to(device)


def combine_draws(ds: list[torch.Tensor], mode: str, agree: float, gaf_tau: float) -> tuple[torch.Tensor, dict]:
    """Combine the per-draw image gradients of one accumulated step (docs/RESEARCH_gradient_consensus.md).

    mean = plain average; and = AND-mask (Parascandolo et al. 2021): the mean, zeroed where fewer than `agree` of the
    draws share the majority sign; vote = per-pixel majority sign (signSGD majority vote) × mean magnitude, 0 on ties;
    gaf = gradient agreement filtering (Chaubard et al. 2024), leave-one-out variant: keep the draws whose cosine
    distance to the sum of the others is ≤ `gaf_tau`, average those (all rejected → plain mean, logged).
    Always logs the mean pairwise cosine between draws and the fraction of pixels where ≥ 75 % of the signs agree."""
    g = torch.stack(ds)
    a = len(ds)
    mean = g.mean(0)
    if a == 1:
        return mean, {}
    flat = g.flatten(1)
    unit = F.normalize(flat, dim=1)
    cos = unit @ unit.T
    sign_agree = torch.maximum((g > 0).float().mean(0), (g < 0).float().mean(0))
    rec = {"draw_cos": round(float((cos.sum() - a) / (a * (a - 1))), 4),
           "draw_sign_agree75": round(float((sign_agree >= 0.75).float().mean()), 4)}
    if mode == "mean":
        return mean, rec
    if mode == "and":
        mask = sign_agree >= agree
        rec["and_kept_frac"] = round(float(mask.float().mean()), 4)
        return mean * mask, rec
    if mode == "vote":
        return torch.sign(torch.sign(g).sum(0)) * g.abs().mean(0), rec
    if mode == "gaf":
        loo = F.normalize(flat.sum(0, keepdim=True) - flat, dim=1)
        keep = (1 - (unit * loo).sum(1)) <= gaf_tau
        rec["gaf_kept"] = int(keep.sum())
        return (g[keep].mean(0) if keep.any() else mean), rec
    raise ValueError(f"unknown --accum-combine {mode}")


def parse_accum_schedule(spec: str) -> list[tuple[int, int]]:
    """'8:50,4:100,2:200' -> [(8, 50), (4, 100), (2, 200)]: A draws for steps < U, checked in order; then 1."""
    out = []
    for part in spec.split(","):
        a, u = part.split(":")
        out.append((int(a), int(u)))
    if any(a < 1 for a, _ in out) or [u for _, u in out] != sorted({u for _, u in out}):
        raise ValueError(f"--accum-schedule {spec}: need A ≥ 1 and strictly increasing U")
    return out


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of an (N, C, H, W) tensor, reflect padding, kernel radius ceil(3σ)."""
    r = max(1, math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ipc", type=int, default=1, help="images per class")
    p.add_argument("--iters", type=int, default=1000, help="outer optimisation steps")
    p.add_argument("--lr", type=float, default=0.01, help="Adam LR on pixels in [0, 1]")
    p.add_argument("--outer-batch", type=int, default=256, help="real images per outer step")
    p.add_argument("--outer-chunk", type=int, default=128)
    p.add_argument("--inner-chunk", type=int, default=16, help="images per chunk inside one evaluator batch")
    p.add_argument("--store", choices=["cuda", "cpu"], default=None,
                   help="where the trajectory (θ, m, v per step) lives; default cuda if ≤ 6 steps else cpu")
    p.add_argument("--init", choices=["noise", "real", "typical"], default="noise")
    p.add_argument("--init-from", type=Path, default=None,
                   help="start from an existing candidate dir (labels.csv + PNGs), overrides --init")
    p.add_argument("--init-lbp", choices=["codes", "colour"], default=None,
                   help="replace each start image by a local-binary-pattern image of it (see lbp_init)")
    p.add_argument("--lbp-amp", type=float, default=0.25, help="texture amplitude for --init-lbp colour")
    p.add_argument("--init-eigen", type=int, default=None,
                   help="replace each start image by its class mean + its projection on the class's top-K "
                        "eigen-images (pixel PCA of that class's train images); 0 = class mean")
    p.add_argument("--param", choices=["pixels", "lowres", "pyramid", "dct", "flow"], default="pixels",
                   help="optimise free 64×64 pixels, or a low-res residual: image = clamp(init + upsample(δ)), "
                        "so the start keeps full detail and only the learned change is smooth; pyramid = clamp(init + "
                        "Σ_k upsample(δ_k)) over --pyr-sizes (coarse cells get the summed gradient of their patch, so "
                        "Adam moves whole patches coherently); dct = image = clamp(IDCT(DCT(init) + δ)), Adam on "
                        "orthonormal 2-D DCT coefficients (FReD-style frequency parametrisation, all 64×64 kept); "
                        "flow = image = G(z), G a frozen flow-matching prior (--flow-ckpt) integrated over --flow-steps "
                        "Euler steps, Adam on the noise z (latent distillation)")
    p.add_argument("--flow-ckpt", type=Path, default=None, help="--param flow: train_flow_prior.py ckpt.pt")
    p.add_argument("--flow-steps", type=int, default=8,
                   help="--param flow: Euler steps of G (and of the inversion) between --flow-t-start and 1")
    p.add_argument("--flow-t-start", type=float, default=0.0,
                   help="--param flow: time at which the optimised state lives (GLaD's intermediate layer): 0 = the "
                        "noise z (whole prior in the loop), 0.5 = a half-noised image decoded by the last half of the "
                        "flow; larger = more freedom, less prior")
    p.add_argument("--flow-init", choices=["invert", "noise"], default="invert",
                   help="--param flow: z0 = G⁻¹(start images) (starts at ≈ the --init-from images) or z0 ~ N(0, I) "
                        "drawn with --seed (an unconditional sample; labels are then arbitrary at the start)")
    p.add_argument("--lowres-size", type=int, default=32)
    p.add_argument("--pyr-sizes", type=int, nargs="+", default=[4, 8, 16, 32, 64],
                   help="grid sizes of the --param pyramid levels (each upsampled bilinearly to 64)")
    p.add_argument("--dct-keep", type=int, default=64,
                   help="--param dct: optimise only the lowest K×K DCT coefficients per channel (the rest stay at the "
                        "start image's); 64 = all")
    p.add_argument("--warmup", type=int, default=0,
                   help="linear lr warmup from --lr/W to --lr over the first W iterations, then cosine over the rest "
                        "(single cycle only). Damps the first, noisy Adam steps that otherwise lock in the pattern")
    p.add_argument("--optim", choices=["adam", "radam"], default="adam",
                   help="image optimiser; radam = RAdam (Liu et al. 2020, rectified early adaptive-lr variance)")
    p.add_argument("--pyr-fine-start", type=int, default=0,
                   help="--param pyramid coarse-to-fine: levels larger than --pyr-coarse-max get no update before this "
                        "iteration (their Adam state starts when they unfreeze). 0 = all levels from the start")
    p.add_argument("--pyr-coarse-max", type=int, default=8)
    p.add_argument("--accum", type=int, default=1,
                   help="gradient accumulation (--siamese-k > 1 path): average the image gradient over A independent "
                        "draws (outer batch, heads, augs) before each Adam step, for steps < --accum-until")
    p.add_argument("--accum-until", type=int, default=0)
    p.add_argument("--accum-schedule", default=None,
                   help="replaces --accum/--accum-until: 'A1:U1,A2:U2,…' = A1 draws for steps < U1, then A2 for "
                        "steps < U2, …, then 1 (e.g. 8:50,4:100,2:200)")
    p.add_argument("--accum-combine", choices=["mean", "and", "vote", "gaf"], default="mean",
                   help="how the accumulated draws are combined (see combine_draws)")
    p.add_argument("--accum-agree", type=float, default=0.75,
                   help="--accum-combine and: minimum share of draws with the majority sign for a pixel to move")
    p.add_argument("--gaf-tau", type=float, default=1.0,
                   help="--accum-combine gaf: max cosine distance (1 − cos) to the other draws' sum for a draw to count")
    p.add_argument("--accum-neighbour", type=float, default=0.0,
                   help="variance-tuning style: every second accumulated draw is computed at images + N(0, σ²) "
                        "(clamped to [0, 1]) instead of at the images themselves (0 = off)")
    p.add_argument("--inner-area-min", type=float, default=0.75,
                   help="input diversity: lower bound of the simulated evaluator's RandomResizedCrop area "
                        "(baseline.py uses 0.75)")
    p.add_argument("--bpool-arch", choices=["resnet34", "resnet18"], default=None,
                   help="second simulated evaluator (--siamese-k > 1 path): each step also unrolls this ImageNet CNN "
                        "(panel recipe, BatchNorm running statistics modelled) and merges its image gradient with the "
                        "ViT's by --bpool-mix. Panel nets (resnet50, convnext_tiny, swin_t) are not allowed")
    p.add_argument("--bpool-lr", type=float, default=1e-3, help="inner AdamW lr of the CNN evaluator (cosine, 5 epochs)")
    p.add_argument("--bpool-mix", choices=["fixed", "norm", "pcgrad"], default="norm",
                   help="fixed: (1-w)·g_vit + w·g_cnn; norm: same on unit-normalised gradients, rescaled to |g_vit|; "
                        "pcgrad: remove each gradient's component along the other when they conflict, then norm")
    p.add_argument("--bpool-weight", type=float, default=0.5, help="w, the CNN share in --bpool-mix")
    p.add_argument("--state-every", type=int, default=0,
                   help="save the full optimiser state (params, Adam, lr schedule, RNG) to states/it_XXXX.pt every N "
                        "iterations (state at iteration it = before update it); 0 = off")
    p.add_argument("--stop-at", type=int, default=None,
                   help="stop after iteration K (images, evals, state saved) without shortening the --iters schedule")
    p.add_argument("--resume-state", type=Path, default=None,
                   help="continue from a states/it_XXXX.pt of a run with the same config (schedule, init, recipe)")
    p.add_argument("--inner-cutmix", type=float, default=0.0,
                   help="probability per simulated-evaluator step of CutMix between the synthetic images of that batch "
                        "(α = 1, mixed targets inside the simulation only; stored images and their hard labels are "
                        "never mixed). Applies to the training unrolls, not to the sim-score evaluations. 0 = off")
    p.add_argument("--outer-cutmix-sc", type=float, default=0.0,
                   help="probability per real outer image of same-class CutMix: a box (area ~ U(0, 1), uniform centre, "
                        "clipped) from another train image of the same class, drawn from the class pool; labels "
                        "unchanged. Only inside the objective. 0 = off")
    p.add_argument("--rot90-every", type=int, default=0,
                   help="--param pixels: rotate every image by 90° (counter-clockwise) right before updates "
                        "N-1, 2N-1, … (N-1 plain updates, then one that starts by rotating). 0 = off")
    p.add_argument("--rot90-adam", choices=["rotate", "keep"], default="rotate",
                   help="with --rot90-every: rotate Adam's moment buffers with the pixels (a pure change of frame) or "
                        "keep them unrotated (each pixel keeps the momentum of the pixel that was there before)")
    p.add_argument("--grad-blur", type=float, default=0.0,
                   help="Gaussian σ (pixels) applied to the image gradient before each Adam step (--param pixels); "
                        "a smoothed / Sobolev-style gradient. 0 = off")
    p.add_argument("--head-align", type=float, default=0.0,
                   help="weight of an extra outer loss: CE of scaled cosine between θ_T's CLS features of real "
                        "images and the evaluator's fixed initial head rows (the head barely moves in 5 steps)")
    p.add_argument("--head-scale", type=float, default=10.0, help="cosine-logit scale for --head-align")
    p.add_argument("--dm-weight", type=float, default=0.0,
                   help="distribution-matching regulariser (DM / class-centre concentration, survey §2.1.3, §2.1.5): "
                        "cosine distance between each synthetic image's CLS feature at θ0 (evaluator train view) "
                        "and its class's mean real-train CLS feature at θ0")
    p.add_argument("--theta-noise", type=float, default=0.0,
                   help="model augmentation (weight perturbation, survey §2.3.4): each outer step the simulated "
                        "evaluator starts from θ0 + noise with per-tensor norm = this × ‖θ0 tensor‖")
    p.add_argument("--supcon-weight", type=float, default=0.0,
                   help="supervised contrastive term at IPC=1 (DATM-CLR / MIM4DD, survey §2.3.5, §2.1.5): CE of "
                        "real-image CLS features at θ_T against the synthetic images' CLS features at θ_T as class "
                        "prototypes (cosine / --supcon-temp); gradient reaches the images directly and via θ_T")
    p.add_argument("--supcon-temp", type=float, default=0.1)
    p.add_argument("--dino-mode", choices=["nn", "anchor", "dist"], default=None,
                   help="realism prior in DINOv2-B/14 (reg4) CLS space, an independent net (not the evaluator): "
                        "nn = cosine pull of each synthetic image toward its nearest same-class real train image "
                        "(recomputed every step); anchor = toward one same-class real image drawn once per synthetic "
                        "image; dist = RBF-MMD² between each class's synthetic and 256 random real features")
    p.add_argument("--dino-share", type=float, default=0.25,
                   help="the prior's gradient is rescaled every step to this share of the total image-gradient norm: "
                        "|g_dino| = s/(1−s)·|g_distill| (so modes with different loss scales are comparable)")
    p.add_argument("--dino-grad-blur", type=float, default=0.0,
                   help="σ (px) of a Gaussian blur applied to the prior's image gradient before it is rescaled, so the "
                        "prior can only change coarse structure (0 = off)")
    p.add_argument("--sep-weight", type=float, default=0.0,
                   help="confusability-weighted separation: penalise cosine similarity between the synthetic class "
                        "features (θ0 CLS, train view, mean per class), each class pair weighted by how mixed the two "
                        "classes are among real train images (share of --sep-k nearest neighbours of the other class)")
    p.add_argument("--sep-k", type=int, default=10)
    p.add_argument("--observer-ce", type=float, default=0.0,
                   help="RDED-style realism term (Sun et al., arXiv 2312.03526): weight of the cross-entropy of a "
                        "full-data baseline.py checkpoint (--observer-ckpt) on each synthetic image's own label, "
                        "evaluator train view with a fresh crop/flip draw per step")
    p.add_argument("--observer-ckpt", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "runs"
                   / "saola" / "best.pt")
    p.add_argument("--outer-sampling", choices=["random", "balanced", "strata", "tilt"], default="random",
                   help="real images per outer step: uniform over the pool, equal count per class, or stratified: "
                        "strata = class × --strata-k k-means clusters of the frozen-ViT embedding, "
                        "n_h = max(1, round(B·W_h)) per stratum, loss weighted W_h / n_h (unbiased for the "
                        "train = val class/sub-type mix, lower variance than uniform)")
    p.add_argument("--strata-k", type=int, default=8, help="k-means clusters per class for --outer-sampling strata")
    p.add_argument("--tilt", choices=["hard", "easy"], default=None,
                   help="--outer-sampling tilt: draw real images with probability tilted by their 10-NN ViT label "
                        "agreement a, within each class (class shares stay = pool shares), loss NOT re-weighted, so "
                        "the objective itself shifts. hard: ∝ (1 − a)^γ + 0.05 (boundary / ambiguous images), easy: ∝ a^γ + 0.05")
    p.add_argument("--tilt-power", type=float, default=1.0, help="γ of --tilt")
    p.add_argument("--tilt-mix", type=float, default=0.5,
                   help="share of uniform probability mixed into the tilt (0 = pure tilt, 1 = uniform)")
    p.add_argument("--min-agreement", type=float, default=None,
                   help="drop train images whose 10-NN ViT label agreement is below this from the outer pool")
    p.add_argument("--eps-start", type=float, default=None,
                   help="Adam ε curriculum: start at this ε, anneal log-linearly to the evaluator's 1e-8")
    p.add_argument("--eps-anneal-frac", type=float, default=0.7,
                   help="fraction of outer steps over which ε reaches 1e-8 (exact recipe afterwards)")
    p.add_argument("--soft-labels", action="store_true",
                   help="also learn per-image label distributions (simulator-only diagnostic: baseline.py takes "
                        "hard labels, so the official eval uses each soft label's argmax)")
    p.add_argument("--label-mix", type=float, default=0.5,
                   help="soft-label init = (1 - mix)·one-hot(own class) + mix·train class distribution")
    p.add_argument("--label-lr", type=float, default=0.01, help="Adam LR on the soft-label logits")
    p.add_argument("--nested-ipc", type=int, default=None,
                   help="also train the first K images of each class as a stand-alone set (its own evaluator "
                        "schedule); that subset becomes the run's primary candidate in <out>/images, the full "
                        "set goes to <out>/full_set/images")
    p.add_argument("--nested-weight", type=float, default=1.0, help="weight of the nested subset's outer loss")
    p.add_argument("--teacher-ckpt", type=Path, default=None,
                   help="baseline.py best.pt of a teacher; its predictions on the real outer batch become an "
                        "extra soft target (KL) in the outer loss")
    p.add_argument("--teacher-mix", type=float, default=0.5, help="outer CE weight → (1-mix)·CE + mix·T²·KL")
    p.add_argument("--teacher-temp", type=float, default=2.0)
    p.add_argument("--image-classes", type=lambda s: [int(c) for c in s.split(",")], default=None,
                   help="comma-separated class indices that get synthetic images (default: all); the outer loss "
                        "still scores real images of every class, so absent classes must be learnt implicitly")
    p.add_argument("--tm-expert", default=None,
                   help="trajectory-matching target: 'real:M' (M real-data AdamW steps from θ0) or a baseline.py "
                        "best.pt; adds tm_weight·‖θ_T − θ*‖²/‖θ0 − θ*‖² to the outer loss")
    p.add_argument("--tm-weight", type=float, default=1.0)
    p.add_argument("--tm-fisher", type=int, default=0,
                   help="weight the TM distance per parameter by the diagonal batch Fisher at θ*, estimated "
                        "from this many real 32-image batches (0 = plain L2)")
    p.add_argument("--tm-box", type=float, default=None,
                   help="replace θ* by θ0 + clip(θ* − θ0, ±tm_box·Σlr), the nearest point the 5 steps can reach")
    p.add_argument("--ce-weight", type=float, default=1.0, help="weight of the real-image outer loss (0 = pure TM)")
    p.add_argument("--evaluator-augs", action="store_true",
                   help="inner training uses the exact crops/flips baseline.py (seed 42, 2 workers) will apply, "
                        "instead of random draws")
    p.add_argument("--evaluator-augs-prob", type=float, default=1.0,
                   help="with --evaluator-augs: per outer step, use the exact crops with this probability and random "
                        "ones otherwise (hedge against the evaluator drawing different crops)")
    p.add_argument("--exact-view", action="store_true",
                   help="with --evaluator-augs: bit-exact copies of baseline.py's transforms (PIL integer-crop "
                        "bilinear resize with uint8 rounding for the synthetic images, uint8 resize 256 + centre crop "
                        "for real/validation images) instead of the float approximations")
    p.add_argument("--real-pool", choices=["train", "test-oracle"], default="train",
                   help="images the outer loss is scored on. test-oracle = POST-COMPETITION ORACLE CONTROL ONLY: the "
                        "test images with labels recovered from public EuroSAT (outputs/oracle_test/test_labels.csv, "
                        "scripts/oracle_test_labels.py) replace train; never for a submission or robustness number")
    p.add_argument("--add-val-frac", type=float, default=0.0,
                   help="move this fraction of validation (fixed split, seed 1234) into the real pool; the rest "
                        "stays held out for the simulator and is listed in <out>/val_holdout.csv")
    p.add_argument("--siamese-k", type=int, default=1,
                   help="inner unrolls per outer step, each with an independent crop/flip draw; the outer loss is "
                        "their mean (K > 1 = expectation over augmentation draws)")
    p.add_argument("--siamese-weight", type=float, default=0.0,
                   help="with --siamese-k > 1: weight of the mean pairwise symmetric KL between the K trained "
                        "models' predictions on the same real outer batch (consistency across draws)")
    p.add_argument("--siamese-warmup-frac", type=float, default=0.0,
                   help="ramp --siamese-weight linearly from 0 over this fraction of --iters")
    p.add_argument("--siamese-stopgrad", action="store_true",
                   help="consistency term = mean_k KL(stopgrad(mean_j p_j) || p_k) instead of the pairwise "
                        "symmetric KL (each draw is pulled toward the detached ensemble, not toward each other)")
    p.add_argument("--siamese-strat", action="store_true",
                   help="with --siamese-k > 1: Latin-hypercube stratify the K crop/flip draws per (epoch, image) "
                        "instead of drawing them independently (lower-variance estimate of the augmentation mean)")
    p.add_argument("--head-pool-anchor", action="store_true",
                   help="with --head-pool: branch 0 always starts from the seed-42 head (the official evaluator's), the "
                        "other branches from the pool (hedge between the official seed and unseen seeds)")
    p.add_argument("--head-pool", type=int, default=0,
                   help="with --siamese-k > 1: each branch starts from the head baseline.py would use under a random "
                        "--seed from 1000 … 1000+N−1 instead of the seed-42 head (robustness to the evaluator seed; "
                        "seeds 0–2 and 42 stay unseen). --head-align then uses that branch's own head rows")
    p.add_argument("--head-pool-fresh", action="store_true",
                   help="with --siamese-k > 1: each branch starts from a freshly drawn head (same distribution as "
                        "nn.Linear's default init in baseline.py, new draw every step) instead of a fixed seed pool")
    p.add_argument("--sigreg-weight", type=float, default=0.0,
                   help="weight of a head-free spread term on the synthetic images' θ0 CLS features (random train-view "
                        "draws, L2-normalised, ZCA-whitened with real-train statistics), sliced Epps–Pulley "
                        "(SIGReg, LeJEPA); see --sigreg-target")
    p.add_argument("--sigreg-target", choices=["gauss", "real", "class"], default="real",
                   help="gauss: whole set vs N(0, I) (isotropic spread); real: whole set vs real-train features "
                        "(cover the data distribution); class: each class's images vs that class's real features")
    p.add_argument("--sigreg-proj", type=int, default=256, help="random projection directions per step")
    p.add_argument("--sigreg-augs", type=int, default=4, help="train-view draws per synthetic image per step")
    p.add_argument("--siamese-worst", type=int, default=0,
                   help="with --siamese-k > 1: average the task loss over the M worst of the K draws only "
                        "(CVaR-style tail objective; 0 = mean over all K). The consistency term is unchanged")
    p.add_argument("--sim-head-seeds", type=int, nargs="*", default=[],
                   help="also log simulator val acc with the head baseline.py uses under these --seed values "
                        "(sim_val_acc_s<seed>; random crops), as an in-run robustness meter")
    p.add_argument("--class-groups", type=Path, default=None,
                   help="JSON {\"groups\": [[c, …], …]} partitioning the classes: the inner evaluator gets a "
                        "len(groups)-way head and every label (synthetic, outer real, val) is mapped to its group; "
                        "candidates are still saved with their fine class so a later run can --init-from them")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--keep-snapshot", type=int, nargs="*", default=[],
                   help="also keep a copy of the candidate at these iters as images_step<it>/ (scored later as a "
                        "short-run probe; the live images/ keeps being overwritten)")
    p.add_argument("--no-final-eval", action="store_true")
    p.add_argument("--relabel-every", type=int, default=None,
                   help="class-free-init 'rotating classes': every K outer steps, randomly permute which image carries "
                        "which (class-major) label slot, Adam moments moved with the pixels; images become good under "
                        "many class assignments. Default off.")
    p.add_argument("--relabel-seed", type=int, default=0)
    p.add_argument("--langevin-sigma", type=float, default=0.0,
                   help="plateau arm: after every Adam step add N(0, σ_t²) to the pixels, σ_t = σ·sqrt(lr_t / --lr) "
                        "(SGLD: noise ∝ sqrt(step size), so it anneals with the lr schedule), [0, 1] pixel units. Default off.")
    p.add_argument("--lr-restarts", type=int, default=1,
                   help="cosine lr schedule split into N equal cycles (warm restarts to --lr at it = k·iters/N); 1 = the "
                        "single cosine over --iters (default). Combine with --kick-every iters/N for basin hopping.")
    p.add_argument("--kick-every", type=int, default=None,
                   help="plateau probe (basin hopping): at every iteration it with it %% K == 0, including it = 0, add "
                        "one N(0, --kick-sigma²) perturbation to the pixels, then keep optimising. Default off.")
    p.add_argument("--kick-sigma", type=float, default=0.08)
    p.add_argument("--noise-seed", type=int, default=0, help="generator for --langevin-sigma / --kick-every noise")
    args = p.parse_args()
    if (args.langevin_sigma > 0 or args.kick_every is not None) and (args.param != "pixels"
                                                                     or (args.kick_every is not None and args.kick_every < 1)):
        p.error("--langevin-sigma / --kick-every need --param pixels (and K ≥ 1)")
    if args.grad_blur < 0 or (args.grad_blur > 0 and args.param != "pixels"):
        p.error("--grad-blur σ needs σ ≥ 0 and --param pixels")
    if not 0.0 <= args.flow_t_start < 1.0:
        p.error("--flow-t-start must be in [0, 1)")
    if args.flow_t_start > 0 and args.flow_init == "noise":
        p.error("--flow-t-start > 0 needs --flow-init invert (a pure-noise state only exists at t = 0)")
    if (args.param == "flow") != (args.flow_ckpt is not None) or args.flow_steps < 1:
        p.error("--param flow needs --flow-ckpt (and --flow-ckpt needs --param flow); --flow-steps ≥ 1")
    if args.param in ("pyramid", "dct", "flow") and args.sigreg_weight > 0:
        p.error("--sigreg-weight is implemented for --param pixels / lowres only")
    if not 1 <= args.dct_keep <= 64:
        p.error("--dct-keep must lie in 1..64")
    if args.param == "pyramid" and any(k < 1 or k > 64 for k in args.pyr_sizes):
        p.error("--pyr-sizes must lie in 1..64")
    if args.warmup < 0 or args.warmup >= args.iters or (args.warmup > 0 and args.lr_restarts != 1):
        p.error("--warmup W needs 0 ≤ W < --iters and --lr-restarts 1")
    if args.pyr_fine_start and (args.param != "pyramid" or not 0 < args.pyr_fine_start < args.iters
                                or not any(k <= args.pyr_coarse_max for k in args.pyr_sizes)):
        p.error("--pyr-fine-start needs --param pyramid, 0 < start < --iters and at least one level ≤ --pyr-coarse-max")
    if args.accum < 1 or (args.accum > 1 and args.accum_until < 1):
        p.error("--accum A > 1 needs --accum-until ≥ 1")
    if (args.accum > 1 or args.accum_schedule is not None) and args.siamese_k == 1 and (
            args.accum_combine != "mean" or args.accum_neighbour > 0 or args.outer_cutmix_sc > 0):
        p.error("with --siamese-k 1, accumulation averages A real outer batches through one trajectory "
                "(exact: the inner run does not depend on the real batch); --accum-combine/--accum-neighbour/"
                "--outer-cutmix-sc are only wired for --siamese-k > 1")
    if args.accum_schedule is not None:
        if args.accum > 1:
            p.error("--accum-schedule replaces --accum")
        try:
            args.accum_schedule = parse_accum_schedule(args.accum_schedule)
        except ValueError as e:
            p.error(str(e))
    if not 0 < args.inner_area_min <= 1 or args.accum_neighbour < 0 or not 0.5 < args.accum_agree <= 1:
        p.error("need 0 < --inner-area-min ≤ 1, --accum-neighbour ≥ 0, 0.5 < --accum-agree ≤ 1")
    if args.bpool_arch is not None and (args.siamese_k < 2 or not 0 <= args.bpool_weight <= 1):
        p.error("--bpool-arch needs --siamese-k > 1 and 0 ≤ --bpool-weight ≤ 1")
    if args.dino_mode is not None and (args.param != "pixels" or not 0 < args.dino_share < 1):
        p.error("--dino-mode needs --param pixels and 0 < --dino-share < 1")
    if args.dino_grad_blur < 0 or (args.dino_grad_blur > 0 and args.dino_mode is None):
        p.error("--dino-grad-blur needs --dino-mode and σ ≥ 0")
    if args.stop_at is not None and not 0 <= args.stop_at < args.iters:
        p.error("--stop-at K needs 0 ≤ K < --iters")
    if (args.state_every or args.resume_state) and args.soft_labels:
        p.error("--state-every / --resume-state do not save soft-label logits")
    if not 0 <= args.outer_cutmix_sc <= 1:
        p.error("--outer-cutmix-sc needs a probability in [0, 1]")
    if not 0 <= args.inner_cutmix <= 1:
        p.error("--inner-cutmix needs a probability in [0, 1]")
    if args.rot90_every < 0 or args.rot90_every == 1 or (args.rot90_every and args.param != "pixels"):
        p.error("--rot90-every N needs N ≥ 2 and --param pixels")
    if (args.outer_sampling == "tilt") != (args.tilt is not None) or not 0 <= args.tilt_mix <= 1 or args.tilt_power <= 0:
        p.error("--outer-sampling tilt needs --tilt {hard,easy} (and vice versa), 0 ≤ --tilt-mix ≤ 1")
    if args.lr_restarts < 1 or args.iters % args.lr_restarts:
        p.error("--lr-restarts N needs N ≥ 1 dividing --iters")
    if args.relabel_every is not None and (args.relabel_every < 1 or args.param != "pixels" or args.soft_labels
                                           or args.image_classes is not None or args.class_groups is not None):
        p.error("--relabel-every K needs K ≥ 1, --param pixels, hard labels, no --image-classes/--class-groups")
    if args.supcon_weight > 0 and args.ipc != 1:
        p.error("--supcon-weight uses the synthetic images as one prototype per class, so it needs --ipc 1")
    if args.nested_ipc is not None and not (0 < args.nested_ipc < args.ipc and not args.soft_labels):
        p.error("--nested-ipc needs 0 < K < --ipc and hard labels")
    if args.image_classes is not None and (args.init_from is None or args.nested_ipc is not None or args.soft_labels
                                           or args.dm_weight > 0 or args.sep_weight > 0 or args.supcon_weight > 0):
        p.error("--image-classes is only wired for --init-from, hard labels, and no nested/dm/sep/supcon terms")
    if args.init_lbp is not None and args.init_eigen is not None:
        p.error("--init-lbp and --init-eigen are separate starts; pick one")
    if args.ce_weight <= 0 and args.tm_expert is None:
        p.error("--ce-weight 0 needs --tm-expert (otherwise there is no outer loss)")
    if args.tm_expert is not None and (args.nested_ipc is not None or args.soft_labels or args.supcon_weight > 0):
        p.error("--tm-expert is only wired for the direct hard-label run (no nested/soft-label/supcon)")
    if args.exact_view and not args.evaluator_augs:
        p.error("--exact-view needs --evaluator-augs")
    if args.siamese_k < 1 or (args.siamese_weight > 0 and args.siamese_k < 2):
        p.error("--siamese-weight needs --siamese-k ≥ 2")
    if (args.siamese_warmup_frac > 0 or args.siamese_stopgrad) and args.siamese_weight <= 0:
        p.error("--siamese-warmup-frac / --siamese-stopgrad need --siamese-weight > 0")
    if args.siamese_k > 1 and (args.soft_labels or args.tm_expert is not None or args.supcon_weight > 0
                               or args.evaluator_augs):
        p.error("--siamese-k > 1 is only wired for hard labels without tm/supcon/evaluator-augs")
    if (args.siamese_strat or args.head_pool > 0 or args.siamese_worst > 0) and args.siamese_k < 2:
        p.error("--siamese-strat / --head-pool / --siamese-worst need --siamese-k ≥ 2")
    if args.siamese_worst != 0 and not 1 <= args.siamese_worst < args.siamese_k:
        p.error("--siamese-worst M needs 1 ≤ M < --siamese-k")
    if args.head_pool < 0:
        p.error("--head-pool must be ≥ 0")
    if args.head_pool_fresh and (args.head_pool > 0 or args.siamese_k < 2):
        p.error("--head-pool-fresh replaces --head-pool N and needs --siamese-k ≥ 2")
    if args.head_pool_anchor and args.head_pool == 0 and not args.head_pool_fresh:
        p.error("--head-pool-anchor needs --head-pool N > 0 or --head-pool-fresh")
    if args.sigreg_weight < 0 or args.sigreg_proj < 1 or args.sigreg_augs < 1:
        p.error("--sigreg-weight ≥ 0, --sigreg-proj ≥ 1, --sigreg-augs ≥ 1")
    if args.class_groups is not None and (args.soft_labels or args.teacher_ckpt is not None or args.tm_expert is not None
                                          or args.image_classes is not None or args.dm_weight > 0
                                          or args.sep_weight > 0 or args.supcon_weight > 0 or args.sigreg_weight > 0):
        p.error("--class-groups is only wired for hard labels without teacher/tm/image-classes/dm/sep/supcon/sigreg")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2) + "\n")
    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, _ = load_split(root, "train", classes)
    if args.real_pool == "test-oracle":
        if args.add_val_frac > 0 or args.init in ("typical",) or args.init_from is None:
            raise ValueError("--real-pool test-oracle is wired only for --init-from without --add-val-frac")
        if args.outer_sampling != "random" or args.sep_weight > 0 or args.min_agreement is not None \
                or args.dino_mode is not None:
            raise ValueError("--real-pool test-oracle: train-indexed caches (embeddings, DINO) are not aligned with test")
        oracle = pd.read_csv(Path(__file__).resolve().parents[1] / "outputs/oracle_test/test_labels.csv", dtype=str)
        train_u8 = torch.from_numpy(np.stack([np.asarray(Image.open(root / "test" / f).convert("RGB"))
                                              for f in oracle["filename"]])).permute(0, 3, 1, 2).contiguous()
        train_y = torch.tensor([classes.index(c) for c in oracle["label"]])
        print(f"ORACLE real pool: {len(train_y)} test images with recovered labels (train not used)", flush=True)
    val_u8, val_y, val_names = load_split(root, "validation", classes)
    if args.add_val_frac > 0:
        perm = torch.randperm(len(val_y), generator=torch.Generator().manual_seed(1234))
        moved, kept = perm[:round(args.add_val_frac * len(val_y))], perm[round(args.add_val_frac * len(val_y)):]
        train_u8, train_y = torch.cat([train_u8, val_u8[moved]]), torch.cat([train_y, val_y[moved]])
        val_u8, val_y = val_u8[kept], val_y[kept]
        pd.DataFrame({"filename": [val_names[i] for i in kept.tolist()],
                      "label": [classes[c] for c in val_y.tolist()]}).to_csv(args.out / "val_holdout.csv", index=False)
        print(f"real pool: train + {len(moved)} validation images; {len(kept)} validation images held out", flush=True)
    group_of = torch.arange(len(classes))  # fine class -> inner label (identity unless --class-groups)
    if args.class_groups is not None:
        class_groups = json.loads(args.class_groups.read_text())["groups"]
        if sorted(c for g in class_groups for c in g) != list(range(len(classes))):
            raise ValueError(f"{args.class_groups}: groups {class_groups} do not partition {len(classes)} classes")
        for gi, g in enumerate(class_groups):
            group_of[g] = gi
        val_y = group_of[val_y]  # val accuracy is measured at group level
        print(f"class groups: {class_groups} -> {len(class_groups)}-way inner head", flush=True)
    n_out = int(group_of.max()) + 1
    train_u8, train_y, val_u8, val_y = (t.to(device) for t in (train_u8, train_y, val_u8, val_y))
    group_of = group_of.to(device)
    train_t = group_of[train_y]  # outer-loss targets; train_y stays fine for class-balanced sampling

    model = dd2018.evaluator_init(n_out).to(device)
    model.requires_grad_(False)
    theta0 = {k: v.detach() for k, v in model.named_parameters()}

    gen = torch.Generator().manual_seed(args.seed)
    image_classes = torch.tensor(args.image_classes) if args.image_classes is not None else torch.arange(len(classes))
    labels = image_classes.repeat_interleave(args.ipc).to(device)
    missing = torch.isin(val_y, image_classes.to(device), invert=True)  # val images of classes with no synthetic image
    emb =(selection.train_embeddings(root)
           if (args.init == "typical" or args.min_agreement is not None or args.outer_sampling in ("strata", "tilt")
               or args.sep_weight > 0) else None)
    if args.init_from is not None:
        init01 = load_candidate(args.init_from, classes, labels.cpu()).to(device)
    else:
        init01 = init_images(args, train_u8.cpu(), train_y.cpu(), len(classes), gen, emb).to(device)
    if args.init_eigen is not None:
        init01 = eigen_init(init01, labels.cpu(), train_u8.cpu(), train_y.cpu(), args.init_eigen)
        print(f"eigen init: class mean + top-{args.init_eigen} eigen-images of each start image", flush=True)
    if args.init_lbp is not None:
        init01 = lbp_init(init01, args.init_lbp, args.lbp_amp)
        print(f"LBP init ({args.init_lbp}, amp {args.lbp_amp})", flush=True)
    labels_fine = labels  # saved with the candidate; `labels` below is what the inner evaluator trains on
    labels = group_of[labels]
    if args.param == "lowres":
        param = torch.zeros(len(init01), 3, args.lowres_size, args.lowres_size, device=device, requires_grad=True)
        render = lambda: (init01 + F.interpolate(param, size=64, mode="bilinear", align_corners=False)).clamp(0, 1)
        params = [param]
    elif args.param == "pyramid":
        params = [torch.zeros(len(init01), 3, k, k, device=device, requires_grad=True) for k in args.pyr_sizes]
        param = params[0]

        def render() -> torch.Tensor:
            delta = sum(z if z.shape[-1] == 64 else F.interpolate(z, size=64, mode="bilinear", align_corners=False)
                        for z in params)
            return (init01 + delta).clamp(0, 1)
    elif args.param == "dct":
        dct_m = dct_matrix(64, device)  # orthonormal: X = Mᵀ C M, C = M X Mᵀ
        coef0 = dct_m @ init01 @ dct_m.T
        kd = args.dct_keep
        param = torch.zeros(len(init01), 3, kd, kd, device=device, requires_grad=True)
        render = lambda: (dct_m.T @ (coef0 + F.pad(param, (0, 64 - kd, 0, 64 - kd))) @ dct_m).clamp(0, 1)
        params = [param]
    elif args.param == "flow":
        prior = flow_prior.load_prior(args.flow_ckpt, device)
        if args.flow_init == "invert":
            z0 = flow_prior.invert(prior, init01, args.flow_steps, args.flow_t_start)
        else:
            z0 = torch.randn(init01.shape, generator=torch.Generator().manual_seed(args.seed)).to(device)
        param = z0.clone().requires_grad_(True)
        render = lambda: flow_prior.sample(prior, param, args.flow_steps, args.flow_t_start)
        params = [param]
        with torch.no_grad():
            start_err = (render() - init01).abs().mean().item()
        print(f"flow prior {args.flow_ckpt}: z0 = {args.flow_init}, {args.flow_steps} Euler steps from t = "
              f"{args.flow_t_start}, "
              f"|G(z0) − start| = {start_err:.4f} (mean abs pixel)", flush=True)
    else:
        param = init01.clone().requires_grad_(True)
        render = lambda: param
        params = [param]
    feats: dict[str, torch.Tensor] = {}
    if (args.head_align > 0 or args.dm_weight > 0 or args.supcon_weight > 0 or args.sep_weight > 0
            or args.sigreg_weight > 0):
        # capture the CLS features entering the head while feats["on"] is set
        model.heads.register_forward_hook(lambda m, i, o: feats.__setitem__("f", i[0]) if feats.get("on") else None)
    if args.head_align > 0:
        head_w0 = F.normalize(theta0["heads.head.weight"], dim=1)
    head_ref = {"w": head_w0} if args.head_align > 0 else {}  # head rows --head-align aligns to (per branch)
    head_pool = [theta0 | {k: v.to(device) for k, v in dd2018.head_init(n_out, 1000 + i).items()}
                 for i in range(args.head_pool)]
    sim_heads = {s: theta0 | {k: v.to(device) for k, v in dd2018.head_init(n_out, s).items()}
                 for s in args.sim_head_seeds}
    if head_pool:
        print(f"head pool: {len(head_pool)} evaluator heads (baseline --seed 1000 … {999 + len(head_pool)})", flush=True)
    if args.teacher_ckpt is not None:  # teacher log-probs (temperature T) on every real train image, once
        ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
        if ckpt["classes"] != classes:
            raise ValueError(f"teacher classes {ckpt['classes']} != {classes}")
        teacher = dd2018.evaluator_init(len(classes)).to(device).eval()
        teacher.load_state_dict(ckpt["model_state"])
        with torch.no_grad():
            t_logits = torch.cat([teacher(dd2018.eval_view(train_u8[i:i + 512].float() / 255))
                                  for i in range(0, len(train_y), 512)])
        teacher_logp = F.log_softmax(t_logits / args.teacher_temp, dim=1)
        print(f"teacher {args.teacher_ckpt}: train acc {(t_logits.argmax(1) == train_y).float().mean().item():.4f}",
              flush=True)
        del teacher, ckpt, t_logits
    if args.observer_ce > 0:
        ckpt = torch.load(args.observer_ckpt, map_location="cpu", weights_only=True)
        if ckpt["classes"] != classes:
            raise ValueError(f"observer classes {ckpt['classes']} != {classes}")
        observer = dd2018.evaluator_init(len(classes)).to(device).eval()
        observer.load_state_dict(ckpt["model_state"])
        observer.requires_grad_(False)
        del ckpt
    if args.tm_expert is not None:  # trajectory-matching target θ* and its normaliser ‖θ0 − θ*‖²
        if args.tm_expert.startswith("real:"):
            tm_target = trajectory.train_real_expert(model, train_u8, train_y, int(args.tm_expert[5:]), args.seed)
        else:
            tm_target = trajectory.load_checkpoint_expert(Path(args.tm_expert), list(theta0), device)
        tm_raw_acc = dd2018.accuracy(model, tm_target, val_u8, val_y)
        if args.tm_box is not None:
            tm_target = trajectory.box_project(theta0, tm_target, args.tm_box * sum(dd2018.inner_lrs()))
        tm_w = {k: torch.ones((), device=device) for k in theta0}
        if args.tm_fisher > 0:  # diag E[g²] at θ* over real batches (eval view, the outer loss's input)
            fgen = torch.Generator(device=device).manual_seed(args.seed + 7)
            leaf_f = {k: v.detach().clone().requires_grad_(True) for k, v in tm_target.items()}
            fisher = {k: torch.zeros_like(v) for k, v in tm_target.items()}
            for _ in range(args.tm_fisher):
                bidx = torch.randint(len(train_y), (32,), device=device, generator=fgen)
                ce = F.cross_entropy(functional_call(model, leaf_f, (dd2018.eval_view(train_u8[bidx].float() / 255),)),
                                     train_y[bidx])
                for k, g in zip(leaf_f, torch.autograd.grad(ce, list(leaf_f.values()))):
                    fisher[k] += g.pow(2)
            mean_f = sum(f.sum() for f in fisher.values()) / sum(f.numel() for f in fisher.values())
            tm_w = {k: f / mean_f for k, f in fisher.items()}
            del leaf_f, fisher
        tm_norm = sum((tm_w[k] * (tm_target[k] - theta0[k]).pow(2)).sum() for k in theta0)
        print(f"TM target {args.tm_expert} (box {args.tm_box}): val acc raw {tm_raw_acc:.4f}, "
              f"target {dd2018.accuracy(model, tm_target, val_u8, val_y):.4f}, ‖θ0 − θ*‖² {tm_norm.item():.4g}",
              flush=True)

    def real_loss(params: dict[str, torch.Tensor], chunk: torch.Tensor, w: torch.Tensor,
                  x: torch.Tensor, return_logits: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Weighted outer loss on real images `chunk` (pre-viewed as `x`) under parameters `params`."""
        feats["on"] = args.head_align > 0
        logits = functional_call(model, params, (x,))
        per = F.cross_entropy(logits, train_t[chunk], reduction="none")
        if args.teacher_ckpt is not None:
            kl = F.kl_div(F.log_softmax(logits / args.teacher_temp, dim=1), teacher_logp[chunk],
                          log_target=True, reduction="none").sum(1)
            per = (1 - args.teacher_mix) * per + args.teacher_mix * args.teacher_temp ** 2 * kl
        loss = (w * per).sum()
        if args.head_align > 0:
            cos = F.normalize(feats.pop("f"), dim=1) @ head_ref["w"].T
            loss = loss + args.head_align * (w * F.cross_entropy(args.head_scale * cos, train_t[chunk],
                                                                 reduction="none")).sum()
        feats["on"] = False
        return (loss, logits) if return_logits else loss

    def cls_features(params: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        feats["on"] = True
        functional_call(model, params, (x,))
        feats["on"] = False
        return feats.pop("f")

    if args.dm_weight > 0:  # real class centres at θ0 (unit-normalised CLS features, mean per class, renormalised)
        with torch.no_grad():
            f_real = torch.cat([F.normalize(cls_features(theta0, dd2018.eval_view(train_u8[i:i + 512].float() / 255)),
                                            dim=1) for i in range(0, len(train_y), 512)])
            centres = F.normalize(torch.stack([f_real[train_y == c].mean(0) for c in range(len(classes))]), dim=1)
            del f_real
    if args.sigreg_weight > 0:  # real θ0 CLS features (same view and normalisation as --dm-weight) and their whitening
        with torch.no_grad():
            sig_real = torch.cat([F.normalize(cls_features(theta0, dd2018.eval_view(train_u8[i:i + 512].float() / 255)),
                                              dim=1) for i in range(0, len(train_y), 512)])
            sig_whiten = sigreg.Whitener(sig_real)
            sig_real = sig_whiten(sig_real)
        sig_y = train_y.to(device)
    sig_gen = torch.Generator(device=device).manual_seed(args.seed + 7)
    dm_gen = torch.Generator(device=device).manual_seed(args.seed + 2)
    noise_gen = torch.Generator(device=device).manual_seed(args.seed + 3)
    pool_gen = torch.Generator().manual_seed(args.seed + 6)  # --head-pool draws
    sep_gen = torch.Generator(device=device).manual_seed(args.seed + 4)
    obs_gen = torch.Generator(device=device).manual_seed(args.seed + 5)
    if args.dino_mode is not None:  # frozen DINOv2 + real-train CLS features (cached by scripts/dino_realism.py)
        dino_gen = torch.Generator(device=device).manual_seed(args.seed + 8)
        dino = torch.hub.load(str(Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"), "dinov2_vitb14_reg",
                              source="local").to(device).eval().requires_grad_(False)
        dino_cache = Path(__file__).resolve().parents[1] / "outputs/dino_realism/cache/train_dinov2_vitb14_reg.pt"
        if not dino_cache.exists():
            raise FileNotFoundError(f"{dino_cache}: run scripts/dino_realism.py first")
        dino_real, dino_y = torch.load(dino_cache)
        if not torch.equal(dino_y.to(device), train_y):
            raise ValueError("DINO feature cache is not aligned with train.csv")
        dino_real, dino_y = dino_real.to(device), dino_y.to(device)
        dino_pools = [(dino_y == c).nonzero().squeeze(1) for c in range(len(classes))]
        dino_anchor = torch.stack([dino_pools[c][torch.randint(len(dino_pools[c]), (1,), device=device,
                                                               generator=dino_gen)] for c in labels_fine.tolist()]).squeeze(1)
        print(f"DINO prior: mode {args.dino_mode}, gradient share {args.dino_share}", flush=True)
    if args.sep_weight > 0:  # class-pair confusability from real-train kNN on frozen ViT embeddings
        nn_idx, _ = selection.knn(emb, args.sep_k)
        y_t = train_y.to(nn_idx.device)
        mix = torch.zeros(len(classes), len(classes), device=device)
        mix.index_put_((y_t[:, None].expand_as(nn_idx).flatten(), y_t[nn_idx].flatten()),
                       torch.ones(nn_idx.numel(), device=device), accumulate=True)
        mix = mix / mix.sum(1, keepdim=True)
        sep_w = (mix + mix.T) / 2
        sep_w.fill_diagonal_(0)
        sep_w = sep_w / sep_w.sum()
        top = [(sep_w[a, b].item(), classes[a], classes[b]) for a in range(len(classes)) for b in range(a + 1, len(classes))]
        print("sep pair weights (top 5):", [(f"{w:.3f}", a, b) for w, a, b in sorted(top, reverse=True)[:5]], flush=True)
        del nn_idx

    def perturbed(base: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in base.items():
            n = torch.randn(v.shape, device=device, generator=noise_gen)
            out[k] = v + args.theta_noise * v.norm() * n / n.norm().clamp_min(1e-12)
        return out

    def perturbed_theta0() -> dict[str, torch.Tensor]:
        return perturbed(theta0)
    pool = torch.arange(len(train_y), device=device)
    if args.min_agreement is not None:
        agree = torch.from_numpy(selection.knn_agreement(emb, train_y.cpu().numpy())).to(device)
        pool = pool[agree >= args.min_agreement]
        print(f"outer pool: kept {len(pool)} / {len(train_y)} train images (10-NN agreement ≥ {args.min_agreement})",
              flush=True)
    class_pools = [pool[train_y[pool] == c] for c in range(len(classes))]
    if args.outer_sampling == "tilt":
        a = torch.from_numpy(selection.knn_agreement(emb, train_y.cpu().numpy())).to(device)[pool]
        t = (1 - a if args.tilt == "hard" else a) ** args.tilt_power + 0.05
        tilt_p = torch.zeros(len(pool), device=device)
        for c in range(len(classes)):
            m = train_y[pool] == c
            tilt_p[m] = m.sum() / len(pool) * t[m] / t[m].sum()  # class share kept, tilted within the class
        tilt_p = (1 - args.tilt_mix) * tilt_p + args.tilt_mix / len(pool)
        low = a < 0.5
        print(f"outer tilt {args.tilt} (γ {args.tilt_power}, mix {args.tilt_mix}): P(agreement < 0.5) {tilt_p[low].sum().item():.3f} "
              f"vs uniform {low.float().mean().item():.3f}; P(agreement = 1) {tilt_p[a == 1].sum().item():.3f} "
              f"vs {(a == 1).float().mean().item():.3f}", flush=True)
    if args.outer_sampling == "strata":
        stratum = torch.from_numpy(selection.class_clusters(emb, train_y.cpu().numpy(), args.strata_k)).to(device)
        strata_pools = [pool[stratum[pool] == h] for h in torch.unique(stratum[pool]).tolist()]
        strata_w = torch.tensor([len(sp) / len(pool) for sp in strata_pools], device=device)
        strata_n = [max(1, round(args.outer_batch * w.item())) for w in strata_w]
        print(f"outer strata: {len(strata_pools)} (class × {args.strata_k} clusters), "
              f"{sum(strata_n)} real images per step", flush=True)

    outer_mix: dict = {}

    def sample_outer(gen_: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Real-image indices for one outer step and their loss weights (summing to 1); with --outer-cutmix-sc also
        draws this step's same-class CutMix of those images (read back per chunk by `real01`)."""
        idx, wts = _sample_outer(gen_)
        if args.outer_cutmix_sc > 0:
            g, n, size = gens["omix"], len(idx), train_u8.shape[-1]
            rand = lambda *sh: torch.rand(*sh, generator=g, device=device)
            partner = idx.clone()
            for c, cp in enumerate(class_pools):
                m = train_y[idx] == c
                if m.any():
                    partner[m] = cp[torch.randint(len(cp), (int(m.sum()),), generator=g, device=device)]
            side = (size * (1 - rand(n)).sqrt()).round()
            cy, cx = (rand(n) * size).floor(), (rand(n) * size).floor()
            r = torch.arange(size, device=device, dtype=torch.float32)
            in_y = (r[None] >= (cy - side // 2)[:, None]) & (r[None] < (cy + side // 2)[:, None])
            in_x = (r[None] >= (cx - side // 2)[:, None]) & (r[None] < (cx + side // 2)[:, None])
            mask = (in_y[:, :, None] & in_x[:, None, :] & (rand(n) < args.outer_cutmix_sc)[:, None, None])[:, None]
            x = torch.where(mask, train_u8[partner], train_u8[idx]).float() / 255
            outer_mix.update(idx=idx, x01=x, mixed_frac=float(mask.float().mean()))
        return idx, wts

    def real01(chunk: torch.Tensor) -> torch.Tensor:
        """The real outer images of `chunk` (a split of this step's idx) in [0, 1], CutMixed when enabled."""
        if args.outer_cutmix_sc <= 0:
            return train_u8[chunk].float() / 255
        base = outer_mix["idx"]
        if chunk.untyped_storage().data_ptr() != base.untyped_storage().data_ptr():
            raise RuntimeError("real01: chunk is not a split of this step's outer indices")
        off = chunk.storage_offset() - base.storage_offset()
        return outer_mix["x01"][off:off + len(chunk)]

    def _sample_outer(gen_: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        if args.outer_sampling == "strata":
            idx = torch.cat([sp[torch.randint(len(sp), (k,), device=device, generator=gen_)]
                             for sp, k in zip(strata_pools, strata_n)])
            wts = torch.cat([w.expand(k) / k for w, k in zip(strata_w, strata_n)])
            return idx, wts
        if args.outer_sampling == "tilt":
            idx = pool[torch.multinomial(tilt_p, args.outer_batch, replacement=True, generator=gen_)]
            return idx, torch.full((len(idx),), 1 / len(idx), device=device)
        if args.outer_sampling == "random":
            idx = pool[torch.randint(len(pool), (args.outer_batch,), device=device, generator=gen_)]
            return idx, torch.full((len(idx),), 1 / len(idx), device=device)
        counts = [args.outer_batch // len(classes)] * len(classes)
        for c in torch.randperm(len(classes), device=device, generator=gen_)[:args.outer_batch % len(classes)].tolist():
            counts[c] += 1
        idx = torch.cat([cp[torch.randint(len(cp), (k,), device=device, generator=gen_)]
                         for cp, k in zip(class_pools, counts)])
        return idx, torch.full((len(idx),), 1 / len(idx), device=device)

    def siamese_grads(imgs: torch.Tensor, labs: torch.Tensor, batches_: list, store_: str, weight: float,
                      eps: float, idx: torch.Tensor, wts: torch.Tensor, lam: float) -> tuple[torch.Tensor, float, dict]:
        """d(outer loss)/d imgs for K = --siamese-k evaluator runs on `imgs` with independent augmentation draws.

        Outer loss = weight·(mean_k L(θ_T^k) + λ·mean over pairs of Σ_i w_i·symKL(p_k(x_i), p_l(x_i))) on the
        same real batch (with --siamese-stopgrad: λ·mean_k Σ_i w_i·KL(sg(p̄(x_i)) || p_k(x_i))); each branch's
        dθ_T^k is then pulled back through its own stored trajectory. `siam_kl` always logs the pairwise symKL.
        --siamese-strat draws the K augmentation tables jointly (stratified), --head-pool gives each branch its own
        evaluator head, --siamese-worst M replaces mean_k L(θ_T^k) by the mean over the M largest (chosen on a
        no-grad pass over the same batch)."""
        tables = (dd2018.stratified_aug_tables(args.siamese_k, len(imgs), aug_gen) if args.siamese_strat
                  else [None] * args.siamese_k)
        if args.head_pool_fresh:
            starts = [theta0 | dd2018.random_head(theta0["heads.head.weight"].shape, pool_gen, device)
                      for _ in range(args.siamese_k)]
        elif head_pool:
            starts = [head_pool[j] for j in torch.randint(len(head_pool), (args.siamese_k,), generator=pool_gen).tolist()]
        else:
            starts = [theta0] * args.siamese_k
        if args.head_pool_anchor:
            starts[0] = theta0
        if args.theta_noise > 0:  # model augmentation: each branch of each draw from its own perturbed weights
            starts = [perturbed(s) for s in starts]
        heads = [F.normalize(s["heads.head.weight"], dim=1) for s in starts] if args.head_align > 0 else []
        trajs, leaves = [], []
        for k in range(args.siamese_k):
            theta_T, traj = dd2018.train_forward(model, starts[k], imgs, labs, aug_gen, batches_, args.inner_chunk,
                                                 store=store_, eps=eps, aug_table=tables[k],
                                                 cutmix=cutmix, area_min=args.inner_area_min)
            trajs.append(traj)
            leaves.append({k: v.requires_grad_(True) for k, v in zip(traj.names, theta_T)})
            del theta_T
        task_w = None  # per-branch weights of the task loss; None = plain mean
        if args.siamese_worst > 0:
            with torch.no_grad():
                full = [0.0] * args.siamese_k
                for chunk, w in zip(idx.split(args.outer_chunk), wts.split(args.outer_chunk)):
                    x = dd2018.eval_view(real01(chunk))
                    for k, leaf in enumerate(leaves):
                        if heads:
                            head_ref["w"] = heads[k]
                        full[k] += real_loss(leaf, chunk, w, x).item()
            worst = sorted(range(args.siamese_k), key=lambda k: full[k], reverse=True)[:args.siamese_worst]
            task_w = [1 / args.siamese_worst if k in worst else 0.0 for k in range(args.siamese_k)]
        total, kl_total, agree, branch = 0.0, 0.0, 0.0, [0.0] * args.siamese_k
        pairs = [(a, b) for a in range(args.siamese_k) for b in range(a + 1, args.siamese_k)]
        for chunk, w in zip(idx.split(args.outer_chunk), wts.split(args.outer_chunk)):
            x = dd2018.eval_view(real01(chunk))
            losses, logps = [], []
            for k, leaf in enumerate(leaves):
                if heads:
                    head_ref["w"] = heads[k]
                loss_k, logits_k = real_loss(leaf, chunk, w, x, return_logits=True)
                losses.append(loss_k)
                logps.append(F.log_softmax(logits_k, dim=1))
                branch[k] += loss_k.item()
            kl = sum((w * ((logps[a].exp() - logps[b].exp()) * (logps[a] - logps[b])).sum(1)).sum()
                     for a, b in pairs) / len(pairs)
            if args.siamese_stopgrad:
                log_mean = (torch.logsumexp(torch.stack(logps), 0) - math.log(len(logps))).detach()
                consistency = sum((w * (log_mean.exp() * (log_mean - lp)).sum(1)).sum() for lp in logps) / len(logps)
            else:
                consistency = kl
            task = (sum(losses) / len(losses) if task_w is None
                    else sum(c * l for c, l in zip(task_w, losses) if c > 0))
            loss = weight * (task + lam * consistency)
            loss.backward()
            total += loss.item()
            kl_total += kl.item()
            agree += sum((w * (logps[a].argmax(1) == logps[b].argmax(1))).sum().item() for a, b in pairs) / len(pairs)
        dimgs = torch.zeros_like(imgs)
        for traj, leaf in zip(trajs, leaves):
            dtheta = [leaf[k].grad for k in traj.names]
            if dtheta[0] is None:  # branch outside the --siamese-worst set with λ = 0: no gradient reaches it
                continue
            dimgs += dd2018.train_backward(model, traj, imgs, labs, dtheta, args.inner_chunk)[0]
            del dtheta
        del trajs, leaves
        rec = {"siam_kl": round(kl_total, 5), "siam_agree": round(agree, 4),
               "siam_branch_loss": [round(b, 5) for b in branch]}
        if task_w is not None:
            rec["siam_worst"] = [k for k, c in enumerate(task_w) if c > 0]
        return dimgs, total, rec

    def eps_at(it_: int) -> float:
        if args.eps_start is None:
            return dd2018.EPS
        frac = min(1.0, it_ / max(1, args.eps_anneal_frac * args.iters))
        return float(math.exp((1 - frac) * math.log(args.eps_start) + frac * math.log(dd2018.EPS)))
    groups = [{"params": params, "lr": args.lr}]
    label_logits = None
    if args.soft_labels:
        prior = torch.bincount(train_y, minlength=len(classes)).float().to(device)
        prior /= prior.sum()
        init_probs = (1 - args.label_mix) * F.one_hot(labels, len(classes)).float() + args.label_mix * prior
        label_logits = init_probs.log().requires_grad_(True)
        groups.append({"params": [label_logits], "lr": args.label_lr})
    opt = torch.optim.Adam(groups) if args.optim == "adam" else torch.optim.RAdam(groups)
    soft_probs = lambda: label_logits.softmax(1) if label_logits is not None else None
    train_labels = lambda: soft_probs().detach() if label_logits is not None else labels
    hard_labels = lambda: soft_probs().argmax(1) if label_logits is not None else labels
    if args.warmup > 0:
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=1 / args.warmup, total_iters=args.warmup),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters - args.warmup)], milestones=[args.warmup])
    else:
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters) if args.lr_restarts == 1 else
                 torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=args.iters // args.lr_restarts))
    aug_gen = torch.Generator(device=device).manual_seed(args.seed)
    batch_gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    batches = dd2018.evaluator_batches(len(labels))
    aug_table = dd2018.evaluator_aug_params if args.exact_view else (lambda n: dd2018.evaluator_augs(n)[0])
    real_view = dd2018.exact_eval_view if args.exact_view else dd2018.eval_view
    augs = aug_table(len(labels)) if args.evaluator_augs else None
    exact_gen = torch.Generator().manual_seed(args.seed + 3)
    relabel_gen = torch.Generator().manual_seed(args.relabel_seed)
    noise_gen = torch.Generator(device=device).manual_seed(args.noise_seed)
    gens = {"aug": aug_gen, "batch": batch_gen, "pool": pool_gen, "exact": exact_gen, "noise": noise_gen}
    if args.inner_cutmix > 0:  # own stream, so the crop/flip draws stay those of the plain recipe
        gens["mix"] = torch.Generator(device=device).manual_seed(args.seed + 7919)
    cutmix = (args.inner_cutmix, gens["mix"]) if args.inner_cutmix > 0 else None
    cnn = None
    if args.bpool_arch is not None:  # own crop/flip stream, so the ViT draws stay those of the plain recipe
        gens["bpool"] = torch.Generator(device=device).manual_seed(args.seed + 31337)
        cnn = cnn_branch.CNNBranch(args.bpool_arch, n_out, args.bpool_lr, device, args.seed)
        print(f"backbone pool: ViT + {args.bpool_arch} (inner lr {args.bpool_lr}), mix {args.bpool_mix} "
              f"w {args.bpool_weight}", flush=True)
    nbr_gen = torch.Generator(device=device).manual_seed(args.seed + 65537)
    if args.outer_cutmix_sc > 0:  # own stream: batches, heads and crops stay those of the plain recipe
        gens["omix"] = torch.Generator(device=device).manual_seed(args.seed + 104729)
    start_it = 0
    if args.resume_state is not None:
        state = torch.load(args.resume_state, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for z, z0 in zip(params, state["params"], strict=True):
                z.copy_(z0.to(device))
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        for k, g in gens.items():
            g.set_state(state["gens"][k])
        start_it = state["it"]
        print(f"resumed from {args.resume_state} at iteration {start_it}", flush=True)
    n_steps = sum(len(b) for b in batches)
    store = args.store or ("cuda" if n_steps <= 6 else "cpu")
    print(f"{len(labels)} images -> {n_steps} evaluator steps; trajectory stored on {store}", flush=True)
    sub = None
    if args.nested_ipc is not None:  # labels are class-major, so the first K of class c sit at c·ipc + j
        sub = ((torch.arange(len(classes)) * args.ipc)[:, None] + torch.arange(args.nested_ipc)).flatten().to(device)
        sub_batches = dd2018.evaluator_batches(len(sub))
        sub_augs = aug_table(len(sub)) if args.evaluator_augs else None
        sub_steps = sum(len(b) for b in sub_batches)
        sub_store = args.store or ("cuda" if sub_steps <= 6 else "cpu")
        print(f"nested subset: {len(sub)} images -> {sub_steps} evaluator steps (weight {args.nested_weight})",
              flush=True)
    log = (args.out / "log.jsonl").open("a")

    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):  # double backward support
        for it in range(start_it, args.iters + 1):
            record: dict = {"iter": it}
            if it % args.eval_every == 0 or it == args.iters:
                theta_T, _ = dd2018.train_forward(model, theta0, render().detach(), train_labels(), aug_gen, batches,
                                                  args.inner_chunk, store=None, aug_table=augs)
                theta = dict(zip(theta0, theta_T))
                full_acc = dd2018.accuracy(model, theta, val_u8, val_y, exact=args.exact_view)
                if missing.any():
                    record["sim_missing_acc"] = dd2018.accuracy(model, theta, val_u8[missing], val_y[missing], exact=args.exact_view)
                    record["sim_present_acc"] = dd2018.accuracy(model, theta, val_u8[~missing], val_y[~missing], exact=args.exact_view)
                if sub is None:
                    record["sim_val_acc"] = full_acc
                else:  # the subset is the primary candidate (what the watcher scores)
                    theta_T, _ = dd2018.train_forward(model, theta0, render().detach()[sub], labels[sub], aug_gen,
                                                      sub_batches, args.inner_chunk, store=None, aug_table=sub_augs)
                    record["sim_val_acc"] = dd2018.accuracy(model, dict(zip(theta0, theta_T)), val_u8, val_y, exact=args.exact_view)
                    record["sim_full_val_acc"] = full_acc
                record["sim_init_val_acc"] = dd2018.accuracy(model, theta0, val_u8, val_y, exact=args.exact_view) if it == 0 else None
                for s, start in sim_heads.items():  # the scored candidate (subset when nested) under other heads
                    cand, cand_y, cand_b = ((render().detach(), train_labels(), batches) if sub is None
                                            else (render().detach()[sub], labels[sub], sub_batches))
                    theta_T, _ = dd2018.train_forward(model, start, cand, cand_y, aug_gen, cand_b, args.inner_chunk,
                                                      store=None)
                    record[f"sim_val_acc_s{s}"] = dd2018.accuracy(model, dict(zip(theta0, theta_T)), val_u8, val_y, exact=args.exact_view)
            if args.state_every and it % args.state_every == 0:
                (args.out / "states").mkdir(exist_ok=True)
                torch.save({"it": it, "params": [z.detach().cpu() for z in params], "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "gens": {k: g.get_state() for k, g in gens.items()}},
                           args.out / "states" / f"it_{it:04d}.pt")
            if it % args.save_every == 0 or it == args.iters or it in args.keep_snapshot or it == args.stop_at:
                if sub is None:
                    save_candidate(args.out, render().detach(),
                                   (hard_labels() if args.class_groups is None else labels_fine).cpu(), classes,
                                   soft_probs())
                else:
                    save_candidate(args.out / "full_set", render().detach(), labels_fine.cpu(), classes)
                    save_candidate(args.out, render().detach()[sub], labels_fine[sub].cpu(), classes)
                if it in args.keep_snapshot:
                    shutil.copytree(args.out / "images", args.out / f"images_step{it}", dirs_exist_ok=True)
            if it == args.iters or it == args.stop_at:
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
                break

            if args.relabel_every is not None and it > 0 and it % args.relabel_every == 0:
                perm = torch.randperm(len(labels), generator=relabel_gen).to(device)
                with torch.no_grad():
                    param.copy_(param[perm])
                    for state in opt.state[param].values():
                        if torch.is_tensor(state) and state.shape == param.shape:
                            state.copy_(state[perm])
                record["relabel"] = it // args.relabel_every
            if args.rot90_every and it % args.rot90_every == args.rot90_every - 1:
                with torch.no_grad():
                    param.copy_(torch.rot90(param, 1, dims=(2, 3)))
                    if args.rot90_adam == "rotate":
                        for state in opt.state[param].values():
                            if torch.is_tensor(state) and state.shape == param.shape:
                                state.copy_(torch.rot90(state, 1, dims=(2, 3)))
                record["rot90"] = (it + 1) // args.rot90_every
            if args.kick_every is not None and it % args.kick_every == 0:
                with torch.no_grad():
                    param.add_(torch.randn(param.shape, generator=noise_gen, device=device) * args.kick_sigma).clamp_(0, 1)
                record["kick"] = args.kick_sigma

            t0 = time.time()
            probs = soft_probs()  # keeps the graph to label_logits
            y_inner = probs.detach() if probs is not None else labels
            eps = eps_at(it)
            images = render()  # graph to `param` (identity for pixels)
            theta_start = perturbed_theta0() if args.theta_noise > 0 else theta0
            exact = augs is not None and torch.rand((), generator=exact_gen).item() < args.evaluator_augs_prob
            record["exact_augs"] = exact if augs is not None else None
            if args.accum_schedule is not None:
                n_acc = next((a for a, u in args.accum_schedule if it < u), 1)
            else:
                n_acc = args.accum if it < args.accum_until else 1
            if args.siamese_k > 1:
                lam = args.siamese_weight
                if args.siamese_warmup_frac > 0:
                    lam *= min(1.0, it / (args.siamese_warmup_frac * args.iters))
                    record["siam_lambda"] = round(lam, 4)
                draws, outer_loss = [], 0.0
                for j in range(n_acc):  # each draw: its own real batch, heads and augmentations
                    idx, wts = sample_outer(batch_gen)
                    x_in = images.detach()
                    if args.accum_neighbour > 0 and j % 2 == 1:
                        x_in = (x_in + args.accum_neighbour * torch.randn(x_in.shape, device=device,
                                                                           generator=nbr_gen)).clamp(0, 1)
                    d, loss_a, rec = siamese_grads(x_in, labels, batches, store, 1.0, eps, idx, wts, lam)
                    record |= rec
                    if cnn is not None:
                        dc, loss_c = cnn.grads(x_in, labels, batches, gens["bpool"], real01, idx, wts,
                                               train_t, args.outer_chunk, eps)
                        d, rec = cnn_branch.combine(d, dc, args.bpool_mix, args.bpool_weight)
                        record |= rec | {"bpool_loss": round(loss_c, 5)}
                    if sub is not None:  # the subset trained alone under its own schedule, same real batch
                        dsub, nested_loss, rec = siamese_grads(x_in[sub], labels[sub], sub_batches,
                                                               sub_store, args.nested_weight, eps, idx, wts, lam)
                        if cnn is not None:
                            dsc, loss_sc = cnn.grads(x_in[sub], labels[sub], sub_batches, gens["bpool"],
                                                     real01, idx, wts, train_t, args.outer_chunk, eps)
                            dsub, rec_c = cnn_branch.combine(dsub, args.nested_weight * dsc, args.bpool_mix,
                                                             args.bpool_weight)
                            rec |= rec_c | {"bpool_loss": round(loss_sc, 5)}
                        d = d.index_add(0, sub, dsub)
                        record |= {"nested_loss": round(nested_loss, 5)} | {f"nested_{k}": v for k, v in rec.items()}
                    draws.append(d)
                    outer_loss += loss_a / n_acc
                dimages, rec_c = combine_draws(draws, args.accum_combine, args.accum_agree, args.gaf_tau)
                del draws
                record |= rec_c
                record["accum"] = n_acc
                if outer_mix:
                    record["ocutmix_area"] = round(outer_mix["mixed_frac"], 4)
                opt.zero_grad(set_to_none=True)
                images.backward(dimages)  # into `param`
            else:
                theta_T, traj = dd2018.train_forward(model, theta_start, images.detach(), y_inner, aug_gen, batches,
                                                     args.inner_chunk, store=store, eps=eps,
                                                     aug_table=augs if exact else None, cutmix=cutmix)
                del theta_start
                opt.zero_grad(set_to_none=True)  # before the outer loop: --supcon-weight writes image grads there
                names = traj.names
                # dL/dθ_T on a real batch, chunked; then pull it back through the stored training trajectory.
                leaf = {k: v.requires_grad_(True) for k, v in zip(names, theta_T)}
                # accumulation here = the mean outer loss over A independent real batches (the gradient is linear in
                # the loss, so this equals averaging A draws; the trajectory does not depend on the real batch)
                outer = [sample_outer(batch_gen) for _ in range(n_acc)]
                idx = torch.cat([o[0] for o in outer])
                wts = torch.cat([o[1] for o in outer]) / n_acc
                del outer
                record["accum"] = n_acc
                outer_loss, supcon_total = 0.0, 0.0
                if args.tm_expert is not None:
                    tm = sum((tm_w[k] * (leaf[k] - tm_target[k]).pow(2)).sum() for k in names) / tm_norm
                    (args.tm_weight * tm).backward()
                    record["tm_loss"] = round(tm.item(), 6)
                    outer_loss += args.tm_weight * tm.item()
                for chunk, w in zip(idx.split(args.outer_chunk), wts.split(args.outer_chunk)):
                    if args.ce_weight <= 0:
                        break
                    x = real_view(real01(chunk))
                    loss = args.ce_weight * real_loss(leaf, chunk, w, x)
                    if args.supcon_weight > 0:
                        f_real = F.normalize(cls_features(leaf, x), dim=1)
                        protos = F.normalize(cls_features(leaf, dd2018.eval_view(render())), dim=1)  # fresh graph
                        sc = (w * F.cross_entropy(f_real @ protos.T / args.supcon_temp, train_y[chunk],
                                                  reduction="none")).sum()
                        loss = loss + args.supcon_weight * sc
                        supcon_total += sc.item()
                    loss.backward()
                    outer_loss += loss.item()
                dtheta = [leaf[k].grad for k in names]
                del leaf, theta_T
                dimages, dlabels = dd2018.train_backward(model, traj, images.detach(), y_inner, dtheta, args.inner_chunk)
                del traj, dtheta
                if sub is not None:  # the subset trained alone under its own schedule, same real batch
                    theta_T, traj = dd2018.train_forward(model, theta0, images.detach()[sub], labels[sub], aug_gen,
                                                         sub_batches, args.inner_chunk, store=sub_store, eps=eps,
                                                         aug_table=sub_augs, cutmix=cutmix)
                    leaf = {k: v.requires_grad_(True) for k, v in zip(traj.names, theta_T)}
                    nested_loss = 0.0
                    for chunk, w in zip(idx.split(args.outer_chunk), wts.split(args.outer_chunk)):
                        loss = args.nested_weight * real_loss(leaf, chunk, w, real_view(real01(chunk)))
                        loss.backward()
                        nested_loss += loss.item()
                    dtheta = [leaf[k].grad for k in traj.names]
                    del leaf, theta_T
                    dsub, _ = dd2018.train_backward(model, traj, images.detach()[sub], labels[sub], dtheta,
                                                    args.inner_chunk)
                    dimages = dimages.index_add(0, sub, dsub)
                    record["nested_loss"] = round(nested_loss, 5)
                images.backward(dimages)  # into `param`
                if probs is not None:
                    probs.backward(dlabels)
            if args.dm_weight > 0:
                x_syn = dd2018.train_view(render(), dd2018.sample_aug(len(labels), dm_gen))
                dm = (1 - (F.normalize(cls_features(theta0, x_syn), dim=1) * centres[labels]).sum(1)).mean()
                (args.dm_weight * dm).backward()
                record["dm_loss"] = round(dm.item(), 5)
            if args.sigreg_weight > 0:
                n_syn = len(labels)
                y_syn = labels.repeat(args.sigreg_augs)
                x_syn = dd2018.train_view(render().repeat(args.sigreg_augs, 1, 1, 1),
                                          dd2018.sample_aug(n_syn * args.sigreg_augs, sig_gen))
                f = sig_whiten(F.normalize(cls_features(theta0, x_syn), dim=1))
                dirs = sigreg.random_directions(f.shape[1], args.sigreg_proj, sig_gen, device)
                if args.sigreg_target == "gauss":
                    sig = sigreg.sigreg(f, dirs)
                elif args.sigreg_target == "real":
                    ref = sig_real[torch.randint(len(sig_real), (2048,), device=device, generator=sig_gen)]
                    sig = sigreg.sliced_cf_distance(f, ref, dirs)
                else:
                    sig = 0.0
                    for c in range(len(classes)):
                        pool_c = (sig_y == c).nonzero().squeeze(1)
                        ref = sig_real[pool_c[torch.randint(len(pool_c), (512,), device=device, generator=sig_gen)]]
                        sig = sig + sigreg.sliced_cf_distance(f[y_syn == c], ref, dirs) / len(classes)
                g_before = param.grad.clone()
                (args.sigreg_weight * sig).backward()
                record["sigreg_loss"] = round(sig.item(), 6)
                record["sigreg_grad_norm"] = round((param.grad - g_before).norm().item(), 6)
                record["grad_norm_before_sigreg"] = round(g_before.norm().item(), 6)
                del g_before
            if args.sep_weight > 0:
                x_syn = dd2018.train_view(render(), dd2018.sample_aug(len(labels), sep_gen))
                f = F.normalize(cls_features(theta0, x_syn), dim=1)
                f = F.normalize(torch.stack([f[labels == c].mean(0) for c in range(len(classes))]), dim=1)
                sep = (sep_w * (f @ f.T)).sum()
                (args.sep_weight * sep).backward()
                record["sep_loss"] = round(sep.item(), 5)
            if args.dino_mode is not None:
                x_syn = dd2018.train_view(render(), dd2018.sample_aug(len(labels_fine), dino_gen))
                f = F.normalize(dino(x_syn), dim=1)
                if args.dino_mode == "nn":
                    with torch.no_grad():
                        tgt = torch.stack([dino_real[dino_pools[c][(dino_real[dino_pools[c]] @ f[i]).argmax()]]
                                           for i, c in enumerate(labels_fine.tolist())])
                    dl = (1 - (f * tgt).sum(1)).mean()
                elif args.dino_mode == "anchor":
                    dl = (1 - (f * dino_real[dino_anchor]).sum(1)).mean()
                else:
                    dl = 0.0
                    for c in range(len(classes)):
                        ref = dino_real[dino_pools[c][torch.randint(len(dino_pools[c]), (256,), device=device,
                                                                    generator=dino_gen)]]
                        z = torch.cat([f[labels_fine == c], ref])
                        d2 = torch.cdist(z, z).pow(2)
                        k = torch.exp(-d2 / d2.detach()[d2.detach() > 0].median())
                        m = int((labels_fine == c).sum())
                        dl = dl + (k[:m, :m].mean() + k[m:, m:].mean() - 2 * k[:m, m:].mean()) / len(classes)
                g_dino = torch.autograd.grad(dl, param)[0]
                if args.dino_grad_blur > 0:
                    g_dino = gaussian_blur(g_dino, args.dino_grad_blur)
                g_main = param.grad.norm()
                scale = args.dino_share / (1 - args.dino_share) * g_main / (g_dino.norm() + 1e-20)
                param.grad.add_(scale * g_dino)
                record["dino_loss"] = round(float(dl), 6)
                record["dino_cos_to_main"] = round(float((g_dino * (param.grad - scale * g_dino)).sum()
                                                         / (g_dino.norm() * g_main + 1e-20)), 4)
            if args.observer_ce > 0:
                x_syn = dd2018.train_view(render(), dd2018.sample_aug(len(labels), obs_gen))
                obs = F.cross_entropy(observer(x_syn), labels)
                (args.observer_ce * obs).backward()
                record["observer_ce"] = round(obs.item(), 5)
            if args.supcon_weight > 0:
                record["supcon_loss"] = round(supcon_total, 5)
            if args.pyr_fine_start and it < args.pyr_fine_start:
                for k, z in zip(args.pyr_sizes, params):
                    if k > args.pyr_coarse_max:
                        z.grad = None  # Adam skips it; its state (incl. bias correction) starts at unfreeze
                record["pyr_frozen_fine"] = True
            grad_norm = math.sqrt(sum(float(z.grad.pow(2).sum()) for z in params if z.grad is not None))
            if not np.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite image gradient at iter {it}")
            if args.grad_blur > 0:
                with torch.no_grad():
                    param.grad.copy_(gaussian_blur(param.grad, args.grad_blur))
            opt.step()
            sched.step()
            with torch.no_grad():
                if args.param == "pixels":
                    if args.langevin_sigma > 0:
                        sigma_t = args.langevin_sigma * math.sqrt(max(sched.get_last_lr()[0], 0.0) / args.lr)
                        param.add_(torch.randn(param.shape, generator=noise_gen, device=device) * sigma_t)
                        record["langevin_sigma"] = round(sigma_t, 6)
                    param.clamp_(0, 1)
                elif args.param == "lowres":  # keep δ inside the reachable range so clamped pixels do not accumulate dead residual
                    lo = F.interpolate(-init01, size=args.lowres_size, mode="area")
                    param.copy_(torch.maximum(torch.minimum(param, lo + 1), lo))
            if probs is not None:
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(1)
                record |= {"label_entropy": round(ent.mean().item(), 4),
                           "own_class_prob": round(probs.gather(1, labels[:, None]).mean().item(), 4),
                           "argmax_changed": int((probs.argmax(1) != labels).sum().item())}
            record |= {"adam_eps": eps, "outer_loss": outer_loss, "grad_norm": grad_norm, "lr": sched.get_last_lr()[0],
                       "sec": round(time.time() - t0, 2), "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if it % 10 == 0:
                print(json.dumps(record), flush=True)

    if not args.no_final_eval:
        result = evaluate_candidate(args.out / "images", args.out / "eval")
        print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
