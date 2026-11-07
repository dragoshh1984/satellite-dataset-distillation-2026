"""SRe2L — Squeeze, Recover and Relabel (Yin, Xing & Shen, NeurIPS 2023, arXiv 2306.13092), hard-label variant.

Follows the authors' Tiny-ImageNet configuration (64×64 inputs, the same resolution as ours):
- Squeeze: ResNet-18 with a 3×3 stride-1 conv1 and no max-pool, trained from scratch on the train split
  (VILA-Lab tiny-imagenet `train_rn18.sh`: SGD lr 0.2, momentum 0.9, wd 1e-4, batch 256, 50 epochs, 5 linear
  warm-up epochs from 0.01·lr, cosine; RandomResizedCrop(64) + horizontal flip; normalised by the train split's
  own channel mean/std, as they used Tiny-ImageNet's).
- Recover (`recover_tiny.py`): one image per class from N(0, 1) in normalised space; Adam lr 0.1, betas
  (0.5, 0.9), cosine to 0 over --iters; each iteration RandomResizedCrop(64) + horizontal flip on the whole
  batch, then a random roll of ±jitter px; loss = CE(teacher(x), y) + r_bn · Σ_l (‖σ²_l − RV_l‖₂ + ‖μ_l − RM_l‖₂)
  over every BatchNorm input, the first BN weighted × first_bn_multiplier; pixels clipped to the valid range
  after each step; the last iterate is kept.
- --teacher vit (our adaptation, not in the paper): recover against a full-data baseline.py ViT-B/16 (`saola`)
  through the evaluator's eval view; the BN term becomes the distance of every LayerNorm input's per-channel
  mean / variance to the same statistics of real train images under that teacher. No squeeze.
- --init-from: start recover from a candidate set (e.g. real images) instead of N(0, 1).
- Relabel: not applicable. baseline.py trains on the hard labels in labels.csv, so the synthetic images are
  evaluated in the hard-label (HL) regime ("Hard Truths about Soft Labels", arXiv 2604.18811, Tab. 1).

Writes to --out: squeeze/model.pt + squeeze/log.jsonl (skipped with --squeeze-from), recover/log.jsonl,
images/ + labels.csv (the candidate set for eval_set.py), config.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill_dd2018 import load_candidate, load_split, save_candidate  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import data_root  # noqa: E402


def tiny_resnet18(num_classes: int) -> nn.Module:
    model = torchvision.models.resnet18(num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
    model.maxpool = nn.Identity()
    return model


def squeeze(args, train_u8, train_y, val_u8, val_y, mean, std, num_classes: int, device) -> nn.Module:
    model = tiny_resnet18(num_classes).to(device)
    opt =torch.optim.SGD(model.parameters(), lr=args.squeeze_lr, momentum=0.9, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_y) / args.squeeze_batch)
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=args.squeeze_warmup)
    main = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.squeeze_epochs - args.squeeze_warmup)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, main], milestones=[args.squeeze_warmup])
    aug = transforms.Compose([transforms.RandomResizedCrop(64, antialias=True), transforms.RandomHorizontalFlip()])
    gen = torch.Generator().manual_seed(args.seed)
    log = (args.out / "squeeze" / "log.jsonl").open("w")
    for epoch in range(args.squeeze_epochs):  # scheduler steps per epoch, as torchvision's reference train.py
        model.train()
        t0, total, n = time.time(), 0.0, 0
        perm = torch.randperm(len(train_y), generator=gen)
        for s in range(steps_per_epoch):
            idx = perm[s * args.squeeze_batch:(s + 1) * args.squeeze_batch]
            x = train_u8[idx].to(device).float() / 255
            x = torch.stack([aug(img) for img in x])  # per-image crop/flip, as a DataLoader transform would
            x = (x - mean) / std
            y = train_y[idx].to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)
        sched.step()
        rec = {"epoch": epoch + 1, "train_loss": total / n, "lr": opt.param_groups[0]["lr"],
               "val_acc": teacher_accuracy(model, val_u8, val_y, mean, std, device), "sec": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
    torch.save({"model": model.state_dict(), "mean": mean.cpu(), "std": std.cpu()}, args.out / "squeeze" / "model.pt")
    return model


@torch.no_grad()
def teacher_accuracy(model: nn.Module, u8: torch.Tensor, y: torch.Tensor, mean, std, device, bs: int = 1024) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(y), bs):
        x = (u8[i:i + bs].to(device).float() / 255 - mean) / std
        correct += (model(x).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return correct / len(y)


class BNFeatureHook:
    """Distance of a BN layer's batch input statistics to its running statistics (SRe2L `BNFeatureHook`)."""

    def __init__(self, module: nn.BatchNorm2d):
        self.module = module
        self.hook = module.register_forward_hook(self.hook_fn)
        self.r_feature = None

    def hook_fn(self, module, inputs, output):
        x = inputs[0]
        nch = x.shape[1]
        mean = x.mean([0, 2, 3])
        var = x.permute(1, 0, 2, 3).contiguous().reshape([nch, -1]).var(1, unbiased=False)
        self.r_feature = torch.norm(module.running_var.data - var, 2) + torch.norm(module.running_mean.data - mean, 2)


class LNFeatureHook:
    """ViT analogue of BNFeatureHook: LayerNorm has no running statistics, so the target is the per-channel mean /
    variance (over batch and tokens) of the LayerNorm input on real train images, measured once under the teacher."""

    def __init__(self, module: nn.LayerNorm, real_mean: torch.Tensor, real_var: torch.Tensor):
        self.real_mean, self.real_var = real_mean, real_var
        self.hook = module.register_forward_hook(self.hook_fn)
        self.r_feature = None

    def hook_fn(self, module, inputs, output):
        x = inputs[0].flatten(0, 1)  # (batch·tokens, channels)
        self.r_feature = (torch.norm(self.real_var - x.var(0, unbiased=False), 2)
                          + torch.norm(self.real_mean - x.mean(0), 2))


@torch.no_grad()
def ln_real_stats(teacher: nn.Module, train_u8: torch.Tensor, n: int, seed: int, device) -> list[tuple]:
    """Exact pooled per-channel mean / variance of every LayerNorm input over n random train images (eval view)."""
    lns = [m for m in teacher.modules() if isinstance(m, nn.LayerNorm)]
    sums = [[0.0, 0.0, 0] for _ in lns]

    def make(i):
        def fn(module, inputs, output):
            x = inputs[0].float().flatten(0, 1)
            sums[i][0] = sums[i][0] + x.sum(0)
            sums[i][1] = sums[i][1] + x.pow(2).sum(0)
            sums[i][2] += len(x)
        return fn
    handles = [m.register_forward_hook(make(i)) for i, m in enumerate(lns)]
    pick = torch.randperm(len(train_u8), generator=torch.Generator().manual_seed(seed))[:n]
    for j in range(0, n, 256):
        teacher(dd2018.eval_view(train_u8[pick[j:j + 256]].float().to(device) / 255))
    for h in handles:
        h.remove()
    return [(s1 / c, s2 / c - (s1 / c) ** 2) for s1, s2, c in sums]


def recover(args, model: nn.Module, mean, std, num_classes: int, device, hooks: list | None = None,
            forward=None, init01: torch.Tensor | None = None) -> torch.Tensor:
    """Default: the ResNet teacher on normalised 64×64 inputs with its BN hooks. `forward` maps the normalised
    inputs to logits (ViT teacher: back to [0, 1], then the evaluator's eval view); `init01` replaces the N(0, 1) start."""
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    if hooks is None:
        hooks = [BNFeatureHook(m) for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    forward = forward or model
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    targets = torch.arange(num_classes, device=device).repeat_interleave(args.ipc)
    inputs = torch.randn((len(targets), 3, 64, 64), device=device, requires_grad=True)
    if init01 is not None:
        inputs = ((init01.to(device) - mean) / std).clone().requires_grad_(True)
    opt = torch.optim.Adam([inputs], lr=args.recover_lr, betas=(0.5, 0.9), eps=1e-8)
    aug = transforms.Compose([transforms.RandomResizedCrop(64, antialias=True), transforms.RandomHorizontalFlip()])
    lo, hi = (0 - mean) / std, (1 - mean) / std
    log = (args.out / "recover" / "log.jsonl").open("w")
    for it in range(args.recover_iters):
        for g in opt.param_groups:
            g["lr"] = 0.5 * (1 + math.cos(math.pi * it / args.recover_iters)) * args.recover_lr
        x = aug(inputs)  # one crop/flip for the whole batch, as in the authors' code
        off1, off2 = random.randint(-args.jitter, args.jitter), random.randint(-args.jitter, args.jitter)
        x = torch.roll(x, shifts=(off1, off2), dims=(2, 3))
        logits = forward(x)
        loss_ce = F.cross_entropy(logits, targets)
        rescale = [args.first_bn_multiplier] + [1.0] * (len(hooks) - 1)
        loss_bn = sum(h.r_feature * r for h, r in zip(hooks, rescale))
        loss = loss_ce + args.r_bn * loss_bn
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            inputs.data = torch.max(torch.min(inputs.data, hi), lo)
        if it % 100 == 0 or it == args.recover_iters - 1:
            with torch.no_grad():
                acc = (forward(inputs).argmax(1) == targets).float().mean().item()
            rec = {"iter": it, "loss": loss.item(), "loss_ce": loss_ce.item(), "loss_bn": loss_bn.item(),
                   "teacher_acc_full_view": acc}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
    return (inputs.detach() * std + mean).clamp(0, 1), targets.cpu()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ipc", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--squeeze-from", type=Path, default=None, help="reuse a squeeze/model.pt instead of training")
    p.add_argument("--squeeze-epochs", type=int, default=50)
    p.add_argument("--squeeze-warmup", type=int, default=5)
    p.add_argument("--squeeze-lr", type=float, default=0.2)
    p.add_argument("--squeeze-batch", type=int, default=256)
    p.add_argument("--recover-iters", type=int, default=1000, help="recover iterations (paper Tab. 7c: 1k; released script: 4k)")
    p.add_argument("--recover-lr", type=float, default=0.1)
    p.add_argument("--r-bn", type=float, default=1.0)
    p.add_argument("--first-bn-multiplier", type=float, default=10.0)
    p.add_argument("--jitter", type=int, default=4)
    p.add_argument("--teacher", choices=["resnet", "vit"], default="resnet",
                   help="resnet = SRe2L as published (squeezed ResNet-18, BN statistics); vit = recover against a "
                        "full-data baseline.py ViT-B/16 (--teacher-ckpt) through the evaluator's eval view, matching "
                        "LayerNorm-input statistics of real train images (no squeeze)")
    p.add_argument("--teacher-ckpt", type=Path,
                   default=Path(__file__).resolve().parents[1] / "outputs" / "runs" / "saola" / "best.pt")
    p.add_argument("--real-sample", type=int, default=4096, help="train images for the ViT LayerNorm targets")
    p.add_argument("--init-from", type=Path, default=None, help="start from this candidate set instead of N(0, 1)")
    p.add_argument("--limit-train", type=int, default=0, help="smoke tests only: first N train images")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.squeeze_warmup >= args.squeeze_epochs and args.squeeze_from is None:
        p.error("--squeeze-warmup must be < --squeeze-epochs")

    device = torch.device(args.device)
    (args.out / "squeeze").mkdir(parents=True, exist_ok=True)
    (args.out / "recover").mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                       for k, v in vars(args).items()}, indent=2) + "\n")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, _ = load_split(root, "train", classes)
    val_u8, val_y, _ = load_split(root, "validation", classes)
    if args.limit_train:
        train_u8, train_y = train_u8[:args.limit_train], train_y[:args.limit_train]
        val_u8, val_y = val_u8[:args.limit_train], val_y[:args.limit_train]

    init01 = None
    if args.init_from is not None:
        init01 = load_candidate(args.init_from, classes, torch.arange(len(classes)).repeat_interleave(args.ipc))
    if args.teacher == "vit":
        ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
        if ckpt["classes"] != classes:
            raise ValueError(f"teacher classes {ckpt['classes']} != {classes}")
        teacher = dd2018.evaluator_init(len(classes)).to(device).eval()
        teacher.load_state_dict(ckpt["model_state"])
        x = train_u8.float() / 255
        mean = x.mean((0, 2, 3)).view(1, 3, 1, 1).to(device)
        std = x.std((0, 2, 3)).view(1, 3, 1, 1).to(device)
        del x
        print(f"teacher {args.teacher_ckpt} val acc "
              f"{dd2018.accuracy(teacher, dict(teacher.named_parameters()), val_u8.to(device), val_y.to(device)):.4f}",
              flush=True)
        real = ln_real_stats(teacher, train_u8, min(args.real_sample, len(train_u8)), args.seed, device)
        lns = [m for m in teacher.modules() if isinstance(m, nn.LayerNorm)]
        hooks = [LNFeatureHook(m, rm, rv) for m, (rm, rv) in zip(lns, real)]
        forward = lambda xn: teacher(dd2018.eval_view((xn * std + mean).clamp(0, 1)))
        images01, labels = recover(args, teacher, mean, std, len(classes), device, hooks, forward, init01)
        save_candidate(args.out, images01, labels, classes)
        print(f"wrote {args.out / 'images'}", flush=True)
        return
    if args.squeeze_from is not None:
        ckpt = torch.load(args.squeeze_from, map_location="cpu", weights_only=True)
        model = tiny_resnet18(len(classes))
        model.load_state_dict(ckpt["model"])
        model = model.to(device)
        mean, std = ckpt["mean"].to(device), ckpt["std"].to(device)
    else:
        x = train_u8.float() / 255
        mean = x.mean((0, 2, 3)).view(1, 3, 1, 1).to(device)
        std = x.std((0, 2, 3)).view(1, 3, 1, 1).to(device)
        del x
        model = squeeze(args, train_u8, train_y, val_u8, val_y, mean, std, len(classes), device)
    print(f"squeezed model val acc {teacher_accuracy(model, val_u8, val_y, mean, std, device):.4f}", flush=True)

    images01, labels = recover(args, model, mean, std, len(classes), device, init01=init01)
    save_candidate(args.out, images01, labels, classes)
    print(f"wrote {args.out / 'images'}", flush=True)


if __name__ == "__main__":
    main()
