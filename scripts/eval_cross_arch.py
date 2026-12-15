"""Cross-architecture panel: score a candidate set with baseline.py's training recipe, backbone swapped.

  eval_cross_arch.py --data <eval_data dir> --name <set name> [--archs resnet50 convnext_tiny swin_t] [--seeds 0 1 2]
                     [--lr-override arch=lr ...]

Recipe = third_party/challenge_2026_public/baseline.py `train` exactly (imported, never edited): its Images dataset and
transforms (train aug RandomResizedCrop(224, 0.75–1) + flips; val = ViT_B_16 IMAGENET1K_V1 preprocessing), its seeded
loaders (bs 32, 2 workers), AdamW (lr: PANEL_LR below; baseline's 3e-5 for vit_b_16) wd 0.05, cosine over 5 epochs, best validation epoch. Only build_model
differs: a torchvision ImageNet checkpoint (never EuroSAT-fine-tuned) with its classifier replaced by a fresh
nn.Linear(·, 10). No checkpoint and no test predictions are written. `--archs vit_b_16` reproduces baseline.py's own
validation curve (sanity check against an existing eval_seed<s>/history.json).

The panel (rn50, ConvNeXt-T, Swin-T) is evaluation-only by project rule: never used in any training objective.
Unseen-augmentation evaluators (`--augs`, 2026-11-08): the same recipe with one augmentation baseline.py never uses
added to its training (validation untouched): `rot90` (random multiple of 90° before the crop), `color` (ColorJitter
0.3/0.3/0.3/0.05 before the crop), `cutmix` (torchvision CutMix α = 1 on every batch, soft-target CE). Meant for
`--archs vit_b_16` (lr 3e-5 = baseline.py). They test robustness of a set to evaluator augmentations; no set is ever
selected on them. Files: <arch>-<aug>_s<seed>.json (`baseline` = no suffix).
Output: outputs/cross_arch/<name>/<arch>_s<seed>.json = {arch, seed, lr, history, best_val_acc, best_epoch}; existing
files are skipped, so the script can be re-run to fill gaps.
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
from torch import nn
from torchvision import models, transforms
from torchvision.transforms import v2

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "outputs" / "cross_arch"
# Frozen panel lrs (fallback rule, 2026-11-06): at baseline.py's 3e-5 the 5-step recipe leaves these archs near chance on
# the undistilled real control `none__real10` (RN50 12.5 %, ConvNeXt-T 19.3 %, Swin-T 26.7 %); each lr is the argmax of
# that control's mean over seeds 0–2 in a sweep 1e-4 … 1e-2 (outputs/cross_arch_lrsweep), chosen before any distilled
# set was scored at it. Everything else stays baseline.py's recipe. vit_b_16 keeps 3e-5.
PANEL_LR = {"resnet50": 1e-3, "convnext_tiny": 3e-4, "swin_t": 3e-4}

# a real import (not spec_from_file_location) so DataLoader workers under forkserver/spawn can unpickle baseline.Images
sys.path.insert(0, str(REPO / "third_party" / "challenge_2026_public"))
import baseline  # noqa: E402


def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "vit_b_16":
        return baseline.build_model(num_classes)
    if arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    elif arch == "swin_t":
        model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        model.head = nn.Linear(model.head.in_features, num_classes)
    elif arch == "resnet34":  # diagnostic only: the distiller's --bpool-arch, never in the panel
        model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch in ("vgg16", "vgg16_bn"):  # diagnostic only (stem vs BatchNorm question), never in the panel
        weights = models.VGG16_Weights.IMAGENET1K_V1 if arch == "vgg16" else models.VGG16_BN_Weights.IMAGENET1K_V1
        model = getattr(models, arch)(weights=weights)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    else:
        raise ValueError(f"unknown arch {arch}")
    return model


AUGS = ("baseline", "rot90", "color", "cutmix")


def rot90_random(im):
    return im.rotate(90 * random.randrange(4))  # python RNG: seeded per run / per worker like baseline.py's own augs


def train_one(data: Path, arch: str, seed: int, lr: float, device: torch.device, aug: str = "baseline",
              epochs: int = 5, val_every: int = 1) -> dict:
    """baseline.train with build_model swapped (and optionally one extra train augmentation); per-epoch history."""
    args = argparse.Namespace(batch_size=32, workers=2, device=str(device), seed=seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    classes = json.loads((data / "classes.json").read_text())
    train_data = baseline.Images(data, "train", classes, augment=True)
    if aug == "rot90":
        train_data.transform = transforms.Compose([transforms.Lambda(rot90_random), train_data.transform])
    elif aug == "color":
        train_data.transform = transforms.Compose([transforms.ColorJitter(0.3, 0.3, 0.3, 0.05), train_data.transform])
    cutmix = v2.CutMix(alpha=1.0, num_classes=len(classes)) if aug == "cutmix" else None
    val_data = baseline.Images(data, "validation", classes)
    if {r["filename"] for r in train_data.rows} & {r["filename"] for r in val_data.rows}:
        raise ValueError("Training and validation filenames overlap")
    train_loader, val_loader = baseline.loader(train_data, args, True), baseline.loader(val_data, args)
    model = build_model(arch, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = seen = 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            targets = labels
            if cutmix is not None:
                images, targets = cutmix(images, labels)  # targets: (B, C) mixing weights
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            seen += len(labels)
        if epoch % val_every == 0 or epoch == epochs:  # validation is the cost at long budgets
            history.append({"epoch": epoch, "train_loss": loss_sum / seen,
                            "validation_accuracy": baseline.evaluate(model, val_loader, device)})
        scheduler.step()
    return {"history": history, "n_train": len(train_data)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="eval_data dir (classes.json, train.csv, validation.csv …)")
    p.add_argument("--name", required=True, help="set name → outputs/cross_arch/<name>/")
    p.add_argument("--archs", nargs="+", default=["resnet50", "convnext_tiny", "swin_t"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--lr-override", nargs="*", default=[], help="arch=lr; fallback rule only (chosen on the real control)")
    p.add_argument("--augs", nargs="+", choices=AUGS, default=["baseline"],
                   help="evaluator train augmentation(s) on top of baseline.py's; see the module docstring")
    p.add_argument("--epochs", type=int, default=5,
                   help="evaluator training length (baseline.py --epochs; cosine over all of it). 1 epoch = 1 step at n=10")
    p.add_argument("--val-every", type=int, default=0,
                   help="validate every k epochs (+ the last); 0 = max(1, epochs // 20). best_val_acc is over these")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = p.parse_args()

    lrs = {a: PANEL_LR.get(a, 3e-5) for a in args.archs}
    for item in args.lr_override:
        arch, lr = item.split("=")
        if arch not in lrs:
            p.error(f"--lr-override for {arch}, which is not in --archs")
        lrs[arch] = float(lr)
    out_dir = args.out_root / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    val_every = args.val_every or max(1, args.epochs // 20)
    suffix = "" if args.epochs == 5 else f"_e{args.epochs}"
    for arch in args.archs:
        for aug in args.augs:
            for seed in args.seeds:
                out = out_dir / f"{arch}{'' if aug == 'baseline' else '-' + aug}_s{seed}{suffix}.json"
                if out.exists():
                    continue
                t0 = time.time()
                res = train_one(args.data, arch, seed, lrs[arch], device, aug, args.epochs, val_every)
                best = max(res["history"], key=lambda h: h["validation_accuracy"])
                res |= {"epochs": args.epochs, "val_every": val_every,
                        "last_val_acc": res["history"][-1]["validation_accuracy"]}
                rec = {"set": args.name, "data": str(args.data), "arch": arch, "aug": aug, "seed": seed, "lr": lrs[arch],
                       "best_val_acc": best["validation_accuracy"], "best_epoch": best["epoch"],
                       "sec": round(time.time() - t0, 1), **res}
                out.write_text(json.dumps(rec, indent=1) + "\n")
                print(json.dumps({k: rec.get(k) for k in ("set", "arch", "aug", "seed", "lr", "epochs", "best_val_acc",
                                                            "best_epoch", "last_val_acc", "sec")}),
                      flush=True)


if __name__ == "__main__":
    main()
