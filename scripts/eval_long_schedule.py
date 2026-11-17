"""Long-schedule evaluator: baseline.py's ViT recipe trained for a fixed number of optimiser steps.

  eval_long_schedule.py --candidate <dir with *.png + labels.csv> --name <set> [--steps 3000]
                        [--seeds 0 1 2 42] [--eval-at 5 10 25 50 100 300 1000 2000 3000] [--persistent-workers]

Recipe = third_party/challenge_2026_public/baseline.py `train` (imported, never edited): its Images dataset and
transforms, seeded loaders (batch 32, 2 workers), build_model (ViT-B/16 IMAGENET1K_V1 + fresh Linear(768, 10)),
AdamW lr 3e-5 wd 0.05, cross-entropy. Two changes: (1) cosine schedule over --steps optimiser steps, stepped every
step (for n <= 32 one epoch is one step, so this equals baseline.py with --epochs <steps>); (2) validation only at
--eval-at. Reported number: validation accuracy at the last step. The best checkpoint is logged too, but it is picked
on validation, so it is optimistic. No checkpoints, no test predictions.
Output: outputs/long_schedule/<name>/vit_b_16_s<seed>_T<steps>[_pw].json; existing files are skipped.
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
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "third_party" / "challenge_2026_public"))
sys.path.insert(0, str(REPO / "src"))
import baseline  # noqa: E402
from landcover.evalset import build_eval_dir, data_root  # noqa: E402

OUT_ROOT = REPO / "outputs" / "long_schedule"


def loader_args(seed: int) -> argparse.Namespace:
    return argparse.Namespace(batch_size=32, workers=2, device="cuda", seed=seed)


def make_train_loader(dataset, seed: int, persistent: bool) -> DataLoader:
    if not persistent:  # identical to baseline.py: workers restart and reseed every epoch
        return baseline.loader(dataset, loader_args(seed), True)
    # faster: workers live across epochs; crops/flips still change every epoch but no longer match baseline.py's draws
    return DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True,
                      worker_init_fn=baseline.seed_worker, generator=torch.Generator().manual_seed(seed),
                      persistent_workers=True)


def run(data: Path, seed: int, steps: int, eval_at: set[int], persistent: bool, device: torch.device) -> list[dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    classes = json.loads((data / "classes.json").read_text())
    train_data = baseline.Images(data, "train", classes, augment=True)
    val_data = baseline.Images(data, "validation", classes)
    if len(train_data) > 32:
        print("warning: n > 32, so per-step cosine no longer equals baseline.py's per-epoch cosine", flush=True)
    train_loader = make_train_loader(train_data, seed, persistent)
    val_loader = baseline.loader(val_data, loader_args(seed))
    model = baseline.build_model(len(classes)).to(device)  # same RNG order as baseline.train -> same head init
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    loss_fn = nn.CrossEntropyLoss()
    checkpoints, history, step = eval_at | {steps}, [], 0
    while step < steps:
        model.train()
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            lr_used = scheduler.get_last_lr()[0]
            scheduler.step()
            step += 1
            if step in checkpoints:
                acc = baseline.evaluate(model, val_loader, device)
                history.append({"step": step, "lr": lr_used, "train_loss": loss.item(), "validation_accuracy": acc})
                print(json.dumps(history[-1]), flush=True)
                model.train()
            if step == steps:
                break
    return history


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", type=Path, required=True, help="dir with the set's *.png and labels.csv")
    p.add_argument("--name", required=True, help="set name -> outputs/long_schedule/<name>/")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 42])
    p.add_argument("--eval-at", nargs="+", type=int, default=[5, 10, 25, 50, 100, 300, 1000, 2000, 3000])
    p.add_argument("--persistent-workers", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    out_dir = OUT_ROOT / args.name
    data = out_dir / "eval_data"
    n = build_eval_dir(args.candidate, data, data_root())
    device = torch.device(args.device)
    eval_at = {s for s in args.eval_at if s <= args.steps}
    for seed in args.seeds:
        out = out_dir / f"vit_b_16_s{seed}_T{args.steps}{'_pw' if args.persistent_workers else ''}.json"
        if out.exists():
            continue
        t0 = time.time()
        history = run(data, seed, args.steps, eval_at, args.persistent_workers, device)
        best = max(history, key=lambda h: h["validation_accuracy"])
        rec = {"set": args.name, "candidate": str(args.candidate), "n": n, "seed": seed, "steps": args.steps,
               "persistent_workers": args.persistent_workers,
               "final_val_acc": history[-1]["validation_accuracy"],
               "best_val_acc": best["validation_accuracy"], "best_step": best["step"],
               "sec": round(time.time() - t0, 1), "history": history}
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec[k] for k in ("set", "seed", "steps", "final_val_acc", "best_val_acc",
                                               "best_step", "sec")}), flush=True)


if __name__ == "__main__":
    main()
