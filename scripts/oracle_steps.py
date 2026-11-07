"""How far can the evaluator get in its own step budget with the best-informed gradient? (oracle probe)

Starts from the evaluator's exact init (seed 42, ViT-B/16 + seeded head) and takes the evaluator's
schedule of AdamW steps (lr 3e-5 cosine per epoch, wd 0.05, betas 0.9/0.999, eps 1e-8) — but every
step uses the mean cross-entropy gradient over ALL real train images instead of a distilled batch.
Reports validation accuracy after each step. With --steps 5 this is the n ≤ 32 regime.

Not a strict upper bound (a distilled batch can produce a better-than-real gradient for val accuracy),
but it shows whether ~72% at n = 10 is near what 5 tiny steps can buy.
Images use the eval view (no train augmentation).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill_dd2018 import load_split  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import data_root  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="JSONL of per-step val accuracy")
    p.add_argument("--steps", type=int, default=5, help="optimizer steps; LR follows the per-epoch cosine of 5 epochs")
    p.add_argument("--chunk", type=int, default=128)
    args = p.parse_args()

    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, _ = load_split(root, "train", classes)
    val_u8, val_y, _ = load_split(root, "validation", classes)
    val_u8, val_y = val_u8.to(device), val_y.to(device)

    model = dd2018.evaluator_init(len(classes)).to(device)
    model.train()  # the evaluator trains in train mode (ViT-B/16 has dropout 0, so this matches eval numerically)
    opt = torch.optim.AdamW(model.parameters(), lr=dd2018.BASE_LR, betas=dd2018.BETAS, eps=dd2018.EPS,
                            weight_decay=dd2018.WEIGHT_DECAY)
    steps_per_epoch = max(1, args.steps // dd2018.EPOCHS)
    lrs = dd2018.inner_lrs()
    params = dict(model.named_parameters())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as log:
        def report(step: int) -> None:
            acc = dd2018.accuracy(model, {k: v.detach() for k, v in params.items()}, val_u8, val_y)
            row = {"step": step, "val_acc": acc}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()

        report(0)
        for step in range(1, args.steps + 1):
            for group in opt.param_groups:
                group["lr"] = lrs[min((step - 1) // steps_per_epoch, len(lrs) - 1)]
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(train_y), args.chunk):
                x = dd2018.eval_view(train_u8[i:i + args.chunk].to(device).float() / 255)
                y = train_y[i:i + args.chunk].to(device)
                (F.cross_entropy(model(x), y, reduction="sum") / len(train_y)).backward()
            opt.step()
            report(step)


if __name__ == "__main__":
    main()
