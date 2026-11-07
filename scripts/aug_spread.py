"""How much does a distilled set's score depend on the evaluator's crop/flip draw? (diagnostic D1)

Re-trains the evaluator (simulator: exact init θ0, exact AdamW schedule and batch order) on one candidate
set under --draws independent augmentation draws, in three conditions:
  both   random crops and random h/v flips (what a different evaluator seed would do)
  flips  random flips, full-image crop (crop variance removed)
  crops  random crops, no flips (flip variance removed)
plus the evaluator's own seed-42 / 2-worker draw (`dd2018.evaluator_augs`) as the reference point.
Reports per condition the mean, s.d., min and max of val accuracy and where the official draw ranks.
The head seed stays 42 throughout (only the augmentation draw changes).
See docs/research/vit_distillation_ideas.md (D1).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill_dd2018 import load_candidate, load_split  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import data_root  # noqa: E402

CONDITIONS = ("both", "flips", "crops")


def draw_table(n_images: int, condition: str, generator: torch.Generator) -> torch.Tensor:
    """(EPOCHS, n, 2, 3) affine params for one evaluator run under `condition`."""
    table = torch.stack([dd2018.sample_aug(n_images, generator) for _ in range(dd2018.EPOCHS)]).cpu()
    if condition == "flips":  # keep the flip signs, full image, centred
        table[..., 0, 0] = table[..., 0, 0].sign()
        table[..., 1, 1] = table[..., 1, 1].sign()
        table[..., :, 2] = 0
    elif condition == "crops":
        table[..., 0, 0] = table[..., 0, 0].abs()
        table[..., 1, 1] = table[..., 1, 1].abs()
    elif condition != "both":
        raise ValueError(condition)
    return table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, required=True, help="candidate dir (labels.csv + PNGs)")
    p.add_argument("--out", type=Path, required=True, help="JSON summary; per-draw rows go to <out>.jsonl")
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--seed", type=int, default=0, help="seed of the augmentation draws")
    p.add_argument("--chunk", type=int, default=16)
    args = p.parse_args()
    conditions = args.conditions.split(",")
    if not set(conditions) <= set(CONDITIONS):
        p.error(f"--conditions must be a subset of {CONDITIONS}")

    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    val_u8, val_y, _ = load_split(root, "validation", classes)
    val_u8, val_y = val_u8.to(device), val_y.to(device)
    n = sum(1 for _ in (args.images / "labels.csv").open()) - 1
    labels = torch.arange(len(classes)).repeat_interleave(n // len(classes))
    if len(labels) != n:
        raise ValueError(f"{n} images is not a whole number per class")
    images01 = load_candidate(args.images, classes, labels).to(device)
    labels = labels.to(device)

    model = dd2018.evaluator_init(len(classes)).to(device)
    model.requires_grad_(False)
    theta0 = {k: v.detach() for k, v in model.named_parameters()}
    batches = dd2018.evaluator_batches(n)

    def score(table: torch.Tensor) -> float:
        theta_T, _ = dd2018.train_forward(model, theta0, images01, labels, gen, batches, args.chunk, store=None,
                                          aug_table=table)
        return dd2018.accuracy(model, dict(zip(theta0, theta_T)), val_u8, val_y)

    gen = torch.Generator(device=device).manual_seed(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_path = args.out.with_suffix(".jsonl")
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH), rows_path.open("w") as rows:
        official = score(dd2018.evaluator_augs(n)[0])
        rows.write(json.dumps({"condition": "official", "draw": 0, "val_acc": official}) + "\n")
        print(f"official seed-42 draw: {official:.4f}", flush=True)
        summary = {"images": str(args.images), "n": n, "draws": args.draws, "seed": args.seed,
                   "official": official, "conditions": {}}
        for cond in conditions:
            accs = []
            for d in range(args.draws):
                accs.append(score(draw_table(n, cond, gen)))
                rows.write(json.dumps({"condition": cond, "draw": d, "val_acc": accs[-1]}) + "\n")
                rows.flush()
            summary["conditions"][cond] = {
                "mean": statistics.mean(accs), "sd": statistics.stdev(accs), "min": min(accs), "max": max(accs),
                "official_rank": sum(a > official for a in accs) + 1,  # 1 = official beats every random draw
            }
            print(cond, json.dumps(summary["conditions"][cond]), flush=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
