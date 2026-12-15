"""Per-class validation recall of already-trained official evaluators (no retraining).

For each set name, loads outputs/runs/<name>/eval_seed{0,1,2}/best.pt (written by the unmodified baseline.py), predicts
the validation split with baseline.py's own eval transform, and writes per-class recall (mean over seeds) to
outputs/per_class/recall.csv (+ per-seed rows in recall_seeds.csv). Inference only.

  uv run python scripts/per_class_recall.py gvardiol_v3 gvardiol_v4 ...
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from landcover.evalset import data_root  # noqa: E402


def load_baseline():
    # importable by name so DataLoader workers (forkserver) can unpickle baseline.Images
    sys.path.insert(0, str(REPO / "third_party" / "challenge_2026_public"))
    return importlib.import_module("baseline")


@torch.no_grad()
def predict(model: torch.nn.Module, batches, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    preds, targets = [], []
    for images, labels, _ in batches:
        preds.append(model(images.to(device)).argmax(1).cpu())
        targets.append(labels)
    return torch.cat(preds), torch.cat(targets)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sets", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", type=Path, default=REPO / "outputs" / "per_class")
    args = p.parse_args()
    bl = load_baseline()
    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    ds = bl.Images(root, "validation", classes)
    batches = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=8)
    rows = []
    for name in args.sets:
        for s in args.seeds:
            ckpt_path = REPO / "outputs" / "runs" / name / f"eval_seed{s}" / "best.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(ckpt_path)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ckpt["classes"] != classes:
                raise ValueError(f"{ckpt_path}: class order differs")
            model = bl.build_model(len(classes), pretrained=False)
            model.load_state_dict(ckpt["model_state"])
            pred, y = predict(model.to(device), batches, device)
            rec = {f"class_{c:02d}": float((pred[y == c] == c).float().mean()) for c in range(len(classes))}
            rows.append({"set": name, "seed": s, "acc": float((pred == y).float().mean()), **rec})
            print(f"{name} seed {s}: acc {rows[-1]['acc']:.4f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "recall_seeds.csv", index=False)
    mean = df.drop(columns="seed").groupby("set", sort=False).mean()
    mean.to_csv(args.out / "recall.csv")
    print((mean * 100).round(1).to_string())


if __name__ == "__main__":
    main()
