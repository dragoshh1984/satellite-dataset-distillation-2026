"""Score a candidate training set with the unmodified baseline.py.

  eval_set.py --candidate <dir with *.png + labels.csv> --out <run dir>
  eval_set.py --random-per-class K --seed S --out <run dir>   # control: K random real train images/class

Writes <out>/result.json (val acc, best epoch, n, competition score on val) plus the baseline run files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover.evalset import data_root, evaluate_candidate  # noqa: E402


def random_real_candidate(out: Path, per_class: int, seed: int) -> Path:
    """labels.csv + symlinks to K random train images per class (sampled with a fixed seed)."""
    root = data_root()
    train = pd.read_csv(root / "train.csv", dtype=str)
    picked = train.groupby("label", group_keys=False).sample(n=per_class, random_state=seed).sort_values("label")
    cand = out / "candidate"
    cand.mkdir(parents=True, exist_ok=True)
    for name in picked["filename"]:
        link = cand / name
        if not link.is_symlink():
            link.symlink_to(root / "train" / name)
    picked[["filename", "label"]].to_csv(cand / "labels.csv", index=False)
    return cand


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--candidate", type=Path)
    src.add_argument("--random-per-class", type=int)
    p.add_argument("--seed", type=int, default=0, help="sampling seed for --random-per-class")
    args = p.parse_args()
    cand = args.candidate or random_real_candidate(args.out, args.random_per_class, args.seed)
    result = evaluate_candidate(cand, args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}))


if __name__ == "__main__":
    main()
