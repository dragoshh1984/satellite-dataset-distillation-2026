"""Accuracy of baseline.py checkpoints on a held-out subset of validation, with the unmodified evaluator.

  score_holdout.py --holdout <run>/val_holdout.csv --ckpt <run>/eval/best.pt [--ckpt ...] --out result.json

For distillation runs that moved part of validation into the real pool (`distill_dd2018.py --add-val-frac`):
the official val accuracy is contaminated there, so every candidate (and its control) is re-scored on the
same held-out images. Runs `baseline.py predict` on a data dir whose test split is the held-out images.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover.evalset import BASELINE, data_root  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holdout", type=Path, required=True, help="csv filename,label (validation images)")
    p.add_argument("--ckpt", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto", help="passed to baseline.py predict")
    args = p.parse_args()

    root = data_root()
    holdout = pd.read_csv(args.holdout, dtype=str)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        (data / "test").symlink_to(root / "validation")
        holdout[["filename"]].assign(label="").to_csv(data / "test.csv", index=False)
        (data / "classes.json").symlink_to(root / "classes.json")
        for ckpt in args.ckpt:
            preds_path = data / "preds.csv"
            subprocess.run([sys.executable, str(BASELINE), "predict", "--checkpoint", str(ckpt), "--data", str(data),
                            "--output", str(preds_path), "--device", args.device], check=True, stdout=subprocess.DEVNULL)
            preds = pd.read_csv(preds_path, dtype=str).merge(holdout, on="filename", suffixes=("_pred", ""))
            if len(preds) != len(holdout):
                raise RuntimeError(f"{ckpt}: {len(preds)} predictions for {len(holdout)} held-out images")
            results[str(ckpt)] = (preds["label_pred"] == preds["label"]).mean()
            print(f"{ckpt}: held-out acc {results[str(ckpt)]:.4f} on {len(holdout)} images", flush=True)
    args.out.write_text(json.dumps({"holdout": str(args.holdout), "n": len(holdout), "acc": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
