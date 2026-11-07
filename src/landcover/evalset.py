"""Score a candidate training set with the unmodified official evaluator (baseline.py).

A candidate set is a folder with `<name>.png` images (64×64 RGB) and `labels.csv` (`filename,label`).
`build_eval_dir` turns it into a baseline-compatible data dir: own `train/` + `train.csv`, while
`validation/`, `test/` and their CSVs plus `classes.json` are symlinks to the real data.
"""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "third_party" / "challenge_2026_public" / "baseline.py"
DEFAULT_DATA = Path("/kaggle/input/competitions/data-centric-land-cover-classification-challenge-26")
N_FULL = 18900


def data_root() -> Path:
    return Path(os.environ.get("LANDCOVER_DATA", DEFAULT_DATA))


def competition_score(accuracy: float, n_images: int) -> float:
    return 0.5 * accuracy + 0.5 * (1.0 - math.log(n_images) / math.log(N_FULL))


def read_labels(candidate: Path) -> list[tuple[str, str]]:
    with (candidate / "labels.csv").open(newline="", encoding="utf-8") as f:
        rows = [(r["filename"], r["label"]) for r in csv.DictReader(f)]
    if not rows:
        raise ValueError(f"empty labels.csv in {candidate}")
    return rows


def build_eval_dir(candidate: Path, eval_dir: Path, real: Path) -> int:
    """Materialise the baseline data layout for `candidate`; returns the number of training images."""
    rows = read_labels(candidate)
    classes = json.loads((real / "classes.json").read_text())
    unknown = {label for _, label in rows} - set(classes)
    if unknown:
        raise ValueError(f"unknown labels {unknown}")
    train_dir = eval_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    for name, _ in rows:
        src = (candidate / name).resolve()
        if not src.is_file():
            raise FileNotFoundError(src)
        link = train_dir / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src)
    with (eval_dir / "train.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(rows)
    for name in ("validation", "test", "validation.csv", "test.csv", "classes.json"):
        link = eval_dir / name
        if not link.is_symlink():
            link.symlink_to(real / name)
    return len(rows)


def run_baseline(eval_dir: Path, run_dir: Path) -> dict:
    """Run baseline.py train with its default (fixed) hyperparameters; returns best-epoch metrics."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "train.log").open("w") as log:
        subprocess.run([sys.executable, str(BASELINE), "train", "--data", str(eval_dir), "--output", str(run_dir)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    history = json.loads((run_dir / "history.json").read_text())
    best = max(history, key=lambda h: h["validation_accuracy"])
    return {"best_epoch": best["epoch"], "val_acc": best["validation_accuracy"],
            "last_val_acc": history[-1]["validation_accuracy"], "history": history}


def evaluate_candidate(candidate: Path, run_dir: Path, real: Path | None = None) -> dict:
    real = real or data_root()
    n = build_eval_dir(candidate, run_dir / "eval_data", real)
    result = run_baseline(run_dir / "eval_data", run_dir)
    result |= {"n": n, "score_val": competition_score(result["val_acc"], n)}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
