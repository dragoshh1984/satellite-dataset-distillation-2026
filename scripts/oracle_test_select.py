"""POST-COMPETITION ORACLE CONTROL: score every saved official evaluation (seed 42) against recovered test labels.

Every run's final eval (outputs/runs/<run>/eval/) and every distillation snapshot eval
(outputs/runs/<run>/snapshots/iter_XXXX/eval/) holds baseline.py's test predictions (submission.csv) and its validation
accuracy (result.json). This joins them with outputs/oracle_test/test_labels.csv (scripts/oracle_test_labels.py) so we
can compare selecting a set by validation (what we did) with selecting it by test (the oracle).

Writes outputs/oracle_test/all_evals.csv (run, iter, n, val_acc, test_acc, score_test).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def competition_score(acc: float, n: int) -> float:
    return 0.5 * acc + 0.5 * (1 - math.log(n) / math.log(18900))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", type=Path, default=REPO / "outputs/oracle_test/test_labels.csv")
    p.add_argument("--runs", type=Path, default=REPO / "outputs/runs")
    p.add_argument("--out", type=Path, default=REPO / "outputs/oracle_test/all_evals.csv")
    args = p.parse_args()
    truth = pd.read_csv(args.labels, dtype=str).set_index("filename")["label"]
    rows = []
    for sub in sorted(args.runs.glob("*/eval/submission.csv")) + sorted(args.runs.glob("*/snapshots/*/eval/submission.csv")):
        ev = sub.parent
        res = ev / "result.json"
        if not res.exists():
            continue
        r = json.loads(res.read_text())
        pred = pd.read_csv(sub, dtype=str)
        pred = pred[pred["filename"] != "__num_train_images__"].set_index("filename")["label"]
        if len(pred) != len(truth) or set(pred.index) != set(truth.index):
            print(f"skip {sub}: {len(pred)} predictions", file=sys.stderr)
            continue
        acc = float((pred.reindex(truth.index) == truth).mean())
        is_snap = ev.parent.parent.name == "snapshots"
        run = ev.parent.parent.parent.name if is_snap else ev.parent.name
        it = int(ev.parent.name.split("_")[1]) if is_snap else -1
        n = int(r.get("n", 10))
        rows.append({"run": run, "iter": it, "n": n, "val_acc": r["val_acc"], "test_acc": acc,
                     "score_val": competition_score(r["val_acc"], n), "score_test": competition_score(acc, n)})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} evals from {df['run'].nunique()} runs -> {args.out}")


if __name__ == "__main__":
    main()
