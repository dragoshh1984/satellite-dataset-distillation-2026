"""Score a running distillation's snapshots with the official baseline.py as they appear.

Polls <run>/log.jsonl; whenever a record carries `sim_val_acc` for iteration k, <run>/images holds the
iteration-k snapshot (it is saved before that record is written and only overwritten at k + save_every).
The snapshot is copied to <run>/snapshots/iter_k/, evaluated, and appended to <run>/official.jsonl.
Exits once the run's final iteration has been scored.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover.evalset import evaluate_candidate  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--poll", type=float, default=30.0)
    args = p.parse_args()
    while not (args.run / "config.json").exists():  # the run may not have started yet
        time.sleep(args.poll)
    config = json.loads((args.run / "config.json").read_text())
    if "iters" not in config:  # selection / recovery scripts write no snapshots
        print("no 'iters' in config.json: not a distillation run, nothing to watch", flush=True)
        return
    final_iter = int(config["iters"])
    if config.get("stop_at") not in (None, "None"):  # --stop-at runs end early
        final_iter = int(config["stop_at"])
    out_log = args.run / "official.jsonl"
    done = {json.loads(line)["iter"] for line in out_log.open()} if out_log.exists() else set()
    while True:
        log = args.run / "log.jsonl"
        records = [json.loads(line) for line in log.open()] if log.exists() else []
        pending = [r["iter"] for r in records if r.get("sim_val_acc") is not None and r["iter"] not in done]
        if pending:
            k = pending[-1]  # newest only: older snapshots are already overwritten
            snap = args.run / "snapshots" / f"iter_{k:04d}"
            shutil.copytree(args.run / "images", snap / "images", dirs_exist_ok=True)
            sim = next(r["sim_val_acc"] for r in records if r["iter"] == k and r.get("sim_val_acc") is not None)
            for older in pending[:-1]:
                done.add(older)
            result = evaluate_candidate(snap / "images", snap / "eval")
            row = {"iter": k, "val_acc": result["val_acc"], "score_val": result["score_val"],
                   "sim_val_acc": sim, "n": result["n"]}
            with out_log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            done.add(k)
            if k >= final_iter:
                return
        else:
            time.sleep(args.poll)


if __name__ == "__main__":
    main()
