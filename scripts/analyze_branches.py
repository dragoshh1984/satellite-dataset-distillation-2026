"""Memory-graph stage 0: do short branches from the same start diverge, and do they differ in quality?

  analyze_branches.py --runs outputs/runs/<branch1> ... --out outputs/branches/<name>/summary.json
                      [--select-heads 1016 ... 1023] [--confirm-heads 1024 ... 1031]

Every branch run starts from the same init images and differs only in --seed (head draws, outer batches, augs); each
keeps images_step<t> snapshots (--keep-snapshot) and logs sim_val_acc_s<h> for the selection / confirmation heads.

Reported per step t (mean over the 10 scored images, pixels 0–255, d_t = x_t − x_0):
- between-branch cos(d_t^a, d_t^b), mean over branch pairs: 1 = every branch moves the same way (the pattern is set by
  the start and the objective), ~0 = the pattern is chosen by the random draws;
- between-branch distance ‖x_t^a − x_t^b‖ / mean ‖d_t‖: how far apart the branches are relative to how far they moved.
Scores: mean sim val acc over the selection heads and over the confirmation heads, per branch and checkpoint.
The selection heads choose; the confirmation heads (disjoint) check the choice; evaluator-like heads 0–2 are reported
but never used to choose.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_images(d: Path) -> np.ndarray:
    files = sorted(d.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no png in {d}")
    return np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) for f in files])


def cos_per_image(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return float(np.mean((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))


def head_mean(rec: dict, heads: list[int]) -> float | None:
    vals = [rec.get(f"sim_val_acc_s{h}") for h in heads]
    return None if any(v is None for v in vals) else 100 * float(np.mean(vals))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--select-heads", type=int, nargs="+", default=list(range(1016, 1024)))
    p.add_argument("--confirm-heads", type=int, nargs="+", default=list(range(1024, 1032)))
    args = p.parse_args()
    if len(args.runs) < 2:
        p.error("need at least two branches")

    steps = sorted({int(d.name.removeprefix("images_step")) for d in args.runs[0].glob("images_step*")})
    x0 = {r: load_images(r / "images_step0") for r in args.runs}
    for r in args.runs[1:]:
        if not np.array_equal(x0[r], x0[args.runs[0]]):
            raise ValueError(f"{r} does not start from the same images as {args.runs[0]}")
    motion = []
    for t in steps:
        if t == 0:
            continue
        d = {r: load_images(r / f"images_step{t}") - x0[r] for r in args.runs}
        pairs = list(itertools.combinations(args.runs, 2))
        mean_disp = float(np.mean([np.linalg.norm(d[r].reshape(len(d[r]), -1), axis=1).mean() for r in args.runs]))
        motion.append({
            "step": t,
            "between_branch_cos": round(float(np.mean([cos_per_image(d[a], d[b]) for a, b in pairs])), 3),
            "between_branch_rel_dist": round(float(np.mean(
                [np.linalg.norm((d[a] - d[b]).reshape(len(d[a]), -1), axis=1).mean() for a, b in pairs])) / mean_disp, 3),
            "mean_abs_disp": round(float(np.mean([np.abs(d[r]).mean() for r in args.runs])), 2),
        })

    scores = {}
    for r in args.runs:
        recs = [json.loads(line) for line in (r / "log.jsonl").open()]
        scores[r.name] = [{"step": x["iter"],
                           "select": head_mean(x, args.select_heads),
                           "confirm": head_mean(x, args.confirm_heads),
                           "evaluator_like_0_2": head_mean(x, [0, 1, 2])}
                          for x in recs if x.get("sim_val_acc") is not None and x["iter"] > 0]
    last = max(s["step"] for s in scores[args.runs[0].name])
    at_last = {n: next(s for s in v if s["step"] == last) for n, v in scores.items()}
    best_select = max(at_last, key=lambda n: at_last[n]["select"])
    rank_sel = sorted(at_last, key=lambda n: -at_last[n]["select"])
    rank_conf = sorted(at_last, key=lambda n: -at_last[n]["confirm"])
    summary = {"runs": [str(r) for r in args.runs], "motion": motion, "scores": scores,
               "at_step": last, "best_by_select": best_select,
               "select_spread": round(max(v["select"] for v in at_last.values())
                                      - min(v["select"] for v in at_last.values()), 2),
               "confirm_spread": round(max(v["confirm"] for v in at_last.values())
                                       - min(v["confirm"] for v in at_last.values()), 2),
               "rank_select": rank_sel, "rank_confirm": rank_conf,
               "best_is_top_on_confirm": rank_conf[0] == best_select}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print("step | between-branch cos | rel. distance | mean |Δ|")
    for m in motion:
        print(f"{m['step']:4d} | {m['between_branch_cos']:.3f} | {m['between_branch_rel_dist']:.3f} | {m['mean_abs_disp']:.2f}")
    print(f"step {last}: select / confirm / heads 0–2")
    for n, v in at_last.items():
        print(f"  {n}: {v['select']:.2f} / {v['confirm']:.2f} / {v['evaluator_like_0_2']:.2f}")
    print(json.dumps({k: summary[k] for k in ("best_by_select", "select_spread", "confirm_spread",
                                               "best_is_top_on_confirm")}))


if __name__ == "__main__":
    main()
