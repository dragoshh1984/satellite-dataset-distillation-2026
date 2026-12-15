"""Per-class swap search: build a 10-image set by taking each class's image from whichever set helps most.

Greedy coordinate ascent with the real evaluator (unmodified baseline.py, retrained per trial):
  current = --base set; for each class (in --class-order): try replacing that class's image by the same class's
  image of every --pool set; keep the best replacement if it raises the objective by > --min-gain; next class.
Objective = validation accuracy on half A (fixed split by filename hash) of the best-epoch checkpoint, mean over
--seeds; half B is never used for a decision and is reported as the honest estimate. The checkpoint itself is
selected by baseline.py on the full validation set, exactly as in the official evaluation.

Each set is given as name=<dir with the 10 PNGs + train.csv/labels.csv> (e.g. outputs/runs/<run>/eval/eval_data/train
— the CSV beside it is read). Slot file names of --base are kept, so a set keeps its train.csv order.

  swap_search.py --out outputs/swap_search/evalaware --seeds 42 --base foden_v9=... --pool foden_v7=... ...

Writes <out>/trials.jsonl (one line per trial), <out>/state.json (current best), <out>/best/ (candidate dir).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from landcover.evalset import build_eval_dir, data_root  # noqa: E402

BASELINE = REPO / "third_party" / "challenge_2026_public" / "baseline.py"


def half_of(filename: str) -> str:
    return "A" if int(hashlib.sha1(filename.encode()).hexdigest()[:8], 16) % 2 == 0 else "B"


def read_set(spec: str) -> tuple[str, dict[str, Path]]:
    """name=dir → {label: image path}; exactly one image per class."""
    name, d = spec.split("=", 1)
    d = Path(d)
    csv = d / "labels.csv" if (d / "labels.csv").exists() else d.parent / "train.csv"
    df = pd.read_csv(csv, dtype=str)
    if df["label"].duplicated().any():
        raise ValueError(f"{spec}: more than one image per class")
    return name, {lab: (d / fn).resolve() for fn, lab in zip(df["filename"], df["label"])}


def write_candidate(dst: Path, slots: dict[str, str], images: dict[str, Path]) -> None:
    """slots: label → slot filename (from --base); images: label → source PNG."""
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for lab, fn in sorted(slots.items(), key=lambda kv: kv[1]):
        shutil.copyfile(images[lab], dst / fn)
        rows.append((fn, lab))
    pd.DataFrame(rows, columns=["filename", "label"]).to_csv(dst / "labels.csv", index=False)


def run_trial(trial_dir: Path, seed: int) -> dict:
    """Train baseline.py on trial_dir/candidate with `seed`, score halves A/B from its best checkpoint (subprocess)."""
    run = trial_dir / f"seed{seed}"
    if (run / "score.json").exists():
        return json.loads((run / "score.json").read_text())
    cmd = [sys.executable, __file__, "--_score", str(trial_dir), str(seed)]
    for attempt in range(4):  # transient CUDA OOM when sharing the GPU with a distillation run
        with (trial_dir / f"seed{seed}.log").open("w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            return json.loads((run / "score.json").read_text())
        print(f"{trial_dir.name} seed {seed}: attempt {attempt + 1} failed (rc {rc}), retrying in 60 s", flush=True)
        time.sleep(60)
    raise RuntimeError(f"{trial_dir} seed {seed} failed 4 times; see {trial_dir}/seed{seed}.log")


def score_worker(trial_dir: Path, seed: int) -> None:
    import torch

    run = trial_dir / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    with (run / "train.log").open("w") as log:
        subprocess.run([sys.executable, str(BASELINE), "train", "--data", str(trial_dir / "eval_data"),
                        "--output", str(run), "--seed", str(seed)], check=True, stdout=log, stderr=subprocess.STDOUT)
    sys.path.insert(0, str(BASELINE.parent))
    import baseline as bl  # noqa: E402

    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    ds = bl.Images(root, "validation", classes)
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = bl.build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model = model.cuda().eval()
    correct: dict[str, bool] = {}
    with torch.no_grad():
        for images, labels, names in torch.utils.data.DataLoader(ds, batch_size=64, num_workers=4):
            pred = model(images.cuda()).argmax(1).cpu()
            correct.update({n: bool(p == y) for n, p, y in zip(names, pred, labels)})
    history = json.loads((run / "history.json").read_text())
    halves = {h: [v for n, v in correct.items() if half_of(n) == h] for h in "AB"}
    score = {"seed": seed, "full": sum(correct.values()) / len(correct),
             "A": sum(halves["A"]) / len(halves["A"]), "B": sum(halves["B"]) / len(halves["B"]),
             "best_val_hist": max(h["validation_accuracy"] for h in history)}
    (run / "correct.json").write_text(json.dumps(correct))
    (run / "score.json").write_text(json.dumps(score))
    (run / "best.pt").unlink()  # 328 MB each; the final set is re-trained for its submission


def evaluate(trial_dir: Path, seeds: list[int], pool: cf.Executor) -> dict:
    scores = list(pool.map(lambda s: run_trial(trial_dir, s), seeds))
    mean = {k: sum(s[k] for s in scores) / len(scores) for k in ("full", "A", "B")}
    return {**mean, "per_seed": scores}


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_score":
        score_worker(Path(sys.argv[2]), int(sys.argv[3]))
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", required=True, help="name=dir")
    p.add_argument("--pool", nargs="+", required=True, help="name=dir …")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=3, help="concurrent baseline.py trainings")
    p.add_argument("--min-gain", type=float, default=0.0, help="accept a swap only above this gain on half A")
    p.add_argument("--class-order", nargs="*", default=None, help="labels in visiting order (default classes.json)")
    p.add_argument("--init-source", nargs="*", default=[],
                   help="label=poolname: resume from an earlier state (these classes start from that pool set)")
    p.add_argument("--skip-classes", nargs="*", default=[], help="labels already decided; not revisited")
    args = p.parse_args()
    classes = json.loads((data_root() / "classes.json").read_text())
    base_name, base = read_set(args.base)
    pool_sets = dict(read_set(s) for s in args.pool)
    for name, imgs in [(base_name, base), *pool_sets.items()]:
        if set(imgs) != set(classes):
            raise ValueError(f"{name}: classes {sorted(imgs)} != {classes}")
    slots = {lab: path.name for lab, path in base.items()}
    order = args.class_order or classes
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "trials.jsonl").open("a")
    source = {lab: base_name for lab in classes}
    current = dict(base)
    for spec in args.init_source:
        lab, name = spec.split("=", 1)
        current[lab], source[lab] = pool_sets[name][lab], name

    def trial(tag: str, imgs: dict[str, Path], src: dict[str, str], ex: cf.Executor) -> dict:
        d = args.out / "trials" / tag
        if not (d / "candidate").exists():
            write_candidate(d / "candidate", slots, imgs)
        if not (d / "eval_data" / "train.csv").exists():  # once per trial: seed workers share it
            build_eval_dir(d / "candidate", d / "eval_data", data_root())
        t0 = time.time()
        r = evaluate(d, args.seeds, ex)
        rec = {"tag": tag, "source": src, **{k: r[k] for k in ("full", "A", "B")}, "sec": round(time.time() - t0)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"{tag}: full {r['full']:.4f}  A {r['A']:.4f}  B {r['B']:.4f}", flush=True)
        return rec

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        start_key = hashlib.sha1(json.dumps(source, sort_keys=True).encode()).hexdigest()[:8]
        best = trial("base" if not args.init_source else f"resume_{start_key}", current, dict(source), ex)
        for lab in [c for c in order if c not in args.skip_classes]:
            jobs = {}
            with cf.ThreadPoolExecutor(max_workers=max(1, args.workers // len(args.seeds))) as outer:
                for name, imgs in pool_sets.items():
                    if imgs[lab].read_bytes() == current[lab].read_bytes():
                        continue
                    cand = {**current, lab: imgs[lab]}
                    src = {**source, lab: name}
                    key = hashlib.sha1(json.dumps(src, sort_keys=True).encode()).hexdigest()[:8]
                    tag = f"{lab}_{name}_{key}"
                    jobs[name] = outer.submit(trial, tag, cand, src, ex)
                results = {name: f.result() for name, f in jobs.items()}
            if not results:
                continue
            name, rec = max(results.items(), key=lambda kv: kv[1]["A"])
            if rec["A"] > best["A"] + args.min_gain:
                print(f"ACCEPT {lab} ← {name}: A {best['A']:.4f} → {rec['A']:.4f} (B {best['B']:.4f} → {rec['B']:.4f})",
                      flush=True)
                current[lab], source[lab], best = pool_sets[name][lab], name, rec
            else:
                print(f"keep {lab} ({source[lab]}): best alternative {name} A {rec['A']:.4f}", flush=True)
            (args.out / "state.json").write_text(json.dumps({"best": best, "source": source}, indent=1))
    write_candidate(args.out / "best", slots, current)
    print(json.dumps({"best": best, "source": source}, indent=1))


if __name__ == "__main__":
    main()
