"""Pick --ipc images per class by testing candidate sets inside the simulated evaluator.

Candidates are either the --candidates most typical real train images of each class (default), or every image of an
existing candidate dir (--pool-from, e.g. a larger distilled set: the cascade 200 → 20 → 10). With --cad-scores, the
typical candidates are taken only among train images whose within-class CAD-Prune score sits in --cad-band.
Coordinate ascent: start from the first --ipc candidates of every class (most typical / pool order); for each class
and slot in turn, try each unused candidate in that slot (others fixed), train the simulated evaluator (θ0 = seed-42
init, exact batch schedule for the set size, exact ε) on the set, and keep the one that scores best on a fixed probe of
real **train** images (validation is never used for the choice, so the official val score of the result stays honest).
Common random numbers: every candidate set sees the same --aug-seeds augmentation draws.

Writes to --out: search.jsonl (every evaluated swap), images/ + labels.csv (the chosen set),
selected.json (train or pool filenames), eval/ (official baseline.py run on the chosen set).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from distill_dd2018 import load_split, save_candidate  # noqa: E402
from landcover import dd2018, selection  # noqa: E402
from landcover.evalset import data_root, evaluate_candidate  # noqa: E402


@torch.no_grad()
def probe_metrics(model, params, x_u8: torch.Tensor, y: torch.Tensor, batch_size: int = 512) -> tuple[float, float]:
    correct, ce = 0, 0.0
    for i in range(0, len(y), batch_size):
        logits = functional_call(model, params, (dd2018.eval_view(x_u8[i:i + batch_size].float() / 255),))
        correct += (logits.argmax(1) == y[i:i + batch_size]).sum().item()
        ce += F.cross_entropy(logits, y[i:i + batch_size], reduction="sum").item()
    return correct / len(y), ce / len(y)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidates", type=int, default=24, help="most typical train images tried per class")
    p.add_argument("--pool-from", type=Path, default=None,
                   help="candidate dir (labels.csv + PNGs) whose images are the candidates, instead of train images")
    p.add_argument("--ipc", type=int, default=1, help="images kept per class")
    p.add_argument("--probe", type=int, default=2048, help="random train images (not candidates) used as objective")
    p.add_argument("--aug-seeds", type=int, default=2, help="augmentation draws averaged per candidate set")
    p.add_argument("--sweeps", type=int, default=2)
    p.add_argument("--cad-scores", type=Path, default=None,
                   help="scores.pt from cad_prune.py: restrict typical candidates to a within-class CAD quantile band")
    p.add_argument("--cad-band", type=float, nargs=2, default=(0.25, 0.75), metavar=("LO", "HI"),
                   help="with --cad-scores: keep train images whose within-class CAD quantile is in [LO, HI]")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.cad_scores is not None and args.pool_from is not None:
        p.error("--cad-scores filters train candidates; it does not apply to --pool-from")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2) + "\n")
    device = torch.device("cuda")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, train_files = load_split(root, "train", classes)
    num_classes = len(classes)

    if args.pool_from is None:
        emb = selection.train_embeddings(root)
        typ = selection.typicality(emb, train_y.numpy())
        allowed = np.ones(len(train_y), dtype=bool)
        if args.cad_scores is not None:  # CAD-Prune difficulty as a pre-filter ("Hard Truths", arXiv 2604.18811)
            scores = torch.load(args.cad_scores, map_location="cpu", weights_only=False)
            if scores["filenames"] != train_files:
                raise ValueError("cad scores were computed on a different train file list")
            cad = scores["cad"].numpy()
            for c in range(num_classes):
                rows = np.flatnonzero(train_y.numpy() == c)
                q = cad[rows].argsort().argsort() / (len(rows) - 1)  # within-class quantile
                allowed[rows] = (q >= args.cad_band[0]) & (q <= args.cad_band[1])
        cands = []
        for c in range(num_classes):
            rows = np.flatnonzero((train_y.numpy() == c) & allowed)
            cands.append(rows[np.argsort(-typ[rows])[:args.candidates]])
        cand_set = set(np.concatenate(cands).tolist())
        cand_imgs = [train_u8[r].float().div(255).to(device) for r in cands]
        cand_names = [[train_files[i] for i in r] for r in cands]
    else:  # synthetic pool: no train image is a candidate, so the probe may use any train image
        df = pd.read_csv(args.pool_from / "labels.csv", dtype=str)
        cand_set = set()
        cand_imgs, cand_names = [], []
        for c in classes:
            files = df.loc[df["label"] == c, "filename"].tolist()
            arrs = np.stack([np.asarray(Image.open(args.pool_from / f).convert("RGB")) for f in files])
            cand_imgs.append(torch.from_numpy(arrs).permute(0, 3, 1, 2).float().div(255).to(device))
            cand_names.append(files)
    if min(len(ci) for ci in cand_imgs) < args.ipc:
        raise ValueError(f"every class needs at least --ipc {args.ipc} candidates")
    rng = np.random.default_rng(args.seed)
    probe = rng.choice([i for i in range(len(train_y)) if i not in cand_set], size=args.probe, replace=False)
    probe_x, probe_y = train_u8[probe].to(device), train_y[probe].to(device)

    model = dd2018.evaluator_init(num_classes).to(device)
    model.requires_grad_(False)
    theta0 = {k: v.detach() for k, v in model.named_parameters()}
    labels = torch.arange(num_classes, device=device).repeat_interleave(args.ipc)
    batches = dd2018.evaluator_batches(len(labels))

    def assemble(chosen_: list[list[int]]) -> torch.Tensor:  # class-major, --ipc per class
        return torch.cat([cand_imgs[c][chosen_[c]] for c in range(num_classes)])

    def score(chosen_: list[list[int]]) -> tuple[float, float]:
        images = assemble(chosen_)
        accs, ces = [], []
        for s in range(args.aug_seeds):
            gen = torch.Generator(device=device).manual_seed(1000 + s)
            theta_T, _ = dd2018.train_forward(model, theta0, images, labels, gen, batches, store=None)
            acc, ce = probe_metrics(model, dict(zip(theta0, theta_T)), probe_x, probe_y)
            accs.append(acc)
            ces.append(ce)
        return float(np.mean(accs)), float(np.mean(ces))

    chosen = [list(range(args.ipc)) for _ in range(num_classes)]
    best = score(chosen)
    log = (args.out / "search.jsonl").open("a")
    log.write(json.dumps({"sweep": 0, "class": None, "chosen": chosen, "probe_acc": best[0], "probe_ce": best[1]})
              + "\n")
    print(f"start (first {args.ipc} per class): probe acc {best[0]:.4f} ce {best[1]:.4f}", flush=True)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for sweep in range(1, args.sweeps + 1):
            changed = 0
            for c in range(num_classes):
                t0 = time.time()
                for slot in range(args.ipc):
                    for k in range(len(cand_imgs[c])):
                        if k in chosen[c]:
                            continue
                        trial = [list(x) for x in chosen]
                        trial[c][slot] = k
                        acc, ce = score(trial)
                        log.write(json.dumps({"sweep": sweep, "class": c, "slot": slot, "cand": cand_names[c][k],
                                              "probe_acc": acc, "probe_ce": ce}) + "\n")
                        if (acc, -ce) > (best[0], -best[1]):
                            chosen, best = trial, (acc, ce)
                            changed += 1
                log.flush()
                print(f"sweep {sweep} class {c}: probe acc {best[0]:.4f} ce {best[1]:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if changed == 0:
                break

    save_candidate(args.out, assemble(chosen), labels.cpu(), classes, None)
    (args.out / "selected.json").write_text(
        json.dumps([cand_names[c][k] for c in range(num_classes) for k in chosen[c]], indent=2) + "\n")
    result = evaluate_candidate(args.out / "images", args.out / "eval")
    print(json.dumps({k: v for k, v in result.items() if k != "history"} | {"probe_acc": best[0]}), flush=True)


if __name__ == "__main__":
    main()
