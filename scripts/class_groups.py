"""Pair similar classes for `distill_dd2018.py --class-groups`. Train images only: no validation or test data is read.

--method confusion (default): load a baseline.py checkpoint (default: `modric_v7`'s official eval model, trained on
its 10 distilled images), predict every train image (eval view), build the row-normalised train confusion matrix C,
and pair classes greedily by C[a,b] + C[b,a] (largest first, each class used once).
--method centroid: pair by the cosine similarity of class-mean CLS features of a checkpoint's inner representation
(e.g. `--checkpoint outputs/runs/saola/best.pt`, ViT-B/16 trained on all of train). --block k takes the CLS token
after encoder block k (0–11); default -1 = the final-norm CLS feature that enters the head.

Writes --out: {"groups": [[a, b], …], "pair_score": […], "method": …, "matrix": C or S, "train_acc": …, …}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill_dd2018 import load_split  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import REPO, data_root  # noqa: E402


def greedy_pairs(sym: torch.Tensor) -> list[tuple[int, int, float]]:
    """Disjoint pairs, highest symmetric confusion first; an odd class count leaves the last class alone."""
    n = len(sym)
    order = sorted(((sym[a, b].item(), a, b) for a in range(n) for b in range(a + 1, n)), reverse=True)
    used: set[int] = set()
    pairs = []
    for w, a, b in order:
        if a not in used and b not in used:
            pairs.append((a, b, w))
            used |= {a, b}
    return pairs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=REPO / "outputs" / "runs" / "modric_v7" / "eval" / "best.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", choices=["confusion", "centroid"], default="confusion")
    p.add_argument("--block", type=int, default=-1, help="centroid: encoder block whose CLS token is used; -1 = head input")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device)
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt["classes"] != classes:
        raise ValueError(f"checkpoint classes {ckpt['classes']} != {classes}")
    model = dd2018.evaluator_init(len(classes))
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()
    train_u8, train_y, _ = load_split(root, "train", classes)

    feats: dict[str, torch.Tensor] = {}
    if args.block >= 0:
        model.encoder.layers[args.block].register_forward_hook(lambda m, i, o: feats.__setitem__("f", o[:, 0]))
    else:
        model.heads.register_forward_hook(lambda m, i, o: feats.__setitem__("f", i[0]))
    preds, f_sum = [], torch.zeros(len(classes), model.heads.head.in_features)
    with torch.no_grad():
        for i in range(0, len(train_y), 512):
            preds.append(model(dd2018.eval_view(train_u8[i:i + 512].to(device).float() / 255)).argmax(1).cpu())
            f_sum.index_add_(0, train_y[i:i + 512], feats["f"].float().cpu())
    pred = torch.cat(preds)
    counts = torch.zeros(len(classes), len(classes))
    counts.index_put_((train_y, pred), torch.ones(len(pred)), accumulate=True)
    conf = counts / counts.sum(1, keepdim=True)
    if args.method == "confusion":
        matrix = conf
        sym = conf + conf.T
    else:
        centres = torch.nn.functional.normalize(f_sum / torch.bincount(train_y, minlength=len(classes))[:, None], dim=1)
        matrix = sym = centres @ centres.T
    sym = sym.clone().fill_diagonal_(float("-inf"))
    pairs = greedy_pairs(sym)
    groups = [[a, b] for a, b, _ in pairs] + [[c] for c in range(len(classes)) if all(c not in g for g in pairs)]

    result = {"groups": groups, "pair_score": [round(w, 4) for _, _, w in pairs], "method": args.method,
              "block": args.block, "train_acc": round((pred == train_y).float().mean().item(), 4),
              "checkpoint": str(args.checkpoint), "classes": classes,
              "matrix": [[round(v, 4) for v in row] for row in matrix.tolist()]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("groups", "pair_score", "method", "train_acc")}), flush=True)


if __name__ == "__main__":
    main()
