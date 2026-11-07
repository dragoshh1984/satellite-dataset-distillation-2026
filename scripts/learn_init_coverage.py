"""Class-free-init campaign, "coverage" arm: pretrain an init set to be distinct AND to carry the real data's class
structure, without labels.

  learn_init_coverage.py --init DIR --out DIR [--iters 3000 --lr 0.005 --views 4 --tau 0.1 --rep-weight 0.5
                         --real-batch 1024 --assign matched|random --device cuda|cpu]

Objective (all on the frozen evaluator backbone's pre-head features, ViT-B/16 IMAGENET1K_V1 = θ0):
  * pseudo-labels: k-means (k = number of init images) on the cached, L2-normalised θ0 features of train/ only
    (`outputs/dataset_overview/cache/vit_emb.npy`, train rows; no labels, no validation/test images);
  * classification term: the init images act as a nearest-prototype classifier of the unlabeled real data —
    for a random batch of real features, logits_j = cos(real, prototype_j) / τ, cross-entropy against the k-means
    pseudo-label (DeepCluster-style; prototype_j = mean feature of image j's augmented views);
  * contrastive term: NT-Xent between the images' augmented views (as `learn_init_repulsion.py`), weight --rep-weight.
Labels are used only AFTER pretraining and only with --assign matched: clusters are paired one-to-one (n/10 per class)
with classes by Hungarian matching on train label counts. --assign random uses the campaign's fixed permutation
(seed 0). Images are written in class-major order as PNG + labels.csv (what the distiller's --init-from expects).
Logged to log.jsonl: loss terms, pseudo-label accuracy on a held-out 10% of train, true-label nearest-prototype
accuracy on that held-out train slice and on validation (diagnostic only, never optimised), mean off-diagonal cosine.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover import dd2018  # noqa: E402
from landcover.evalset import REPO, data_root  # noqa: E402
from landcover.metadata import DatasetPaths, load_manifest  # noqa: E402

EMB = REPO / "outputs" / "dataset_overview" / "cache" / "vit_emb.npy"


def nt_xent(f: torch.Tensor, image_id: torch.Tensor, tau: float) -> torch.Tensor:
    sim = f @ f.T / tau
    same_view = torch.eye(len(f), dtype=torch.bool, device=f.device)
    sim = sim.masked_fill(same_view, float("-inf"))
    pos = (image_id[:, None] == image_id[None, :]) & ~same_view
    return -((sim - torch.logsumexp(sim, dim=1, keepdim=True))[pos]).mean()


def real_features(classes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached θ0 features: (train X, train label ids, validation X, validation label ids). Test rows are dropped."""
    man = load_manifest(DatasetPaths(data_root()))
    emb = np.load(EMB)
    if len(emb) != len(man):
        raise ValueError(f"embedding cache {emb.shape} does not match manifest ({len(man)} rows); rebuild the overview")
    out = []
    for split in ("train", "validation"):
        m = (man["split"] == split).to_numpy()
        out += [emb[m].astype(np.float32), np.array([classes.index(c) for c in man.loc[m, "label"]], dtype=np.int64)]
    return tuple(out)


def match_clusters(pseudo: np.ndarray, labels: np.ndarray, k: int, n_classes: int) -> np.ndarray:
    """cluster -> class, k / n_classes clusters per class, maximising the number of train images whose cluster's
    class equals their label (Hungarian on the count matrix with each class column repeated)."""
    counts = np.zeros((k, n_classes))
    np.add.at(counts, (pseudo, labels), 1)
    cap = k // n_classes
    rows, cols = linear_sum_assignment(-np.repeat(counts, cap, axis=1))
    out = np.empty(k, dtype=int)
    out[rows] = cols // cap
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", type=Path, required=True, help="start set dir (images/labels.csv + PNGs)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--lr", type=float, default=0.005, help="Adam step in [0, 1] pixel units")
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--rep-weight", type=float, default=0.5)
    p.add_argument("--real-batch", type=int, default=1024)
    p.add_argument("--assign", choices=("matched", "random"), default="matched")
    p.add_argument("--perm-seed", type=int, default=0, help="used by --assign random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    img_dir = args.init / "images" if (args.init / "images").exists() else args.init
    df = pd.read_csv(img_dir / "labels.csv", dtype=str)
    x0 = torch.from_numpy(np.stack([np.asarray(Image.open(img_dir / f).convert("RGB")) for f in df["filename"]]))
    x0 = x0.permute(0, 3, 1, 2).float() / 255
    n = len(x0)
    if n % len(classes):
        raise ValueError(f"{n} init images is not a multiple of {len(classes)} classes")
    device = torch.device(args.device)

    xtr, ytr, xva, yva = real_features(classes)
    rng = np.random.default_rng(args.seed)
    hold = np.zeros(len(xtr), dtype=bool)
    hold[rng.choice(len(xtr), len(xtr) // 10, replace=False)] = True
    km = KMeans(n, n_init=10, random_state=args.seed).fit(xtr[~hold])
    pseudo = km.predict(xtr).astype(np.int64)
    cluster_class = match_clusters(pseudo[~hold], ytr[~hold], n, len(classes))
    real = torch.from_numpy(xtr).to(device)
    pseudo_t = torch.from_numpy(pseudo).to(device)
    fit_idx = torch.from_numpy(np.flatnonzero(~hold)).to(device)
    hold_idx = torch.from_numpy(np.flatnonzero(hold)).to(device)
    ytr_t, xva_t, yva_t = torch.from_numpy(ytr).to(device), torch.from_numpy(xva).to(device), torch.from_numpy(yva).to(device)
    cc_t = torch.from_numpy(cluster_class).to(device)

    model = dd2018.evaluator_init(len(classes)).to(device).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    feats: dict[str, torch.Tensor] = {}
    model.heads.register_forward_hook(lambda m, i, o: feats.__setitem__("f", i[0]))

    pixels = x0.clone().to(device).requires_grad_(True)
    opt = torch.optim.Adam([pixels], lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)
    image_id = torch.arange(n, device=device).repeat(args.views)

    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "log.jsonl", "w")
    t0 = time.time()
    rec: dict = {}
    for it in range(args.iters + 1):
        x = dd2018.quantize_ste(pixels.clamp(0, 1))
        model(dd2018.train_view(x.repeat(args.views, 1, 1, 1), dd2018.sample_aug(n * args.views, gen).to(device)))
        f = F.normalize(feats["f"], dim=1)
        protos = F.normalize(torch.stack([f[image_id == i].mean(0) for i in range(n)]), dim=1)
        b = fit_idx[torch.randint(len(fit_idx), (args.real_batch,), generator=gen).to(device)]
        l_cls = F.cross_entropy(real[b] @ protos.T / args.tau, pseudo_t[b])
        l_rep = nt_xent(f, image_id, args.tau)
        loss = l_cls + args.rep_weight * l_rep
        if it % args.log_every == 0 or it == args.iters:
            with torch.no_grad():
                cos = protos @ protos.T
                nearest_hold = (real[hold_idx] @ protos.T).argmax(1)
                rec = {"iter": it, "loss": round(loss.item(), 4), "l_cls": round(l_cls.item(), 4),
                       "l_rep": round(l_rep.item(), 4),
                       "mean_cos": round(((cos.sum() - cos.diagonal().sum()) / (n * (n - 1))).item(), 4),
                       "pseudo_acc_hold": round((nearest_hold == pseudo_t[hold_idx]).float().mean().item(), 4),
                       "true_acc_hold": round((cc_t[nearest_hold] == ytr_t[hold_idx]).float().mean().item(), 4),
                       "true_acc_val": round((cc_t[(xva_t @ protos.T).argmax(1)] == yva_t).float().mean().item(), 4),
                       "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if it == args.iters:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            pixels.clamp_(0, 1)

    if args.assign == "matched":
        image_class = cluster_class  # image j was trained as the prototype of cluster j
    else:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.perm_seed)).numpy()
        image_class = np.empty(n, dtype=int)
        image_class[perm] = np.arange(n) // (n // len(classes))
    order = np.argsort(image_class, kind="stable")  # class-major
    out_img = args.out / "images"
    if out_img.exists():
        shutil.rmtree(out_img)
    out_img.mkdir(parents=True)
    u8 = (pixels.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    rows = []
    for j, src in enumerate(order.tolist()):
        cls = classes[image_class[src]]
        name = f"init_{j:03d}_{cls}.png"
        Image.fromarray(u8[src]).save(out_img / name)
        rows.append((name, cls))
    pd.DataFrame(rows, columns=["filename", "label"]).to_csv(out_img / "labels.csv", index=False)
    meta_src = args.init / "meta.json"
    meta = json.loads(meta_src.read_text()) if meta_src.exists() else {}
    meta["coverage"] = vars(args) | {"init": str(args.init), "out": str(args.out),
                                     "cluster_class": cluster_class.tolist(), "image_order": order.tolist(),
                                     "final": rec}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(json.dumps({"out": str(args.out), **rec,
                      "pixel_change_l2": (pixels.detach().cpu() - x0).pow(2).mean().sqrt().item()}))


if __name__ == "__main__":
    main()
