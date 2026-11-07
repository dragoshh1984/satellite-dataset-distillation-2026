"""RDED / CA2D patch selection at factor 1 (one patch per synthetic image).

RDED (Sun et al., CVPR 2024, arXiv 2312.03526; LINs-lab/RDED `synthesize/`): per class take `mipc` train
images, cut `num_crop` RandomResizedCrop patches from each (output side = input size / factor, ratio 1,
scale 0.08–1), score every patch with the observer's cross-entropy on its true class, keep each image's
lowest-CE patch, then the `ipc · factor²` lowest-CE patches of the class, and stitch factor × factor of them
into one image.
CA2D ("Hard Truths about Soft Labels", arXiv 2604.18811, Sec. 5): the same, but the per-class pool is the
CAD-Prune coreset (samples of compute-appropriate difficulty) instead of random images.

Factor 1 only: factor ≥ 2 stitches patches of several training images into one picture, which the host has
ruled out (composites/grids banned). Factor 1 is the variant the Hard Truths paper also reports (Tab. 11).

Observer: a baseline.py checkpoint trained on the full train split (default: `saola`, ViT-B/16, 98.7% val),
scored on the evaluator's eval view of the 64×64 patch. That observer is near-certain on every patch (CE ≈ 3e-4), so
`--observer-mode compute-matched` instead averages the CE of the CAD-Prune compute-matched students (θ5 of
cad_prune.py's runs: the evaluator's own 5-step budget), in the spirit of "Hard Truths" (difficulty must match compute).

Writes to --out: images/ + labels.csv (the candidate), patches.json (chosen source image, crop box, CE), config.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cad_prune import compute_matched_runs  # noqa: E402
from distill_dd2018 import load_split, save_candidate  # noqa: E402
from landcover import dd2018  # noqa: E402
from landcover.evalset import REPO, data_root  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pool", choices=["random", "cad"], required=True,
                   help="random = RDED; cad = CA2D (top --mipc per class by CAD from --cad-scores)")
    p.add_argument("--cad-scores", type=Path, default=None, help="scores.pt written by cad_prune.py")
    p.add_argument("--mipc", type=int, default=300, help="candidate images per class (RDED IN-1K script: 300)")
    p.add_argument("--num-crop", type=int, default=5, help="patches per candidate image (RDED cr5 script: 5)")
    p.add_argument("--min-scale", type=float, default=0.08)
    p.add_argument("--max-scale", type=float, default=1.0)
    p.add_argument("--ipc", type=int, default=1)
    p.add_argument("--observer", type=Path, default=REPO / "outputs" / "runs" / "saola" / "best.pt")
    p.add_argument("--observer-mode", choices=["checkpoint", "compute-matched"], default="checkpoint",
                   help="checkpoint = --observer (full-data, near-saturated); compute-matched = mean CE over "
                        "--observer-runs evaluator runs of 5 AdamW steps on random 10-image train draws from θ0 "
                        "(the CAD-Prune runs of cad_prune.py, i.e. a student with the downstream budget)")
    p.add_argument("--observer-runs", type=int, default=8)
    p.add_argument("--observer-seed", type=int, default=0, help="seed of the compute-matched runs (cad_prune default)")
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=42, help="RDED default seed")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.pool == "cad" and args.cad_scores is None:
        p.error("--pool cad needs --cad-scores")

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                       for k, v in vars(args).items()}, indent=2) + "\n")
    root = data_root()
    classes = json.loads((root / "classes.json").read_text())
    train_u8, train_y, filenames = load_split(root, "train", classes)

    observer = dd2018.evaluator_init(len(classes)).to(device).eval()
    if args.observer_mode == "checkpoint":
        ckpt = torch.load(args.observer, map_location="cpu", weights_only=True)
        if ckpt["classes"] != classes:
            raise ValueError(f"observer classes {ckpt['classes']} != {classes}")
        observer.load_state_dict(ckpt["model_state"])
        observer_params = [dict(observer.named_parameters())]
    else:
        observer.requires_grad_(False)
        names = [k for k, _ in observer.named_parameters()]
        theta0 = [p.detach().clone() for _, p in observer.named_parameters()]
        observer_params = [params for _, k, params in compute_matched_runs(
            observer, names, theta0, train_u8, train_y, args.observer_runs, 10, args.observer_seed, args.chunk, device)
            if k == dd2018.EPOCHS]
    print(f"observer: {args.observer_mode}, {len(observer_params)} parameter set(s)", flush=True)

    @torch.no_grad()
    def patch_ce(patches: torch.Tensor, c: int) -> torch.Tensor:
        """Mean over observer parameter sets of the per-patch CE on class c, eval view."""
        total = torch.zeros(len(patches))
        for params in observer_params:
            for j in range(0, len(patches), 512):
                x = dd2018.eval_view(patches[j:j + 512].to(device))
                logits = functional_call(observer, params, (x,))
                total[j:j + 512] += F.cross_entropy(logits, torch.full((len(x),), c, device=device),
                                                    reduction="none").cpu()
        return total / len(observer_params)

    if args.pool == "cad":
        scores = torch.load(args.cad_scores, map_location="cpu", weights_only=False)
        if scores["filenames"] != filenames:
            raise ValueError("cad scores were computed on a different train file list")
        cad = scores["cad"]

    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    chosen, rows = [], []
    for c in range(len(classes)):
        members = torch.nonzero(train_y == c).flatten()
        if args.pool == "random":
            pool = members[torch.randperm(len(members), generator=gen)[:args.mipc]]
        else:
            pool = members[cad[members].argsort(descending=True)[:args.mipc]]
        patches, boxes = [], []
        for i in pool.tolist():
            img = train_u8[i].float() / 255
            for _ in range(args.num_crop):
                top, left, h, w = RandomResizedCrop.get_params(img, scale=(args.min_scale, args.max_scale),
                                                               ratio=(1.0, 1.0))
                patches.append(TF.resized_crop(img, top, left, h, w, [64, 64], antialias=True))
                boxes.append((i, top, left, h, w))
        patches = torch.stack(patches)
        ce = patch_ce(patches, c).view(len(pool), args.num_crop)
        best_crop = ce.argmin(1)  # each image's most confident patch
        best_ce = ce[torch.arange(len(pool)), best_crop]
        for rank in best_ce.argsort()[:args.ipc].tolist():  # the class's most confident images
            j = rank * args.num_crop + best_crop[rank].item()
            chosen.append(patches[j])
            i, top, left, h, w = boxes[j]
            rows.append({"class": classes[c], "source": filenames[i], "box_tlhw": [top, left, h, w],
                         "ce": round(best_ce[rank].item(), 5), "pool_median_ce": round(best_ce.median().item(), 5)})
        print(json.dumps(rows[-1]), flush=True)
    labels = torch.arange(len(classes)).repeat_interleave(args.ipc)
    save_candidate(args.out, torch.stack(chosen), labels, classes)
    (args.out / "patches.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
