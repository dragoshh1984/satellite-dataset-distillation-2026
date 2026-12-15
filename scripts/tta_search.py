"""Training-time 'TTA': apply one deterministic single-image transform to all 10 images of a finished set, re-score.

The evaluator (baseline.py) is fixed, so any test-time-augmentation idea has to be baked into the training images.
Composites of several training images are banned by the host, so every transform here uses one image only
(flips, rotations, zoom, sharpen, contrast/colour, self-mix with its own transformed copy). Scoring reuses
swap_search.run_trial (real baseline.py, halves A/B of validation, seeds given).

  tta_search.py --out outputs/tta_search/aware --base outputs/runs/foden_v9__acc4u200/eval/eval_data/train \
      --seeds 42 --variants hflip sharpen50 ...
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swap_search as ss  # noqa: E402


def _arr(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB")).astype(np.float32)


def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))


def zoom(im: Image.Image, f: float) -> Image.Image:
    w, h = im.size
    cw, ch = round(w * f), round(h * f)
    l, t = (w - cw) // 2, (h - ch) // 2
    return im.crop((l, t, l + cw, t + ch)).resize((w, h), Image.BICUBIC)


def selfmix(im: Image.Image, other: Image.Image, frac: float = 0.5) -> Image.Image:
    """Right `frac` of the image replaced by the same region of `other` (a transform of the same image)."""
    a, b = _arr(im), _arr(other)
    w = a.shape[1]
    a[:, w - round(w * frac):] = b[:, w - round(w * frac):]
    return _img(a)


def blend(im: Image.Image, other: Image.Image, alpha: float) -> Image.Image:
    return _img((1 - alpha) * _arr(im) + alpha * _arr(other))


def transform(name: str, im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    if "+" in name:
        for part in name.split("+"):
            im = transform(part, im)
        return im
    if name == "hflip":
        return im.transpose(Image.FLIP_LEFT_RIGHT)
    if name == "vflip":
        return im.transpose(Image.FLIP_TOP_BOTTOM)
    if name == "rot180":
        return im.transpose(Image.ROTATE_180)
    if name.startswith("sharpen"):  # unsharp mask, percent = amount
        return im.filter(ImageFilter.UnsharpMask(radius=1, percent=int(name[7:]), threshold=0))
    if name.startswith("contrast"):
        return ImageEnhance.Contrast(im).enhance(int(name[8:]) / 100)
    if name.startswith("sat"):
        return ImageEnhance.Color(im).enhance(int(name[3:]) / 100)
    if name.startswith("bright"):
        return ImageEnhance.Brightness(im).enhance(int(name[6:]) / 100)
    if name.startswith("zoom"):
        return zoom(im, int(name[4:]) / 100)
    if name.startswith("blur"):
        return im.filter(ImageFilter.GaussianBlur(int(name[4:]) / 100))
    if name == "selfmix-hflip":
        return selfmix(im, im.transpose(Image.FLIP_LEFT_RIGHT))
    if name.startswith("avg-hflip"):  # blend with own mirror, alpha = suffix/100
        return blend(im, im.transpose(Image.FLIP_LEFT_RIGHT), int(name[9:]) / 100)
    if name.startswith("avg-zoom"):  # blend with own zoomed-in copy (zoom 0.8)
        return blend(im, zoom(im, 0.8), int(name[8:]) / 100)
    if "+" in name:
        for part in name.split("+"):
            im = transform(part, im)
        return im
    raise ValueError(name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True, help="dir with the 10 PNGs (+ train.csv beside it)")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    _, base = ss.read_set(f"base={args.base}")
    slots = {lab: path.name for lab, path in base.items()}
    jobs = []
    for v in args.variants:
        d = args.out / "trials" / v
        cand = d / "candidate"
        if not (cand / "labels.csv").exists():
            src = d / "src"
            src.mkdir(parents=True, exist_ok=True)
            imgs = {}
            for lab, path in base.items():
                out = src / path.name
                (Image.open(path).convert("RGB") if v == "base" else transform(v, Image.open(path))).save(out)
                imgs[lab] = out
            ss.write_candidate(cand, slots, imgs)
        if not (d / "eval_data" / "train.csv").exists():
            ss.build_eval_dir(cand, d / "eval_data", ss.data_root())
        jobs += [(v, d, s) for s in args.seeds]
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(ss.run_trial, d, s): (v, s) for v, d, s in jobs}
        res: dict[str, dict[int, dict]] = {}
        for f in cf.as_completed(futs):
            v, s = futs[f]
            res.setdefault(v, {})[s] = f.result()
            print(f"{v} seed {s}: full {res[v][s]['full']*100:.2f}", flush=True)
    log = (args.out / "results.jsonl").open("a")
    for v in args.variants:
        r = res[v]
        rec = {"variant": v, **{k: float(np.mean([r[s][k] for s in args.seeds])) for k in ("full", "A", "B")},
               "per_seed": {s: r[s]["full"] for s in args.seeds}}
        log.write(json.dumps(rec) + "\n")
        print(f"RESULT {v}: full {rec['full']*100:.2f} A {rec['A']*100:.2f} B {rec['B']*100:.2f} "
              f"{ {s: round(x*100, 2) for s, x in rec['per_seed'].items()} }", flush=True)


if __name__ == "__main__":
    main()
