# Doru — 16 Nov brief

The competition closed on 15 Nov. This brief has two independent parts:

- **Part A** (GPU, for your colleague or an agent on the GPU machine): evaluate our best evaluation-aware set and our
  best robust set under a long training schedule instead of the 5-step regime. It is the only experiment in this
  brief.
- **Part B** (no GPU, for a research agent): an in-depth literature and theory study of whether Wang-style unrolled
  distillation is the best you can do when train and test come from the same distribution, or whether there is a
  well-grounded reason generative models could do better.

Repo rules from `CLAUDE.md` still apply: never edit `third_party/challenge_2026_public/baseline.py`, never touch test
images or features, never use public EuroSAT copies or EuroSAT-fine-tuned checkpoints. The competition is over, so
nothing here is submitted to Kaggle and no test predictions are written.

---

## Part A — our two best sets under a long schedule

### Why

Every number we have for a 10-image set comes from the official recipe: 5 epochs, which for 10 images is 5 AdamW
steps. With so few steps the network barely moves away from its starting weights. That is what made the seed-42 exploit
work (`foden_v9` is fitted to that one starting head and those 50 crops), and it is also what `gvardiol`'s random-head
training was robust against. Under a long schedule the head trains fully and loses its random start, so both tricks
may stop mattering, and what remains is how good the 10 images are as training examples. We have never measured this.
The host floated exactly this rule change on the forum (thread 752384: a fixed ~3,000 gradient steps), and the
organisers' stated follow-up varies seeds, architectures and augmentations. So this is the evaluation most likely to
resemble theirs.

### The regime

- **Model and recipe:** baseline.py's, unchanged: ViT-B/16 `IMAGENET1K_V1` with a fresh `Linear(768, 10)` head, all
  weights trained, AdamW lr 3e-5, weight decay 0.05, batch 32, RandomResizedCrop(224, 0.75–1) + both flips.
- **The one change:** a fixed **3,000 optimiser steps** with the cosine schedule spread over those 3,000 steps.
  Why 3,000: it is the host's floated number, and it matches the step count of the official recipe on the full
  18,900 images (5 · ⌈18900/32⌉ = 2,955), which reaches 98.7%. For a 10-image set every epoch is one batch holding all
  10 images, so this is exactly `baseline.py --epochs 3000`. We don't run it that way, because baseline.py would then
  run validation (4,050 images) after every one of the 3,000 epochs and keep the best of them, picked on validation.
- **Evaluator seeds:** 0, 1, 2 are the verdict, as in all our robust work; 42 is context only.
- **Reported number:** validation accuracy **at the last step**. The script also logs a few intermediate checkpoints
  (to see the curve) and the best of them. That best is picked on validation, so it is optimistic and only a secondary
  number.

### The sets

Main sets:

- `foden_v9`: best evaluation-aware set (seed-42 head, exact crops; 83.2% at seed 42, Kaggle 0.7995). Images:
  `outputs/runs/foden_v9/snapshots/iter_2000/images`.
- `gvardiol_v3`: best robust recipe (pool of 16 random heads; 5-step seeds 0–2: 55.7 / 60.4 / 61.4, mean 59.2).
  Images: `outputs/runs/gvardiol_v3/snapshots/iter_1000/images`.
- `gvardiol_v4`: our final robust pick (random heads + seed-42 anchor; seeds 0–2: 55.6 / 57.9 / 62.9, mean 58.8,
  seed 42 68.0). Images: `outputs/runs/gvardiol_v4/snapshots/iter_1000/images`.

Controls. These aren't new experiments: without them the main numbers can't be read. Each is the unedited real start of
a main set, so they answer "did distillation help over the photos it started from, once training is long?"

- `haaland` selection: the 10 real photos `foden_v9` started from (47.1% at seed 42, 5 steps). Images:
  `outputs/runs/haaland/selection/images`.
- `none__real10`: the 10 real photos `gvardiol_v3`/`v4` started from (5-step seeds 0–2: 46.2 / 49.3 / 50.4, mean
  48.6). Find its candidate folder (journal entry that introduced it, 2026-11-07). If there is none, it is the first
  image of each class in `outputs/runs/bellingham_v4/selection/images` (class-major order, so indices 0, 2, 4, …, 18).
  The 5-step check below confirms you have the right 10.

Optional: `foden_v9__acc4u200` was the evaluation-aware set we actually picked as final on Kaggle (83.1% vs 83.2%, a
tie). Add it if time allows. It costs 4 more runs.

Each images folder must hold exactly 10 PNGs plus a `labels.csv` with one image per class. Check this before running.

### The script

Save this as `scripts/eval_long_schedule.py`. It is a new file that imports baseline.py and does not edit it. Nobody has
run it yet.

```python
"""Long-schedule evaluator: baseline.py's ViT recipe trained for a fixed number of optimiser steps.

  eval_long_schedule.py --candidate <dir with *.png + labels.csv> --name <set> [--steps 3000]
                        [--seeds 0 1 2 42] [--eval-at 5 10 25 50 100 300 1000 2000 3000] [--persistent-workers]

Recipe = third_party/challenge_2026_public/baseline.py `train` (imported, never edited): its Images dataset and
transforms, seeded loaders (batch 32, 2 workers), build_model (ViT-B/16 IMAGENET1K_V1 + fresh Linear(768, 10)),
AdamW lr 3e-5 wd 0.05, cross-entropy. Two changes: (1) cosine schedule over --steps optimiser steps, stepped every
step (for n <= 32 one epoch is one step, so this equals baseline.py with --epochs <steps>); (2) validation only at
--eval-at. Reported number: validation accuracy at the last step. The best checkpoint is logged too, but it is picked
on validation, so it is optimistic. No checkpoints, no test predictions.
Output: outputs/long_schedule/<name>/vit_b_16_s<seed>_T<steps>[_pw].json; existing files are skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "third_party" / "challenge_2026_public"))
sys.path.insert(0, str(REPO / "src"))
import baseline  # noqa: E402
from landcover.evalset import build_eval_dir, data_root  # noqa: E402

OUT_ROOT = REPO / "outputs" / "long_schedule"


def loader_args(seed: int) -> argparse.Namespace:
    return argparse.Namespace(batch_size=32, workers=2, device="cuda", seed=seed)


def make_train_loader(dataset, seed: int, persistent: bool) -> DataLoader:
    if not persistent:  # identical to baseline.py: workers restart and reseed every epoch
        return baseline.loader(dataset, loader_args(seed), True)
    # faster: workers live across epochs; crops/flips still change every epoch but no longer match baseline.py's draws
    return DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True,
                      worker_init_fn=baseline.seed_worker, generator=torch.Generator().manual_seed(seed),
                      persistent_workers=True)


def run(data: Path, seed: int, steps: int, eval_at: set[int], persistent: bool, device: torch.device) -> list[dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    classes = json.loads((data / "classes.json").read_text())
    train_data = baseline.Images(data, "train", classes, augment=True)
    val_data = baseline.Images(data, "validation", classes)
    if len(train_data) > 32:
        print("warning: n > 32, so per-step cosine no longer equals baseline.py's per-epoch cosine", flush=True)
    train_loader = make_train_loader(train_data, seed, persistent)
    val_loader = baseline.loader(val_data, loader_args(seed))
    model = baseline.build_model(len(classes)).to(device)  # same RNG order as baseline.train -> same head init
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    loss_fn = nn.CrossEntropyLoss()
    checkpoints, history, step = eval_at | {steps}, [], 0
    while step < steps:
        model.train()
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            lr_used = scheduler.get_last_lr()[0]
            scheduler.step()
            step += 1
            if step in checkpoints:
                acc = baseline.evaluate(model, val_loader, device)
                history.append({"step": step, "lr": lr_used, "train_loss": loss.item(), "validation_accuracy": acc})
                print(json.dumps(history[-1]), flush=True)
                model.train()
            if step == steps:
                break
    return history


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", type=Path, required=True, help="dir with the set's *.png and labels.csv")
    p.add_argument("--name", required=True, help="set name -> outputs/long_schedule/<name>/")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 42])
    p.add_argument("--eval-at", nargs="+", type=int, default=[5, 10, 25, 50, 100, 300, 1000, 2000, 3000])
    p.add_argument("--persistent-workers", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    out_dir = OUT_ROOT / args.name
    data = out_dir / "eval_data"
    n = build_eval_dir(args.candidate, data, data_root())
    device = torch.device(args.device)
    eval_at = {s for s in args.eval_at if s <= args.steps}
    for seed in args.seeds:
        out = out_dir / f"vit_b_16_s{seed}_T{args.steps}{'_pw' if args.persistent_workers else ''}.json"
        if out.exists():
            continue
        t0 = time.time()
        history = run(data, seed, args.steps, eval_at, args.persistent_workers, device)
        best = max(history, key=lambda h: h["validation_accuracy"])
        rec = {"set": args.name, "candidate": str(args.candidate), "n": n, "seed": seed, "steps": args.steps,
               "persistent_workers": args.persistent_workers,
               "final_val_acc": history[-1]["validation_accuracy"],
               "best_val_acc": best["validation_accuracy"], "best_step": best["step"],
               "sec": round(time.time() - t0, 1), "history": history}
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec[k] for k in ("set", "seed", "steps", "final_val_acc", "best_val_acc",
                                               "best_step", "sec")}), flush=True)


if __name__ == "__main__":
    main()
```

### Step 1 — check the script reproduces the official 5-step runs

With `--steps 5` the script should reproduce baseline.py exactly: same head init, same crops, same 5 per-epoch
validation accuracies. Run these checks before anything long:

```bash
uv run python scripts/eval_long_schedule.py --name check5__gvardiol_v3 --steps 5 --eval-at 1 2 3 4 5 --seeds 0 \
  --candidate outputs/runs/gvardiol_v3/snapshots/iter_1000/images
# compare with outputs/runs/gvardiol_v3/eval_seed0/history.json (epochs 1-5)

uv run python scripts/eval_long_schedule.py --name check5__foden_v9 --steps 5 --eval-at 1 2 3 4 5 --seeds 42 \
  --candidate outputs/runs/foden_v9/snapshots/iter_2000/images
# best of the 5 must be 83.23% (outputs/runs/foden_v9/official.jsonl, iter 2000)

uv run python scripts/eval_long_schedule.py --name check5__none__real10 --steps 5 --eval-at 1 2 3 4 5 --seeds 0 \
  --candidate <none__real10 images>
# compare with outputs/runs/none__real10/eval_seed0/history.json (best 46.15%): confirms the right 10 photos
```

Expect exact agreement, or within about 0.2 points from cuDNN nondeterminism. A larger gap means the recipe differs
somewhere. Stop and find it before going on.

The 5-step checks also fill in a missing number. `foden_v9` and the `haaland` start have no seed 0–2 results yet, so
run `--steps 5 --eval-at 1 2 3 4 5 --seeds 0 1 2` for both. Report the best of the 5 epochs, which is baseline.py's
own rule and the competition's metric.

### Step 2 — the long runs

```bash
for spec in \
  "foden_v9:outputs/runs/foden_v9/snapshots/iter_2000/images" \
  "gvardiol_v3:outputs/runs/gvardiol_v3/snapshots/iter_1000/images" \
  "gvardiol_v4:outputs/runs/gvardiol_v4/snapshots/iter_1000/images" \
  "haaland_start:outputs/runs/haaland/selection/images" \
  "none__real10:<none__real10 images>"; do
  uv run python scripts/eval_long_schedule.py --name "${spec%%:*}" --candidate "${spec#*:}" --steps 3000
done
```

That is 5 sets × 4 seeds = 20 runs. They can also go through `scripts/run_queue.sh`, one `<name>\t<command>` line per
set in `outputs/queue/pending.tsv`.

**Cost:** 3,000 ViT-B/16 steps on a batch of 10 is a few minutes of compute. I expect DataLoader worker restarts to
dominate: baseline.py's loader starts 2 fresh workers every epoch, and here every step is an epoch. Time the first run.
If it is much over ~20 min, add `--persistent-workers` to the remaining runs. Augmentation stays random every step;
only the exact draws differ from baseline.py, which doesn't matter for unseen seeds. Use the same setting for every set
so they stay comparable (the output filename records it).

### What to report

One line per set, in this order:

- 5-step result: seeds 0–2 mean (best epoch) and seed 42.
- 3,000-step result: seeds 0–2 per seed and mean (final step) and seed 42.
- The change between the two.

Then a few sentences on the comparisons that matter:

1. **`foden_v9` vs its `haaland` start at 3,000 steps.** Does the seed-42 fitting survive, vanish, or turn into a
   handicap? Seed 42 is worth looking at here too. Its first 5 epochs use the same crops as the official run, but its
   head no longer stays near its start.
2. **`gvardiol_v3`/`v4` vs `none__real10` at 3,000 steps.** Is anything of the +10 points that random-head distillation
   gave under 5 steps still there?
3. **`foden_v9` vs `gvardiol` at 3,000 steps.** Which is the better training set once the evaluator stops being
   exploitable?
4. **The curve.** From the intermediate checkpoints: where each set peaks, and whether any set gets worse late in
   training.

**My predictions** (inference, not measured), so the result can confirm or refute them:

- All sets gain over their 5-step numbers, because 3,000 steps let the network actually fit the images.
- The gaps between sets shrink.
- `foden_v9` loses most or all of its lead and may end below its own `haaland` start.
- `gvardiol` ends close to `none__real10`.

If the distilled sets keep a clear lead over their starts at 3,000 steps, the picture we gave the paper (distilled
pixels mostly steer early training dynamics) is wrong for this setup. That would matter for Part B.

Where to write it: an entry in `docs/JOURNAL.md`, and an update to `docs/RESEARCH_FINDINGS.md`. These are new findings
on schedule dependence. They are also relevant to F6/F10, the lock-in findings. Results go in `outputs/long_schedule/`.

**Not in scope:** other architectures, unseen augmentations, other step counts, new distillation runs. Ask before
adding any of them.

---

## Part B — research brief: is Wang-style distillation the ceiling?

*Instructions for a research agent. Read all of it before starting.*

### The question

We distilled EuroSAT-RGB into 10 images using unrolled bilevel optimisation in the style of Wang et al. 2018 ("Dataset
Distillation", arXiv 1811.10959). In each outer iteration we take a fresh copy of the evaluator network and train it on
the 10 images exactly as the official evaluator would. We then measure its loss on real training images and backprop
through the whole training run into the pixels.

We want to establish, as rigorously as the literature and a careful mathematical argument allow:

> When the training and test images come from the same distribution, and resolution and compute are no obstacle to
> running this unrolled optimisation exactly, is Wang-style distillation the best you can do for a fixed number of
> images (here 10)? Or is there a mathematically well-grounded reason why a generative model (a GAN, diffusion or flow
> prior, either parameterising the images or generating them) could produce a better 10-image set?

"Best" means the test accuracy of the evaluator after it trains on the set. Treat "most information you can distill"
as that, not as bits of storage. Ten 64×64 RGB PNGs hold about a million bits, far more than any learner can absorb in
a few steps. Part of your job is to say whether a better formal notion of "information" exists in the literature (for
example teaching dimension, or reachable sets of the learner) and use it if it does.

### The setting (use these facts)

- **Data:** EuroSAT-RGB, 10 classes, 18,900 train / 4,050 validation / 4,050 test images, 64×64, same distribution
  for all splits.
- **The set:** 10 images, hard labels only (no soft labels), 8-bit PNG. Composites of several training images are
  banned. Optimised real images are allowed.
- **Evaluator:** ImageNet-pretrained ViT-B/16 with a fresh random `Linear(768, 10)` head, all weights trained.
  AdamW lr 3e-5, weight decay 0.05, batch 32, 5 epochs with cosine schedule, random resized crops (scale 0.75–1) and
  flips, best epoch on validation. For 10 images that is **5 AdamW steps**, with a summed learning rate of about 9e-5.
  The official run uses seed 42, which fixes the head init and every crop.
- **Our pipeline:** unrolled Wang-style distillation through all 5 steps, Adam on the pixels, outer loss =
  cross-entropy on fresh batches of 512–2,048 real training images. Validation is never used for distillation.

### Our empirical findings (data your theory should explain)

- **Fitting the known evaluator works enormously and doesn't transfer.**
  - With the seed-42 head and crops built into the distillation, `foden_v9` reaches 83.2% at seed 42.
  - The same kind of set drops to about 45% on unseen seeds, below the unedited real photos (48.6%).
  - The fixed head is worth roughly 15–20 points of that, the fixed crops roughly 8–10.
- **Training against random heads is the only thing that transferred.** `gvardiol_v3`: 59.2% on unseen seeds, against
  48.6% for its real starting photos. It also gains on ConvNeXt-T and Swin-T, but not on ResNet-50.
- **The start decides the layout.** The optimisation retextures its initial images rather than moving far from them.
  - Noise starts end several points below real starts.
  - Every attempt to escape the start (restarts, Langevin noise, kicks, pyramids, consensus gradients) tied or lost.
- **Reference points:**
  - Five steps on the full real gradient: 65.9% at seed 42.
  - Prototype classifier on k-means of the starting features: 61.8%.
  - Full fine-tune on all 18,900 images (about 2,955 steps): 98.7%.
- **Generative prior:** a flow-matching prior (images = G(z), optimise z, G trained on our training images only) gave
  the best cross-architecture panel score of any set at 500 iterations (55.5), at 54.2% ViT. At 1,000 iterations it
  collapsed, probably because of the learning rate. One run each, so the evidence is weak.
- **Hypergradient anatomy:** with Adam, the evaluator's first steps are close to sign updates of fixed size. Every
  weight moves by at most about the summed learning rate, whatever the images are. The images mostly choose the
  *direction* (signs) of those tiny moves.

Part A runs the same sets at 3,000 steps. If its results exist when you start, use them.

### A framing to test, not to assume

Here is the decomposition we think the answer turns on. Scrutinise it, find literature that formalises or refutes each
piece, and correct it where it is wrong.

The ideal target is to pick the 10 images S that minimise the evaluator's expected test risk after training on them:

  best set = argmin over S of  E_ξ [ R( θ_T(S, ξ) ) ]

- **S** is the 10 images with their labels.
- **ξ** is the evaluator's randomness: head init, crops, data order (and, for the robust question, architecture).
- **θ_T(S, ξ)** is the weights after T training steps on S.
- **R** is the risk (error rate or loss) on the true image distribution.

Wang-style distillation attacks this objective directly, with three approximations:

1. R is replaced by the loss on a finite sample of training images.
2. E_ξ is replaced by one fixed ξ (seed 42) or a few sampled ones.
3. A non-convex objective is minimised by gradient descent from one starting set.

The space it searches is all 64×64 images. A generator's outputs are a subset of that space, so at the global optimum
of the exact objective no generator can win. In that idealised sense Wang-style is an upper bound by construction.
Whatever a generator achieves in practice must therefore come from one of three gaps:

- **Optimisation gap:** gradient descent finds a poor local optimum. Our lock-in finding suggests this gap is large.
  Re-parameterising through a generator changes the landscape (GLaD, deep image prior). Long unrolls make
  hypergradients chaotic or exploding, and truncating them biases them.
- **Estimation gap:** the set overfits the finite scoring sample. S has 122,880 free pixel values chosen using 18,900
  images. A prior shrinks the effective hypothesis class, which could tighten generalisation bounds. Candidates are
  information-theoretic bounds (mutual information between the scoring sample and S), PAC-Bayes, and stability of the
  bilevel outer loop.
- **Mismatch gap:** the evaluator at test time differs from the one optimised against (seed, architecture, step
  count). Off-manifold pixel edits may be learner-specific, in the spirit of "adversarial examples are features".
  On-manifold content may be shared across learners. If so, a data-manifold prior would be a principled tool for
  robustness, not for raw accuracy.

There is a fourth route that is genuinely different: **external information.** A generator pretrained on outside data
brings knowledge that isn't in the 18,900 images. One trained only on our training images can't add information about
the distribution, by the data processing inequality. It can only add inductive bias. Note that the evaluator's
ImageNet backbone already carries external knowledge.

### Sub-questions to answer

1. **Is the "upper bound by construction" argument sound?** State it carefully, with its assumptions: the exact
   objective, the global optimum, a known learner, and an infinite or very large scoring sample. Is it trivial, or are
   there subtleties? Candidates: 8-bit quantisation, the pixel box [0, 1], hard labels, best-epoch selection on
   validation inside the evaluator.
2. **Capacity under a short schedule.**
   - Can you bound the set of weights reachable by 5 AdamW steps from a fixed init, as the 10 images vary? Use Adam's
     per-coordinate step bound (Kingma & Ba) and, in the linearised/NTK regime, the span of the per-example gradients.
   - How does the best accuracy inside that reachable set compare with our 83.2% (seed 42) and the 65.9% oracle?
   - Does any data source (real, distilled, generated) escape this bound? We believe none can, because the bound
     depends only on the learner.
3. **The long-schedule limit.**
   - As T grows, an over-parameterised learner fits S and its solution depends on S through its implicit bias. In the
     kernel regime, training to convergence becomes kernel (ridge) regression on S, so Wang-style at T = ∞ is KIP.
   - What do the theoretical results on distilled-set size for linear and kernel ridge regression say? Check the
     claim that one point per class can recover the full-data ridge solution (Chen et al. 2024), and what it assumes
     (surjective feature map, i.e. that feature-space points can be realised as images).
   - What does this imply for 10 images and a frozen or near-frozen ViT backbone?
4. **Optimisation:**
   - Is there theory on the landscape of the unrolled distillation objective: local minima, conditioning, chaos at long
     horizons (Metz et al. 2021), short-horizon bias (Wu et al. 2018)?
   - Is there evidence that generator parameterisations provably or reliably find better optima?
   - What does Feng et al. (RaT-BPTT, ICLR 2024) conclude about full unrolling against matching methods, and about the
     horizon?
5. **Estimation:** do generalisation bounds exist for bilevel or hyperparameter optimisation or meta-learning that apply
   with S as the outer variable? Do they predict that a lower-complexity parameterisation (a generator's latent) helps,
   and at what scoring-sample size the effect becomes negligible? With 18,900 scoring images, is the estimation gap
   plausibly material?
6. **Machine teaching:**
   - Map our two tracks onto that literature: an omniscient teacher who knows the learner (our seed-42 track) and a
     teacher facing an unknown or randomised learner (our robust track). Sources: Zhu 2015; Zhu, Singla, Zilles &
     Rafferty 2018; Liu et al. 2017 "Iterative Machine Teaching".
   - What does that theory say about constructive (synthetic) vs pool-based (real-only) teaching sets, and about
     robustness across learners? Restricting to a generator's manifold is close to pool-based teaching.
7. **The empirical record of generative distillation:**
   - GLaD, IT-GAN, DiM, Minimax diffusion, D4M, SRe2L, RDED, and any remote-sensing work.
   - In a fair comparison (same learner, same budget, hard labels, matched compute, same distribution), does a
     generative method beat a well-run unrolled method at 1 image per class? Or do its wins come from long schedules,
     soft labels, large-scale datasets or cross-architecture evaluation?
   - Use the evaluation-protocol critiques: DD-Ranking (Li et al., arXiv 2505.13300), Dey et al. "Hard Truths About
     Soft Labels" (arXiv 2604.18811), Mittal et al. "Do Distilled Sets Outperform Coresets?" (arXiv 2606.18209).
8. **Verdict:** answer the question with an explicit confidence level, under two settings.
   - **Known evaluator:** our seed-42 case.
   - **Evaluator randomised over seeds, or a long schedule:** our robust case.
   - For each, say which gap a generator could close, and by roughly how much the evidence suggests.

### Starting literature (verify every claim; this list is a start, not the scope)

All of these are from memory and need checking. Get the arXiv versions and read the relevant sections. Do not cite
anything you haven't opened.

- **Unrolled / bilevel:**
  - Maclaurin, Duvenaud & Adams, ICML 2015, "Gradient-based Hyperparameter Optimization through Reversible Learning":
    distilled training sets before Wang.
  - Wang et al. 2018, especially its linear-regression analysis. We recall that with random inits the number of
    distilled points must be at least the feature dimension. Check it.
  - Feng, Vedantam & Kempe, ICLR 2024, "Embarrassingly Simple Dataset Distillation" (RaT-BPTT).
  - Deng & Russakovsky, NeurIPS 2022, "Remember the Past".
- **Kernel / theory:**
  - Nguyen, Chen & Lee, ICLR 2021 (KIP); Nguyen, Novak, Xiao & Lee, NeurIPS 2021.
  - Zhou, Nezhadarya & Ba, NeurIPS 2022 (FRePo); Loo et al., NeurIPS 2022 (RFAD).
  - Maalouf et al., NeurIPS 2023, "On the Size and Approximation Error of Distilled Sets".
  - Chen, Huang & Weng, NeurIPS 2024, "Provable and Efficient Dataset Distillation for Kernel Ridge Regression".
  - Izzo & Zou 2023, "A Theoretical Study of Dataset Distillation".
- **What distilled data encodes:**
  - Yang et al., ICML 2024, "What is Dataset Distillation Learning?" (arXiv 2406.04284).
  - Ilyas et al., NeurIPS 2019, "Adversarial Examples Are Not Bugs, They Are Features".
- **Long-horizon hypergradients:**
  - Metz et al. 2021, "Gradients Are Not All You Need".
  - Wu, Ren, Liao & Grosse, ICLR 2018, "Understanding Short-Horizon Bias in Stochastic Meta-Optimization".
- **Generalisation of bilevel/meta objectives:**
  - Xu & Raginsky, NeurIPS 2017 (mutual-information generalisation bound).
  - Bao et al., NeurIPS 2021, "Stability and Generalization of Bilevel Programming in Hyperparameter Optimization".
  - PAC-Bayes meta-learning bounds.
- **Machine teaching:**
  - Zhu, AAAI 2015.
  - Zhu, Singla, Zilles & Rafferty 2018, "An Overview of Machine Teaching".
  - Liu et al., ICML 2017, "Iterative Machine Teaching".
  - Teaching-dimension results.
- **Generative distillation:**
  - Cazenavette et al., CVPR 2023 (GLaD).
  - Zhao & Bilen 2022 (IT-GAN); Wang et al. 2023 (DiM).
  - Gu et al., CVPR 2024 (Minimax diffusion); Su et al., CVPR 2024 (D4M).
  - Yin, Xing & Shen, NeurIPS 2023 (SRe2L); Sun et al., CVPR 2024 (RDED).
  - Xu, Ghamisi & Weng, IEEE TGRS 2026 (DPD, remote sensing, arXiv 2601.15829).
- **Surveys:**
  - Sachdeva & McAuley, TMLR 2023.
  - Yu, Liu & Wang, TPAMI 2023.
  - Lei & Tao, TPAMI 2023.

`my-docs/paper_notes.md` already summarises several of these (Wang, Hard Truths, Yang, DPD, Mittal, DD-Ranking). Read
it first to avoid repeating work.

### How to work

- **Go deep, not wide.** Read the theory papers' theorem statements and assumptions, not just abstracts. Where the
  literature stops short, derive the argument yourself and label it as your derivation.
- **Tag every claim** as one of: *proven* (theorem, with its assumptions), *empirical* (paper, table, setting), or
  *conjecture* (yours or the paper's). Separate what holds for linear or kernel models from what is shown for deep
  networks.
- **Cite precisely:** title, authors, venue, year, arXiv ID, and the section/theorem/table you rely on. No citation
  you haven't opened.
- **Downloads:** put downloaded PDFs in their own empty folder, never run anything from it, and keep notes separate.
- **No GPU work, no repo code changes.** If an experiment would settle a point, describe it and estimate its cost
  instead of running it. Candidates we already see:
  - Closed-form test with frozen ViT features and a linear head: can 10 feature-space points reproduce the full-data
    linear probe, and can images realise those points?
  - Accuracy of `foden_v9` on its scoring pool against validation, as a direct measure of the estimation gap.
  - Several Wang restarts from different starts at seed 42, as a measure of the optimisation gap.
  - Generator-parameterised vs pixel Wang at seed 42 at equal compute.

### The deliverable

Write a Markdown report to `my-docs/doru_16nov_partB_report.md`. It is a local working document: don't commit it
unless the user asks, and don't touch `.gitignore`.

The reader is the user, a computer-vision engineer. Write intuition-first:

- Give each idea in words first, then at most one simple formula, then explain each term in plain language.
- No notation tables, no chains of numbered equations, no analogies, no dense result tables.
- Label inferences as inferences.

Structure:

1. **The answer in one paragraph:** the verdict for the known-evaluator and robust settings, with confidence.
2. **The upper-bound argument:** when it holds, and why it is or isn't trivial.
3. **The gaps**, one section each (optimisation, estimation, mismatch, external information). For each: what the
   theory says, what the experiments say, how big it plausibly is for us, and whether a generator can close it.
4. **The short-schedule capacity bound and the long-schedule (kernel) limit:** what each implies for 10 images.
5. **Machine-teaching view** of our two tracks.
6. **Experiments** that would settle the open points, ranked by information per GPU-hour.
7. **Annotated bibliography:** one or two lines per paper on what it contributes to this question, with the exact
   location of the claim.
