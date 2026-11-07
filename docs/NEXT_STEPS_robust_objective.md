# Next steps — robust objective (expectation over evaluator randomness and backbones)

Written 2026-11-05 after the host's reply in thread 755322. **Start after the current queue** (`foden_v8`,
`foden_v10`) has finished, building on whichever recipe has the best score at that point (see §0).
Deadline 2026-11-15.

## Why

- Ranking: the re-check runs `baseline.py` with default settings, **seed 42** (thread 749047, 2026-10-19). The
  exact-crop track (`foden*`) is valid for the leaderboard and stays our ranking entry.
- Research: the host will, after the challenge, re-test winning approaches with **other seeds, augmentations and
  architectures** and compare against existing methods for a paper (thread 755322, 2026-11-05). Our sets collapse there:

  | set | seed 42 | seeds 0 / 1 / 2 (mean) |
  |---|---|---|
  | `foden` (exact crops) | 81.46 | 42.57 / 41.28 / 50.02 (44.6) |
  | `modric_v7` (general best) | 74.69 | 43.83 / 44.72 / 54.20 (47.6) |
  | `gvardiol_v4` (head pool, anchor, K = 4) | 68.0 | 55.60 / 57.88 / 62.89 (58.8) |

## The model change

Current (exact-crop track): images x are fitted to one training run,

    min_x  L_real( θ_T(x; θ0 = θ0(42), crops = c(42)) )

Robust objective: an expectation over what the host may vary, with an explicit hedge weight λ on the official run,

    min_x  λ · L_real(θ_T(x; θ0(42), c(42)))  +  (1 − λ) · E_{s, A} [ L_real(θ_T^A(x; θ0^A(s), c(s))) ]

- **s (seed)** changes only the 10×768 head init (nn.Linear default, U(±1/√768) ≈ ±0.036), the crops/flips and the
  batch order (irrelevant for n ≤ 32). The backbone stays the ImageNet checkpoint. The distribution is known exactly
  (`dd2018.random_head`, `--head-pool`, `--head-pool-fresh`).
- Why the head is the weak point: AdamW moves every weight by ≈ lr per step, so 5 steps at 3e-5 move the head ≈ 1.5e-4
  (≈ 0.5 % of |w|). The head is effectively frozen; the images learn to steer backbone features toward one head's
  rows. A head-robust set must induce a feature shift that works for any random head (feasible: `gvardiol_v4`).
- **A (backbone)** is unknown (which architectures, which recipe). Each backbone in the objective is a second-order unroll
  through its own training (ViT-B: ~15 GB, 2–6 s/step), so a K-backbone pool costs ≈ K×. Measure before building (§2).
- λ = 1, no pool → today's exact track. λ = 1/K with `--head-pool-anchor` → `gvardiol_v2`/`v4` (only λ = 1/K is
  possible today; a free λ needs one new flag, §1).

## 0. Inputs from the current queue (decide first)

- If `foden_v10` (seed-1 repeat) confirms `foden_v9`'s gain, the base outer batch becomes **2048** on both tracks
  (on the robust track it multiplies cost ~2.8×; use 1024 if time is short).
- If `foden_v8` (4000 iters) beats `foden_v7` by ≥ +0.5, queue `foden` + batch 2048 + 4000 iters as the final
  ranking candidate (~7 h). Hold back if ≥ 0.81; submission needs the user's OK.

## 1. Head-distribution robustness (do first — the axis certain to vary)

Code (small, off by default): `--head-pool-anchor-weight λ` in `scripts/distill_dd2018.py` — the seed-42 branch's
share of the task loss (the other K − 1 branches share 1 − λ); default = 1/K reproduces `--head-pool-anchor` exactly.
Smoke in `outputs/smoke_runs/` (2 steps; check λ = 1/K matches the old path bit-for-bit on the loss).

Arms (variants of `gvardiol_v4`: K = 4, head pool 16, anchor, `--sim-head-seeds 0 1 2`, seed 1, 1000 iters; each
followed by the standard seed sweep `eval_seed{0,1,2}` and the full-set eval):

| run | change vs `gvardiol_v4` (λ = 0.25) | question |
|---|---|---|
| `gvardiol_v8` | λ = 0.5 | how much seed 42 comes back, at what cost on seeds 0–2 |
| `gvardiol_v9` | λ = 0.75 | second point on the trade-off curve |
| `gvardiol_v10` | `--exact-view` style bit-exact resampling with random integer crops (needs §3 code) | does the exact transform help the robust track |

Report every arm as: seed 42 | seeds 0/1/2 | mean 0–2 | 4-seed mean | full set — and plot seed 42 vs mean 0–2
(the Pareto curve; `foden_v9` and `modric_v7` as reference points). Judge on the mean 0–2 (bar +2 over `gvardiol_v4`
58.8) and state the seed-42 cost. ~1.2 h per arm + ~20 min sweep.

## 2. Cross-architecture check (cheap, before any backbone pool)

Script `scripts/eval_cross_arch.py` (new; does **not** edit `baseline.py`): `baseline.py`'s recipe — same transforms,
AdamW lr 3e-5, wd 0.05, cosine over 5 epochs, bs 32, best-val epoch, seed 42 and 0–2 — with the backbone swapped for
torchvision ImageNet checkpoints only (never EuroSAT-fine-tuned): `resnet50` (IMAGENET1K_V2), `convnext_tiny`,
`vit_b_32`, `swin_t`. Head replaced by a fresh `nn.Linear(·, 10)` as in `build_model`. Outputs
`outputs/cross_arch/<set>/<arch>_s<seed>.json`.

Sets to score: `foden_v9`, `modric_v7`, `gvardiol_v4`, plus a real-image control (`haaland` selection, 10 real images).
~5 min per (set, arch, seed) on the GPU → ~1.5 h for 4 sets × 4 archs × 2 seeds (42, 0).

Decision:
- Sets transfer within ~10 pts of the ViT-B/16 number → no backbone pool; the head-distribution objective is enough.
- Sets collapse toward the real-image control → §4.

## 3. Bit-exact transform on the general/robust track

The exact resampling (`dd2018.exact_train_view`) reproduces the evaluator's fixed transform, not its random numbers,
so it is fair under any reading. Needs a random-integer-crop sampler that follows torchvision's RandomResizedCrop
(area/ratio/position drawn on integers, flips) → `(b, 6)` tables for `train_view`. CPU check: marginals of the sampled
boxes vs torchvision's own `get_params` over 10⁵ draws. Then arm `gvardiol_v10` (§1) and `modric_v17` (= `modric_v7`
+ exact view, judged on seed 42 vs `modric_v7`).

## 4. Backbone pool (only if §2 shows a collapse)

`--backbone-pool vit_b_16,resnet50` (new, sizeable): per outer step, unroll the evaluator recipe on one sampled backbone
(each with its own fixed pretrained θ0 and random head), accumulate image gradients. Memory: one unroll at a time, so
peak stays at the largest model's. Cost ≈ mean over the pool per step. New player name (check unused).

## Not doing

- Larger images, composites, soft labels, test data, EuroSAT checkpoints (rules).
- Fewer than 10 images: measured on the general track (`lewandowski`: absent classes 27.7 %, present 59.2 %); break-even
  vs 0.7993 at n = 9 would need ≤ 1 pt loss for a whole missing class.

## Open questions for the user

- Post the one-line follow-up in thread 755322 ("is the final ranking only the seed-42 re-check, with the
  seed/augmentation/architecture experiments for the paper?") — outward-facing, needs OK.
- Submit `foden_v9` (local 0.7993) for a public reading — needs OK.
