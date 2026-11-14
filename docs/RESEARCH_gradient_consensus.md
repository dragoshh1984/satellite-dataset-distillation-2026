# Gradient consensus — techniques related to accumulation (literature note, 2026-11-11)

**Why:** accumulation (`--accum A --accum-until U`) is the strongest lever found so far (it500: acc4u200 +3.11 ViT /
+4.57 panel / +3.08 aug over the control). Question from the user: what else in the literature does "ask several
evaluators and move where they agree", and what could we try. Challenge-agnostic survey, then the mapping to our code.

**How our accumulation works today** (`distill_dd2018.py`, siamese path, ~line 992): for steps < U, A independent
draws (own real batch, heads from the pool of 16, augmentations); their image gradients are **averaged**
(`dimages += d / n_acc`), then one Adam step. The images are tiny (20 × 3 × 64 × 64), so keeping the A per-draw
gradients separately costs nothing — every "combine differently" idea below is a ~15-line change.

**Our own evidence that bears on this:**
- `wu200` (small learning rate for the first 200 steps, no averaging): tie with its control → being *cautious* early
  does not help; being *better informed* early does. The gain is not the usual "lower SGD temperature" effect.
- `gblur2` (Gaussian blur of the main image gradient, σ = 2): −9.65 ViT, −12.4 panel → smoothing the *main* gradient
  (the TI idea below) hurts badly here.
- `tilt-easy8` (weight real images the head pool agrees on): +0.25 ViT, +1.61 panel (mostly RN50) → agreement-weighting
  on the data side is mildly positive.
- F6 / F10: the layout is decided in the first ~100–200 steps; later steps retexture → noise matters most early.
- acc8u100 vs acc4u200 (sim val, one run each): 8 draws to step 100 led at step 100 (+1.4) but lost the lead by step
  150; 4 draws to step 200 kept climbing → *how long* you average seems to matter more than *how many* draws.

## 1. Average more (what we do) — how much is useful, and when

- **Gradient noise scale / critical batch size** — McCandlish et al. 2018, [arXiv 1812.06162](https://arxiv.org/abs/1812.06162).
  The useful batch size ≈ the gradient noise scale (signal-to-noise of the per-example gradients). Beyond it, extra
  averaging buys almost nothing per unit of compute. In standard training the noise scale *grows* as loss falls (bigger
  batches pay off later). Our case is the opposite (early matters most) because early steps lock in the layout.
  → **Measure it on our draws** (cheap diagnostic): log the cosine between the A per-draw gradients over steps. It tells
  us the useful A at each step and when to stop accumulating (an adaptive U instead of a guessed one).
- **Increase the batch instead of decaying the LR** — Smith et al. ICLR 2018, [arXiv 1711.00489](https://arxiv.org/abs/1711.00489).
  More averaging ≈ lower noise at fixed LR. → A *schedule* (e.g. A = 8 → 4 → 2 → 1) instead of the on/off step at U.

## 2. Keep only what the draws agree on (vote instead of average)

Averaging is an OR: a pixel change that one draw wants strongly survives even if the others don't care. These methods
are an AND — move only where the draws agree. That is closer to our goal (images that work for *unseen* evaluators).

- **AND-mask** — Parascandolo et al. ICLR 2021, "Learning explanations that are hard to vary",
  [arXiv 2009.00329](https://arxiv.org/abs/2009.00329). Zero each gradient component whose sign is inconsistent across
  environments; averaging "can favor memorization and patchwork solutions". For us: environments = the A draws, components
  = pixels. Soft version (SAND-mask) also asks for agreement in magnitude. Known risk: with weak signal it shrinks the
  gradient a lot (needs A ≥ 4 and an agreement threshold, e.g. ≥ 75 % of signs, not 100 %).
- **Gradient Agreement Filtering (GAF)** — Chaubard et al. 2024, [arXiv 2412.18052](https://arxiv.org/abs/2412.18052).
  Keep a micro-batch gradient only if its cosine distance to the running consensus is below τ; drop the rest. Reports
  large gains under label noise (CIFAR-100N). For us: drop draws that disagree (an unlucky head / batch) instead of
  diluting them.
- **signSGD with majority vote** — Bernstein et al. 2018/19, [arXiv 1810.05291](https://arxiv.org/abs/1810.05291).
  Each draw votes the sign per component; the update follows the majority. Robust to outlier draws. Cheap variant for us:
  per-pixel majority sign × mean magnitude.
- **Fishr** — Ramé et al. ICML 2022, [arXiv 2109.02934](https://arxiv.org/abs/2109.02934). Regularise so the gradient
  *variance* is the same across environments (Fish matched only the means). Heavier (needs per-draw gradients w.r.t. the
  evaluator, not the images); lower priority.

## 3. Average over a neighbourhood or over transformations (transfer-attack literature)

The closest analogue to our problem: adversarial examples crafted on one surrogate network that must fool *unseen*
networks. Our synthetic images are crafted on a simulated ViT and must train unseen architectures.

- **Variance tuning (VMI-FGSM)** — Wang & He CVPR 2021, [arXiv 2103.15571](https://arxiv.org/abs/2103.15571). Average
  gradients at N random points around the current image (radius β·ε) and use them to correct the current gradient;
  stops overfitting to the surrogate. For us: some of the A draws evaluated at `images + small noise`, so the update
  favours directions that hold in a neighbourhood (flatter in image space).
- **Translation-invariant attack (TI-FGSM)** — Dong et al. CVPR 2019, [arXiv 1904.02884](https://arxiv.org/abs/1904.02884).
  Convolve the gradient with a Gaussian/linear kernel ≈ averaging over translated copies; more transferable, more visible.
  **We already tested the equivalent on the main gradient (`gblur2`): strongly negative.** Still relevant for auxiliary
  gradients (the queued `dino-dist25-gb3` is exactly this for the DINO term).
- **Input diversity (DI-FGSM)** — Xie et al. CVPR 2019. Random resize + pad per iteration. We already use crops/flips;
  a wider scale range per draw is a cheap extra diversity source. Momentum (MI-FGSM) = averaging across steps; Adam
  already does that.

## 4. Make the draws more different (dataset-distillation literature)

Averaging only helps if the draws disagree in their *errors*. More diverse draws → more useful consensus per draw.

- **Model augmentation** — Zhang et al. CVPR 2023, [arXiv 2212.06152](https://arxiv.org/abs/2212.06152). Use
  early-stage models + parameter perturbation instead of thousands of random inits; diversity from the perturbation is
  what lets few models generalise. For us: per-draw small weight noise on the simulated evaluator (or fresh heads,
  `--head-pool-fresh`, instead of the pool of 16, which repeats beyond 16 draws).
- **Flat trajectories (FTD)** — Du et al. CVPR 2023 ([paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Du_Minimizing_the_Accumulated_Trajectory_Error_To_Improve_Dataset_Distillation_CVPR_2023_paper.pdf));
  cross-architecture studies (e.g. [arXiv 2312.05598](https://arxiv.org/abs/2312.05598)) point to the surrogate's
  inductive bias as the main reason distilled sets transfer badly → a model *pool* across architectures (our `bpool`).

## What to try, ranked (cost = our GPU time at it500)

| # | idea | change | why first | cost |
|---|---|---|---|---|
| 1 | **agreement diagnostic** | log per-draw cosine / sign agreement inside the accumulation loop | free, tells us the useful A per step and where to set U | 0 (logging only, rides on any acc run) |
| 2 | **AND-mask / sign-majority on the A draws** (`--accum-combine and75`) | combine per-draw gradients by per-pixel sign agreement instead of the mean | most direct match to "move where unseen evaluators agree"; same compute as acc4u200 | ~4.5 h |
| 3 | **GAF on the A draws** (`--accum-combine gaf`) | drop draws whose cosine to the consensus is low | removes unlucky draws; same compute | ~4.5 h |
| 4 | **neighbourhood draws (VMI-style)** | half the draws at `images + N(0, σ²)` | flatter, more transferable updates | ~4.5 h |
| 5 | **A schedule** (8 → 4 → 2 → 1) | replace the on/off at U | combines the fast early lead of A = 8 with long averaging | ~5 h |
| 6 | **fresh heads / weight-perturbed evaluator per draw** | more different draws | makes each draw count more | ~4.5 h |

Each is a one-knob change against `acc4u200` (same A, U, compute), so it isolates *how* the draws are combined.
Caveat: all single-seed; panel noise ±2 (F9) — ViT and aug deltas ≥ 1 are the readable ones.

## Implemented and queued (2026-11-11 18:10, user: "all variants, asap")

All nine are `acc4u200` (4 draws to step 200, 500 steps, noise s0, seed 1) with one change; control = `__it500-acc4u200`
(55.47 / 52.21 / 49.32). Every accumulated step now also logs `draw_cos` (mean pairwise cosine of the draws) and
`draw_sign_agree75` (share of pixels where ≥ 75 % of the draws agree in sign) — item 1 of the ranking, free.

| order | arm | flag(s) | family |
|---|---|---|---|
| 1 | `-and75` | `--accum-combine and --accum-agree 0.75` | vote (AND-mask) |
| 2 | `-vote` | `--accum-combine vote` | vote (sign majority) |
| 3 | `accs8x50-4x100-2x200` | `--accum-schedule 8:50,4:100,2:200` | average more (schedule; same 1100 draws) |
| 4 | `-vmi03` | `--accum-neighbour 0.03` | neighbourhood (variance tuning) |
| 5 | `-fresh` | `--head-pool-fresh` | more diverse draws |
| 6 | `-di50` | `--inner-area-min 0.5` | input diversity |
| 7 | `-tn01` | `--theta-noise 0.01` | model augmentation |
| 8 | `-gblur1` | `--grad-blur 1` | translation-invariant (gblur2 was −9.65 ViT; σ 1 is the gentle retest) |
| 9 | `-gaf` | `--accum-combine gaf --gaf-tau 0.9` (τ to be re-set from the measured `draw_cos` before it starts) | vote (filter draws) |

Not implemented: **Fishr** (needs per-draw gradients w.r.t. the evaluator weights and a variance penalty through the
unrolled training — a larger change; next if the vote family wins). GAF here is a leave-one-out variant and falls back
to the plain mean if every draw is rejected (the paper skips the step). Code checks: compile + CPU unit test of
`combine_draws` (mean identical to the old average; GAF rejects a sign-flipped draw), schedule parsing, crop range;
no GPU smoke run (GPU busy) — the first steps of `-and75` are the live check.
