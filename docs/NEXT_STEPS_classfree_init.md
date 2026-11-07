# Class-free image initialisations — campaign plan

Agreed with the user 2026-11-05 (grilled design tree; every node below was an explicit decision). The exact-crop track
is closed (`foden_v9` 83.23 / 0.7993 submitted); this campaign has the GPU to itself until arm 2 is read.

## Idea

Today the distillation starts from selected real images (`haaland`, `bellingham_v4`) or Gaussian noise. Analogy to
pretrained weights: first learn a set of **class-free** images chosen so that distillation *from them* works well, then
assign classes and run the usual class-specific distillation. Three arms, judged separately:

| arm | name | what the init is optimised for | labels during init learning | gradient |
|---|---|---|---|---|
| 2 | `tchouameni` | **basis**: mutual distinctness in the evaluator's θ0 feature space (NT-Xent over augmented views; repulsion only, no real-coverage term) | none | ordinary |
| 3 | `rudiger` | **head-agnostic signal**: low variance, across random heads × random class permutations, of the backbone feature shift the set induces on real images | fresh permutation each step | ordinary |
| 1 | `gundogan` | **meta-init**: a short class-specific distillation from it reaches high accuracy under random head + permutation | fresh permutation per inner run | first-order (Reptile): init += β·(x_inner − init) |

Order: 2 → 3 → 1 (cheapest first; arm 2 shakes down the shared plumbing). Arms 3 and 1 use only the best 1–2 start
distributions found in arm 2.

## Shared plumbing (settled)

- **Init set** = PNGs + `labels.csv` in class-major order (`scripts/make_init_set.py`); the class assignment is a random
  permutation, **one fixed `--perm-seed 0`** for every arm and control. Plugs into the distiller's `--init-from`
  unchanged. Raw 64×64 pixels (no pyramid; `--param lowres` exists and is a separate later arm).
- **Start distributions** (`docs/research/init_distributions.md`): `gaussian` (control), `covgauss`, `spectrum`,
  `lowres`, `deadleaves`. Statistics from train/ only, cached in `outputs/init_stats/train_stats.pt`.
- **Two downstream recipes, both for every arm:**
  - **A** = `modric_v7` exactly: `--ipc 2 --nested-ipc 1 --siamese-k 4 --siamese-weight 1 --outer-batch 512
    --outer-chunk 32 --store cpu --seed 1 --iters 1000` (+ `--eps-start 1e-3 --eps-anneal-frac 0.9 --head-align 1.0
    --head-scale 80`); needs a **20-image** init. Real control exists: `modric_v7` 74.69 (seed 42), 47.6 mean (0–2).
  - **B** = `salah_v14` exactly: `--ipc 1 --iters 1000 --outer-chunk 64 --outer-batch 512` (+ same eps/head flags);
    **10-image** init. Real control exists: `salah_v14` 71.43 (seed 42), 40.4 / 41.9 / 47.6 = 43.3 mean (0–2).
- **New controls per recipe:** Gaussian-noise init (raw, full length) and **shuffled-real** (the recipe's real images
  with permuted labels: `--from-candidate`), i.e. the real-image analogue of a class-free init.
- **Yardstick:** mean over evaluator seeds 0/1/2 (bar: +2 over the real control); seed 42 and the 4-seed mean reported
  alongside; standard seed sweep `eval_seed{0,1,2}` as in `gvardiol_v4`.
- **Raw-vs-optimised split:** every full run keeps `images_step500/` (`--keep-snapshot 500`, new) and scores it
  (`probe500/`); every non-Gaussian distribution also gets a **raw** 500-iter run on both recipes. Same step, same
  recipe → the distribution's own effect vs. the arm's optimisation.

## Arm 2 run table (`tchouameni` family)

Each line = distill → `eval_set` (full_set on A) → seeds 0–2 → probe500 eval + seeds 0–2.

| run | dist | recipe | init | iters |
|---|---|---|---|---|
| `modric_v17` | gaussian (control) | A | raw | 1000 |
| `modric_v18` | shuffled-real `bellingham_v4` (control) | A | raw | 1000 |
| `salah_v19` | gaussian (control) | B | raw | 1000 |
| `salah_v20` | shuffled-real `haaland` (control) | B | raw | 1000 |
| `tchouameni` / `_v2` | gaussian | A / B | repulsion | 1000 |
| `_v3` / `_v4` | covgauss | A / B | repulsion | 1000 |
| `_v5` / `_v6` | spectrum | A / B | repulsion | 1000 |
| `_v7` / `_v8` | lowres | A / B | repulsion | 1000 |
| `_v9` / `_v10` | deadleaves | A / B | repulsion | 1000 |
| `_v11` / `_v12` | covgauss | A / B | raw | 500 |
| `_v13` / `_v14` | spectrum | A / B | raw | 500 |
| `_v15` / `_v16` | lowres | A / B | raw | 500 |
| `_v17` / `_v18` | deadleaves | A / B | raw | 500 |

(Gaussian raw probes = the controls' `probe500/`.) Init sets live in `outputs/init_sets/<dist>_n{10,20}_s0_p0/` (raw)
and `outputs/init_sets/<dist>_n{10,20}_s0_p0_rep/` (after `scripts/learn_init_repulsion.py`, 100 iters, lr 0.005, τ 0.1 — NT-Xent saturates at ~0.005 by then; 5–10 s per set).

Cost (corrected 2026-11-06 from measured runs: A ≈ 7.4 h at ~26 s/step, B ≈ 1.7 h): 22 runs ≈ **80 GPU h** (A full 7 × 7.4, A raw-500 4 × 3.7, B full 7 × 1.7, B raw-500 4 × 0.9) (planned estimate of 36 h assumed A ≈ 2.5 h).
Queue order: controls (B, A), then per distribution B-opt, B-raw, A-opt, A-raw.

## Reading arm 2

Table per recipe: run | dist | init | seed 42 | seeds 0/1/2 | mean 0–2 | 4-seed | probe500 seed 42 | probe500 mean 0–2.
Questions, in order: (1) does any class-free init beat the real control on the 0–2 mean (bar +2)? (2) does the
shuffled-real control lose vs the real control (cost of class-free-ness itself)? (3) raw vs repulsion at step 500 per
distribution (does the arm's optimisation add anything over the distribution)? (4) which 1–2 distributions carry to arms
3 and 1. Journal every run; never call an arm dead — report margins vs the noise floor (~1.3).

## Arm 2 results

Recipe B (ipc 1; real control `salah_v14`). Columns: seed 42 | seeds 0/1/2 | mean 0–2 | 4-seed | probe500 seed 42 | probe500 mean 0–2.

| run | init | seed 42 | seeds 0/1/2 | mean 0–2 | 4-seed | p500 s42 | p500 mean |
|---|---|---|---|---|---|---|---|
| salah_v14 | real (haaland) | 71.43 | 40.37 / 41.93 / 47.56 | 43.28 | 50.32 | - | - |
| salah_v19 | gaussian_n10_s0_p0 | 67.98 | 39.85 / 40.20 / 43.70 | 41.25 | 47.93 | 65.93 | 40.42 |
| salah_v20 | shuffledreal_n10_p0 | 70.15 | 39.70 / 41.85 / 42.64 | 41.40 | 48.59 | 68.20 | 40.23 |
| tchouameni_v2 | gaussian_n10_s0_p0_rep (repulsion) | 67.70 | 41.11 / 39.73 / 46.67 | 42.50 | 48.80 | 66.37 | 42.21 |
| szoboszlai_v2 | gaussian_n10_s0_cov (coverage: contrastive + cluster cls, val proto acc 61.8 %) | 67.85 | 42.49 / 41.60 / 50.12 | **44.74** | 50.52 | 66.35 | 44.28 |

Recipe A (ipc 2 nested 1; real control `modric_v7`).

| run | init | seed 42 | seeds 0/1/2 | mean 0–2 | 4-seed | p500 s42 | p500 mean |
|---|---|---|---|---|---|---|---|
| modric_v7 | real (bellingham_v4) | 74.69 | 43.83 / 44.72 / 54.20 | 47.58 | 54.36 | - | - |
| modric_v17 | gaussian_n20_s0_p0 | 72.44 | 40.94 / 42.79 / 45.80 | 43.18 | 50.49 | 70.67 | 42.01 |
| modric_v18 | shuffledreal_n20_p0 | 71.88 | 39.65 / 39.83 / 42.69 | 40.72 | 48.51 | 69.33 | 39.06 |

## Arms 3 and 1 (sketch; details after arm 2)

- Arm 3 `rudiger`: new script `learn_init_headagnostic.py`: per step draw head h ~ nn.Linear default, permutation π;
  run the 5-step evaluator on the init with labels π; measure the feature shift Δf(h, π) on a fixed real probe batch;
  minimise Var over draws of Δf (plus mean-shift magnitude as a sanity term). ~2–3 h of init learning per distribution.
- Arm 1 `gundogan`: outer script that repeatedly calls the distiller for a short inner run (100 iters, random head
  seed + permutation via `--seed`/`--perm-seed`) and moves the init toward the result (β ≈ 0.5), ~20 outer rounds.

## Not doing / later

- Pyramid / `--param lowres` parametrisation (own arm later). Real-coverage term in arm 2 (user: repulsion only).
- Robust-objective plan (`docs/NEXT_STEPS_robust_objective.md`) waits until arm 2 is read.

## Next arms (user, 2026-11-06): pretraining that carries class information, not just distinctness

Arm 2's repulsion objective is solved in ~100 steps / 5 s (10 images are trivially pushed apart in 768-d; NT-Xent
→ 0.005), so it cannot encode anything about the data. The user wants the init to be "general" but carry
classification information, and to take real training-scale steps. Two new formulations, both implemented:

**Coverage arm** (`scripts/learn_init_coverage.py`, CPU-runnable): contrastive + unsupervised classification.
- Gate passed first (CPU, cached θ0 features of train/ only): k-means clusters vs true labels, NMI 0.583 (k = 10),
  0.592 (k = 20); best one-to-one cluster→class matching explains 61.6 % (k = 10) / 71.9 % (k = 20, two per class) of
  train labels. Unlabeled structure carries most of the class signal → coverage images will carry class information.
- Objective: k-means pseudo-labels (k = n images); the n images act as a nearest-prototype classifier of the
  unlabeled real features (cross-entropy vs pseudo-labels, DeepCluster-style) + NT-Xent repulsion (weight 0.5).
  Fresh 1024-image real batch per step → the objective does not saturate in a few steps. Default 3000 iters.
- Class assignment after pretraining: `--assign matched` (Hungarian on train label counts; default, user's
  recommendation accepted 2026-11-06) or `--assign random` (perm seed 0, arm-2 style).
- Diagnostics logged (never optimised): held-out pseudo-label accuracy, true-label nearest-prototype accuracy on held-out
  train and on validation; ceiling ≈ the matched-cluster accuracy above.
- CPU cost ≈ 3.5 s/step at n = 10 (12 threads) → 3000 steps ≈ 3 h; n = 20 ≈ 6 h. Started 2026-11-06 18:28 on CPU for
  `gaussian_n10_s0_cov` (GPU untouched).

**Rotating-classes arm** (`--relabel-every K` in the distiller, default off; GPU, training-run scale):
- The normal class-specific distillation, but every K outer steps the images are randomly re-permuted over the
  class-major label slots (Adam moments move with the pixels). The images are trained on real classification for K steps
  under one assignment, then another, for many steps → good under many assignments ("general"), then a final fixed-class
  distillation from them. Close to arm 1 (Reptile) without the outer loop.
- Stage 1 = recipe B with `--relabel-every K --iters 1000–2000` (≈ 1–2 h), stage 2 = recipe A/B `--init-from` the
  stage-1 images with a fixed permutation. K to sweep: 10 / 50 (K = 1000 = no rotation = ordinary distillation).
- Needs the GPU → not queued (user rule: nothing else on the GPU until arm 2 is read).

Run names when queued: coverage arm `szoboszlai`, rotating arm `xhaka` (checked unused 2026-11-06; `valverde` and `kimmich` are taken).

## Repurposed arm 2 (user, 2026-11-06 18:41)

User: "arm 2 should be done in this way" — the arm-2 matrix is re-run with the coverage pretraining instead of
repulsion, plus the rotating-classes arm. `tchouameni` (recipe A, repulsion) stopped at step ~404/1000 on the user's
instruction (exit 143; partial run kept, no evals). Old repulsion queue saved as
`outputs/queue/pending_arm2_repulsion_backup_2026-11-06.tsv`. Coverage inits are built inline on the GPU
(3000 iters, 0.19 s/step at n = 20 → ~10 min) unless `<dist>_n{10,20}_s0_cov/images/labels.csv` already exists.
Order changed to **recipe B block first** (all B results within ~13 h), then recipe A.

| run | dist | recipe | init | iters |
|---|---|---|---|---|
| `szoboszlai_v2` | gaussian | B | coverage (matched classes) | 1000 |
| `xhaka` → `xhaka_v2` | gaussian | B | stage 1: rotating classes, K = 10 (1000 it) → stage 2: fixed classes from xhaka/images | 1000 + 1000 |
| `szoboszlai_v4` / `tchouameni_v12` | covgauss | B | coverage / raw probe | 1000 / 500 |
| `szoboszlai_v6` / `tchouameni_v14` | spectrum | B | coverage / raw probe | 1000 / 500 |
| `szoboszlai_v8` / `tchouameni_v16` | lowres | B | coverage / raw probe | 1000 / 500 |
| `szoboszlai_v10` / `tchouameni_v18` | deadleaves | B | coverage / raw probe | 1000 / 500 |
| `xhaka_v3` → `xhaka_v4` | gaussian | B | rotating classes, K = 50 → fixed | 1000 + 1000 |
| `szoboszlai` | gaussian | A | coverage (n = 20, two clusters per class) | 1000 |
| `szoboszlai_v3/_v5/_v7/_v9` + `tchouameni_v11/_v13/_v15/_v17` | covgauss/spectrum/lowres/deadleaves | A | coverage / raw probe | 1000 / 500 |

Controls reused: `salah_v14/_v19/_v20`, `tchouameni_v2` (repulsion, B); `modric_v7/_v17/_v18` (A).
Reading: (1) does coverage beat noise and repulsion on the 0–2 mean, and reach the real control / bar? (2) does
rotating classes beat noise (K = 10 vs 50)? (3) raw vs coverage per distribution; (4) which carries forward.
Cost ≈ 5 × 1.1 h + 4 × 0.6 h + 4 × 1 h (B) + 5 × 7.6 h + 4 × 3.7 h (A) ≈ 64 GPU h; B block done ≈ 2026-11-07 07:30.

## General-recipe arm (user, 2026-11-06 19:41) — supersedes the recipe A/B queue

User: "we aim only for general seed … repurpose everything for this". Recipes A/B train against the seed-42 head only
(DD2018 "fixed init"); the leaderboard entry is settled (`foden_v9`), so every run now uses the general recipe
**G = `gvardiol_v3`** (ipc 2, nested 1, `--siamese-k 2 --head-pool 16`, no seed-42 anchor, seed 1, 1000 it; each
step trains against heads drawn from seeds 1000–1015, i.e. DD2018 "random init" on the head; seeds 0–2/42 unseen).
Its real-image start `gvardiol_v3` = **59.16** mean 0–2 (seed 42 52.96) is the real control; bar = 61.16.
`xhaka` (recipe B rotating, stage 1) stopped at ~step 70 on this instruction (exit 143). Old queue saved as
`outputs/queue/pending_arm2_recipeAB_backup_2026-11-06.tsv`; generator `$CLAUDE_JOB_DIR/tmp/gen_queue_general.py`.
~4 h per run (distill + full-set eval + seeds 0–2 + probe500); 11 lines ≈ 44 h, done ≈ 2026-11-08 16:00.

| order | run | init (n = 20) | question |
|---|---|---|---|
| 1 | `gvardiol_v11` | gaussian_n20_s0_p0 (noise) | noise control under G |
| 2 | `szoboszlai_v11` | gaussian_n20_s0_cov (coverage, built inline) | does the pretrained start beat noise / real under G |
| 3 | `xhaka_v5` → `xhaka_v6` | rotating classes K = 10 from noise → fixed | rotating vs noise |
| 4–7 | `szoboszlai_v12/_v13/_v14/_v15` | covgauss/spectrum/lowres/deadleaves coverage | which start distribution |
| 8 | `xhaka_v7` → `xhaka_v8` | rotating K = 50 | rotation period |
| 9 | `gvardiol_v12` | shuffledreal_n20_p0 | shuffled-real control |

Untested combination: `--relabel-every` with `--ipc 2 --nested-ipc 1 --head-pool` runs first in `xhaka_v5` (the
distiller is CUDA-only, no CPU smoke possible). Recipe-B results already in (`szoboszlai_v2` 44.74 vs noise 41.25)
stay as the first evidence.
