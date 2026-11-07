# Next steps — research robustness (seeds × architectures), agreed 2026-11-06 ~20:10

Supersedes the queue parts of `NEXT_STEPS_classfree_init.md` (repulsion arm, recipe A/B runs, raw-distribution probes)
and of `NEXT_STEPS_robust_objective.md` (§1 λ seed-42 anchor and §3 bit-exact transform are dropped; §2 is built
below; §4 backbone pool is conditional). Hard goal (CLAUDE.md "Research goal"): sets that hold up under unseen seeds,
architectures and augmentations; seed 42 is context only.

## Yardstick (both numbers reported for every set)

- **(a) ViT seeds:** ViT-B/16 via `baseline.py`, best-val accuracy, mean over seeds 0–2.
- **(b) Panel:** `scripts/eval_cross_arch.py`, baseline.py's recipe with the backbone swapped for ResNet-50
  (IMAGENET1K_V2), ConvNeXt-T, Swin-T (IMAGENET1K_V1), mean over 3 archs × seeds 0–2. Verified: `--archs vit_b_16`
  reproduces `gvardiol_v3/eval_seed0` bit-for-bit (5 epochs, acc and loss). ~15–40 s per cell.
- **Win rule:** beat the control by ≥ 2 on one number while losing ≤ 1.3 on the other.
- **Panel recipe fallback:** if the real (`none__real10`) and noise controls are both near chance on an arch, raise that
  arch's lr (chosen on the real control only, before any distilled set is scored), freeze it, record it here.
- **Panel lrs frozen (2026-11-06, fallback rule applied):** at baseline.py's 3e-5, `none__real10` scored RN50 12.5 %,
  ConvNeXt-T 19.3 %, Swin-T 26.7 % (ViT 48.6 %) — the panel could not rank anything. Sweep on `none__real10` only
  (mean seeds 0–2; `outputs/cross_arch_lrsweep`):

  | arch | 3e-5 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | frozen |
  |---|---|---|---|---|---|---|---|
  | ResNet-50 | 12.5 | 14.4 | 19.6 | **32.2** | 24.0 | 11.1 | 1e-3 |
  | ConvNeXt-T | 19.3 | 41.0 | **57.9** | 52.8 | – | – | 3e-4 |
  | Swin-T | 26.7 | 47.3 | **52.2** | 32.2 | – | – | 3e-4 |

  `PANEL_LR` in `scripts/eval_cross_arch.py`; ViT keeps 3e-5. The 3e-5 panel results are archived in
  `outputs/cross_arch_lr3e-5_archive` (not used). Caveat: one lr per arch, picked on one 10-image real set.
- **Holdout:** RN50, ConvNeXt-T, Swin-T are evaluation-only — never in any training or pretraining objective.
  Multi-backbone training (if ever) uses other ImageNet nets (ResNet-34, EfficientNet-B0, VGG-16).

## Gate: does distillation transfer across architectures? (running now, next to training)

Lane `scripts/run_panel.sh` scores every set in `outputs/cross_arch/sets.tsv`; finished training runs append
themselves. First sets: `none__real10` (the 10 undistilled real images = nested subset of `bellingham_v4`, ViT mean
0–2 48.62), `gvardiol_v3` (= `hpool16k2__real20`), `szoboszlai_v2`, `salah_v19`, `salah_v14`, `haaland` selection,
`gvardiol_v4`, `modric_v7`, `foden_v9`.
**Trigger:** if `hpool16k2__real20` does not beat `none__real10` by ≥ 2 on the panel mean → distillation is
ViT-specific → build `--backbone-pool` (non-panel nets). Otherwise no backbone pool.

**Gate result (2026-11-06 ~21:00, frozen panel lrs):**

| set | ViT mean 0–2 | RN50 | ConvNeXt-T | Swin-T | panel mean |
|---|---|---|---|---|---|
| `none__real10` (undistilled) | 48.63 | 32.2 | 57.9 | 52.2 | 47.46 |
| `gvardiol_v3` = `hpool16k2__real20` | 59.16 | 26.8 | 67.4 | 69.2 | **54.48** |

Distillation transfers: +7.0 on the panel mean (≥ 2) → **backbone pool not triggered**. But not uniformly: +9.5
ConvNeXt-T, +17.0 Swin-T, **−5.4 ResNet-50**. The ResNet drop is the first architecture-specific weakness to watch
(BatchNorm net; possibly the ViT-steered pixel statistics). Single distillation seed.

**Panel of existing sets (frozen lrs, 2026-11-06 20:45):**

| set | ViT mean 0–2 | RN50 | ConvNeXt-T | Swin-T | panel mean | n |
|---|---|---|---|---|---|---|
| none__real10 | 48.63 | 32.2 | 57.9 | 52.2 | 47.46 | 9 |
| gvardiol_v3 | 59.16 | 26.8 | 67.4 | 69.2 | 54.48 | 9 |
| szoboszlai_v2 | 44.74 | 25.6 | 51.3 | 57.7 | 44.86 | 9 |
| salah_v19 | 41.25 | 33.3 | 53.3 | 52.1 | 46.22 | 9 |
| salah_v14 | 43.28 | 26.0 | 53.7 | 58.4 | 46.04 | 9 |
| none__real10-haaland | nan | 33.8 | 57.5 | 52.4 | 47.89 | 9 |
| gvardiol_v4 | 58.79 | 28.5 | 66.9 | 66.3 | 53.87 | 9 |
| modric_v7 | 47.58 | 31.5 | 60.0 | 59.0 | 50.17 | 9 |
| foden_v9 | nan | 30.4 | 60.7 | 54.1 | 48.40 | 9 |

Recipe-B / seed-42-trained sets (`salah_*`, `szoboszlai_v2`, `modric_v7`, `foden_v9`) land at or below the undistilled real images on the panel (44.9–50.2 vs 47.5); the random-head recipe (`gvardiol_v3` 54.48, `gvardiol_v4` 53.87) transfers.

## Screening budget (user decision 2026-11-07 00:25)

Init and recipe arms are **screened at 500 iterations** (cosine lr and ε fully annealed by 500; suffix `__it500`) and
compared with a 500-iteration real control `hpool16k2__real20__it500`. Winners and anything within ~2 of a decision get
1000 iterations plus a replicate. Plateau arms (`cont-real20`, `real20__sgld005/wr4/wr4-kick08/lowres32`) keep their
length because they test late dynamics. Rotating stage-1 pretraining keeps 1000. Step-500 probe evals are dropped
from every queued line. Backup: `outputs/queue/pending_before_it500_2026-11-07.tsv`.
**Update 00:35 (user: "can't we cut at 500? do what it needs"):** everything queued is now 500 iterations — plateau
arms renamed `hpool16k2__real20__it500-{sgld005,wr4,wr4-kick08,lowres32}` (wr4 = restarts every 125, kicks every 125),
rotating stage-1 500 it (rot10 → 50 assignments, rot50 → 10). Added the 500-it noise control
`hpool16k2__noise-gauss20__it500`. Order: probes → real 500 control → 4 plateau arms → noise 500 control → init/recipe
arms. Backup `outputs/queue/pending_before_all500_2026-11-07.tsv`. Live page compares `__it500` runs against the
500-it controls.
Evidence (existing 1000-it runs): sim (simulated unseen-head acc) rises another +0.7 … +2.9 from step 500 to 1000, but
the ordering at step 500 matches the final ViT ordering within noise (head-pool family: sim@500 v4 58.3 > v3 57.6 > v1
56.9 > v7 56.7 > v11 55.4 > v5 54.9 > v2 54.5; final ViT v3 59.16, v4 58.79, v7 57.93, v1 57.09, v5 56.26, v2 55.44,
v11 55.27), and the paired gap to the control is visible from step 250 (v11 − v3: −2.7, −2.2, −2.6, −3.4 at 250 / 500 /
750 / 1000; final ViT −3.89). A second derivative of the sim curve was considered and rejected: checkpoint noise
(±0.7) is larger than the late per-checkpoint gains (~0.3), and differencing twice amplifies it.

## Queue (`outputs/queue/pending.tsv`, generator `$CLAUDE_JOB_DIR/tmp/gen_queue_research.py`)

Recipe codes: `hpool16k2` = `gvardiol_v3` (ipc 2, nested 1, head pool 16, K = 2, no anchor, siamese weight 0, seed 1,
1000 it); `hfreshk2` = same with `--head-pool-fresh`; `hpool16k4` = same with K = 4. Init codes: `real20`
(`bellingham_v4` selection), `noise-gauss20`, `cov-<dist>20` (coverage-pretrained, built inline), `rot<K>-gauss20`,
`shufreal20`. Aliases: `outputs/runs/hpool16k2__real20` → `gvardiol_v3`, `hpool16k2__noise-gauss20` → `gvardiol_v11`.

| # | run | question | ~ends |
|---|---|---|---|
| 0 | `gvardiol_v11` = `hpool16k2__noise-gauss20` (running) | noise control | 11-07 00:05 |
| 0b | plateau probe (user idea, 2026-11-06 23:30): `hpool16k2__cont-real20__it200` (warm restart: 200 more steps from `gvardiol_v3`'s final 20 images, lr cosine 0.01 → 0 again) · `…__it200-sgld005` (+ Langevin N(0, 0.005²) per step) · `…__it200-kick08` (one N(0, 0.08²) kick at step 0, then re-optimise) | does the set escape its plateau with a restart / noise / kick? ~1 h each, full ViT + panel eval | 11-07 ~03:30 |
| 0c | plateau arms, full 1000 it from `real20` (user: "push this up, asap", 2026-11-06 23:55), each vs `hpool16k2__real20`: `hpool16k2__real20__sgld005` (Langevin σ_t = 0.005·sqrt(lr_t/0.01) after every step) · `…__wr4` (cosine lr with 4 warm restarts, every 250 it) · `…__wr4-kick08` (warm restarts + an N(0, 0.08²) kick at each restart = basin hopping without acceptance) · `…__lowres32` (`--param lowres`: 32×32 residual on the start image, the literature's low-frequency lever) | does keeping the images moving / constraining them to low frequencies beat the locked-in pattern? ~4 h each | 11-07 ~19:30 |
| 1 | `hpool16k2__cov-gauss20` | coverage start vs noise / real | 11-07 04:00 |
| 2 | `hfreshk2__real20` | recipe: fresh heads, no anchor | 11-07 08:00 |
| 3 | `…__rot10-stage1` → `hpool16k2__rot10-gauss20` | rotating classes vs noise | 11-07 16:00 |
| 4 | `hpool16k4__real20` | recipe: K = 4 | 11-07 ~23:30 |
| 5 | `hpool16k2__hagn-gauss20` (init: `learn_init_headagnostic.py`, 300 it, 3 draws, probe 128; ~1.5–2 h) | init whose induced backbone shift is the same for any head/permutation | |
| 6 | `…__rot50-stage1` → `hpool16k2__rot50-gauss20` | rotation period | |
| 7 | `hpool16k2__cov-{covgauss,spectrum,lowres,deadleaves}20` | which pretraining distribution | |
| 8 | `hpool16k2__shufreal20` | shuffled-real control | |
| 9 | replicates `__s2` | real + noise controls, and any arm within ~2× noise floor of a decision | |

A winning recipe arm gets its own noise/real controls and the best init is ported to it.

## Results

Controls: real `hpool16k2__real20` (= `gvardiol_v3`) ViT 59.16 / panel 54.48; undistilled `none__real10` 48.63 / 47.46.
Δ = ViT mean / panel mean. Single distillation seed each.

| run | ViT s0/s1/s2 | ViT mean | RN50 / ConvNeXt / Swin | panel mean | Δ vs real | Δ vs noise |
|---|---|---|---|---|---|---|
| `hpool16k2__noise-gauss20` (= `gvardiol_v11`, noise control) | 52.00 / 55.46 / 58.35 | 55.27 | 29.4 / 61.3 / 62.1 | 50.91 | −3.89 / −3.57 | – |
| `hpool16k2__cont-real20__it200` (probe: lr restart 0.01 → 0 over 200 it from `gvardiol_v3`'s final set) | 47.93 / 53.41 / 55.75 | 52.36 | 26.2 / 58.9 / 57.0 | 47.38 | −6.80 / −7.10 | −2.91 / −3.53 |
| `hpool16k2__cont-real20__it200-sgld005` (probe: restart + Langevin σ_t = 0.005·sqrt(lr_t/0.01)) | 45.51 / 51.01 / 53.23 | 49.92 | 20.0 / 54.7 / 56.4 | 43.70 | −9.24 / −10.78 | −5.35 / −7.21 |
| `hpool16k2__cont-real20__it200-kick08` (probe: restart + one N(0, 0.08²) kick at step 0) | 48.27 / 51.26 / 53.31 | 50.95 | 22.8 / 58.4 / 63.7 | 48.30 | −8.21 / −6.18 | −4.32 / −2.61 |
| `hpool16k2__real20__it500` (**500-it real control**; it500 arms are compared with this) | 52.59 / 56.10 / 58.05 | 55.58 | 30.5 / 62.0 / 64.5 | 52.34 | −3.58 / −2.14 vs 1000-it real | +0.31 / +1.43 vs 1000-it noise |
| `hpool16k2__real20__it500-sgld005` (SGLD from the start, σ_t = 0.005·sqrt(lr_t/0.01); vs real500) | 50.57 / 55.09 / 59.28 | 54.98 | 24.2 / 64.8 / 62.1 | 50.40 | −0.60 / −1.94 vs real500 | – |
| `hpool16k2__real20__it500-wr4` (4 cosine warm restarts to lr 0.01, every 125 it; vs real500) | 45.26 / 50.74 / 51.16 | 49.05 | 22.5 / 55.0 / 52.5 | 43.30 | −6.53 / −9.04 vs real500 | – |
| `hpool16k2__real20__it500-wr4-kick08` (wr4 + N(0, 0.08²) pixel kick at every restart, it 0/125/250/375; vs real500) | 45.11 / 50.10 / 52.05 | 49.09 | 18.7 / 48.0 / 54.0 | 40.27 | −6.49 / −12.07 vs real500 (+0.04 / −3.03 vs wr4) | – |

## Queue reorder (user, 2026-11-07 10:40: "why so many exp with real init?")

The plateau arms had all been started from real images (my choice, not flagged). Queue now noise-first: 500-it noise
control on 3 init seeds (`hpool16k2__noise-gauss20__it500`, `…-iseed1__it500`, `…-iseed2__it500`; init sets
`outputs/init_sets/gaussian_n20_s{0,1,2}_p0`), then every noise-start init arm (coverage, rotating 10/50,
head-agnostic, coverage on 4 distributions), shuffled-real, and the real-start recipe arms (`hfreshk2`, `hpool16k4`)
and `real20__it500-lowres32` last. `lowres32` stays on the real start: `--param lowres` learns a 32×32 residual on top
of the start image, so from noise the per-pixel noise could never be removed. Backup
`outputs/queue/pending_before_noisefirst_2026-11-07.tsv`. Init-seed codes: `noise-gauss20-iseed<k>`.

## Noise-start runs back to 1000 steps (user, 2026-11-07 10:50)

"For these runs that oscillate a bit more let them run 1000": every noise-start / label-free queue run (init seeds,
coverage ×5, rotating 10/50 stage 1 + 2, head-agnostic, shuffled-real) now distils 1000 steps; names lose `__it500`.
Their noise control is `gvardiol_v11` (= `hpool16k2__noise-gauss20`, 1000 it), so the 500-step noise control was
dropped (identical config). Init seeds 1/2: `hpool16k2__noise-gauss20-iseed{1,2}`. Real-start recipe arms
(`hfreshk2`, `hpool16k4`, `real20__it500-lowres32`) stay 500-step screens vs `hpool16k2__real20__it500`. Backup
`outputs/queue/pending_before_noise1000_2026-11-07.tsv`. Queue ≈ 16 runs, ~2 h (500) / ~4 h (1000) each.

## Image parametrisation arms (user, 2026-11-07 12:30: "modify via gradient on patch level")

Pixel updates are small and mostly cancel (step-by-step path ≈ 3.5× the net displacement after step 300). Three
noise-start arms, 1000 it, front of the queue, judged vs `gvardiol_v11` and the init-seed spread (iseed1/2):
`hpool16k2__noise-gauss20__pyr` (`--param pyramid`), `…__gblur2` (`--grad-blur 2`), `…__dct16-lr4x`
(`--param dct --dct-keep 16 --lr 0.04`). Literature: IDC (low-res + upsample, ICML 2022), FReD (frequency
parametrisation, NeurIPS 2023), GLaD (generator latent, CVPR 2023, best cross-arch evidence; not built: needs a
pretrained ImageNet GAN), DDiF (neural fields, ICLR 2025). Confound: pyramid steps are ~2.7× larger than pixels.
Backup `outputs/queue/pending_before_param_arms_2026-11-07.tsv`.

## Later arms (kept, not queued)

- Reptile-style init (old arm 1), after rotating classes is read.
- Augmentation-varied training; needs an augmentation-variant evaluator, decided when planned.

## Dropped

λ seed-42 anchor, bit-exact transform, repulsion init, raw-distribution probes, all recipe A/B (seed-42-only) runs.
