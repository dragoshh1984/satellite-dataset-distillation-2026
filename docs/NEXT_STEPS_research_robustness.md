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

Paper-relevant conclusions drawn from these rows live in `docs/RESEARCH_FINDINGS.md` (F1–F5 so far).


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
| `hpool16k2__noise-gauss20-iseed1` (noise start, init seed 1, 1000 it) | 51.60 / 55.68 / 58.20 | 55.16 | 33.7 / 61.4 / 60.9 | 52.01 | −4.00 / −2.47 | −0.11 / +1.10 |
| `hpool16k2__noise-gauss20__pyr` (`--param pyramid` 4/8/16/32/64, noise s0, 1000 it) | 53.21 / 55.58 / 57.09 | 55.29 | 33.4 / 57.7 / 60.5 | 50.53 | −3.87 / −3.95 | +0.02 / −0.38 |
| `hpool16k2__noise-gauss20__gblur2` (`--grad-blur 2`, noise s0, 1000 it) | 48.07 / 51.56 / 48.91 | 49.51 | 20.6 / 54.1 / 51.4 | 42.06 | −9.65 / −12.42 | −5.76 / −8.85 |
| `hpool16k2__noise-gauss20__wu200` (`--warmup 200`, noise s0, 1000 it) | 51.75 / 54.89 / 58.30 | 54.98 | 33.1 / 57.4 / 61.7 | 50.73 | −4.18 / −3.75 | −0.29 / −0.18 |
| `hpool16k2__noise-gauss20__pyr-c2f150` (pyramid, levels > 8 frozen < step 150, noise s0, 1000 it) | 52.47 / 54.72 / 57.63 | 54.94 | 32.0 / 55.6 / 62.8 | 50.15 | −4.22 / −4.33 | −0.33 / −0.76 |
| `hpool16k2__noise-gauss20__rot90e5@500` (rot90 every 5th update, Adam rotated; stopped at step 500 of the 1000-step schedule, user) | 51.09 / 54.64 / 57.14 | 54.29 | 32.9 / 57.1 / 58.8 | 49.59 | – | vs `gvardiol_v11@500` (ViT 53.83, panel 50.94, aug 47.63): +0.46 / −1.35; aug 48.89 (+1.26; ViT+rot90 54.0 vs 50.9, +3.1 on every seed) | |
| `hpool16k2__noise-gauss20__rot90e5-adamkeep` (rot90 every 5th update, Adam moments NOT rotated; `--stop-at 500`) | 46.99 / 50.81 / 51.21 | 49.67 | 24.6 / 52.1 / 54.9 | 43.85 | – | vs `gvardiol_v11@500` (53.83 / 50.94 / aug 47.63): −4.16 / −7.09; aug 45.17 (−2.46); vs `rot90e5@500`: −4.62 / −5.74 | |
| `hpool16k2__noise-gauss20__icutmix05` (CutMix between synthetic images inside the simulated evaluator, half of its steps; 1000 steps) | 50.42 / 54.91 / 56.27 | 53.87 | 32.7 / 58.4 / 54.5 | 48.56 | – | vs `gvardiol_v11` (55.27 / 50.91 / aug 49.08): −1.40 / −2.35; aug 48.94 (−0.14; ViT+CutMix 44.2 vs 41.4, +2.8) | |
| `hpool16k2__noise-gauss20__ocutmix-sc05` (same-class CutMix of the real scoring images, half of them; 1000 steps) | 49.68 / 53.83 / 55.58 | 53.03 | 26.5 / 53.8 / 57.8 | 46.01 | – | vs `gvardiol_v11` (55.27 / 50.91 / aug 49.08): −2.24 / −4.90; aug 47.43 (−1.65; CutMix evaluator 40.5 vs 41.4) | |
| `hpool16k2__noise-gauss20__tilt-easy8` (outer batch tilted toward images the head pool agrees on, γ 8, mix 0.25; 1000 steps) | 51.38 / 55.83 / 59.36 | 55.52 | 35.3 / 61.1 / 61.1 | 52.52 | – | vs `gvardiol_v11` (55.27 / 50.91 / aug 49.08): +0.25 / +1.61; aug 49.49 (+0.41). Panel gain is all RN50 (+5.9; per seed 36.7/42.0/27.3 vs 26.5/34.8/26.9); ConvNeXt −0.2, Swin −1.0. Best noise-init arm on all three numbers, no win (needs +2). Sim 56.21 vs 56.71 | |
| `hpool16k2__noise-gauss20__tilt-hard` (outer batch tilted toward images the head pool disagrees on, γ 1, mix 0.5; 1000 steps) | 51.53 / 55.31 / 57.33 | 54.72 | 30.0 / 56.5 / 59.8 | 48.78 | – | vs `gvardiol_v11` (55.27 / 50.91 / aug 49.08): −0.55 / −2.13; aug 48.52 (−0.56). ConvNeXt −4.8, Swin −2.3, RN50 +0.6. Opposite of `tilt-easy8` (+1.61 panel): emphasising disputed images hurts transfer. Sim 55.51 vs 56.71 | |
| `hpool16k2__cov-gauss20` (Gaussian init coverage-pretrained 3000 it, then plain recipe; 1000 steps) | 51.90 / 55.70 / 56.47 | 54.69 | 27.2 / 58.2 / 58.4 | 47.92 | – | vs `gvardiol_v11` (55.27 / 50.91 / aug 49.08): −0.58 / −2.99; aug 48.38 (−0.70). Panel loss spread: ConvNeXt seed 0 51.1 and Swin seed 2 49.3 are the outliers (others level). Sim +14 at step 50, level from 150, 55.14 vs 56.71 at 1000 | |
| `hpool16k2__noise-gauss20-iseed2` (plain recipe, Gaussian noise drawn with seed 2 — replicate of `gvardiol_v11`'s init) | 52.02 / 56.37 / 57.19 | 55.19 | 32.2 / 53.5 / 58.4 | 48.03 | – | **Replicate of the control.** vs `gvardiol_v11` (55.27 / 50.91 / aug 49.08): −0.08 / **−2.88**; aug 49.29 (+0.21). Same recipe, different noise draw, panel differs by 2.9 (ConvNeXt −7.8, Swin −3.7, RN50 +2.8) → panel noise floor between init draws ≈ 3, larger than every panel delta seen so far | |
| `hpool16k2__hagn-gauss20` (head-agnostic pre-step 300 it, then plain recipe) | 51.19 / 55.38 / 56.96 | 54.51 | 37.6 / 55.4 / 58.2 | 50.40 | – | vs `gvardiol_v11` (55.27 / 50.91 / 49.08): −0.76 / −0.51 / aug 48.40 (−0.68); vs mean of v11+iseed2 (55.23 / 49.47 / 49.19): −0.72 / +0.93 / −0.79 — all inside the init-draw spread (F9). **Pre-step did not optimise** (loss 0.79 → 1.88, mean_pair_cos 0.34 → 0.04) → tests a perturbed-noise init, not the head-agnostic idea. RN50 37.6 is the highest of any noise arm (v11 29.4, iseed2 32.2, tilt-easy8 35.3) | |
| `hpool16k2__noise-gauss20__acc4u100` (4× gradient accumulation for steps 0–100) | 52.62 / 54.86 / 59.53 | 55.67 | 33.7 / 62.3 / 62.7 | 52.94 | – | vs `gvardiol_v11` (55.27 / 50.91 / 49.08): +0.40 / **+2.03** / aug 50.07 (+0.99) → **formally meets the win rule** (panel ≥ 2, nothing lost). Caveat: the rule assumes noise ≈ 1.1; the control replicate (F9) shows panel spread 2.9 between init draws, so +2.03 is inside it. vs mean of v11+iseed2 (55.23 / 49.47 / 49.19): +0.44 / +3.47 / +0.88. Panel cells RN50 31.9/29.8/39.5, ConvNeXt 61.8/57.9/67.2, Swin 60.5/70.5/57.3. Stacking edit held for the user (see JOURNAL 09:15) | |
| `hpool16k2__noise-gauss20__it500` (plain recipe, 500 iterations — control for the it500 sweep and the bpool arms) | 49.46 / 52.37 / 55.26 | 52.36 | 27.0 / 55.6 / 60.4 | 47.64 | – | **Control, not a candidate.** vs `gvardiol_v11` (1000 it): −2.91 ViT / −3.27 panel / aug 46.24 (−2.84). Seed 42 val 47.01. Sim val (unseen heads) 54.7 at 500 vs v11 55.4. All it500 arms compare to this row, not to v11 | |
| `hpool16k2__noise-gauss20__it500-bpool-r34-norm` (ViT + ResNet-34 image gradients, unit-normalised 50/50 merge, 500 it) | 46.59 / 48.86 / 51.98 | 49.14 | 23.1 / 50.9 / 57.7 | 43.93 | – | vs `__it500` control (52.36 / 47.64 / 46.24): **−3.22 / −3.71 / aug 43.47 (−2.77)** — lower on every column, RN50 included (−3.9; ConvNeXt −4.7, Swin −2.7). Not a win. Seed 42 val 40.9 (control 47.0). ViT↔ResNet image-gradient cosine ≈ 0 every step; ResNet outer loss 2.29 → ~1.7–1.9 | |
| `hpool16k2__noise-gauss20__it500-bpool-r34-pcg` (as `-norm`, PCGrad projection when cos < 0; ResNet lr 1e-3) | 47.31 / 49.31 / 53.41 | 50.01 | 25.5 / 48.6 / 57.3 | 43.77 | – | vs `__it500` (52.36 / 47.64 / 46.24): **−2.35 / −3.87 / aug 43.88 (−2.36)**, same picture as `-norm`; vs `-norm` +0.87 (inside noise). Projection fired on ~53 % of steps (cos sign ≈ random) | |
| `hpool16k2__noise-gauss20__it500-bpool-r34-lr3e4-norm` (as `-norm`, ResNet inner lr 3e-4 = real ResNet-34's best) | 48.49 / 49.19 / 52.86 | 50.18 | 30.3 / 52.1 / 53.3 | 45.23 | – | vs `__it500` (52.36 / 47.64 / 46.24): **−2.18 / −2.41 / aug 44.27 (−1.97)**. **RN50 +3.3** (27.0 → 30.3; lr-1e-3 norm was 23.1) but ConvNeXt −3.5, Swin −7.1: the matched CNN signal moves the CNN judge up and the transformers down. RN50 init-draw spread ≈ 4 (29.4–33.7 across noise controls), so +3.3 is suggestive, not established; vs lr-1e-3 `-norm` +1.04 (inside noise). ResNet outer loss 2.22 → 1.2 (1e-3 run: ~1.7–1.9) | |
| `hpool16k2__noise-gauss20__it500-bpool-r34-lr3e4-w100` (ResNet-34 gradient only, inner lr 3e-4; diagnostic) | 16.35 / 15.04 / 16.12 | 15.84 | 21.1 / 19.7 / 15.7 | 18.84 | 15.51 | ViT near chance as expected; **but RN50 also falls (21.1 vs control 27.0)** — the pure ResNet-34 signal does not transfer even to the held-out CNN. Weakens the 'CNN signal helps CNNs' reading of lr3e4-norm's RN50 +3.3 (more likely noise or an interaction with the ViT term). Open check: real R34 on this set (does it fit its own simulator?) | |
| `hpool16k2__noise-gauss20__it500-dino-nn25` (DINOv2 pull to nearest same-class real image, 25 % of update) | 48.52 / 53.09 / 53.06 | 51.56 | 26.8 / 52.7 / 52.1 | 43.87 | 45.96 | vs `__it500` (52.36 / 47.64 / 46.24): −0.80 / **−3.77** / −0.28. Swin −8.3, ConvNeXt −2.9, RN50 −0.2: being closer to real in DINOv2 space did not make the set transfer better; Swin is the main loser (also −7.1 in lr3e4-norm; Swin seed spread in the control is 53.8–66.9, so single-arm Swin deltas are noisy). DINO nn loss 0.56 → ~0.05; cos to main ≈ 0 throughout | |
| `hpool16k2__noise-gauss20__it500-dino-anc25` (DINOv2 pull to a fixed random same-class real anchor per image, 25 %) | 48.91 / 52.35 / 54.96 | 52.07 | 23.6 / 53.3 / 59.4 | 45.43 | 46.04 | vs `__it500` (52.36 / 47.64 / 46.24): −0.29 / −2.21 / −0.20. Swin level (−1.0; nn25 was −8.3), RN50 −3.4, ConvNeXt −2.3. Not a win; panel loss smaller than nn25 (−3.77). Anchor loss 0.81 → ~0.06 | |
| `hpool16k2__noise-gauss20__it500-dino-dist25` (DINOv2 per-class RBF-MMD² to 256 real features, 25 %) | 50.15 / 53.16 / 54.40 | 52.57 | 27.7 / 59.4 / 59.6 | 48.91 | 46.97 | vs `__it500` (52.36 / 47.64 / 46.24): **+0.21 / +1.27 / +0.73 — first arm of the campaign above the control on all three yardsticks.** ConvNeXt +3.8, RN50 +0.7, Swin −0.8. Not a win by the rule (needs ≥ +2) and inside the noise floor on one seed; candidate for replicates (distillation seed / init seed) and a share sweep (dist50). MMD 1.11 → ~0.17 | |
| `hpool16k2__noise-gauss20__it500-acc4u100` (`--accum 4 --accum-until 100`) | 51.78 / 54.49 / 57.56 | **54.61** | 30.1 / 57.9 / 60.2 | 49.41 | 47.89 | vs `__it500` (52.36 / 47.64 / 46.24): **+2.25 / +1.77 / +1.65 → WIN** (ViT ≥ +2, nothing lost; all three up). Second independent confirmation of acc4u100 (1000-it run: panel +2.03 vs v11). RN50 +3.1, ConvNeXt +2.3, Swin −0.2. Stacking deferred to the end of the acc sweep, per the plan (§ accumulation sweep: best setting stacked after the sweep). Every seed above control (+2.3 / +2.1 / +2.3). Sim lead +12 at step 50 → ~+1.5 by 400–450 | |
| `hpool16k2__noise-gauss20__it500-acc2u100` (`--accum 2 --accum-until 100`) | 51.56 / 53.43 / 56.42 | 53.80 | 31.5 / 58.3 / 60.1 | 49.98 | 47.79 | vs `__it500` (52.36 / 47.64 / 46.24): +1.44 / **+2.34** / +1.55 → **WIN on the panel** (nothing lost). vs acc4u100 (54.61 / 49.41 / 47.89): −0.81 / +0.57 / −0.10 — the two are tied within noise. Each seed above control (+2.1 / +1.1 / +1.2) | |
| `hpool16k2__noise-gauss20__it500-acc4u200` (`--accum 4 --accum-until 200`) | 51.78 / 55.63 / 59.01 | **55.47** | 38.7 / 61.0 / 57.0 | **52.21** | **49.32** | vs `__it500` (52.36 / 47.64 / 46.24): **+3.11 / +4.57 / +3.08 → WIN on all three**; RN50 +11.7, Swin −3.4 (inside Swin seed spread). Beats 1000-it v11 (55.27 / 50.91 / 49.08) on all three at half the steps; vs acc4u100 (54.61) +0.86 (per seed +0.00 / +1.14 / +1.45). Best it500 noise-start ViT so far | |
| `hpool16k2__noise-gauss20__it500-acc8u100` (`--accum 8 --accum-until 100`) | 50.37 / 55.63 / 57.56 | 54.52 | 32.8 / 53.7 / 55.7 | 47.38 | 47.93 | vs `__it500` (52.36 / 47.64 / 46.24): +2.16 / −0.26 / +1.69 → WIN on ViT only (panel flat); vs acc4u200: −0.95 / −4.83 / −1.39; vs acc4u100 (54.61) −0.09, vs acc4u200 (55.47) −0.95. 8 draws to step 100 ≈ 4 draws to step 100; the longer window (acc4u200) is better at similar cost (1200 vs 1100 draws) | |
| `hpool16k2__noise-gauss20__it500-acc4u200-and75` (`--accum-combine and --accum-agree 0.75`; control acc4u200) | 52.20 / 55.51 / 58.07 | 55.26 | 28.5 / 56.2 / 60.6 | 48.42 | 48.39 | vs acc4u200 (55.47 / 52.21 / 49.32): −0.21 / −3.79 / −0.93 → not a win; panel loss driven by RN50 (−10.2; ConvNeXt −4.8, Swin +3.6), beyond the ±2 panel noise (F9) but single seed. Draws nearly independent (draw_cos 0.02–0.15, 3-of-4 sign agreement ≈ 0.65 vs 0.625 chance) → the mask drops a near-random ~35 % of pixels; images keep the same layout (layout corr vs acc4u200 0.93 @50, 0.85 @200) | |
| `hpool16k2__noise-gauss20__it500-acc4u200-vote` (`--accum-combine vote`; control acc4u200) | 51.73 / 54.40 / 57.43 | 54.52 | 37.9 / 58.8 / 60.4 | 52.37 | 48.40 | vs acc4u200 (55.47 / 52.21 / 49.32): −0.95 / +0.16 / −0.92 → tie, not a win; vs it500 +2.16 / +4.73 / +2.16. Sim val tracked and75 almost exactly (both ~0.9 below the mean arm from step 200 on) | |
| `hpool16k2__noise-gauss20__it500-accs8x50-4x100-2x200` (`--accum-schedule 8:50,4:100,2:200`; same 1100 draws as acc4u200) | 51.16 / 56.20 / 58.17 | 55.18 | 33.5 / 58.1 / 61.0 | 50.89 | 48.40 | vs acc4u200 (55.47 / 52.21 / 49.32): −0.29 / −1.32 / −0.92 → not a win (panel −1.32 sits on the 1.3 loss line, inside the ±2 panel noise F9); vs acc8u100 54.52 +0.66; vs it500 +2.82. Sim val: led acc4u200 at 50–100 (+1.7 / +1.1), behind at 150–200 (−1.0 / −1.6), tied after — same shape as acc8u100 | |
| `hpool16k2__noise-gauss20__it500-acc4u200-vmi03` (`--accum-neighbour 0.03`: every 2nd draw at images + N(0, 0.03²); control acc4u200) | 51.28 / 54.00 / 58.27 | 54.52 | 28.1 / 57.0 / 56.7 | 47.25 | 48.70 | vs acc4u200 (55.47 / 52.21 / 49.32): −0.95 / −4.96 / −0.62 → not a win; panel drop is mostly RN50 (−10.6). Sim val −2.0 at step 50, level by 100, then 0.4–1.2 below to the end | |
| `hpool16k2__noise-gauss20__it500-acc4u200-fresh` (`--head-pool-fresh`: new random head every draw; control acc4u200) | 51.93 / 57.75 / 58.40 | 56.03 | 27.4 / 60.4 / 56.2 | 47.99 | 50.10 | vs acc4u200 (55.47 / 52.21 / 49.32): +0.56 / −4.22 / +0.78 → not a win by the rule; panel loss is RN50 only (−11.3; ConvNeXt −0.6, Swin −0.8). Best ViT and best aug of the noise-init it500 arms; vs it500 +3.67. Sim val +0.9 at 100/150 and 350/400, level at 200–300 and 450 | |
| `hpool16k2__noise-gauss20__it500-acc4u200-di50` (`--inner-area-min 0.5`: wider random crops in the simulated evaluator; control acc4u200) | 52.12 / 54.42 / 57.80 | 54.78 | 34.4 / 58.6 / 65.1 | 52.69 | 48.88 | vs acc4u200 (55.47 / 52.21 / 49.32): −0.69 ViT / +0.48 panel / −0.44 aug → tie (Swin +8.1 — highest Swin of any noise-init set; RN50 −4.3, ConvNeXt −2.4); vs it500 +2.42. Sim val −4.1 at step 50, +0.6 at 150, −2.9 at 250, level by 400 | |
| `hpool16k2__real20__acc4u200` (`gvardiol_v3` recipe, 1000 it, real20 init + `--accum 4 --accum-until 200`; control `gvardiol_v3`) | 54.05 / 57.48 / 61.19 | 57.57 | 28.4 / 67.1 / 62.0 | 52.51 | 51.61 | vs `gvardiol_v3` (59.16 / 54.48 / 52.19; ViT seeds 55.70 / 60.37 / 61.41): −1.59 / −1.97 / −0.58 → not a win (panel loss is Swin −7.2; RN50 +1.6, ConvNeXt −0.3). Sim val +3.4 / +3.9 / +3.0 / +3.5 at steps 50–200 (accumulation phase), then 0–2.8 below to step 800, level 850–950 (58.5 vs 58.5). On noise init the same change gave +3.1 ViT; on real init the early lead does not survive single-draw steps | |
| `hpool16k2__mix50-gauss20__it500` (init 0.5·real20 + 0.5·gauss20, 500 it; controls real/noise it500) | 51.19 / 56.15 / 59.16 | 55.50 | 26.6 / 60.7 / 64.7 | 50.67 | 49.71 | vs real it500 (55.58 / 52.34 / 49.08): −0.08 / −1.67 / +0.63; vs noise it500 (52.36 / 47.64 / 46.24): +3.14 / +3.03 / +3.47 → recovers the full real-vs-noise gap, no win over real. Seed 42 49.31 / 0.6296; Kaggle public 0.63678 | |
| `hpool16k2__mix70-gauss20__it500` (init 0.7·real20 + 0.3·gauss20, 500 it; controls real/noise it500) | 51.78 / 55.80 / 58.59 | 55.39 | 33.0 / 61.5 / 62.8 | 52.41 | 49.40 | vs real it500 (55.58 / 52.34 / 49.08): −0.19 / +0.07 / +0.32 → tie; vs noise it500: +3.03 / +4.77 / +3.16. Seed 42 50.77 / 0.6369 (best it500 init on seed 42, does not carry to seeds 0–2); Kaggle public 0.64196 | |
| `hpool16k2__real20__it500-flow8` (latent distillation through frozen flow-matching prior `outputs/flow_prior/w64`, 8 Euler steps, z0 = G⁻¹(real20); 500 it; control real it500) | 55.93 / 56.37 / 50.42 | 54.24 | 33.7 / 66.6 / 66.2 | **55.51** | 48.42 | vs real it500 (55.58 / 52.34 / 49.08): −1.34 / **+3.17** / −0.66 → misses the win rule by 0.04 on ViT (borderline, inconclusive; seed 2 −7.6, seeds 0/1 +3.3/+0.3). Panel 55.51 is above every 1000-it set (gvardiol_v3 54.48, v4 53.87); ConvNeXt +4.6, Swin +1.7, RN50 +3.2. Start handicap: 8-step round trip drops real20 sim val 47.8 → 14.0 %. Seed 42 50.22 / 0.6342; Kaggle public 0.63925. Follow-up queued: 1000-it `hpool16k2__real20__flow8` | |
| `hpool16k2__real20__flow8` (same as it500-flow8, 1000 it; lr 0.01 cosine) | 40.49 / 40.72 / 35.65 | 38.95 | 32.7 / 46.6 / 47.9 | 42.40 | 33.52 | vs it500-flow8 (54.24 / 55.51 / 48.42): −15.3 / −13.1 / −14.9. Stuck at 23–29 % official from step 100 to 450 while lr ≥ 0.005, recovered only to ~38 % by 1000. The longer schedule keeps lr high too long for the latent path; next formulation: 1000 it at --lr 0.005. Seed 42 39.19 / 0.5790; Kaggle public 0.57406 | |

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

## Memory graph + gradient accumulation (user, 2026-11-07 23:30)
- Distiller: `--state-every N` (params + Adam + lr schedule + RNG to `states/it_XXXX.pt`), `--stop-at K` (stop without
  shortening the schedule), `--resume-state` (bit-exact continuation, smoke max |Δ| = 0), `--accum A --accum-until S`.
  Watcher honours `stop_at`. Analysis: `scripts/analyze_branches.py`.
- **Stage 0** (queued after `__pyr-c2f150`): `hpool16k2__noise-gauss20__br-s{2,3,4,5}`, 100 steps each (~30 min).
  Heads 1016–1023 choose, 1024–1031 confirm (head pool uses 1000–1015; 0–2 never used to choose).
  Pre-registered rule → **stage 1** (continue the best branch from its `it_0100` state to 1000 with full evals) only if
  the branch chosen on 1016–1023 is also top on 1024–1031 and the confirm spread is ≥ 1.0 points. Otherwise the result
  is a finding (lock-in is deterministic or branch differences are noise) and the full graph is not built.
  Caveat: heads choose on the validation split, which is also what ViT eval reports; with 4 branches the selection
  bias is small but non-zero.
- **Stage 2** (only after stage 1 wins): the full graph — states from several branches and steps as nodes, branch
  further from the best nodes (beam search), recombination tested separately.
- `hpool16k2__noise-gauss20__acc4u100` (queued after the branches): 4-draw accumulation for steps < 100.

## 90° rotation during distillation (user, 2026-11-08 08:20)
- Steps 0–3 normal; before update 4 rotate all images 90° (counter-clockwise), then updates 5–8 normal, rotate before
  update 9, and so on (`--rot90-every 5`, 200 rotations in 1000 steps, the images pass all 4 orientations every 20 steps).
- `hpool16k2__noise-gauss20__rot90e5`: Adam moments rotated with the pixels, so each rotation is a pure change of frame
  (CPU check: identical to a never-rotated run whose loss sees the rotated image, max |Δ| 0).
- **Change (user, 10:15):** `__rot90e5` stopped at step 500 and compared at 500 (`@500` sets, control
  `gvardiol_v11@500` = its `probe500`); `__rot90e5-adamkeep` runs with `--stop-at 500`, right after.
- `hpool16k2__noise-gauss20__rot90e5-adamkeep`: Adam moments left in place, so for a few steps every pixel is pushed by
  the momentum of the pixel that used to be there.
- Why: the evaluator only flips (h + v, so 180° is already covered); 90° is an augmentation no evaluator in the yardstick
  uses. Aerial images have no "up", so labels are unchanged. Question: does forcing orientation-robust images cost ViT
  and help the panel? Control `gvardiol_v11`. Queued first, right after the last branch (user, 08:20); `__acc4u100` moved behind them.

## Tilted outer sampling: hard vs easy real images (user, 2026-11-08 08:40)
- The 512 real images that score each update are drawn with probability tilted by 10-NN frozen-ViT label agreement,
  within each class (class shares unchanged), loss not re-weighted, so the objective itself shifts (unlike `strata`,
  which only lowered variance and tied).
- `__tilt-hard`: ∝ (1 − a) + 0.05, 50 % uniform → P(agreement < 0.5) 0.10 → 0.21, P(agreement = 1) 0.62 → 0.45.
- `__tilt-easy8`: ∝ a⁸ + 0.05, 25 % uniform → P(agreement = 1) 0.62 → 0.79, P(< 0.5) 0.10 → 0.03 (same size of shift).
- Literature (DATM, ICLR 2024; PAD, 2024) predicts easy wins at 1–2 images per class. Gate: half of `gvardiol_v11`'s val
  errors are on agreement-1 images (acc 64.8 there), so both arms have room. Report also val accuracy per agreement band
  (`outputs/smoke_runs/hard_gate/val_agreement.npy`). Control `gvardiol_v11`. Queued after the rot90 arms.

## Augmentation arms + unseen-augmentation evaluators (user, 2026-11-08 08:55)
- **Yardstick (c), new:** ViT-B/16 with baseline.py's recipe plus one augmentation it never uses — `rot90`, `color`
  (ColorJitter 0.3/0.3/0.3/0.05), `cutmix` (α 1, soft targets) — × seeds 0–2 (`eval_cross_arch.py --archs vit_b_16
  --augs …`, files `vit_b_16-<aug>_s<seed>.json`; panel lane runs them after the main panel). Never used to choose.
  Smoke on `none__real10` seed 0: 44.4 / 42.3 / 32.1 (plain ViT mean 48.63).
- `hpool16k2__noise-gauss20__icutmix05`: CutMix between the synthetic images of each simulated-evaluator batch, on half
  of the inner steps (mixed targets only inside the simulation; stored images and hard labels never mixed — stored
  composites are ruled out by the host). Own RNG stream, crops/flips identical to the control. CPU check: gradient =
  direct autograd through the unroll (rel. error 0.0). Control `gvardiol_v11`. Queued after `__tilt-easy8`.
- `hpool16k2__noise-gauss20__ocutmix-sc05` (user, 09:20): same-class CutMix of the 512 real images that score each
  update — each real image, with probability 0.5, gets a box (area ~ U(0, 1), uniform centre, clipped; mean pasted area
  ≈ 0.32 of mixed images) from another train image of its class; labels unchanged, only inside the objective; own RNG.
  Pressure: the student learned from the images must recognise a class from part of a real image. Queued right after
  `__icutmix05`.
- Candidates not built: circular shift by 8 px (half a ViT patch, persistent like rot90), random D4 element, transient
  colour/scale/cutout, same-class CutMix.

## Stacking rule: a winner modifies the queued arms (user, 2026-11-08 09:25)
- **Win** (vs the arm's control): ≥ 2.0 on one of (a) ViT mean 0–2, (b) panel mean, (c) unseen-augmentation mean
  (ViT + rot90 / colour / CutMix), without losing > 1.3 on another. Noise floor ≈ 1.1 (F2), so 2.0 ≈ 2× noise.
  Judged once the arm's ViT evals and panel are complete (aug evaluators follow in the panel lane).
- Controls on (c), ViT + rot90 / colour / CutMix → mean: `gvardiol_v11` 52.7 / 53.1 / 41.4 → **49.08**;
  `gvardiol_v3` 56.0 / 56.0 / 44.6 → 52.19; `none__real10` 46.2 / 43.4 / 40.4 → 43.34.
- **On a win:** every queued arm that has not started and is compatible gets the winning change added (name
  `<recipe>__<init>__<winner>-<change>`, e.g. `__rot90e5-tilt-easy8`), and its control becomes the winning run.
  The winner's own pending replicate (if any) is left as is. The edit is logged in JOURNAL with a queue backup.
- **Compatibility:** `rot90e5[-adamkeep]` needs `--param pixels` (not `dct16-lr4x`, `pyr*`); `tilt-hard` and
  `tilt-easy8` exclude each other (take the winner); `icutmix05`, `ocutmix-sc05`, `acc4u100` combine with everything.
  If both rot90 variants win, stack the better one on (a).
- **No win:** nothing changes; losers stay registered and are not called dead (user decides).

## Later arms (kept, not queued)

- Reptile-style init (old arm 1), after rotating classes is read.
- Augmentation-varied training; needs an augmentation-variant evaluator, decided when planned.
- **Pyramid parametrisation — parked, to revisit (user, 2026-11-08 22:15).** Two noise-start runs tied v11
  (`__pyr` 55.29 / 50.53, `__pyr-c2f150` 54.94 / 50.15). Not explored: (1) lr matched to the ~2.7× larger pyramid
  steps (e.g. lr ÷ 2.7), (2) real start (`hpool16k2__real20__pyr`), (3) a second seed, (4) other level sets.
  First run when revisited: pyramid + matched lr on `real20`.
  - *Modern (token) version, noted 2026-11-08 22:25:* optimise the codes of a pretrained, frozen tokenizer instead
    of pixels, so every intermediate image stays on the natural-image manifold.
    - **VAR** (Tian et al., NeurIPS 2024): multi-scale residual tokenizer, token maps 1×1 … 16×16, each scale encodes
      the residual of the coarser ones — the direct analogue of our 4/8/16/32/64 levels. Use continuous
      (pre-quantisation) latents, decode, resize to 64×64, backprop through the frozen decoder; coarse-to-fine =
      unfreeze scales one at a time.
    - **TiTok / FlexTok** (2024 / 2025): 1-D coarse-to-fine token sequences; c2f = optimise the first k tokens first.
    - Caveats: ImageNet-only checkpoints (no EuroSAT fine-tunes); VAR is 256 px with 16× downsampling (64 px → 4×4
      grid, so decode at 256 and downsample, more compute); generated single images should not count as
      composites, but confirm on the forum.

## Latent / feature-map-level distillation (user idea, 2026-11-08 22:25) — parked

Moved to `docs/NEXT_STEPS_latent_distillation.md` (prior work, first arm, checks). Queue it if the current queue runs dry
or stops producing value.

## Dropped

λ seed-42 anchor, bit-exact transform, repulsion init, raw-distribution probes, all recipe A/B (seed-42-only) runs.

## Accumulation sweep (user, 2026-11-10 10:20)

`acc4u100` formally won (panel +2.03 vs `gvardiol_v11`, F9 caveat). User: "acc should be done", but first sweep
the knob with short runs and stack the best setting on the rest of the queue.

- Screening length: 500 iterations (`it500`), noise start `gaussian_n20_s0_p0`, seed 1, plain `hpool16k2` otherwise.
  Control: `hpool16k2__noise-gauss20__it500` (no noise-start it500 run existed).
- Arms (`acc<A>u<U>` = average A independent draws per step for steps < U):
  | arm | A | U | extra draws | est. hours |
  |---|---|---|---|---|
  | `__it500` (control) | 1 | – | 0 | 1.8 |
  | `__it500-acc4u100` | 4 | 100 | 300 | 2.9 |
  | `__it500-acc2u100` | 2 | 100 | 100 | 2.2 |
  | `__it500-acc4u200` | 4 | 200 | 600 | 3.9 |
  | `__it500-acc8u100` | 8 | 100 | 700 | 4.3 |
  | `__it500-acc2u500` | 2 | 500 (whole run) | 500 | 3.6 |
- Read on all three yardsticks vs the it500 control. Panel deltas below ~3 are inside the init-draw spread (F9);
  ViT / aug deltas ≥ ~1 are meaningful at one seed.
- After the sweep: the best setting is stacked on every compatible pending arm (stacking rule), with that arm's
  control re-pointed. Real-start `it500` arms compare against `hpool16k2__real20__it500` (55.58 / 52.34 / 49.08).
- Not covered (needs code): accumulating only over heads or only over real batches; a ramp-down schedule.

## Backbone pool: ViT + ResNet-34 (user, 2026-11-10 11:00)

Why now: RN50 is the weakest column of nearly every distilled set (19–38 %, often below the undistilled 32.2 %), which
fits images steered by one ViT. The old trigger (§ gate, panel mean ≥ +2) did not fire; the per-architecture pattern
is the better reason. RN50 / ConvNeXt-T / Swin-T stay held-out judges, so the second backbone is **ResNet-34**
(torchvision IMAGENET1K_V1; not EuroSAT).

Code: `src/landcover/cnn_branch.py` + `--bpool-arch/--bpool-lr/--bpool-mix/--bpool-weight` in the distiller.
- Simulated CNN evaluator = panel recipe (AdamW wd 0.05, cosine over 5 epochs, one batch per epoch, fresh 10-way head
  per step), inner lr 1e-3 (RN50's panel lr; **assumption**, not tuned for ResNet-34).
- BatchNorm: inner training uses whole-batch statistics; the scored model uses running statistics
  r_T = 0.9^5·r_0 + Σ 0.1·0.9^(5−t)·s_t, and the outer gradient also flows through r_T into the images.
- Merge: `norm` = 0.5·ĝ_vit + 0.5·ĝ_cnn (unit-normalised), rescaled to |g_vit|; `pcgrad` = drop each gradient's
  component along the other when cos < 0, then `norm`. Every step logs `bpool_cos` and `bpool_norm_ratio`.
- Smoke (2026-11-10): hand-written reverse pass vs autograd through a full unroll (ResNet-18, 4 images, 3 steps):
  cos 1.000000, rel err 9e-4; the running-statistics path alone changes the gradient by cos 0.996 on that toy.

Queue (front): `smoke__bpool-cos` (8 steps each from v3, acc4u100 and noise; reads the ViT↔CNN gradient cosine),
then the it500 control, `__it500-bpool-r34-norm`, `__it500-bpool-r34-pcg`, then the accumulation sweep.
Read vs `hpool16k2__noise-gauss20__it500`; RN50 column first. Cost estimate ≈ 1.3× per step (unmeasured).

Backbone pool × accumulation (user, 2026-11-10 11:05): probe later. The code already composes: with `--accum A`
each of the A draws runs the ViT branches and the ResNet-34 branch and merges them before averaging, so it needs no new
code, only queue lines (e.g. `__it500-bpool-r34-norm-acc4u100`). Two variants worth separating:
(a) merge per draw, then average (what the code does); (b) average each backbone over A draws, then merge once (would
need a small change; the merge sees lower-noise gradients, so `bpool_cos` and PCGrad's conflict test become less noisy).
Not queued yet; decide after the smoke cosine and the two it500 bpool arms.

Backbone-pool weight sweep (user-agreed 2026-11-10 13:05, **not queued yet**): after `__it500-bpool-r34-norm` has its
panel numbers (~16:30). If RN50 rises and ViT holds → queue `bpool-r34-w100` (`--bpool-weight 1.0`, ResNet-only signal)
and `bpool-r34-w25` (`--bpool-weight 0.25`). If nothing moves → `w100` first (separates "CNN signal does not transfer"
from "50/50 dilutes it"). Raw ResNet gradient is 7–29× the ViT's, so "more signal" = higher w in the norm mix, not
the raw-scale `fixed` mix.
Conditional (user 2026-11-10 14:10): **only if** `__it500-bpool-r34-norm` panel beats the it500 control (47.64), queue
`hpool16k2__noise-gauss20__bpool-r34-norm` at 1000 iterations (control `gvardiol_v11`, like-for-like with acc4u100).
Reason: each net gets half the update direction, so convergence is slower (ViT sim −3.8 at step 150, gap steady).
Cost ≈ 4.1 h (1000 × 14.6 s). Proposed order: before the weight sweep.

### Matching the simulated ResNet-34 to the real one (user 2026-11-10 16:50: "match the resnet to help for real")
- Real ResNet-34 (eval_cross_arch recipe, `--archs resnet34` diagnostic) lr sweep on `none__real10`, seeds 0–2 mean:
  1e-4 26.5 · **3e-4 43.2** · 1e-3 34.1 · 3e-3 20.3 · 1e-2 10.5. The distiller used 1e-3 (RN50's panel lr) → mismatched.
- Fidelity (`scripts/bpool_fidelity.py`, 8 sets, sim = 8 draws of `CNNBranch.sim_accuracy`, real = seeds 0–2):
  Spearman(sim, real best) = **0.64 at 3e-4** vs **0.17 at 1e-3**; vs real last epoch 0.74 / 0.52.
- The 1e-3 bpool set *did* learn the net it simulated: real R34 @ 1e-3 best 39.1 vs it500 36.0 (+3.1), but at 3e-4 it is
  38.7 vs 43.4 (−4.7) and RN50 −3.9 → it fit one evaluator configuration, not ResNets in general (n = 1 set; tentative).
- Queue: `__it500-bpool-r34-lr3e4-norm` then `__it500-bpool-r34-lr3e4-w100` (the 1e-3 w100 replaced). Control `__it500`.

### DINOv2 realism prior (user 2026-11-10 17:20–17:35: "try all 3", "Yes go")
- Free check (`scripts/dino_realism.py`, `outputs/dino_realism/table.csv`): DINOv2-B/14-reg CLS distance of each scored
  set's 10 images to same-class real train images vs its scores. Noise-init sets (n = 19 panel / 17 ViT), Spearman ρ:
  nearest-neighbour distance vs panel −0.70, vs aug −0.74, vs ViT −0.84, vs RN50 −0.61; centroid / MMD ≈ −0.5.
  All sets (n = 35): −0.27 (real-init sets sit close to real by construction). **Correlational**: a badly optimised run
  may both keep noise and score low (common cause) — the arms test the causal direction.
- Provenance: DINOv2 is trained on LVD-142M (web images retrieved around curated seed sets); not EuroSAT-fine-tuned.
  EuroSAT is not among its curation seed datasets as far as known (unverified here); low but non-zero risk, recorded.
- Code: `--dino-mode nn|anchor|dist --dino-share s` (pixels only). Prior gradient rescaled every step to share s of the
  update. Smoke (6 steps, outputs/smoke_runs/dino_*): DINO loss nn 0.56→0.42, anchor 0.81→0.66, dist 1.11→0.72;
  cosine between prior and distillation gradients ≈ 0 (|·| ≤ 0.04).
- Queue: `__it500-dino-nn25`, `__it500-dino-anc25`, `__it500-dino-dist25` after the two lr3e4 bpool arms, before the
  accumulation sweep (user agreed). Control `__it500` (52.36 / 47.64 / 46.24).
