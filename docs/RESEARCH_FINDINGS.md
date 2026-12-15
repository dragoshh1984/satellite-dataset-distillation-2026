# Research findings — paper register

One entry per finding that could go into the post-challenge paper (robustness of distilled sets to unseen evaluator
seeds, architectures and augmentations). Each entry: the claim in plain words, the evidence (exact numbers, runs,
paths), caveats, status, and what would change it. The day-by-day record stays in `JOURNAL.md`; this file is the
distilled list. Add or update an entry whenever a scored experiment or diagnostic changes what we believe.

Status: **supported** (consistent across ≥ 2 independent sets or seeds) · **tentative** (one set, or inside the noise)
· **open** (question posed, test pending).

Shared setup unless stated: 10 scored images (1 per class), 64×64, evaluator = `baseline.py` recipe (5 epochs, AdamW,
batch 32), mean over evaluator seeds 0–2. Panel lrs: RN50 1e-3, ConvNeXt-T 3e-4, Swin-T 3e-4 (chosen on
`none__real10` only). ViT seed 42 = context only.

---

## F1. Classic-CNN evaluators do not benefit from ViT-distilled images; patch-stem evaluators do — supported

**Plain:** images distilled against ViT help networks that cut the image into patches (ViT, ConvNeXt, Swin) and do not
help — often hurt — networks that start with small convolution filters (VGG, ResNet-50). Batch norm is not the main
cause.

**Evidence** (mean over seeds 0–2; Δ vs the undistilled 10 real images `none__real10`):

| set | VGG-16 (no norm) | VGG-16-BN | ResNet-50 (BN) | ConvNeXt-T | Swin-T | ViT-B/16 |
|---|---|---|---|---|---|---|
| `none__real10` | 49.36 | 48.59 | 32.23 | 57.89 | 52.25 | 48.63 |
| `gvardiol_v3` (real start) | 33.70 (−15.7) | 46.84 (−1.8) | 26.81 (−5.4) | 67.42 (+9.5) | 69.21 (+17.0) | 59.16 (+10.5) |
| `gvardiol_v11` (noise start, init s0) | 24.74 (−24.6) | 34.58 (−14.0) | 29.40 (−2.8) | 61.28 (+3.4) | 62.06 (+9.8) | 55.27 (+6.6) |
| `noise-gauss20-iseed1` (init s1) | 28.30 (−21.1) | 33.14 (−15.5) | 33.70 (+1.5) | 61.42 (+3.5) | 60.92 (+8.7) | 55.16 (+6.5) |

- The no-normalisation VGG-16 loses the most, so batch norm cannot be the cause. Adding BN (VGG-16-BN) *reduces* the
  damage.
- Earlier BN diagnostic on RN50 (JOURNAL 2026-11-06 ~21:20): freezing BN to ImageNet statistics shrank the RN50
  deficit from −5.4 to −0.5 (lr changed at the same time: 1e-3 → 1e-4), but the distilled set still gained nothing on
  RN50. BN on a 10-image batch makes RN50 a noisy learner; it is a secondary effect.
- Dividing line is the stem / early processing: patchify stem (ViT 16×16, ConvNeXt and Swin 4×4) vs small-kernel conv
  stem (VGG 3×3, RN50 7×7 stride 2 + max-pool). Not attention: ConvNeXt has none and still gains.
- Noise starts are worse for classic CNNs than real starts (residual high-frequency texture).

**Caveats:** seed spread is large (VGG-16 on `gvardiol_v3`, seeds 0/1/2: 38.3 / 43.2 / 19.7). One distillation objective (ViT
heads). VGG lr chosen by a 5-point sweep on `none__real10` (3e-4 for both). Untested: does it hold for other
patch-stem CNNs, and for a ResNet with a patchify stem?

**Would change it:** a CNN with a patchify stem that does *not* gain; or a small-kernel CNN that gains once the
distillation objective includes any CNN.

**Paths:** `outputs/smoke_runs/vgg_diag/` (lr sweep + scores), `outputs/smoke_runs/bn_diag/`, `outputs/cross_arch/`.
JOURNAL 2026-11-06 ~21:20 and 2026-11-07 17:20.

**Paper relevance:** the cross-architecture gap of ViT-distilled data is a *stem* gap; report evaluators grouped by
stem type, not by "CNN vs transformer".

---

## F2. The random draw of a Gaussian-noise start does not matter — tentative (2 of 3 seeds)

**Plain:** two noise starts drawn with different seeds end at the same score.

**Evidence:** `gvardiol_v11` (init s0) ViT 55.27 · panel 50.91; `hpool16k2__noise-gauss20-iseed1` (init s1) ViT 55.16 ·
panel 52.01 (Δ −0.11 / +1.10; most of the panel gap is RN50 29.4 vs 33.7). Simulated score within ±1.1 at all 21
checkpoints.

**Pending:** `hpool16k2__noise-gauss20-iseed2` (queued) gives the 3-point spread = noise floor for every noise-start
arm.

---

## F3. Pixels never freeze; they wander around a fixed distance from the start — supported (real + noise start)

**Plain:** the images keep changing to the end, but after ~300 steps the changes go sideways and partly back and forth
instead of further away from the start.

**Evidence** (mean |Δpixel|, grey levels 0–255, 10 scored images):
- Change per 50 steps halves after the first 50 (real 12.7 → 6.8; noise 17.7 → 13.3), then falls roughly with the
  cosine lr to 0.05 at step 1000.
- Distance from start flattens by ~300 (real 17.7 → 19.2 final; noise 32.1 → 35.8).
- Net displacement step 300 → 1000: 10.7 (real) / 16.1 (noise), against a summed step-by-step path of ~38 / ~55.

**Paths:** `snapshots/motion.json` per run; "How much the images still move" on the Live tab. JOURNAL 2026-11-07 11:20.

---

## F4. Shaking a converged set (restarts, kicks) costs more than it explores — supported

**Plain:** jolting the images out of their basin loses accuracy that later steps do not win back; gentle per-step
noise is about neutral.

**Evidence** (vs the 500-step real control `hpool16k2__real20__it500`, ViT 55.58 / panel 52.34):
- Langevin noise σ 0.005 (`it500-sgld005`): −0.60 / −1.94.
- 4 warm restarts (`it500-wr4`): −6.53 / −9.04; each restart costs more as images settle.
- Restarts + N(0, 0.08²) kicks (`it500-wr4-kick08`): −6.49 / −12.07; same ViT as restarts alone, panel −3 worse.
- Continuing a finished set at full lr for 200 steps (`cont-real20__it200` probes): −6.8 to −8.2 ViT.

**Open formulations (not run):** restart peak 0.001–0.003; σ ≤ 0.001; perturbation only in the first half.

---

## F5. More (and patch-coherent) pixel movement does not raise the final simulated score — tentative (one run)

**Plain:** letting the gradient move whole patches (multi-scale pyramid) makes images move ~2.5× more and gives a big
early lead, but the simulated score converges to the pixel run's level.

**Evidence:** `hpool16k2__noise-gauss20__pyr` vs `gvardiol_v11`: simulated score +12.0 at step 50 (44.23 vs 32.27),
+1.5 at 200, level from 250, −1.4 at 950 (55.27 vs 56.62). Movement: 44.1 vs 17.7 grey levels in the first 50
steps; distance from start 60.3 vs 35.0 at step 550.

**Final (ViT):** 55.29 vs 55.27 for pixels (+0.02). VGG-16 28.95 vs 24.74, VGG-16-BN 37.46 vs 34.58 — small
gains inside the init-seed spread (iseed1: 28.30 / 33.14); classic CNNs still lose 11–20 vs undistilled real (F1).
Panel 50.53 vs 50.91 (−0.38; RN50 33.4 vs 29.4, ConvNeXt 57.7 vs 61.3, Swin 60.5 vs 62.1): the patch-stem
evaluators lose a little, the classic CNNs gain a little — same direction as F1, inside the noise.
`__gblur2` (Gaussian-blurred pixel gradient, σ 2): ViT 49.51 vs 55.27 (−5.76); sim plateau ~50 from step 450.
Panel 42.06 vs 50.91 (−8.85; RN50 20.6, ConvNeXt 54.1, Swin 51.4 — worse on every architecture, incl. the classic
CNN). Smoothing the *gradient* (same parameters) hurts everywhere; reparametrising (pyramid) does not.
**Pending:** `__dct16-lr4x` (queued).

---

## F6. The first ~100–200 steps decide most of the final image, but which pattern does not matter — supported (lock-in) / tentative (no effect on score)

**Plain:** by step 100 the images already point in the direction they will end up in; by step 200 about 60 % of the
final change is done. Later steps refine, they rarely redirect.

**Metric (per image, then mean over the 10 scored images):** with d_t = x_t − x_0 (pixels, 0–255),
- *direction lock-in* = cos(d_t, d_T): how aligned the change so far is with the final change;
- *share done* = ⟨d_t, d_T⟩ / ‖d_T‖²: fraction of the final change already made (projection).

| run | t = 50 | 100 | 200 | 300 | 500 |
|---|---|---|---|---|---|
| `gvardiol_v3` (real, pixels) cos / share | 0.47 / 0.31 | 0.59 / 0.42 | 0.73 / 0.62 | 0.82 / 0.76 | 0.93 / 0.92 |
| `gvardiol_v11` (noise, pixels) | 0.47 / 0.23 | 0.64 / 0.41 | 0.81 / 0.65 | 0.89 / 0.79 | 0.96 / 0.93 |
| `noise-gauss20__pyr` (T = 950) | 0.71 / 0.52 | 0.81 / 0.67 | 0.89 / 0.82 | 0.93 / 0.89 | 0.97 / 0.96 |

The pyramid locks in *earlier* (share 0.52 at step 50), consistent with its early lead and flat finish (F5).
Domain-agnostic background: Adam's adaptive lr has very high variance in the first updates (Liu et al., ICLR 2020,
RAdam); critical learning periods (Achille et al., ICLR 2019); primacy bias (Nikishin et al., ICML 2022). Our lr
schedule has no warmup (cosine from step 0 at full lr 0.01).

**Intervention (`__wu200`, 200-step linear lr warmup):** lock-in removed — cos / share at t = 50: 0.21 / 0.02, 100: 0.39 / 0.10,
200: 0.67 / 0.39, 300: 0.81 / 0.63, 500: 0.93 / 0.87 (vs 0.47 / 0.23, 0.64 / 0.41, 0.81 / 0.65, 0.89 / 0.79, 0.96 / 0.93 without).
Final ViT 54.98 vs 55.27 (−0.29), panel 50.73 vs 50.91 (−0.18; RN50 33.1 / ConvNeXt 57.4 / Swin 61.7) — tie on both. **So early-step dominance is real but, on this evidence, not
what limits the final score** — tentative (one run, one seed); `__pyr-c2f150` and `__acc4u100` are the other two
early-step formulations, the branch test (`__br-s*`) asks whether the early pattern is deterministic.
`__pyr-c2f150` (only 4×4 / 8×8 grids learn before step 150): ViT 54.94 vs 55.27, panel 50.15 vs 50.91 — the second
early-step formulation that ties.

**Branch test (memory graph stage 0, 2026-11-08):** 4 branches `hpool16k2__noise-gauss20__br-s2…s5` from the same noise
start, differing only in the outer seed (head draws, real batches, augmentations), stopped at step 100 of the 1000-step
schedule. `outputs/branches/noise-gauss20_stage0/summary.json`.
- They go in **different directions**: between-branch cos of the displacements 0.23 (step 10) → 0.31 (step 100); the
  branches are 1.18× as far from each other as from the start (mean |Δ| 22.8 grey levels at step 100).
- They are **equally good**: heads 0–2 at step 100: 44.61 / 44.59 / 44.60 / 44.71 (spread 0.12; `gvardiol_v11`, seed 1:
  44.5). Selection heads 1016–1023 spread 1.64, confirmation heads 1024–1031 spread 1.68, and the two disagree on the
  winner (selected `br-s2`, top on confirmation `br-s5`) — the differences between branches are evaluation noise.
- **Plain:** which early pattern a run locks into is chosen by the random draws, not by the start, and it does not
  matter — many quite different image sets are equally good. Choosing among early branches cannot raise the score.
  Together with `__wu200` and `__pyr-c2f150` (lock-in changed, score unchanged), the early steps are not the bottleneck.
- Pre-registered stage-1 rule (winner also top on confirmation, spread ≥ 1.0) **not met** → no stage-1 continuation
  (user decides on anything further). Caveat: step 100 only; the branches might separate later (untested).

---

## F7. Rotating the images during distillation makes the set robust to a rotating evaluator, and to little else — tentative (one run, step 500)

**Plain:** turning the images 90° every 5th update leaves the plain ViT score unchanged, but when the evaluator also
trains with random 90° rotations, the set loses almost nothing (−0.3) while the plain set loses 2.9. The effect is
specific: colour jitter and CutMix evaluators barely move, and the CNN/Swin panel is slightly lower.

**Evidence** (step-500 sets of the 1000-step schedule; `hpool16k2__noise-gauss20__rot90e5@500` vs `gvardiol_v11@500`;
baseline.py recipe, seeds 0–2):
- ViT plain 54.29 vs 53.83 (+0.46).
- ViT + random rot90 in the evaluator: 50.0 / 54.8 / 57.1 → 54.0 vs 48.3 / 50.9 / 53.7 → 50.9 (**+3.1, every seed
  positive: +1.7 / +3.9 / +3.4**).
- ViT + colour 52.4 vs 51.8; ViT + CutMix 40.4 vs 40.2 → unseen-aug mean 48.89 vs 47.63 (+1.26).
- Panel 49.59 vs 50.94 (−1.35; RN50 32.9 vs 28.1, ConvNeXt 57.1 vs 60.1, Swin 58.8 vs 64.7).
- Images (rotated back to the start frame) share the large layout with the unrotated run (cos of changes 0.47–0.59)
  — more alike than two runs differing only in the outer seed (0.31). Adam moments rotated with the pixels.

**Reading:** a symmetry the data already has changes texture, not layout, and buys robustness to exactly that
symmetry in the evaluator. Under the pre-registered stacking rule it is not a win (no summary number ≥ +2; panel
−1.35). My prediction (tie on the rot90 column too) was wrong.

**Caveats:** one run, one init seed, stopped at step 500; panel loss −1.35 is at the noise floor; the rot90 gain may
partly come from the evaluator applying rotations the set was trained in.

**Update 2026-11-08 (two more arms):** `__rot90e5-adamkeep@500` (pixels rotated, Adam moments not) is worse everywhere (ViT 49.67, panel 43.85, ViT+rot90 50.7 — no rotation robustness), so the gain needs a clean frame change. `__icutmix05` (CutMix inside the simulated evaluator, 1000 steps) shows the same targeted pattern: ViT+CutMix 44.2 vs 41.4 (+2.8; per seed −0.4 / +2.4 / +6.4), but ViT −1.40, panel −2.35 (Swin −7.6).

`__ocutmix-sc05` (same-class CutMix of the real scoring images) breaks the pattern the other way: worse on every yardstick, including the CutMix evaluator (ViT −2.24, panel −4.90, ViT+CutMix 40.5 vs 41.4). Mixing the *target* distribution does not transfer robustness; only changing the *simulated student's* training does (rot90 with Adam rotated, inner CutMix). **Would change it:** a replicate (init seed 1) without
the rot90-evaluator gain; or a full 1000-step run where it disappears.


## F8. Which real images score each update matters: favouring images the heads agree on helps transfer a little, favouring disputed ones hurts — tentative (one seed per arm)

**Plain:** when the real images used to score each distillation step are tilted toward ones the random heads all
classify the same way, the set transfers slightly better to other architectures; tilting toward images the heads
disagree on makes it transfer worse.

**Evidence (2026-11-09, noise init, vs `gvardiol_v11` 55.27 / 50.91 / 49.08):**
- `hpool16k2__noise-gauss20__tilt-easy8` (`--tilt easy --tilt-power 8 --tilt-mix 0.25`): ViT 55.52 (+0.25), panel 52.52
  (+1.61; RN50 +5.9, ConvNeXt −0.2, Swin −1.0), aug 49.49 (+0.41). Best noise-init arm on all three, below the +2 bar.
- `hpool16k2__noise-gauss20__tilt-hard` (`--tilt hard --tilt-mix 0.5`): ViT 54.72 (−0.55), panel 48.78 (−2.13;
  ConvNeXt −4.8, Swin −2.3), aug 48.52 (−0.56). Simulated score lagged −4 at step 150, level from step 300.

**Caveats:** one distillation seed each; the easy-tilt panel gain is carried by RN50, the noisiest panel member
(per-seed 36.7 / 42.0 / 27.3 vs 26.5 / 34.8 / 26.9). The simulated score did not separate the two arms at step 1000.

**Update 2026-11-09 23:30 — downgraded to open.** The control's own replicate (`noise-gauss20-iseed2`, same recipe, other noise draw) scores panel 48.03 vs `gvardiol_v11` 50.91 (−2.88). Both tilt deltas (+1.61, −2.13) are inside that init-draw spread, so this finding is not established by these runs.

**Would change it:** a second distillation seed of `tilt-easy8` (and of v11) — if the panel margin holds ≥ +1.5 with
ConvNeXt/Swin flat, upgrade to supported; if it collapses, the RN50 gain was seed noise.

## F9. A single distillation run cannot resolve panel differences below ~3 points — supported (one replicate pair)

**Plain:** two runs of the exact same recipe, differing only in the random noise the images start from, land 2.9 apart
on the panel mean. Any single-run panel difference smaller than that could be luck.

**Evidence (2026-11-09):** `gvardiol_v11` vs `hpool16k2__noise-gauss20-iseed2`: ViT 55.27 vs 55.19 (Δ 0.08), panel
50.91 vs 48.03 (Δ 2.88; ConvNeXt 61.3 vs 53.5, Swin 62.1 vs 58.4, RN50 29.4 vs 32.2), unseen-aug 49.08 vs 49.29 (Δ 0.21).
ViT and unseen-aug (both ViT-based) are stable across init draws; the CNN/Swin panel is not.

**Consequence:** the +2 win bar on the panel is below the init-draw noise. Panel claims need ≥ 2 distillation seeds per
arm (and per control); ViT / aug deltas ≥ 1 are already meaningful at one seed. Affects F7, F8 and every panel
comparison in the Results table.

**Would change it:** more replicates of the control (iseed3, iseed4) — if they cluster near one value, v11 or iseed2 was the
outlier and the floor is smaller.

**F9 correction (2026-11-10 10:40):** a third draw of the same control already existed, `hpool16k2__noise-gauss20-iseed1`
(2026-11-07): ViT 55.16, panel 52.01, aug 49.32. Over the three draws (v11, iseed1, iseed2): ViT 55.21 ± 0.06 (sd),
panel **50.32 ± 2.06** (range 3.98), aug 49.23 ± 0.13. Earlier text that compared arms to "the mean of v11+iseed2"
should use the three-draw mean. Re-read: `acc4u100` panel 52.94 = +2.62 (≈ 1.3 sd), `tilt-easy8` 52.52 = +2.20 —
both above the three-draw mean but inside the observed range (48.03–52.01 … 52.94 is just above its top).

## F10. The starting noise sets each image's layout; changing the loss only retextures it — supported (diagnostic, 2026-11-11)

**Plain:** every noise-start arm that shares the same starting noise ends with roughly the same picture per class. The
auxiliary losses (DINO prior, accumulation) change texture, not layout. A different starting noise gives a different
layout. The DINO prior did reach its target: DINO sees the images as 5–7× closer to real, through changes a person
cannot see.

**Evidence:** layout correlation = Pearson correlation of 8×8 block means, per image and per channel, mean-centred,
averaged over the 20 images (1 = same layout, 0 = unrelated; script in the 2026-11-11 JOURNAL entry):
- independent init draws s0 vs s1: −0.01; 1000-it finals from init s1 / s2 vs init s0: 0.06 / 0.04;
- final vs its own starting noise: 0.43–0.51;
- same init, it500 arms vs it500 control: dino-nn25 0.60, dino-anc25 0.58, dino-dist25 0.58, acc4u100 0.63,
  acc2u100 0.70; only the ResNet-only `bpool-r34-lr3e4-w100` departs (0.31);
- same init, distillation seeds 2–5 vs seed 1 at step 100: 0.63–0.66.
- DINO re-score of the final sets (DINOv2-B/14-reg, cached real train features): nearest-real cosine distance control
  0.372 → nn25 0.047 / anc25 0.052 / dist25 0.090; per-class RBF-MMD² 0.781 → 0.593 / 0.319 / 0.158; mean |Δpixel| from
  init unchanged (28.3 vs 28.2–29.1 / 255). Logged cos(g_dino, g_main) stayed within −0.01…+0.04.

**Consequence:** at a 25 % gradient share, a full-resolution DINO term finds an imperceptible, high-frequency route to
"real in DINO space", and the layout stays where the init noise put it (extends F6). To make an auxiliary loss
change what the images look like, it has to act on low frequencies or start from an init with no layout.

**Would change it:** a DINO arm restricted to low frequencies (blurred DINO gradient, or a flat init) that still
correlates ≥ 0.55 with the control's layout.

## F11. Real/noise mixed starts and a flow-matching image prior — mixes tie the real start; the prior is the first arm to lift the panel by > 3 — tentative (one run each, 500 it, 2026-11-14)

**Claim (plain):** starting from a 50/50 or 70/30 blend of real and noise images is as good as starting from real
images, no better. Optimising the images through a learned image prior (the set can only contain images the prior can
produce) lifts the other-architecture score by 3 points, but costs 1.3 on the ViT seed mean, mostly one bad seed.

**Evidence** (ViT seeds 0–2 mean / panel mean / aug mean; control `hpool16k2__real20__it500` 55.58 / 52.34 / 49.08,
noise it500 52.36 / 47.64 / 46.24):
- `mix50-gauss20__it500` 55.50 / 50.67 / 49.71; `mix70-gauss20__it500` 55.39 / 52.41 / 49.40.
- `real20__it500-flow8` 54.24 (55.93 / 56.37 / 50.42) / **55.51** (RN50 33.7, ConvNeXt 66.6, Swin 66.2) / 48.42.
  Its 8-step round trip G(G⁻¹(real20)) starts at 14.0 % sim val vs 47.8 % for real20 itself.
- Kaggle public: 0.63678 / 0.64196 / 0.63925.

**Caveats:** single distillation seed; F9 puts the panel noise floor near 3 points, so +3.17 is at the floor, not
above it. The flow arm also starts handicapped (lossy inversion), so the prior's effect and the start's are confounded.

**Would change it:** the 1000-it `hpool16k2__real20__flow8` (queued) holding panel ≥ 55.5 with ViT ≥ 57; a second
distillation seed; a flow arm with an exact start (more inversion steps) separating prior from start.

**Update 2026-11-14:** the 1000-it run at the same lr collapsed (ViT 38.95 / panel 42.40 / aug 33.52; stuck at 23–29 % while lr ≥ 0.005) — the latent path needs a lower lr on longer schedules; the 1000-it test of the claim is still open (`__lr0.5x`).

**Update 2026-11-15 (see F12):** with the optimised state moved to flow time t* = 0.5 (inversion error 0.085 → 0.023) the real-start arm gives 55.48 / 56.60 / 49.73; with a generated start it gives 59.74 / **61.63** / 53.75. The confound named above is resolved in the prior's favour: a better start through the prior lifts every yardstick.

## F12. Distilling through the flow prior from a generated start is the most robust set we have — supported (3 runs at t* = 0.5: 2 distillation seeds, 2 init draws; 500 it; updated 2026-11-16)

**Claim (plain):** draw many images from our own flow-matching prior, keep the most class-typical two per class, and
distil them through the prior (optimising its state at flow time t* = 0.5). The result beats Final B on every
robustness yardstick at half the steps — most clearly on other architectures — but not on the seed-42 leaderboard.

**Evidence** (ViT seeds 0–2 / panel RN50, ConvNeXt-T, Swin-T → mean / aug mean / seed 42 / public):
- `hpool16k2__genpool20__it500-flow8-t05`: 57.46 / 60.35 / 61.41 → **59.74**; 42.25 / 73.37 / 69.28 → **61.63**; **53.75**; 57.06 / 0.6684; 0.66950.
- real-start twin `hpool16k2__real20__it500-flow8-t05`: 55.48 / 56.60 / 49.73 / 50.62; pixel control `hpool16k2__real20__it500`: 55.58 / 52.34 / 49.08.
- `gvardiol_v4` (Final B, 1000 it): 58.79 / 53.87 / 51.92 / 68.02; `gvardiol_v3`: 59.16 / 54.48 / 52.19.
- No distillation, typical prior samples only (`genpool__flow-n4096`): 43.90 / 49.80 / 41.06 — already above ten evaluator-selected real images on the panel (47.89).
- Failed: decoded class-mean latent (flat colour) and per-class diagonal latent Gaussian (no texture); inverted latents have std 0.5–0.8, not the prior's N(0, I).

**Caveats:** one distillation seed, one draw of generated starts, 500 iterations; the panel noise floor (F9, ~3) makes
the +7.8 vs Final B clear but the ViT +0.9 noise. Selection uses ImageNet-ViT class-mean margins over `train/` only.

**Would change it:** a second genpool draw (`genpool20-s1`) and a second distillation seed landing ≥ 3 below on the
panel; a 1000-it run (lower latent lr) that does not hold the gain.

**Prior work:** GLaD (intermediate generator layer), LD3M, H-GLaD (generator-parametrised distillation); D⁴M / D³HR /
MGD³ (generative starts and prototypes); PGFM (arXiv 2602.05616, flow matching, sampling only). Not found published
(light search): a train-split-only flow prior as the parametrisation of an unrolled-evaluator distiller, the t*
choice, and generated start + distil-through-prior at 1 image per class with hard labels.

**Update 2026-11-16 — second distillation seed** (`hpool16k2__genpool20__it500-flow8-t05-s2`, same generated start, `--seed 2`): ViT seeds 0–2 60.40 / 60.77 / 59.04 → **60.07** (seed 1: 59.74); panel RN50 35.9, ConvNeXt-T 67.8, Swin-T 69.7 → **57.81** (seed 1: 61.63); aug 53.42 (53.75); seed 42 53.80 / 0.6521 (57.06). Two-seed mean: ViT 59.91, panel 59.72, aug 53.59. The ViT gain over the real-start twin (+4.4) and Final B (+1.1) replicates; the panel gain shrinks from +7.8 to +5.9 over Final B (+3.9 for this seed alone, +1.2 over the real-start twin) — seed spread 3.8 on the panel, at the F9 floor. Status stays tentative until the second init draw (`genpool20-iseed1`) lands.

**Update 2026-11-16 — flow time t* = 0.25** (`hpool16k2__genpool20__it500-flow8-t025`, same generated start, 6 Euler steps decoded): ViT seeds 0–2 54.52 / 56.62 / 53.90 → **55.01**; panel RN50 36.2, ConvNeXt-T 65.4, Swin-T 65.5 → **55.68**; aug 49.02; seed 42 48.52. Below the t* = 0.5 two-seed mean on every yardstick (−4.9 / −4.0 / −4.6), level with the real-start t* = 0.5 twin (55.48 / 56.60 / 49.73). More decoding steps = more freedom from the prior = worse transfer here; t* = 0.75 pending.

**Update 2026-11-16 — flow time t* = 0.75** (`hpool16k2__genpool20__it500-flow8-t075`, same generated start, 2 Euler steps decoded): ViT seeds 0–2 57.90 / 64.42 / 62.05 → **61.46**; panel RN50 41.6, ConvNeXt-T 74.1, Swin-T 66.4 → **60.68**; aug rot90 61.6 / color 59.9 / cutmix 49.2 → **56.88**; seed 42 55.78 / 0.6620. Best set on ViT seeds and on unseen augmentations of anything we made; panel level with t* = 0.5 (59.72 two-seed mean), +6.8 over Final B. The t* trend is monotone on ViT and aug (0.25 → 0.5 → 0.75: 55.0 → 59.9 → 61.5; 49.0 → 53.6 → 56.9): the less freedom the distiller has from the prior, the better it transfers — at 500 it, one distillation seed for 0.25/0.75. Inversion is also most exact at t* = 0.75 (round-trip MAE 0.015), so start fidelity and prior strength are confounded along t*.

**Update 2026-11-16 — second generate-then-select draw** (`hpool16k2__genpool20-iseed1__it500-flow8-t05`, pool seed 1, `outputs/init_sets/genpool_n20_s1`): ViT seeds 0–2 61.75 / 62.05 / 60.59 → **61.47**; panel RN50 41.9, ConvNeXt-T 72.1, Swin-T 72.0 → **61.97**; aug rot90 60.2 / color 57.9 / cutmix 48.2 → **55.42**; seed 42 56.37 / 0.6649.

**Summary at t* = 0.5, three runs** (init s0 / dist. seed 1, init s0 / seed 2, init s1 / seed 1): ViT 59.74 / 60.07 / 61.47 → **60.43 ± 0.9**; panel 61.63 / 57.81 / 61.97 → **60.47 ± 2.3**; aug 53.75 / 53.42 / 55.42 → **54.20 ± 1.1**. vs the real-start twin (55.48 / 56.60 / 49.73): **+4.9 / +3.9 / +4.5**, every run above it on every yardstick. vs Final B (58.79 / 53.87 / 51.92): +1.6 / +6.6 / +2.3. Status raised to supported for the ViT and aug claims and for the panel gain over Final B; the panel gain over the real-start twin (+3.9, run spread 2.3) is supported but near the F9 floor. Seed 42 is unchanged-to-lower (53.8–57.1 vs Final B 68.0): the result is a robustness result, not a leaderboard one. t* sweep (one run each off 0.5): 0.25 worse on all three, 0.75 the best ViT/aug single run (61.46 / 56.88) with panel 60.68.

## F13. Longer evaluator training: ViT rankings converge, the stem gap widens — supported for the ViT, tentative for the panel (one seed per cell, 2026-11-15)

**Claim (plain):** training the evaluator for 10–1000 steps instead of 5 lifts every set on the ViT to ~77–87 % and
shrinks the seed-42 advantage of the evaluation-aware set from 39 to ~10 points. On ResNet-50 the pixel-distilled finals
get *worse* as training gets longer, while the prior-constrained set holds ~60 % — F1 seen from the other side.

**Evidence** (best val %, seed 0; steps 5 / 10 / 100 / 200 / 500 / 1000; `outputs/eval_budget/`):
- Final A ViT s42: 83.1 / 86.3 / 87.3 / 86.9 / 87.1 / 84.8; ViT s0: 44.2 / 65.0 / 77.1 / 77.0 / 77.3 / 77.4.
- Final B ViT: 55.6 / 72.2 / 81.8 / 81.8 / 82.1 / 82.1; generated start ViT: 57.5 / 73.4 / 81.1 / 81.4 / 81.4 / 81.5.
- ResNet-50: Final A 24.2 / 32.0 / 26.9 / 23.1 / 15.8 / 17.8; Final B 30.0 / 30.2 / 23.6 / 16.5 / 16.8 / 19.0; generated start 50.5 / 62.8 / 61.0 / 60.5 / 60.1 / 56.4.
- ConvNeXt-T: A 51.1 → 79.4 (100) → 67.4; B 65.5 → 75.8; generated start 71.6 → 84.2 (100) → 82.6.
- Final A at 5 steps, first time on the robustness yardsticks: ViT seeds 0–2 45.18, panel 43.73 (RN50 23.4, ConvNeXt 52.8, Swin 55.0), aug 40.66.

**Mechanism (hypothesis):** pixel-distilled sets carry 16-px patch-grid texture the ViT exploits; patchify stems can
read it, small-kernel conv stems fit it as noise and generalise worse the longer they train. The prior cannot produce
that texture. Consistent with F1 (VGG, no-BN) — not proven.

**Caveats:** panel learning rates were tuned for 5 steps; Swin-T falls for every set at ≥ 500 and ConvNeXt-T's last
epoch is far below its best (generated start 62.5 vs 82.6 at 1000), so long-budget panel numbers are partly lr artefacts.

- **Update 2026-11-16 (ViT, 3 seeds 0/1/42 for both finals):** Final A mean 55.7 / 71.1 / 81.1 / 80.9 / 81.1 / 79.8 at 5/10/100/200/500/1000 steps; Final B 60.5 / 75.3 / 82.5 / 82.7 / 82.9 / 83.0. From 100 steps Final B leads on the mean with seed std < 1 (Final A 4–5); the seed-42 fit of Final A matters mainly at ≤ 10 steps.

## F14. Per-class swaps between finished sets do not transfer — supported (two searches, 2026-11-15)

**Claim (plain):** picking each class's image from whichever finished set is best for it gains only on the evaluator
used for the search. Evaluation-aware images are co-adapted and do not mix; robust swaps chosen by the ViT move only the ViT.

**Evidence:** greedy per-class search, real `baseline.py` retrained per trial, decisions on validation half A (sha1
parity), half B held out. Aware (seed 42, from Final A): one swap, half A +0.05, half B −0.20, public 0.79888 vs 0.79962.
Robust (seeds 0–2, from `gvardiol_v3`): five swaps, ViT 59.16 → 60.58, half B +0.88, panel 54.48 → 54.36, public 0.67295.

## F15. Validation is an almost perfect proxy for test; test-selected early stopping recovers ~0.2 pt — supported (oracle control, 2026-11-17)
- **Claim (plain):** choosing the distilled set by its test accuracy instead of its validation accuracy would have gained about 9 test images out of 4,050. Validation selection left essentially nothing on the table.
- **Evidence:** test labels recovered from public EuroSAT-RGB (99.96 % agreement on train+val; `scripts/oracle_test_labels.py`). All 3,492 saved official seed-42 evals scored on full test (`outputs/oracle_test/all_evals.csv`). Final A shipped (val-selected, iter 2000): val 83.09 / test 83.28. Best by test over all runs and snapshots: Final A iter 1050, test 83.51 (val 82.44): +0.23 pt, score +0.0012. Snapshot val/test correlation 0.998; test − val over 3,337 evals mean +0.18 pt, sd 0.59.
- **Caveats:** the +0.23 is an optimistic upper bound (max over 42 noisy snapshots); seed 42 only; snapshots every 50 steps; the evaluator's own epoch choice inside baseline.py still uses validation; ~2 test labels may be wrong.
- **Would change it:** a denser snapshot grid or using test in the distillation loss itself (a different, stronger oracle).
- **Update 2026-11-17 (stronger oracle, test in the distillation loss):** `oracle__foden-v9-acc4u200__testpool` (Final A's command, outer loss on the 4,050 test images): last step val 82.47 / test 84.62, best by test 84.69 → **+1.3–1.4 pt test over Final A (83.28), +0.010 score**; validation −0.6 vs Final A, test−val gap +2.05. So the full oracle buys ~1.4 pt, all of it test-specific fitting; the 10-image budget, not the real-image pool or selection, caps accuracy. Single distillation seed, seed 42 only.
