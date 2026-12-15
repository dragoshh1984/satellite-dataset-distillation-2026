# Distilling a land-cover dataset into 10 images: a leaderboard set and a robust set

*Team Kakapo · Data-centric Land Cover Classification Challenge 2026 (MVEO @ BMVC)*

**What we did.** We built a differentiable copy of the organisers' evaluator (`baseline.py`: ViT-B/16, 5 epochs of AdamW) and optimised the pixels of 10 images, one per class, by backpropagating through that training run (Wang et al. 2018, *Dataset Distillation*). Over three weeks and ~170 runs we ended with two final submissions:

- **Final A — evaluation-aware set** `exactcrops-view-b2048-acc4`: 83.1 % val accuracy on the official evaluator, competition score 0.7985 local, **0.7996 public**. During distillation it replays the evaluator's exact seed-42 head, crops and flips. It is fitted to that one evaluator and collapses to ~45 % under any other seed.
- **Final B — robust set** `hpool16-anchor-k4`: 68.0 % on the official evaluator (0.7232 local, **0.7256 public**), but **58.8 % averaged over three unseen evaluator seeds** (Final A: 44.6 %) and the best transfer to ConvNeXt-T and Swin-T of anything we made. It is trained against a pool of random classifier heads instead of the fixed one.

The second half of the campaign was a research study on what makes a distilled set *robust* to unseen seeds, architectures and augmentations. Main positive findings: random-head training transfers (+12 points on unseen seeds); the cross-architecture gain is a *stem* effect (patch-stem networks benefit, small-kernel CNNs do not); the first 100–200 steps fix what the images will look like, and the starting noise fixes their layout; a learned image prior is the only knob that lifted the cross-architecture panel. Main negative ones: almost everything that perturbs the optimisation (restarts, noise, blurred gradients, second students, realism priors) ties or loses.

## 1. Setup

**Task.** Score = 0.5 · test accuracy + 0.5 · (1 − ln n / ln 18 900). At n = 10 the size term is worth 0.383, so every set below is 10 images (one per class, 64×64 PNG). The full training set scores 0.494 (98.7 % accuracy, no size bonus). The evaluator is fixed: ViT-B/16 from ImageNet weights, 5 epochs of AdamW (lr 3e-5, batch 32), seed 42, RandomResizedCrop + flip augmentation.

**Method.** Our distiller is Wang et al.'s Algorithm 1 with a fixed initial network: the inner loop is a step-by-step replica of `baseline.py`'s five AdamW steps on the 10 images, including its augmentation (made differentiable); the outer loss is cross-entropy of the trained network on batches of real training images under the evaluator's eval transform; Adam on the pixels (lr 0.01), 1000–2000 outer steps. The hypergradient was checked against finite differences, and the simulator's accuracy tracks the real evaluator within ~1 point. We never touch test images. On top of the baseline we added, in order: a learned-head alignment term, an Adam-ε curriculum (ε annealed from 1e-3 to the real 1e-8, because the exact objective is nearly sign-SGD and non-smooth early on), nested distillation (20 images that contain a stand-alone 10), Siamese branches (K independent inner-loop draws per step), and the two things that define the final variants: exact-view replay and a random-head pool.

**Hardware and software.** One NVIDIA RTX 5090 (32 GB), PyTorch 2.14 / torchvision 0.29 (CUDA 13). Backpropagating through the five evaluator steps costs 1.4 s/step for the plain recipe (1000 steps ≈ 25 min), 6 s/step with the 2048-image outer batch of Final A (2000 steps ≈ 3 h 45 min), and 26 s/step with four Siamese branches for Final B (1000 steps ≈ 7 h). Scoring every set on three evaluator seeds, three other architectures and three augmentations adds roughly 1 h per set. A queue runner kept the GPU busy around the clock; ~170 distillation runs in total.

**How we worked.** The campaign was run with Claude (Anthropic's Claude Code) as the working partner throughout: it wrote and tested the distiller, simulator and evaluation scripts, kept the run queue and the 10-minute status loop going, scored every finished set on the three yardsticks, maintained the journal and findings register, and drafted this report. Research directions, the decision rules (win bars, hold-back thresholds, what to submit) and the final picks were the team's.

**Yardsticks.** Every set is reported on the **official evaluator** (seed 42; what the leaderboard sees), the **mean over evaluator seeds 0–2** (same recipe, different head init / crops / order), and a **panel of other architectures** (ResNet-50, ConvNeXt-T, Swin-T, trained with the same 5-epoch recipe at their own learning rates, mean of three seeds).

**Run names** in this report describe the recipe: `hpool16` = head pool of 16 random heads, `k4` = 4 Siamese branches, `anchor` = one branch keeps the seed-42 head, `λ0` = branch-consistency term off, `exactcrops` = replay of the evaluator's crops/flips, `view` = bit-exact resize/normalise, `b2048` = outer batch 2048, `acc4` = 4-draw gradient accumulation, `noise-gauss20` / `real20` = Gaussian-noise or real starting images (20, with the 10-image subset nested inside), `it500` = 500-step screening run.

## 2. Timeline

![Figure 1](figs/01_timeline.png)

*Figure 1. Every 10-image set we distilled, by date, with the local competition score at evaluator seed 42. Circles are Kaggle submissions (public score); stars are the two final submissions. Orange: general track; blue: evaluation-aware; green: random-head robust track.*

| when | what happened | official acc / score |
|---|---|---|
| Oct 26 | Baseline reproduction: Wang 2018 from Gaussian noise (`wang2018__noise`). Starting from each class's *most typical* real image instead (+12 pts, `wang2018__typical-real`), then the Adam-ε curriculum (+6, `typical-real__eps-curriculum`). | 42.7 / 0.597 → 61.4 / 0.690 |
| Oct 27–28 | Starting images chosen by the evaluator itself (10 candidates per class, each scored by a 5-epoch run), head-aware loss with scale 80, outer batch 512 (`headaware-s80-b512`); nested 20 ⊃ 10 distillation (`nested2to1`). Tried and dropped: distribution matching, SupCon, weight-perturbation, stratified batches, trajectory matching toward an oracle, eigen-image and LBP starts, a full-data teacher, a 200 → 20 → 10 cascade, SRe2L-style recovery. First submission `headaware-s40`: public 0.722. | 71.4 / 0.715 → 72.2 / 0.722 |
| Oct 29–31 | The tracks split. **Evaluation-aware:** replaying the evaluator's exact 50 crops/flips (`exactcrops`) jumps +10 pts in one run. **General:** Siamese branches, 4 draws per step (`siamese-k4`, public 0.7556). | 81.5 / 0.790 (aware) · 74.7 / 0.757 (general) |
| Nov 1 | **Seed sweep.** Running `baseline.py --seed 0/1/2` on every set: all of them lose 27–37 points. "General" had meant crop-general, not evaluator-general — the images were tuned to the seed-42 head that every run started from. | 74.7 → 47.6 (seeds 0–2) |
| Nov 2–5 | **Head pool** (`hpool16-k2`): each branch starts from a head drawn from 16 random seeds. +12 on unseen seeds, −24 on seed 42. Anchoring one of four branches to the seed-42 head (`hpool16-anchor-k4`, Final B) keeps most of both. Exact-view replay + outer batch 2048 gives `exactcrops-view-b2048` (public 0.7995). The hosts confirm the post-challenge study will vary seeds, architectures and augmentations — we make that the goal. | 68.0 / 0.723 · seeds 0–2 58.8 (robust); 83.2 / 0.799 (aware) |
| Nov 6–14 | **Robustness campaign**: ~45 one-knob runs on the random-head recipe, each scored on unseen seeds, the architecture panel and three unseen augmentations; findings in section 5. Last arms: a flow-matching image prior and blended real/noise starts. | see Figure 7 |

## 3. Final A — the evaluation-aware set

**Plain:** this set is built for exactly one evaluator run. It knows the evaluator's initial classifier head, the order of its training batches, and the exact crop and flip applied to every image in every epoch, and it optimises the pixels for that single trajectory.

**How much is evaluation-aware:**

- The inner loop starts from the seed-42 head (true of the whole general track too — it is the default of the fixed-init algorithm).
- `exactcrops`: the 5 × 10 RandomResizedCrop + flip draws that `baseline.py` makes with seed 42 and two data-loader workers are replayed instead of sampled (+10 pts in one step).
- `view`: the simulator's resize and normalisation are bit-exact to the evaluator's (+0.4).
- `b2048` and `acc4` (outer batch 2048; 4-draw gradient accumulation for the first 200 steps): variance reduction, not evaluation knowledge (+0.8 / +0).
- Real starting images picked by the evaluator: 10 candidates per class scored by a 5-epoch run, the best kept.

**Precise:** `exactcrops-view-b2048-acc4`, 2000 outer steps, Adam lr 0.01 on pixels, 1 image per class, seed 0. Official 83.09 % / 0.7985 (simulator = official within 0.1 throughout). Robustness: under a different data-loader worker count (different crops, same head) `exactcrops` drops from 81.5 to 42.2 %; under evaluator seeds 0–2 it averages 44.6 %; on the architecture panel 48.4 (10 undistilled real images: 47.5). So the +10 over the general track is entirely evaluator-specific, and the set is *less* robust than the general-track sets it was derived from. We submitted it because the leaderboard is seed 42; we would not call it a research result.

![Figure 2](figs/06_aware_images.png)

*Figure 2. Final A. Top: the 10 real starting images. Bottom: after 2000 steps. The images stay recognisable; the change is a high-frequency pattern tuned to one training trajectory.*

## 4. Final B — the generic / robust set

**Plain:** instead of training the simulated student from the one head the evaluator will use, every distillation step trains it from a *random* head. The images can no longer memorise a head; they have to carry class information any freshly initialised head can pick up in five epochs.

**Precise:** `hpool16-anchor-k4` = nested distillation (2 images per class, with the 1-per-class subset trained to stand alone), random crops (no replay), 4 Siamese branches per step with a symmetric-KL consistency term (λ = 1), a pool of 16 heads drawn from `baseline.py --seed 1000…1015`, branch 0 anchored to the seed-42 head, 1000 steps, real typical-image start. The 4-seed mean (42, 0, 1, 2) is 61.1 — the best of any set.

![Figure 3](figs/02_seed_gap.png)

*Figure 3. The seed-42 gap. Filled: official evaluator. Hollow: mean over evaluator seeds 0–2. Sets fitted to the fixed head lose 27–37 points on any other head; random-head training closes the gap (`hpool16-k2-λ0` is the most robust at 59.2 but only 53.0 on seed 42; the anchored Final B is the compromise we submitted).*

![Figure 4](figs/03_cross_arch.png)

*Figure 4. Other evaluators, trained from ImageNet weights with the same 5-epoch recipe. Final B gains +9 to +14 on ConvNeXt-T and Swin-T over the undistilled real images; ResNet-50 gains nothing from any distilled set.*

![Figure 5](figs/07_robust_images.png)

*Figure 5. Final B. Top: the real starting images. Bottom: after 1000 steps — stronger colour contrast and a grid-like texture at the ViT patch scale, layout unchanged.*

![Figure 6](figs/04_curves.png)

*Figure 6. Official evaluator accuracy during distillation for four milestone runs. The evaluation-aware run keeps climbing to 2000 steps; the random-head run flattens by step ~400 (its simulated unseen-head score flattens at about the same point).*

## 5. Research track: what we learned about robustness

From Nov 6 every run changed one knob of the random-head recipe and was judged on the unseen-seed mean, the panel and three unseen augmentations (rot90, colour jitter, CutMix in the evaluator). Win bar: ≥ 2 points on one yardstick without losing > 1.3 on another. Three replicates of the control (same recipe, different starting noise) put the noise floor at ±0.1 for the ViT seed mean but **±2–3 for the panel** — the panel cannot resolve single-run differences below 3 points, and most of what follows is read with that in mind.

![Figure 7](figs/05_arms.png)

*Figure 7. Robustness-campaign arms as deltas against their matching control. Grey band: replicate noise floor.*

### The first steps decide the picture: a study on pure-noise starts

**Plain:** when the images start as Gaussian noise, what they will look like is settled within the first 100–200 of 1000 steps, and *which* picture appears is set by the starting noise, not by the loss. Changing the optimiser, the parametrisation or adding an auxiliary loss changes the texture; it does not change the layout, and it does not change the score.

![Figure 8](figs/10_noise_progression.png)

*Figure 8. `hpool16k2__noise-gauss20`, four classes over the run. Fields, roads and water bodies are already in place at step 50; later steps sharpen them.*

![Figure 9](figs/12_lockin.png)

*Figure 9. Lock-in metrics (mean over the 10 images, pixels 0–255, d_t = x_t − x_0): cosine between the change so far and the final change, and the projection of the change so far onto the final change. By step 100 the direction is 0.6–0.8 aligned and by step 200 about 60 % of the final change is done. A 200-step learning-rate warmup removes the early lock-in (dotted) and the pyramid parametrisation locks in earlier (dashed); the final scores are the same (55.3 / 55.0 / 55.3).*

![Figure 10](figs/11_same_init_arms.png)

*Figure 10. Rows 2–7: six different recipes started from the* same *noise draw — plain, multi-scale pyramid, 200-step warmup, 4-draw accumulation, easy-tilted real batches, DINOv2 realism prior. Every one ends with the same picture per class (8×8 block-mean layout correlation 0.58–0.70 with the plain run). Rows 8–9: the same plain recipe from two* other *noise draws — different pictures (correlation ≈ 0.05), same score (55.3 / 55.2 / 55.2).*

**Precise:** (i) four branches from the same noise start under different random draws (head draws, real batches, augmentations), stopped at step 100, go in four different directions (between-branch cosine 0.3) and are equally good (selection-head spread 0.12 points), so choosing among early branches cannot raise the score; (ii) the DINOv2 prior at 25 % of the update made the images 5–7× closer to real *in DINO space* (nearest-real cosine distance 0.37 → 0.05) through changes a person cannot see, with the layout correlation to the control at 0.58; (iii) three noise draws of the control give ViT 55.21 ± 0.06, panel 50.3 ± 2.1. Consequence: an auxiliary loss that should change what the images look like has to act on low frequencies or on the starting point — which is why the last arms were blended real/noise starts and a generative prior.

### Positive findings

- **Random heads are the whole story on evaluator seeds.** Head pool: +12.1 on seeds 0–2 (`hpool16-k2` vs `siamese-k2`); dropping the branch-consistency term adds +2.1 (`hpool16-k2-λ0`); four branches with a seed-42 anchor recovers 68 % on the official seed while keeping 58.8 on unseen ones (Final B).
- **The cross-architecture gap is a stem gap, not a CNN-vs-transformer gap.** ViT-distilled images help every network with a patchify stem (ViT 16×16, ConvNeXt-T and Swin-T 4×4: +9 to +17 over real images) and hurt networks with a small-kernel convolutional stem (ResNet-50 −5, VGG-16 −16). Removing batch norm makes it worse, so BN is not the cause. Noise-started sets hurt classic CNNs more than real-started ones (residual high-frequency texture).
- **Real starting images matter for robustness, not only for seed 42.** Real start vs Gaussian-noise start on the same recipe: 59.2 vs 55.3 unseen seeds, 54.5 vs 50.9 panel. Pre-training the noise to cover the data (coverage init), head-agnostic pre-training, and 50/50 or 70/30 real-noise blends all land between the two or tie the real start.
- **A learned image prior is the one knob that moved the panel.** Optimising a latent z with image = G(z) of a small flow-matching model trained on the training set (`hpool16k2__real20__it500-flow8`): panel 55.5 vs 52.3 (+3.2; RN50 +3, ConvNeXt +5, Swin +2), ViT −1.3. At the noise floor and single-seed, so tentative; the 1000-step run at the same learning rate collapsed (the latent path needs a lower lr), which is the open follow-up.
- **Symmetries in the student transfer, specifically.** Rotating the images 90° every 5th step (Adam moments rotated too) leaves the plain ViT unchanged and makes the set robust to a rotating evaluator (+3.1, every seed positive); CutMix inside the simulated student does the same for a CutMix evaluator (+2.8). Each buys exactly the symmetry it trains and nothing else; mixing the real *targets* (outer CutMix) transfers nothing and hurts.
- **Gradient accumulation (4 draws per step for the first 100–200 steps)** is the best cheap change: +0.4 / +2.0 on 1000 steps, +3.1 / +4.6 on 500. Its consensus variants (AND-mask, majority vote, fresh heads per draw, neighbour draws) do not beat the plain mean.

### Negative findings

- **Shaking a converged set costs more than it explores.** Warm restarts −6.5 / −9.0; restarts + kicks −6.5 / −12.1; continuing a finished set at full lr −7 to −8; Langevin noise about neutral.
- **Smoothing the gradient hurts everywhere; reparametrising does not.** A Gaussian-blurred pixel gradient loses −5.8 / −8.9 on every architecture, including the CNNs it was meant to help. A multi-scale pyramid parametrisation moves pixels 2.5× more and leads by +12 at step 50, then converges to the same final score.
- **Auxiliary losses retexture, they do not relayout** (Figure 10). The DINOv2 realism prior ties or drops on every yardstick; a ResNet-34 trained alongside the ViT as a second student loses −2.2 / −2.4, and at full weight it destroys the set.
- **Choosing which real images score each step** (tilting batches toward images the heads agree or disagree on) gives ±2 on the panel, inside the replicate spread.

![Figure 11](figs/08_noise_flow_images.png)

*Figure 11. Top: Gaussian-noise start. Middle: the same recipe's final images — class structure appears but high-frequency texture remains, which is what classic CNNs dislike. Bottom: the flow-prior arm — every image is a point the prior can generate, smoother and more photographic, the one arm that lifted the architecture panel.*

## 6. Last day: a generative prior, longer evaluators, per-class swaps

### 6.1 The idea: distil through a flow-matching prior

**Plain:** instead of letting the distiller move every pixel freely, every image is the output of a small image generator trained on the challenge's own training images. The distiller can only move the images to places the generator can reach, so they stay looking like satellite tiles instead of drifting into a texture only the ViT can read.

**Precise:** a rectified-flow / conditional flow-matching model (velocity UNet, 11 M parameters, 40k steps on `train/` only, no external data or checkpoints) maps noise z to an image by 8 Euler steps. Image = G(state), Adam on the state, everything else is the random-head recipe of Final B's family (`hpool16k2`, 500 steps). Three versions:

* `flow8` (Nov 14): optimise the noise z itself, start = real images inverted to z. The 8-step inversion is lossy (pixel error 0.085; the start set scores 14 % in the simulator instead of 48 %).
* `flow8-t05`: optimise the flow's state at time t\* = 0.5 and decode with the last 4 steps — the flow analogue of GLaD's finding that an *intermediate* generator layer, not the input latent, balances realism and freedom. Inversion error drops 4× (0.023).
* `flow8-t05` with a **generated start**: draw 4096 samples from the prior, keep the two per class whose ImageNet-ViT features are most typical of that class (cosine to own class mean minus nearest other class mean, class means over `train/`), and distil from those.

**What is already published, and what may not be.** Distilling through a frozen generator is GLaD (StyleGAN-XL latents; best at an intermediate layer, better cross-architecture transfer), extended to latent diffusion by LD3M and to hierarchical GAN features by H-GLaD. Generative starts and prototypes are D4M, D³HR and MGD³. Flow matching for distillation has appeared once (PGFM, Feb 2026), but as guided *sampling* toward prototypes in a pretrained VAE latent space, without a bi-level distillation loop. What we have not found published (light search, not a systematic review): a flow prior trained only on the target training split and used as the parametrisation of an unrolled-evaluator distiller; choosing the optimised state by flow time t\*; and the combination generated-start + distil-through-prior in the 1-image-per-class, hard-label, fixed-ViT setting. We call it a new combination with a strong result, not a new method.

Two literature recipes did *not* transfer to one image per class: decoding the class-mean latent (D4M-style prototype) gives a flat colour patch, and sampling from a per-class Gaussian over latents (D³HR-style) gives smooth, textureless images — inverted training images do not look like the prior's N(0, I) noise (latent std 0.5–0.8), so independent per-pixel draws lose the texture. Sampling the prior's own noise and selecting afterwards works.

![Generative sets next to the two final submissions](figs/13_generative_images.png)

Figure 12. One image per class. Rows 1–2: the two final submissions (pixel distillation). Row 3: the real start. Row 4: real start distilled through the prior at t\* = 0.5. Row 5: prior samples selected by typicality, no distillation. Row 6: the best robust set — generated start distilled through the prior. Rows 7–8: the two failed latent-statistics variants. The prior-constrained rows (4–6) carry no patch-scale grid texture; the pixel-distilled finals (1–2) do.

| set | seed 42 (official) | ViT seeds 0–2 | RN50 / ConvNeXt-T / Swin-T | panel | unseen aug | public |
| --- | --- | --- | --- | --- | --- | --- |
| **generated start → through prior, t\* = 0.5** | 57.1 | **59.7** | 42.2 / 73.4 / 69.3 | **61.6** | **53.8** | 0.6695 |
| same, distillation seed 2 | 53.8 | 60.1 | 35.9 / 67.8 / 69.7 | 57.8 | 53.4 | — |
| same recipe, second draw of generated starts | 56.4 | 61.5 | 41.9 / 72.1 / 72.0 | 62.0 | 55.4 | — |
| generated start, t\* = 0.25 | 48.5 | 55.0 | 36.2 / 65.4 / 65.5 | 55.7 | 49.0 | — |
| generated start, t\* = 0.75 | 55.8 | 61.5 | 41.6 / 74.1 / 66.4 | 60.7 | 56.9 | — |
| real start → through prior, t\* = 0.5 | 50.6 | 55.5 | 38.2 / 65.4 / 66.2 | 56.6 | 49.7 | 0.6390 |
| real start → through prior, t\* = 0 (Nov 14) | 50.2 | 54.2 | 33.7 / 66.6 / 66.2 | 55.5 | 48.4 | 0.6393 |
| prior samples, selected, no distillation | 36.5 | 43.9 | 29.0 / 60.4 / 60.1 | 49.8 | 41.1 | 0.5617 |
| pixels, real start, same 500 steps (control) | 50.0 | 55.6 | 30.5 / 62.0 / 64.5 | 52.3 | 49.1 | — |
| Final B (robust, 1000 steps) | 68.0 | 58.8 | 28.5 / 66.9 / 66.3 | 53.9 | 51.9 | 0.7256 |
| Final A (evaluation-aware) | **83.1** | 45.2 | 23.4 / 52.8 / 55.0 | 43.7 | 40.7 | **0.7996** |
| 10 undistilled real images (evaluator-selected) | — | — | 33.8 / 57.5 / 52.4 | 47.9 | 43.9 | — |

**Reading.** Against its real-start twin the generated start adds +4.3 on ViT seeds, +5.0 on the panel and +4.0 under unseen augmentations; against Final B +0.9 / +7.8 / +1.8 at half the distillation steps — a win under our bar on all three yardsticks. It does not help on the seed-42 leaderboard. Even with no distillation at all, typical prior samples beat ten selected real images on the panel (49.8 vs 47.9). Final A, scored on the robustness yardsticks for the first time here, is the worst set in the table outside seed 42. These were single runs at submission time. **Confirmed after the deadline.** Three runs at t* = 0.5 (two distillation seeds, two independent draws of generated starts) give ViT seeds 60.4 ± 0.9, panel 60.5 ± 2.3, unseen aug 54.2 ± 1.1: +4.9 / +3.9 / +4.5 over the real-start twin with every run above it on every yardstick, and +1.6 / +6.6 / +2.3 over Final B. Along the flow time, t* = 0.25 (more decoding steps, more freedom from the prior) loses 4–5 points everywhere and t* = 0.75 is the best single run on ViT seeds and augmentations (61.5 / 56.9) — the closer the optimised state is to the image end, the better the set transfers. Later t* also inverts the start more exactly, so the two effects are not separated.

### 6.2 Training the evaluator longer than 5 steps

**Plain:** the official evaluator trains for only 5 steps. If a later study trains longer, rankings can change. We retrained every evaluator for 10, 100, 200, 500 and 1000 steps (cosine schedule over the whole run, one optimiser step per epoch at 10 images) on the three sets that matter.

![accuracy vs evaluator training steps, four backbones](figs/14_eval_budget.png)

Figure 13. Best validation accuracy (seed 0; ~20 validation checks per run) against evaluator training steps. Dotted line: the official 5 steps. Dashed blue: Final A at the seed it was fitted to.

| set · evaluator | 5 | 10 | 100 | 200 | 500 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| Final A · ViT seed 42 | 83.1 | 86.3 | 87.3 | 86.9 | 87.1 | 84.8 |
| Final A · ViT seed 0 | 44.2 | 65.0 | 77.1 | 77.0 | 77.3 | 77.4 |
| Final B · ViT | 55.6 | 72.2 | 81.8 | 81.8 | 82.1 | 82.1 |
| generated start · ViT | 57.5 | 73.4 | 81.1 | 81.4 | 81.4 | 81.5 |
| Final A · ResNet-50 | 24.2 | 32.0 | 26.9 | 23.1 | 15.8 | 17.8 |
| Final B · ResNet-50 | 30.0 | 30.2 | 23.6 | 16.5 | 16.8 | 19.0 |
| generated start · ResNet-50 | 50.5 | 62.8 | 61.0 | 60.5 | 60.1 | 56.4 |
| Final A · ConvNeXt-T | 51.1 | 67.2 | 79.4 | 77.6 | 76.0 | 67.4 |
| Final B · ConvNeXt-T | 65.5 | 70.8 | 72.7 | 74.3 | 74.9 | 75.8 |
| generated start · ConvNeXt-T | 71.6 | 77.5 | 84.2 | 83.8 | 83.8 | 82.6 |
| Final A · Swin-T | 58.2 | 61.7 | 76.1 | 76.7 | 70.0 | 56.1 |
| Final B · Swin-T | 61.7 | 77.0 | 75.3 | 66.2 | 62.7 | 49.4 |
| generated start · Swin-T | 67.3 | 75.6 | 72.3 | 77.2 | 65.6 | 64.7 |

**Three evaluator seeds on the ViT (added after the deadline).** The two submitted sets re-run at seeds 1 and 42 (Final B) and seed 1 (Final A), so both have seeds 0, 1 and the official 42 at every budget:

| ViT-B/16 · set · seed | 5 | 10 | 100 | 200 | 500 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| Final A · seed 0 | 44.2 | 65.0 | 77.1 | 77.0 | 77.3 | 77.4 |
| Final A · seed 1 | 39.7 | 62.0 | 78.9 | 78.8 | 79.0 | 77.3 |
| Final A · seed 42 (official) | 83.1 | 86.3 | 87.3 | 86.9 | 87.1 | 84.8 |
| **Final A · mean** | **55.7** | **71.1** | **81.1** | **80.9** | **81.1** | **79.8** |
| Final B · seed 0 | 55.6 | 72.2 | 81.8 | 81.8 | 82.1 | 82.1 |
| Final B · seed 1 | 57.9 | 72.5 | 83.5 | 83.7 | 83.8 | 83.8 |
| Final B · seed 42 (official) | 68.0 | 81.3 | 82.2 | 82.6 | 82.8 | 83.0 |
| **Final B · mean** | **60.5** | **75.3** | **82.5** | **82.7** | **82.9** | **83.0** |

Final A's lead exists only at short budgets and only because of seed 42: at 5 steps it is 83.1 on seed 42 against 42 on seeds 0–1, at 100 steps the spread is down to 77–87, and from 100 steps on Final B is ahead on the three-seed mean (82.5–83.0 vs 79.8–81.1) with a spread under 2 points across seeds. Final B at seed 42 gains 13 points from 5 to 10 steps and is then flat. Std over the three seeds: Final A 23.9 at 5 steps, 4–5 from 100 on; Final B 6.6 at 5 steps, under 1 from 100 on.

* Five steps exaggerate the differences on the ViT. All three sets climb 25–33 points by 100 steps and plateau; Final B and the generated start meet at ~81–82 %. Final A's gap between its own seed and an unseen one shrinks from 39 points at 5 steps to ~10 from 100 steps on: the fitted head matters most when the evaluator barely moves away from it.
* The stem effect gets sharper, not weaker. This is the patch-stem finding of section 5 seen from the other side. Pixel-distilled sets, Final A and Final B, are optimised through a ViT with a 16-pixel patchify stem and carry a grid-like texture at that scale (Figure 5). Networks with a patchify stem can read it (ConvNeXt-T, Swin-T, the ViT); ResNet-50, with a small-kernel convolutional stem, cannot — and the longer it trains on these images, the worse it gets (Final B 30 → 17 %, Final A 32 → 16 %), the signature of fitting a texture that does not generalise to real images. The generated-start set cannot carry that texture, because every image must be a point the prior can produce, and it holds ~60 % on ResNet-50 at every budget. Our best explanation, consistent with the earlier VGG-16 and no-batch-norm results; not a proof.
* The generated start leads on every backbone except where all sets tie. ConvNeXt-T 84 vs 75 (Final B) and 79 (Final A); ViT tie.
* Long-budget panel numbers are partly a learning-rate artefact. The panel's learning rates (ResNet-50 1e-3, ConvNeXt-T and Swin-T 3e-4) were tuned for 5 steps; at 500–1000 steps Swin-T falls for every set and ConvNeXt-T's final-epoch accuracy drops far below its best (e.g. generated start 62.5 last vs 82.6 best at 1000). ViT at its own 3e-5 is stable. One seed per cell; differences under ~3 points are noise.

### 6.3 Per-class swaps between finished sets

**Plain:** could we beat each final by taking each class's image from whichever finished set is best for that class? No.

**Precise:** greedy coordinate search, one class at a time, the real evaluator retrained for every candidate (61 trials on the evaluation-aware track at seed 42, ~50 on the robust track at seeds 0–2). Swaps were accepted on one half of the validation set (split by file hash) and reported on the other half. Evaluation-aware (from Final A, pool of six sibling sets): one swap accepted (+1 image on half A, −4 on half B); public 0.7989 vs 0.7996 — the images are co-adapted to one training trajectory and do not mix. Robust (from `hpool16k2`-1000, pool of five sets): five swaps; ViT seeds 60.6 (+1.4) but only +0.9 on the held-out half and **panel 54.4, unchanged**; public 0.6730. Selecting by the ViT moved only the ViT.

### 6.4 Submissions on the last day

| set | local (seed 42) | public |
| --- | --- | --- |
| real start → through prior, t\* = 0.5 | 0.6362 | 0.6390 |
| prior samples, selected, no distillation | 0.5657 | 0.5617 |
| per-class swap, evaluation-aware | 0.7989 | 0.7989 |
| per-class swap, robust | 0.6670 | 0.6730 |
| generated start → through prior, t\* = 0.5 | 0.6684 | 0.6695 |
| random heads, real start, 4-draw accumulation (`hpool16k2__real20__acc4u200`) | 0.6425 | 0.6464 |
| random heads, noise start, 4-draw accumulation (`hpool16k2__noise-gauss20__acc4u100`) | 0.6391 | 0.6441 |
| evaluation-aware sibling `foden_v7` | 0.7952 | 0.7985 |
| Final A, contrast × 0.95 | 0.7988 | **0.8000** |
| Final B, contrast × 0.95 | 0.7237 | **0.7260** |

**Last hour: training-time "TTA".** The evaluator's test pipeline is fixed, so a test-time augmentation can only be baked into the ten training images; composites of several images are banned, so each variant applied one single-image transform to all ten (24 variants, real evaluator per variant). Final A breaks under anything that moves pixels — zoom 90 % 43 %, flips 50–52 %, blending with its own mirror 68 %, blur 79 %, against 83.0 untouched — the same co-adaptation to the exact crop grid seen in section 3; mild tone changes stay within ±0.5. Final B tolerates flips (58.1 vs 58.8 on seeds 0–2) but loses 4–5 points to sharpening or zoom. The best variant on both tracks was a 5 % contrast reduction (+0.13 at seed 42; +0.39 on seeds 0–2), and its public scores were +0.0004 / +0.0005 — one test image, inside the noise. We report it as a null: no single-image transform helped either set.

The final picks stay Final A for the leaderboard and Final B as the robust submission; the generated-start set is the one we would put forward for the post-challenge robustness study.

### 6.5 Oracle control after the deadline: what test labels would have bought

**Plain:** after the deadline we recovered the test labels and asked how much better Final A could have been if we had been allowed to use them. Choosing the snapshot by test instead of validation gains 0.2 points. Distilling against the test images themselves, same recipe, gains 1.3–1.4 points on test, and nothing on validation. The ten-image limit, not the choice of real images, is what caps the score.

| set | step | validation | test | score (test) |
| --- | --- | --- | --- | --- |
| Final A as shipped (train pool, chosen by validation) | 2000 | 83.09 | 83.28 | 0.7995 |
| Final A, best snapshot chosen by test | 1050 | 82.44 | 83.51 | 0.8006 |
| Oracle: train against test, last step | 2000 | 82.47 | 84.62 | 0.8062 |
| Oracle: train against test, best snapshot by test | 1750 | 82.15 | 84.69 | 0.8065 |

**Precise:** test labels recovered by matching every competition image to public EuroSAT-RGB after per-image standardisation (the hosts shifted brightness/contrast and added mild noise); 99.96 % agreement on train+val, so ≈ 2 test labels may be wrong. Every saved official seed-42 evaluation (3,492 across 189 runs) was rescored on the full test set; Final A's full-test score, 0.7995, matches its public 0.79962. The oracle run is Final A's exact command with the outer loss scored on the 4,050 test images (`--real-pool test-oracle`) instead of train. Val/test correlation over Final A's snapshots is 0.998; from step 1000 on, the oracle run is +1.04 on test and −0.67 on validation against Final A at the same step, and its test−validation gap is +2.05 (Final A ≈ +0.2): it fits the test images rather than the task. Single distillation seed, seed-42 evaluator only.

## 7. What we would do next

- Replicate t* = 0.75, the best single run, and separate start fidelity from prior strength along t*; run the generated-start recipe at 1000 steps, Final B's budget.
- A class-conditional prior, and a prior in a learned latent space instead of pixels; guided sampling with the distillation gradient (IGD-style) as the sampling-side alternative.
- Re-tune the panel learning rates per training budget before reading long-budget cross-architecture numbers.
- Put a small-kernel CNN in the head pool, not as a second student but as one of the heads the images must satisfy, to test whether the stem gap can be closed from the objective side.
- Two distillation seeds per arm for every panel claim; the panel's noise floor made single runs uninformative below 3 points.

## 8. Reproducibility

Every run's config, official evaluator history, per-seed eval histories and panel scores are versioned in our repository (`outputs/runs/<name>/config.json`, `official.jsonl`, `eval_seed*/history.json`, `outputs/cross_arch/`); the day-by-day log is `docs/JOURNAL.md`, the findings register with evidence and caveats is `docs/RESEARCH_FINDINGS.md`. The evaluator was vendored verbatim and never edited; no external copies of the source satellite dataset and no checkpoints fine-tuned on it were used.

## 9. References we built on

Papers we took a method or an idea from and ran (not background reading).

1. Wang, Zhu, Torralba, Efros. **Dataset Distillation**, 2018 (arXiv 1811.10959). The core algorithm: unroll the student's training and backpropagate into the pixels; fixed-initialisation variant.
2. Hacohen, Dekel, Weinshall. **Active Learning on a Budget: Opposite Strategies Suit High and Low Budgets**, ICML 2022 (arXiv 2202.02794). TypiClust typicality — our "most typical real image per class" starting point (+12 points over a noise start).
3. Cazenavette, Wang, Torralba, Efros, Zhu. **Dataset Distillation by Matching Training Trajectories**, CVPR 2022 (arXiv 2203.11932). Trajectory-matching arms toward a full-data oracle (tried, no gain under the fixed 5-step evaluator).
4. Zhao, Bilen. **Dataset Condensation with Distribution Matching**, WACV 2023 (arXiv 2110.04181). Distribution-matching term (tried, dropped).
5. Zhang et al. **Accelerating Dataset Distillation via Model Augmentation**, CVPR 2023 (arXiv 2212.06152). Weight-perturbation of the student (tried, dropped; later reused as a consensus variant).
6. Liu, Du. **The Evolution of Dataset Distillation**, 2025 (arXiv 2502.05673). Survey from which the Oct 27 plug-in round (DM, SupCon, model augmentation, stratification) was drawn.
7. Yin, Xiao, Shen. **Squeeze, Recover and Relabel (SRe2L)**, NeurIPS 2023 (arXiv 2306.13092), and Sun et al. **On the Diversity and Realism of Distilled Dataset (RDED)**, CVPR 2024 (arXiv 2312.03526), together with **Hard Truths about Soft Labels** (CVPR 2026). Run as published and adapted; with hard labels neither beat our unrolled recipe, and RDED-style confident-crop selection became one of our coreset starts.
8. Lipman et al. **Flow Matching for Generative Modeling**, ICLR 2023 (arXiv 2210.02747); Liu, Gong, Liu. **Flow Straight and Fast (Rectified Flow)**, ICLR 2023 (arXiv 2209.03003). The image prior of the `flow8` arms: a velocity UNet trained on the training set, images optimised as G(z).
9. Yun et al. **CutMix**, ICCV 2019 (arXiv 1905.04899). Inner-student and outer-target CutMix arms, and the CutMix evaluator in the unseen-augmentation yardstick.
10. Yu et al. **Gradient Surgery for Multi-Task Learning (PCGrad)**, NeurIPS 2020 (arXiv 2001.06782). Conflict projection when merging the ViT and ResNet-34 student gradients.
11. Parascandolo et al. **Learning Explanations that are Hard to Vary (AND-mask)**, ICLR 2021 (arXiv 2009.00329); Bernstein et al. **signSGD with Majority Vote**, ICLR 2019 (arXiv 1810.05291); Chaubard et al. **Gradient Agreement Filtering**, 2024 (arXiv 2412.18052); Wang, He. **Variance Tuning (VMI-FGSM)**, CVPR 2021 (arXiv 2103.15571). The gradient-consensus variants of accumulation (none beat the plain mean).
12. Welling, Teh. **Bayesian Learning via Stochastic Gradient Langevin Dynamics**, ICML 2011. The Langevin-noise arm. Loshchilov, Hutter. **SGDR**, ICLR 2017 (arXiv 1608.03983). The warm-restart arm.
13. Liu et al. **On the Variance of the Adaptive Learning Rate and Beyond (RAdam)**, ICLR 2020 (arXiv 1908.03265). Motivated the early-step lock-in study, the warmup arm and the RAdam arm.
14. LeJEPA / SIGReg (2025). Isotropic-Gaussian regulariser on student features, tried as a class and real-feature target (null).
15. Cazenavette et al. **Generalizing Dataset Distillation via Deep Generative Prior (GLaD)**, CVPR 2023 (arXiv 2305.01649). Distil through a frozen generator; optimise an intermediate layer — our t* = 0.5 state.
16. Moser et al. **Latent Dataset Distillation with Diffusion Models (LD3M)**, 2024; Zhong et al. **Hierarchical Features Matter (H-GLaD)**, 2024.
17. Su et al. **D⁴M**, CVPR 2024 (arXiv 2407.15138); Zhao et al. **D³HR**, ICML 2025 (arXiv 2505.18399); **MGD³**, ICML 2025 (arXiv 2505.18963). Class-prototype / latent-statistics generation (failed at one image per class) and the generate-then-select start.
18. **Path-Guided Flow Matching for Dataset Distillation (PGFM)**, 2026 (arXiv 2602.05616). Closest flow-matching work: guided sampling, no distillation loop.
