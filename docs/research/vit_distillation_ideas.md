# ViT-oriented distillation ideas for the 5-step evaluator

Research pass, 2026-10-29. Literature and mechanisms only: no GPU was used and no code was changed.
Every arXiv id below was checked against the arXiv API on 2026-10-29. Where I looked for something
and did not find it, the text says "not found".
Scope: the **general track** (random augmentation, fixed seed-42 init). Nothing here builds on the
exact-crop replay (`foden*`). Where that track is mentioned, it is only to read a mechanism off it.

---

## 0. The plain version first

**The plain version.** Our 10 images can already steer ViT-B/16 to about 81% when the training
crops are known in advance (`foden`, 81.5%). With random crops they reach 72%. A random linear
probe that 5 steps can reach (the box oracle) scores 80%. So **10 images × 5 steps have enough
capacity**. Neither the image count nor the outer-loss target is what holds the general track
back. The biggest loss comes from the images being fragile to *which* crops and flips the evaluator
happens to draw. Most of the ViT knowledge-distillation literature (DeiT tokens, TinyViT logits,
MaskedKD) solves a different problem: a student that is short of signal. Our student is short of
**control**: 5 sign-like steps, chosen by crops we don't know in advance. So the strongest ideas
borrowed from Siamese / self-distillation are about **invariance across augmentation draws**
(paired unrolls, consistency, multi-draw averaging), not about better targets.

**The precise version.**
- Reachability. With AdamW at lr 3e-5 on a per-epoch cosine (3.00, 2.71, 1.96, 1.04, 0.29 ×1e-5), each weight moves at most B = Σ lr_t = 9.0e-5. Adam's first step is exactly lr·sign(g₁) after bias correction (m̂₁/√v̂₁ = g₁/|g₁|), whatever the gradient's size ([Balles & Hennig, 1705.07774](https://arxiv.org/abs/1705.07774) treat Adam as sign descent scaled by a variance factor). So every weight with a nonzero gradient moves a full lr₁ on step 1. Our only lever is each weight's **sign pattern, and how consistent it stays over the 5 steps**. `odegaard_v3`: 46% of weights end at the box edge. Box oracle: 90.5%.
- The head is effectively frozen and random. `nn.Linear(768, 10)` default init is U(±1/√768 = ±0.036), so mean |w| ≈ 0.018. B / mean|w| ≈ **0.5%**. All learning therefore has to rotate the backbone's CLS feature toward fixed random rows w_c. That is the "fixed classifier" regime ([Hoffer et al., 1801.04540](https://arxiv.org/abs/1801.04540)), and it explains why the head-align cosine term was the big win. It also connects to LP-FT's point that a random head distorts features during full fine-tuning ([Kumar et al., 2202.10054](https://arxiv.org/abs/2202.10054)).
- Three reference points tell the capacity, target and augmentation effects apart:

  | reference | val acc | what it holds fixed |
  |---|---|---|
  | 5 Adam steps on the full real gradient (`oracle_steps.py`) | 65.9% | real signal, real path |
  | general distilled set, `odegaard_v3` (3 seeds 71.85 ± 0.35) | 72.2% | random crops |
  | box oracle (any θ with \|Δθ\| ≤ B, random-crop CE) | 80.1% | no path constraint |
  | exact-crop distilled set, `foden` | 81.5% | known crops; collapses to 42.2% with other crops |

  Teacher targets (`yamal`, `yamal_v2`), distribution matching, SupCon and separation were all neutral, so the outer *target* is not the cap. `foden` shows that 10 images can encode a trajectory above the box oracle. The general-track gap of about 9.5 points sits between "known draw" and "unknown draw". **Hypothesis, unmeasured:** most of it is augmentation variance, in two places. (i) The hypergradient is noisy, because each outer step uses one inner draw. (ii) The images' induced update loses sign consistency across steps when crops change. Diagnostics D1–D2 below test this before anything is built.

---

## 1. Ranked directions

Priors: low ≈ <25%, med ≈ 25–50%, high ≈ >50% chance of beating the 3-seed mean 71.85 by more than 2× its s.d. (≥ +0.7 pts) on 3 seeds.
Code sizes are rough estimates against `scripts/distill_dd2018.py` / `src/landcover/dd2018.py`.

### Diagnostics first (no training, about 30 min GPU in total; they decide the order of 1–3)

**D1. Spread over crop draws, broken down by augmentation component.** Use the simulator (the
evaluator replica is exact to 0.29/255 with known crops). Re-train from θ₀ on `odegaard_v3`'s 10
images under 16 random crop/flip draws, with the head seed fixed at 42. Run three conditions:
(a) crops and flips both random; (b) flips only (full-image crop); (c) crops only (no flips). Log
the mean, s.d., min and max of val acc, and where the official seed-42 draw ranks.
- If s.d.(a) ≳ 1.5 pts, or the mean is well below 72.2, draw variance is real. Then directions 1–2 lead.
- If (b) carries most of the spread → direction 2 (flip symmetry). If (c) does → crop robustness (direction 1 only).
- Also shows whether 72.2 is a typical draw or a lucky one. That matters for any "general SOTA" claim, which the user wants scored under other seeds anyway.

**D2. Where the hypergradient noise comes from.** Fix `odegaard_v3`'s images. Compute the pixel
hypergradient (i) 8× with the same real outer batch and 8 different inner aug draws, and (ii) 8×
with one inner draw and 8 different real batches of 512. Compare the trace of each covariance (or
the mean pairwise cosine). Outer batch 512→2048 gave only +0.2, so real-batch noise is already
small. If (i) ≫ (ii), multi-draw averaging (direction 1) is the cheap fix.

**D3. Which parameter groups carry the 5-step gain, and is it linear?** Take Δ = θ₅ − θ₀ from the
`odegaard_v3` simulator. Score θ₀ + M⊙Δ for masks M = {head, final LN, all LN, biases, qkv, attn-out,
MLP fc1, MLP fc2, patch-embed + pos + cls, blocks 0–3 / 4–7 / 8–11}, and the complements. Then
compare f(θ₀+Δ) with f(θ₀) + J·Δ (one JVP over val) to check linearity. Literature: BitFit
([2106.10199](https://arxiv.org/abs/2106.10199)) and LN tuning
([2312.11420](https://arxiv.org/abs/2312.11420)) show that biases or LN alone can carry much of a
fine-tune. Surgical fine-tuning ([2210.11466](https://arxiv.org/abs/2210.11466)) shows that which
block group to tune depends on the shift. Not found: any paper that measures which ViT parameters
matter in the *first few* fine-tuning steps. Mechanism worth checking: under an ℓ∞ budget, a layer's
output change is bounded by B·‖input activation‖₁ (the dual norm). Layers with wide fan-in (fc2,
fan-in 3072) or with massive-activation channels ([2402.17762](https://arxiv.org/abs/2402.17762);
high-norm tokens in ViTs, [2309.16588](https://arxiv.org/abs/2309.16588)) should therefore carry the
gain, and head/LN-bias deltas should be negligible. This tells directions 3 and 5 which layers to
target. If the linearity check holds (val logit error from linearising < 5%), the eNTK/SignGD-kernel
view of fine-tuning ([Malladi et al., 2210.05643](https://arxiv.org/abs/2210.05643), which derives
an Adam→SignGD kernel) applies here exactly, and Δθ's effect splits additively across groups.

---

### 1. Siamese trajectories: paired inner unrolls with a consistency term (multi-draw EOT) — prior **med**

- **What.** Each outer step runs K = 2 inner unrolls from the same θ₀ and the same images, with independent crop/flip draws A and B. Outer loss = ½(L(θ₅ᴬ) + L(θ₅ᴮ)) + λ·sym-KL(softmax f_{θ₅ᴬ}(x), softmax f_{θ₅ᴮ}(x)) on the same real outer batch x. L is the current CE + head-align. Options: λ ∈ {0, 0.5, 1}. λ = 0 is plain 2-draw expectation over transformation (EOT); λ > 0 adds the Siamese consistency. A risk-averse variant uses max(L_A, L_B) in place of the mean (2-sample CVaR). Antithetic draws are another option: B = the flips of A complemented, with crops independent.
- **Why (mechanism).** The score is one draw of a random training process, and the set has to work for any draw. We optimise E_draw[acc] with one sample per outer step. That gives a high-variance hypergradient and lets the images exploit draw-specific coincidences that don't carry over. `foden`'s collapse to 42% under other crops is the extreme case. The consistency term directly penalises how much θ₅ depends on the draw. It is BYOL/SimSiam/DINO's invariance objective ([2006.07733](https://arxiv.org/abs/2006.07733), [2011.10566](https://arxiv.org/abs/2011.10566), [2104.14294](https://arxiv.org/abs/2104.14294)), moved from "two views of an image through one network" to "two training runs on one dataset, evaluated on the same real image". This is the most direct reading of "Siamese" for our problem. The collapse-prevention machinery those papers need (predictor, stop-grad, centering) is unnecessary here, because the CE term anchors both branches.
- **Evidence.**
  - [Athalye et al., 1707.07397](https://arxiv.org/abs/1707.07397) (EOT): inputs that survive a transformation distribution have to be optimised in expectation over it; single-transform optimisation does not transfer.
  - [Cazenavette et al., 2511.16674](https://arxiv.org/abs/2511.16674) (linear gradient matching on ViT-B backbones, 1 img/class): **augmentation is their largest ablation**. Without it, same-model accuracy drops 87.2 → 68.6 and cross-model 77.8 → 33.3. They use 10 augmented copies per step (3 on ImageNet-1k).
  - [DSA, Zhao & Bilen, 2102.08259](https://arxiv.org/abs/2102.08259): differentiable Siamese augmentation, the original "same augmentation on both branches" idea in dataset distillation. Our analog is "different draws, matched outcomes".
- **Plug-in.** Inner loop run twice (or batched on a draw axis), plus one extra loss line. About 40–60 lines. Cost 2× per step. Memory is fine if the unrolls run sequentially with backward per branch.
- **Cheapest falsifier.** Gate on D1/D2 first. If D2 shows aug noise ≤ real-batch noise and D1 s.d. < 1 pt, skip this direction. Otherwise run λ = 0 (K = 2) and λ = 1 at 1000 iters on the `odegaard_v3` recipe, seeds 0 and 1, and add seed 2 if the first two agree. Score them on the official seed-42 eval **and** on the D1 16-draw harness (mean and min).
- **Predicted delta.** +1.0 to +2.5 pts official val (3-seed mean). Larger in the 16-draw mean, and the 16-draw s.d. should fall by ≥ 30%. Out of scope: this cannot reach `foden` levels, since that needs a known draw.
- **Risk.** Any gain on official val may be smaller than the robustness gain, because the seed-42 draw could be a favourable one. Watch for consistency at λ = 1 over-regularising: both models agreeing on wrong answers. Check by logging the agreement rate against accuracy.

### 2. Flip-symmetric image parametrisation — prior **med-low** — rule check needed

- **What.** Parametrise each image as x = sym(p) = ¼(p + h(p) + v(p) + hv(p)), where h and v are the horizontal and vertical mirror maps, starting from sym(real start). The evaluator's h/v flips then do nothing. Variant: horizontal symmetry only.
- **Why.** Each image-step draws 2 flip bits, so there are 50 × 2 random bits per evaluation. Flips can reverse which way an image's gradient pushes non-flip-equivariant weights: pos-embed, and patch-embed kernels that are not mirror-symmetric. That lowers sign consistency across the 5 steps, which is exactly what determines how many weights reach the box edge (46% vs the oracle's 90.5%). Exact invariance removes this source of variance for free. Crops still vary. With scale ≥ 0.75 and aspect ratio in [3/4, 4/3], a central ≈ 32–47 px of the 64 px tile is always visible.
- **Evidence.** No dataset-distillation paper found that uses symmetry to remove augmentation variance (not found). Closest analog: invariance by construction in equivariant nets. Land-cover tiles have no canonical orientation, so the class content survives mirroring.
- **Plug-in.** About 10 lines (a `--param sym` branch next to `lowres`). Zero extra compute.
- **Cheapest falsifier.** Two parts. First, D1 condition (b) vs (c): if flips contribute < 25% of the draw variance, deprioritise. Second, one 1000-iter run on the `odegaard_v3` recipe, seed 0, against seed 0 of the base (71.48).
- **Predicted delta.** +0.5 to +1.5. Could be negative: the images lose 3/4 of their free pixels, and the mirror seams create artificial structure.
- **Risk / rule.** A 4-way mirrored single image is not a composite of *several* training images, but it looks grid-like. Ask the host before submitting such a set (same caveat as the eigen class-mean start).

### 3. Function-space and token-level matching to the reachable box oracle ("manifold" KD) — prior **low-med**

- **What.** An outer term that matches θ₅ to the box oracle θ* (80.1%, random crops, reachable by construction) **in function space** on the real outer batch: τ²·KL(f_{θ*}(x)/τ ‖ f_{θ₅}(x)/τ). Optionally add patch-relation matching on the 1–2 blocks that D3 flags: ‖R_{θ₅}(x) − R_{θ*}(x)‖² with R = normalised token Gram matrix (197×197), following manifold distillation. θ*'s outputs can be cached per real image and augmentation key, TinyViT-style stored logits ([2207.10666](https://arxiv.org/abs/2207.10666)), so θ* costs nothing at train time.
- **Why it differs from what failed.** `palmer` used L2 in **parameter** space, which weights all 86M parameters equally, and it was monotonically harmful. `yamal` used a function-space teacher, but a **far** one (96–98% models, not reachable in 5 steps). This combines the reachable target with function-space matching. Function-space matching only asks for what the 86M-parameter perturbation *does* on real data, and the mechanism is the same reason MTT's successors moved toward outcome-aware objectives ([DATM, 2310.05773](https://arxiv.org/abs/2310.05773) — difficulty-aligned matching). Token-relation targets are dense supervision: 197² entries per image instead of 10 logits, which can reduce outer-gradient noise ([manifold distillation, 2107.01378](https://arxiv.org/abs/2107.01378)). Attention maps alone transfer most of a ViT's downstream benefit ([attention transfer, 2411.09702](https://arxiv.org/abs/2411.09702)). That points to an attention-map variant: match θ₅'s CLS-to-patch attention in the last blocks to θ*'s.
- **Honest counter-evidence.** Three different targets converged to about 0.70 (`yamal_v2` reading: "the outer target is not what caps n = 10"). If that holds, this direction is neutral too. It is worth one run only because θ* is reachable, unlike the earlier teachers.
- **Plug-in.** KL to cached θ* logits: about 30 lines, plus one script to dump θ* logits over the real pool (θ* is deterministic per crop key; use the eval view to keep it cheap). Token relations: about 40 more lines, through forward hooks on the chosen blocks of θ₅ (the outer forward already runs).
- **Cheapest falsifier.** Wait for `palmer_v4` (Fisher-weighted TM, queued). If Fisher TM is still harmful, function-space KL is the next formulation. Run KL-only first (mix 0.5, τ = 2, the `yamal` settings with θ* as teacher) on the `odegaard_v3` recipe, seed 0.
- **Predicted delta.** 0 to +1.5. My point estimate is +0.5, inside noise.

### 4. Patch-diversity prior (PSAQ-ViT) as a gradient-rank lever — prior **low** [SPECULATIVE]

- **What.** A regulariser that maximises the entropy of each synthetic image's pairwise patch-token similarity distribution at θ₀, in the blocks D3 flags. This is PSAQ-ViT's "patch similarity" prior: real images show diverse patch responses, while noise and texture-flat images do not.
- **Why (mechanism).** A linear layer's weight gradient is Σ_tokens δ_out ⊗ a_in over the 10 × 197 tokens in a step. If the tokens are near-duplicates, which is likely for homogeneous classes such as SeaLake and Pasture, the gradient has low effective rank. The sign pattern of a low-rank matrix is restricted (sign-rank), so fewer of δ*'s per-weight signs can be hit. More diverse patches inside *one* image give more independent rank-1 terms per step. This is not a composite: a single image whose own patches differ.
- **Evidence.** [PSAQ-ViT, 2203.02250](https://arxiv.org/abs/2203.02250) and [V2, 2209.05687](https://arxiv.org/abs/2209.05687): patch-similarity entropy is the ViT-specific prior that makes inverted data useful. They showed that BN-statistic priors (DeepInversion, [1912.08795](https://arxiv.org/abs/1912.08795)) have no LN counterpart. [Sparse Model Inversion, 2510.27186](https://arxiv.org/abs/2510.27186) / [Patch Rebirth, 2509.23235](https://arxiv.org/abs/2509.23235) disagree on whether background patches matter.
- **Cheapest falsifier (no training).** Compute the effective rank (entropy of normalised singular values) of the per-block token-activation matrix for the starts and finals of runs we already have. Starts: real, class mean, LBP-codes, `odegaard_v3`. Correlate with final acc. If the class-mean start (flat, low rank) ends at 70.2 against 71.4 for real, as it did, rank looks irrelevant. That is mild evidence against this direction already, so check it before any run.
- **Predicted delta.** 0 to +1. About 30 lines.

### 5. Importance-weighted sign agreement with δ* across all 5 unrolled updates — prior **low-med** (only if Fisher TM is informative)

- **What.** Outer term Σ_t Σ_w h_w·softplus(−κ·sign(δ*_w)·u_{t,w}), where u_t is the actual (differentiable) Adam update at step t, δ* = θ* − θ₀, and h_w is an importance weight: diagonal Fisher at θ*, or |∂L_real/∂θ_w| at θ₀. Restrict it to the groups D3 flags.
- **Why.** Under the near-sign regime, only the sign and the cross-step consistency of u_t matter. L2 TM also penalises the magnitude deficit on the 54% of weights not at the edge, and weights unimportant parameters equally. `kane` matched signs to the **real** gradient, whose 5-step path caps at 65.9%; this matches to the 80.1% box oracle, through the full unroll. This is gradient-alignment poisoning ([Witches' Brew, 2009.02276](https://arxiv.org/abs/2009.02276), [Sleeper Agent, 2106.08970](https://arxiv.org/abs/2106.08970) — cosine-align a crafted batch's gradient with a target direction, which works on large nets trained from scratch). Here the target is reachable by construction.
- **Counter-evidence.** Near θ₀, the outer CE gradient already weights each parameter by its first-order effect on real loss. This term adds information only if δ*'s nonlinear structure matters. The D3 linearity check is the gate: if f is linear over the box, skip this.
- **Size.** About 40 lines. Predicted 0 to +1.

### 6. Pyramid and decorrelated-colour parametrisation (robustness axis) — prior **low** for val, **med** for draw robustness

- **What.** Image = sigmoid(Σ_k upsample(P_k)) over tiers 1, 2, 4, …, 64 px, added progressively, in a decorrelated colour basis. This is linear gradient matching's parametrisation.
- **Evidence.** [2511.16674](https://arxiv.org/abs/2511.16674) ablation: the pyramid matters mostly for cross-model transfer (77.8 → 67.1 without it; same-model 87.2 → 85.7). Colour decorrelation matters little (77.8 → 76.4). GLaD ([2305.01649](https://arxiv.org/abs/2305.01649)) reaches the same conclusion with a generator prior.
- **Why here.** Our `musiala` low-res-only run was neutral on val (−1.7, within noise), so this is not a val lever. It is the parametrisation most likely to make the general set hold up under other seeds, crops and later other inits. That is what the user's "general / SOTA" submission needs, so combine it with direction 1 rather than testing it alone. About 40 lines.

### 7. Random-head resampling in the inner loop — prior **n/a now**, parked for the "generalise across inits" phase

- **What.** Each outer step draws a fresh random head (and optionally a fresh crop seed), as linear gradient matching does with its fresh Gaussian linear classifier per step ([2511.16674](https://arxiv.org/abs/2511.16674)).
- **Why parked.** The user fixed the seed-42 head on purpose. Under a fixed head, resampling discards the head-align win, which is head-specific by construction. When the init-generalisation phase starts, this is the literature-standard first step, and it combines naturally with direction 1.

### 8. LayerNorm / token-statistic matching (SRe2L family for LN models) — prior **low**

- **What.** Match per-block token mean and variance (pre-LN residual stream) of the synthetic images at θ₀ to the class's real statistics.
- **Evidence.** SRe2L ([2306.13092](https://arxiv.org/abs/2306.13092)) needs BN. For ViTs it replaced LN with BN (BN-ViT), which the evaluator does not allow. G-VBSM ([2311.17950](https://arxiv.org/abs/2311.17950)) and EDC ([2404.13733](https://arxiv.org/abs/2404.13733)) extend statistic matching across backbones and statistics. Their reported results are ResNet/ConvNet evaluations; I found no ViT-native LN-statistic recovery (not found). CDA ([2311.18838](https://arxiv.org/abs/2311.18838)), CV-DD ([2501.07575](https://arxiv.org/abs/2501.07575)) and RDED ([2312.03526](https://arxiv.org/abs/2312.03526)) all rely on **soft relabelling**, which this evaluator cannot consume. RDED also stitches patches from several images, which is banned here.
- **Why low.** It is a realism prior. Our starts are already real images, and `rodri` (CLS-feature DM) was neutral. Include only as a regulariser for robustness if direction 6 is adopted.

---

## 2. Surveyed and not recommended (and why)

| idea | source | why not here |
|---|---|---|
| DeiT distillation token | [2012.12877](https://arxiv.org/abs/2012.12877) | needs an architecture change; the evaluator's ViT is fixed |
| TinyViT stored teacher logits | [2207.10666](https://arxiv.org/abs/2207.10666) | a compute cache only; useful inside direction 3, not a method |
| MaskedKD (mask teacher-input patches) | [2302.10494](https://arxiv.org/abs/2302.10494) | saves teacher FLOPs; our cost is the unroll, and no teacher is in the loop |
| DINO centering/sharpening, BYOL predictor, SimSiam stop-grad | [2104.14294](https://arxiv.org/abs/2104.14294), [2006.07733](https://arxiv.org/abs/2006.07733), [2011.10566](https://arxiv.org/abs/2011.10566) | anti-collapse tools; our outer loss has labels, so nothing collapses. The *invariance* idea is kept (direction 1) |
| Siamese "synthetic vs real representation" | DM / SupCon | already run (`rodri`, `kimmich`): neutral |
| KRR / self-supervised DD for transfer (KRR-ST) | [2310.06511](https://arxiv.org/abs/2310.06511), KIP [2011.00050](https://arxiv.org/abs/2011.00050) | closed-form linear-probe regime; our backbone moves and the head cannot. Relevant only if D3 shows exact linearity |
| Data-free ViT KD (DearKD, CMI) | [2204.12997](https://arxiv.org/abs/2204.12997), [2105.08584](https://arxiv.org/abs/2105.08584) | they generate many samples for a student; our bottleneck is control of 5 steps |
| FocusDD (ViT-chosen patches stitched) | [2501.06405](https://arxiv.org/abs/2501.06405) | multi-image composites, banned |
| MAML / ANIL | [1703.03400](https://arxiv.org/abs/1703.03400), [1909.09157](https://arxiv.org/abs/1909.09157) | our bilevel *is* a MAML-type unroll. ANIL's finding (fast adaptation = head change, body reused) is inverted here: the head cannot move (0.5% of its scale) |
| Task arithmetic / tangent space | [2212.04089](https://arxiv.org/abs/2212.04089), [2305.12827](https://arxiv.org/abs/2305.12827) | conceptual support for D3's linearity test only |

Context on hard labels: "Hard Truths about Soft Labels" ([2604.18811](https://arxiv.org/abs/2604.18811), CVPR'26) finds that coreset quality matters only in the hard-label regime. That is consistent with our evaluator-in-the-loop selection being worth about +1.

---

## 3. Suggested order

1. **D1 + D2 + D3** (about 30 min GPU, no training). They decide everything below.
2. If draw variance is material: **direction 1** (K = 2, λ ∈ {0, 1}; 2 seeds → 3), scored on official **and** the 16-draw harness. In parallel, **direction 2** if D1 points at flips.
3. After `palmer_v4` reports: **direction 3** (KL to cached θ* logits) if Fisher TM is not clearly positive. Direction 5 only if D3 says the update is nonlinear.
4. For the "general / SOTA" submission: combine direction 1 with direction 6. Direction 7 waits for the init-generalisation phase.

## 4. Open questions for the Expert

- Is the general-track gap really draw variance? The alternative: random-crop optimisation is simply harder, even with zero hypergradient noise. That would cap direction 1 (D2 answers it).
- Does the official seed-42 draw sit high or low in the D1 distribution? If high, a robustness gain may *lower* the official number while improving the true expected score.
- Is a 4-way mirrored image within the composite rule?
- Does D3 show the gain concentrated in fc2 / late blocks? If not, the dual-norm argument behind directions 3–5 is wrong.
