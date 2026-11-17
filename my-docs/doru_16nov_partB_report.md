# Part B — Is Wang-style distillation the ceiling?

Local working document, written 2026-11-16 (evening) for the question posed in `docs/doru_16nov_brief.md`, Part B.
Not committed. No GPU was used and no repo code was changed. Repo numbers are quoted as "our measurement" with the
file they come from. Literature claims carry the paper and the exact section, theorem or table; nothing is cited
that I did not open (what I could and could not open is listed at the end of the bibliography).

Tags used throughout: **[proven]** = a theorem with its assumptions stated; **[empirical]** = a paper's or our own
measurement, with its setting; **[conjecture]** = mine or the paper's; **[derivation]** = an argument I made that the
literature does not make; **[inference]** = a reading of evidence that could be wrong.

Part A (the 3,000-step runs) started on the GPU while this was being written. The files that existed when I checked
are used and marked as *in-flight*; the main comparisons (distilled set vs its own real start at 3,000 steps) were
not finished and are not used.

---

## 1. The answer in one paragraph

For the **known evaluator** (seed 42: fixed head, fixed crops, 5 AdamW steps), Wang-style unrolled distillation is
the ceiling, and not only "by construction": the only places a generator could win are the optimisation gap and the
estimation gap, and the evidence says both are small here. The estimation gap is plausibly a point or two at most
(18,900 scoring images against a set whose content is decided by a few directions; `foden_v9`'s local validation
83.2 % reproduced on Kaggle's public split to within 0.1). The optimisation gap is real — our runs lock into the
basin of their start — but there is no published case, and no case in our runs, where a generator parameterisation
found a better optimum *for the architecture it was distilled on*; GLaD's own same-architecture table is mixed-to-worse
and our flow-prior arm lost 1.3 points on the ViT it was optimised for. Confidence that no generative approach beats
a well-run pixel unroll on the known evaluator at 5 steps: **high, about 85 %**; the remaining 15 % is the
optimisation gap, which one cheap restart experiment would size. For the **robust evaluator** (unseen head and crops,
other architectures, or a long schedule), the upper-bound argument still holds for the *expected* risk, but the
quantity that matters becomes the mismatch gap, and there a data-manifold prior is a principled regulariser rather
than a trick. The literature (GLaD Table 1 vs Table 6; Linear Gradient Matching Table 3; Yang et al. Table 2) and our
F11 flow arm (+3.2 on the architecture panel, −1.3 on ViT, one run, at the F9 noise floor) agree on the size and
sign: a few points on unseen architectures, nothing or a small loss on the architecture used for distillation. On
unseen *seeds* of the same ViT, the mismatch is in the random head only, and our head-pool objective is exactly
Wang's expectation-over-initialisations objective restricted to the head; a prior has little left to fix there.
Confidence that a generator prior gives a real but small (≤ 5-point) gain on cross-architecture robustness:
**medium, about 60 %**; that it beats random-head Wang on unseen seeds of the same ViT: **low, about 25 %**. Under a
long schedule the question turns into a kernel/implicit-bias question, and the relevant theorem (Chen, Huang & Weng,
Theorem 5.1–5.2) says ten feature-space points suffice only when the feature map is surjective, which a ViT is not;
a generator does not change that, it only shrinks the set of images the optimiser may use. The in-flight Part A
numbers (as of 2026-11-17 00:00; controls not yet run) sharpen the picture: `foden_v9` on unseen seeds 0 / 1 / 2 climbs
from 44.0 / 42.6 / 50.0 at 5 steps to 75.1 / 73.6 / 77.5 at 3,000 steps, and the robust set `gvardiol_v3` climbs from
55.7 / 60.4 / 61.4 to **81.8 / 82.4 / 83.0** (mean 82.4) on seeds 0 / 1 / 2 — the random-head set, trained long,
matches what the seed-42-fitted set reaches on its own seed at 5 steps. So the images carry far more than the 5-step evaluator extracts, and the set that
was optimised against *sampled* evaluator randomness is the one that keeps it; whether either exceeds its own real
start at 3,000 steps was still running and is the number that decides the "early dynamics" story.

---

## 2. The upper-bound argument: when it holds, and why it is not trivial

**In words.** The thing we want is the ten images that give the lowest expected test error after the evaluator
trains on them. Wang-style distillation writes down exactly that quantity and runs gradient descent on it. A
generator can only produce images; every image it can produce is also a point in the space the pixel optimiser
searches. So whatever the best generator output is, the pixel search space contains it, and the best pixel set is at
least as good. That is the whole argument, and as stated it is correct.

**The one formula.** Write the ideal objective as

  J(S) = E_ξ [ R(θ_T(S, ξ)) ]

where S is the ten labelled images, ξ is everything random in the evaluator (head init, crops, data order, and for
the robust question the architecture), θ_T(S, ξ) is the weights after T training steps, and R is the error on the
true image distribution. Call X the admissible set: ten 64×64 RGB images with 8-bit values in [0, 1], one hard label
per class, no composites. A generator G with latent space Z produces G(Z), and after clipping and quantisation
G(Z) ⊆ X. Therefore min over X of J ≤ min over G(Z) of J. **[proven, trivially]**

**Why it is not trivial, and what it does and does not say.** The content of the bound is not "generators are
useless". It is a *reduction*: any advantage a generator shows in practice cannot come from the hypothesis space, so
it must come from one of three places — the optimiser finding a better point in a smaller space (optimisation gap),
the surrogate objective being a better proxy for J when the search is restricted (estimation gap), or the evaluator at
test time differing from the one in the objective (mismatch gap). The rest of the report is about sizing those three.
Four subtleties the brief asked about:

- **8-bit quantisation and the pixel box.** They make X finite (2^(8·122,880) points), so a minimiser exists; the
  bound holds on X. What quantisation breaks is the *optimiser*: our pipeline uses straight-through quantisation
  (JOURNAL, 2026-10 setup notes), which is an approximation of gradient descent on a discrete set. That is an
  optimisation-gap issue, not a bound issue. A generator decoded to 8-bit PNGs faces the same discretisation. **[derivation]**
- **Hard labels.** Labels are fixed, so S has only pixel degrees of freedom. The bound is unaffected; what hard labels
  do is remove the one lever (soft targets) that the decoupled/generative literature relies on (Section 3.4 and
  Section 7 of this report).
- **Best-epoch selection on validation inside the evaluator.** The official number is the best of five per-epoch
  validation accuracies, so the evaluator's output is max over t ≤ 5 of acc(θ_t(S, ξ)). That is still a deterministic
  function of (S, ξ), so the bound holds with R replaced by that max. Our outer loss is taken at θ_5 only; with the
  monotone 5-step curves we see (check5 runs in `outputs/long_schedule/`: 17.3 → 45.1 → 74.5 → 81.9 → 83.2 for
  `foden_v9` at seed 42), the maximum sits at step 5 and the surrogate is faithful. Under a long schedule the curve is
  no longer monotone (in-flight: `foden_v9` seed 0 peaks at 77.7 at step 50 and ends at 75.1; at seed 42 it reads
  85.9 at step 5 and 83.3 at step 3,000 — the 85.9 is above the official 83.2 because the 3,000-step cosine keeps the
  first five steps at the undecayed learning rate, a larger budget than the official schedule's 9·10⁻⁵), so if the
  host ever scores "best of checkpoints" the outer loss should be a soft-max over checkpoints. **[derivation]**
- **Known learner and a very large scoring sample.** The bound is about J, which contains the true risk and the true
  expectation over ξ. Nobody optimises J. Wang-style optimises a surrogate: finite scoring batches, one or a few ξ.
  The bound says nothing about the surrogate's optimum, and this is the honest loophole: a generator could in
  principle find a point whose surrogate value is worse but whose J is better. That is what "estimation gap" and
  "mismatch gap" mean, and both are testable.

One more thing the bound is often taken to say but does not. A generator trained only on our 18,900 training images
cannot add information about the image distribution (data-processing inequality: S is a function of the training
data and randomness in both cases). But the same inequality applies to the pixel optimiser, so it says nothing about
which of the two lands closer to the optimum. The DPI argument rules out "new information", not "better inductive
bias". **[derivation]**

---

## 3. The gaps

### 3.1 Optimisation gap

**In words.** The unrolled objective is non-convex in the pixels, gradient descent from one start finds one local
optimum, and our runs show that the start decides the layout. The question is whether a generator's coordinates make
the optimiser find a better optimum for the same learner.

**What the theory says.**

- *Long horizons are chaotic; ours is not long.* Metz et al. (2021, "Gradients are not all you need", Section 2,
  Eq. 7–8) show the gradient of a loss through an iterated map is a sum of products of per-step Jacobians; if their
  spectral radius exceeds 1 the gradient variance grows exponentially with the number of steps, and black-box
  estimates can beat backprop. **[proven for iterated maps; empirical for learned optimisers, Section 3.2]** Bao et
  al. (2021, Theorem 3) bound the Lipschitz and smoothness constants of the unrolled map as (1 + η γ)^K and
  (1 + η γ)^(2K), where η is the inner learning rate, γ the inner loss smoothness and K the unroll length; Appendix B
  gives a worst case where the growth is exactly exponential. **[proven under Assumptions 1–4: compact domains, C²/C³
  losses, Lipschitz-smooth inner loss]** For us K = 5 and η = 3·10⁻⁵, so the exponential factor is essentially 1.
  Feng, Vedantam & Kempe (RaT-BPTT, Section 3, Figure 3) observe unstable meta-gradients at 120-step unrolls and cure
  it by a random 40–100 step window; their Appendix C.2 recommends an unroll of 2–5× the window. **[empirical,
  CIFAR-10 ConvNets]** None of this bites at five steps: our unroll *is* the evaluation horizon, so there is no
  truncation and no truncation bias.
- *Short-horizon bias is about truncation, which we do not do.* Wu, Ren, Liao & Grosse (2018, Theorem 3 and the
  introduction) prove that on a noisy, badly conditioned quadratic the greedy (one-step-ahead) learning-rate schedule
  decays too fast and loses long-run progress; the greedy schedule is optimal only when the problem is deterministic
  or spherical. **[proven for SGD(+momentum) on the noisy quadratic model, Section 2.2; the meta-parameter is the
  learning rate, not the data]** It transfers to data distillation only as a warning: if we ever distilled against a
  truncated horizon shorter than the evaluator's, the images would be tuned to short-term loss. Our objective is
  not truncated.
- *Where the optimisation gap actually lives for us: multiplicity of optima and the pull of the start.* Vicol et al.
  (2022, Theorem 3.1) prove that cold-start bilevel optimisation with exact hypergradients, on convex quadratic inner
  and outer objectives with many inner minimisers, converges to the outer solution of **minimum distance from the
  outer initialisation**. **[proven under Assumption 3.1: quadratic objectives]** Chen, Huang & Weng (2024, Theorem
  4.1 and the text after it) show that for linear ridge regression with more than one point per class there are
  infinitely many exactly-equivalent distilled sets (a free matrix Z). **[proven]** Our F6 branch test is the deep
  analogue: four branches from the same start with different outer seeds go in different directions (between-branch
  cosine 0.23–0.31) and are equally good (44.6 ± 0.1 at step 100), and F10 shows that the layout is set by the start
  and later losses only retexture (`docs/RESEARCH_FINDINGS.md`, F6, F10). **[empirical, ours]** So the landscape has
  a wide plateau of equally good solutions near any start, and gradient descent picks the nearest. Whether a *better*
  plateau exists far away is exactly what restarts test, and the restarts we ran from a converged set lost (F4);
  noise starts end 4 points below real starts on ViT (55.3 vs 59.2, `docs/LEADERBOARD.md`). **[empirical, ours]**
- *The sign-like hypergradient is a real obstacle and a generator does not remove it.* With Adam, the first steps
  are close to sign updates; the images choose directions, not sizes (brief, "hypergradient anatomy"; Kingma & Ba
  2015 Section 2.1: the effective step is bounded by the learning rate and after bias correction the first step is
  the learning rate times the sign of the gradient). **[proven property of the update rule]** Our finite-difference
  check only agreed with the backprop hypergradient once Adam's ε was smoothed to 10⁻³ (JOURNAL, pipeline notes);
  at ε = 10⁻⁸ the objective is nearly piecewise constant in the pixels. A generator reparameterises the pixels but
  the evaluator still runs Adam on them, so the non-smoothness is unchanged. **[derivation]**

**What the experiments say about generators as a landscape change.** GLaD (Cazenavette et al., CVPR 2023) is the
cleanest test because it keeps the objective (MTT/DC/DM) and the learner fixed and only changes the parameterisation
to a frozen StyleGAN-XL feature space. On the architecture used for distillation (Table 6, Appendix D, IPC 1,
ConvNet): MTT pixel 51.7 / 53.3 / 48.0 / 43.0 / 39.5 on ImageNet-A…E against GLaD 50.7 / 51.9 / 44.9 / 39.9 / 37.6,
i.e. worse everywhere; DC and DM gain about 1–3 points. The authors state they "do not expect" GLaD to beat pixels on
the distilling architecture because it is designed to reduce overfitting to it. **[empirical]** IT-GAN (Zhao & Bilen
2022) compares only against DM at a 25 % storage budget and never at 1–10 images per class (Tables 1–2). DiM (Wang et
al. 2023) reports 51.3 vs MTT 46.3 on CIFAR-10 at "INPC 1" (Table 2), but the generator re-samples images on the fly
during 1,000 epochs of student training, the budget unit is forward passes rather than stored images, and the matching
targets are logits — none of which our evaluator allows. **[empirical, protocol mismatch]** Our own flow-prior arm
(F11): ViT seeds 0–2 mean 54.24 vs 55.58 for the pixel control at 500 iterations (−1.34), panel +3.17; at 1,000
iterations it collapsed at the same learning rate (38.95). **[empirical, ours, one run each]** Everything points the
same way: the generator does not find better optima for the learner it was optimised against.

**How big is it for us, and can a generator close it?** For the known evaluator the only direct handle is that
`foden_v9` reaches 83.2 while the box oracle (any weights within the 5-step Adam budget, random crops) reaches 80.1
and the real-gradient 5-step path 65.9 (`docs/research/vit_distillation_ideas.md`, §0); the set is already above the
random-crop oracle because it knows the crops. The distance to the global optimum of the seed-42 surrogate is
unknown; **[inference]** from the spread between starts in the robust track (about 4 points real vs noise) I would put
it at a few points, 2–5. The literature gives no case where a generator closed it. Verdict for this gap: real,
modest, and not the generator's to close; the experiment in Section 6 (several seed-42 restarts) sizes it in one
afternoon.

### 3.2 Estimation gap

**In words.** The set is fitted to the training images used for scoring, not to the true distribution. With 122,880
free pixel values chosen using 18,900 images, could the set overfit the scoring pool? And would a generator's
lower-dimensional latent, as a smaller hypothesis class, generalise better?

**What the theory says.**

- *Mutual-information bound.* Xu & Raginsky (2017, Theorem 1): for a loss that is σ-sub-Gaussian, the expected gap
  between population and empirical risk of a learning algorithm is at most √(2σ² I(D; W)/n), where I(D; W) is the
  mutual information between the n-sample input and the algorithm's output W. **[proven]** Map it to us: the
  "algorithm" is the distiller, its output W is the set S, and the risk is the evaluator's loss after training on S.
  The bound needs I(D; S), which is at most the entropy of S. The trivial route gives nothing: 983,040 bits for ten
  8-bit images is about 681,000 nats, and √(2·681,000/18,900) ≈ 8.5σ, vacuous. A 256-dimensional 32-bit latent gives
  at most about 5,700 nats and √(2·5,700/18,900) ≈ 0.78σ — tighter on paper, still not a useful number for a
  cross-entropy with σ of order 1. **[derivation]** The real I(D; S) is far below the entropy — F6 and F10 show the
  set's content is decided by a few directions chosen by the outer seed and the start — but no one has measured it, and
  the bound cannot be tightened without that.
- *Stability of the bilevel outer loop.* Bao et al. (2021, Theorems 1–3): unrolled differentiation with T outer SGD
  steps, K inner steps and m validation samples has an expected generalisation gap on the validation distribution of
  order T^κ / m, with κ < 1 and constants that grow like (1 + ηγ)^(2K). **[proven under their Assumptions 1–4]** In
  our mapping the "validation set" is the scoring pool (m = 18,900, drawn as batches of 512–2,048 per outer step), T =
  2,000 and K = 5 with a tiny η, so the exponential constant is near 1 and the gap scales like 2,000^κ / 18,900; the
  constants are unknown, but nothing in the bound singles out a generator — it depends on the outer optimiser and the
  horizon, not on the parameterisation.
- *PAC-Bayes meta-learning.* Amit & Meir (2018, Theorem 2) and Rothfuss et al. (PACOH, Theorem 2) bound the transfer
  error of a hyper-posterior over priors by the empirical multi-task error plus two KL terms, one shrinking with the
  number of tasks n and one with samples per task m. **[proven for bounded or sub-gamma losses, i.i.d. tasks]** Our
  setting is one task; the environment term does not apply, and the per-task term is a standard √(KL/m) that would
  favour a parameterisation with a tighter prior (a Gaussian latent) — but these bounds hold for Gibbs posteriors,
  not for a ViT fine-tuned by AdamW, so they apply only by analogy of form, which I will not lean on.

**What the experiments say.** `foden_v9`'s local validation 83.23 % gave a Kaggle public score of 0.7995, which under
the competition's formula (0.5·acc + 0.3831, checked in `docs/research/SOTA_bar_robust_2026-11-05.md`) is 83.3 %
accuracy on the public split: validation-to-test transfer is exact to within 0.1. **[empirical, ours]** The step that
made `foden_v9` was raising the outer batch from 512 to 2,048 real images, worth +0.81 with the set ahead at all 39
checkpoints (JOURNAL 2026-11-05) — that is variance reduction of the hypergradient, the opposite of overfitting the
pool. Validation is never used for distillation, so the scoring-pool-to-validation gap is the honest measure of the
estimation gap and it has not been measured; it costs one evaluation (Section 6). Yang et al. (ICML 2024, Appendix D,
Figure 23) looked for out-of-class information memorised in distilled points and found no more than random real
images carry. **[empirical, CIFAR-10 ConvNet]**

**How big, and can a generator close it?** With 18,900 scoring images, a set whose free content is effectively
low-dimensional, and exact validation-to-test transfer, the estimation gap is plausibly ≤ 1–2 points for the known
evaluator. **[inference]** A generator's smaller latent would shrink a bound that is already not binding. For the
robust track the "sample" also includes sampled heads and crops: with K = 4 heads per outer step over 1,000 steps the
expectation over ξ is estimated from thousands of draws; the 7-point spread across evaluator seeds for `gvardiol_v4`
(55.6 / 57.9 / 62.9) is evaluator variance, not estimation error in S. Verdict: not material; not the generator's
lever.

### 3.3 Mismatch gap

**In words.** The evaluator the set is scored on is not the one it was optimised against: a different head, different
crops, another architecture, or a longer schedule. This is the big one for the robust track, and the only gap where
the theory and the experiments both say a data-manifold prior is the right tool.

**What the theory says.**

- *A small set cannot serve all initialisations.* Wang et al. (2018, Section 3.3, Eq. 6–8): for linear regression
  with squared loss and one gradient step, a distilled set that reaches the full-data optimum for *every* initial
  weight must satisfy I − (η/M) d̃ᵀd̃ = 0, hence M ≥ D distilled points, D the feature dimension. **[proven, linear,
  one step]** Their Table 1 then shows the empirical price of asking for init-robustness on a network: MNIST 96.6 →
  79.5 ± 8.1 and CIFAR-10 54.0 → 36.8 ± 1.2 going from a fixed to a random init (`wang2018`, Section 4.1 text).
  **[empirical]** The lesson is that with M ≪ D a set cannot overwrite the init; it has to *exploit the distribution*
  of inits (Wang's Eq. 4, an expectation over p(θ₀), and their Section 3.5 on choosing p(θ₀) with "similar local
  conditions"). Our head-pool objective (`gvardiol_v3`/`v4`) is Eq. 4 restricted to the head, which is the only part
  of the init that varies with the seed.
- *Robustness across configurations costs set size, for any algorithm.* "Utility Boundary of Dataset Distillation"
  (arXiv 2512.05817, Theorem 5.1 and Corollary 5.3): under bounded-update, Lipschitz-transfer and PL-type
  contraction assumptions, the worst-case gap over a family of configurations (optimiser, augmentation,
  architecture) is bounded by an irreducible floor plus a term of order √(H_cov / k), where H_cov is the covering
  entropy of the configuration family and k the distilled-set size; Theorem 5.2 gives a matching lower bound for any
  distillation algorithm. **[proven under their Assumptions 4.1 and 5.1; empirical slopes for MTT/DC/DSA/DM in
  Section 7]** In words: for fixed k = 10, widening the family of evaluators must lower the guaranteed accuracy, and
  no algorithm — pixel or generator — escapes that. What a prior can do is choose, among the sets of size 10, one
  whose content is in the part all configurations share.
- *Off-manifold features are not automatically learner-specific.* Ilyas et al. (NeurIPS 2019, Section 3.2, Table 1):
  a training set built only from non-robust features, with labels that look wrong to a human, yields 43.7 %
  (D_det) and 63.3 % (D_rand) on the clean CIFAR-10 test set; Section 3.3 (Figure 3) shows that adversarial
  examples transfer to an architecture in proportion to how well that architecture learns those features.
  **[empirical]** So the brief's framing "off-manifold = learner-specific, on-manifold = shared" is only half right:
  off-manifold features are shared among learners that *can see them*. Our F1 is the same pattern in our setting:
  ViT-distilled texture transfers to ConvNeXt-T (+9.5) and Swin-T (+17.0) but not to VGG-16 (−15.7) or ResNet-50
  (−5.4) — the dividing line is the patchify stem, not attention (`docs/RESEARCH_FINDINGS.md`, F1). **[empirical,
  ours]** A manifold prior would then help exactly on learners whose early processing differs from the distilling
  one's, which is where our losses are.

**What the experiments say.**

- GLaD, Table 1 (IPC 1, unseen AlexNet/VGG11/ResNet18/ViT averaged): MTT pixel → GLaD 24.1 → 30.4 on ImageNette,
  33.4 → 39.9 on ImageNet-A; DC 28.2 → 31.0; DM 20.6 → 21.9. Gains of 1–6 points on unseen architectures, against the
  mixed/negative same-architecture numbers of Table 6. **[empirical]**
- Linear Gradient Matching (Cazenavette et al., NeurIPS 2025, Table 3, frozen ViT-B self-supervised backbones, IPC 1):
  removing the low-frequency pyramid parameterisation costs 1.5 points on the distilling model and 10.7 points
  cross-model (87.2 → 85.7 vs 77.8 → 67.1); removing augmentation costs 18.6 same-model and 44.5 cross-model.
  **[empirical]** The pyramid is the closest thing to a "prior" in a pixel method, and its value is almost entirely
  cross-model.
- FRePo (Zhou, Nezhadarya & Ba, NeurIPS 2022, Table 2, CIFAR-10 IPC 10): the feature-regression objective keeps
  57.7–65.5 across ResNet/VGG/AlexNet from 65.5 on its ConvNet, where MTT falls from 64.4 to 34.2–49.2; the authors
  attribute the drop of pixel methods to encoding "the inductive bias of a particular training architecture".
  **[empirical]**
- Yang et al. (2024, Appendix F, Table 2): initialising BPTT's pixels from real images instead of Xavier noise raises
  cross-architecture accuracy from 18.1 / 25.3 / 22.6 / 18.8 / 20.6 to 34.7 / 37.5 / 32.5 / 25.6 / 25.9 on
  AlexNet / VGG / VGG-19 / ResNet-34 / ViT. **[empirical]** A real start is the cheapest manifold prior there is, and
  we already use it.
- Ours: real start vs noise start, panel 54.5 vs 50.9 (`gvardiol_v3` vs `v11`); flow prior +3.17 on the panel at 500
  iterations with the F9 noise floor near 3; K = 1 → K = 4 heads in the loop moved unseen-seed accuracy from 47.6
  (`modric_v7`) to 58.8 (`gvardiol_v4`), the single largest robustness lever we found, and it is not a prior at all —
  it is sampling ξ. **[empirical, ours]**

**How big, and can a generator close it?** The mismatch gap is the dominant loss of the robust track: `foden_v9`
drops 83.2 → 44.6 across seeds, of which the brief attributes 15–20 points to the head and 8–10 to the crops; the
cross-architecture drop of `gvardiol_v3` is 59.2 (ViT) → 26.8 (RN50) in the worst cell. Sampling ξ inside the
objective closes the part that corresponds to ξ we can sample (heads, crops, maybe a small backbone pool); a manifold
prior is the principled tool for the part we cannot sample (architectures the host has not told us). Evidence size for
the prior: 2–6 points on unseen architectures, about zero or slightly negative on the distilling one. **[inference
from GLaD, LGM, F11]** It would be a mistake to read a prior as a route to raw accuracy.

### 3.4 External information

**In words.** A generator pretrained outside our data brings knowledge the 18,900 images do not contain. Does that
knowledge help a 10-image hard-label set? The evidence says the useful part of a generator is its *structure* (low
frequencies first, smooth images), not what it learned from outside data — and under hard labels the externally
informed generative methods barely beat random real images.

- GLaD, Table 4 (ImageNet subsets, DC, 256 px): a StyleGAN-XL trained on ImageNet, one trained on Pokémon, one on
  FFHQ and one **randomly initialised** all land within about 2 points of each other (ImageNet-B: 41.5 / 39.4 / 40.2 /
  40.3), all above pixel space (32.8); Table 3 on CIFAR-10 shows the random-init generator at 27.1 (MTT) against 28.0
  trained and 24.1 pixel. **[empirical]** The prior's benefit survives removing every bit of external data; what
  remains is the architecture of the decoder. This is the deep-image-prior reading and it is the single most useful
  fact in this section.
- Hard Truths (Dey et al., CVPR 2026, Table 1, ImageNet-1K, ResNet-18, hard labels, IPC 10): random real 5.10, D4M
  (Stable Diffusion prior) 5.68, Minimax diffusion 6.32, SRe2L 2.82, RDED (real crops) 14.34; at IPC 50 the diffusion
  methods fall *below* random (D4M 21.56, Minimax 19.62, random 28.52). **[empirical]** Mittal, Mehra & Kimball
  (arXiv 2606.18209, Tables 2–4, hard labels, IPC 10/50): the best coreset beats the best distillation method
  (including diffusion-based D3HR, DiT, MGD, ManifoldGD) on ImageNet-1K and ImageNet-100; and in Appendix C.1 Table 7
  a ViT-B/16 student at IPC 10 gets 20.5 from random real, 23.0 from the AUM coreset and 16.4–20.1 from the
  distilled sets (soft-label protocol). **[empirical]** DPD (Xu, Ghamisi & Weng, TGRS 2026, Table IX, UCM,
  ResNet-18): a k-means coreset beats the Stable-Diffusion-based DPD at every IPC tested (92.37 vs 87.41 at IPC 10),
  and random real beats it at IPC 10–20; no IPC-1 and no EuroSAT result exists. **[empirical]**
- D4M (Su et al., CVPR 2024) reports no hard-label result and says hard-label training on its sets was "prone to low
  accuracy" in preliminary experiments; its gains over SRe2L (Table 2) are all with teacher soft labels and 300-epoch
  students. SRe2L's own recipe (Section 3, "relabel") is soft labels per crop at temperature 20. Minimax (Gu et al.,
  CVPR 2024) has no IPC-1 result and follows IDC's 2,000-epoch protocol. **[empirical, protocol]**

Two further points. First, our evaluator's backbone already carries ImageNet; an image-side ImageNet prior would be
telling the evaluator what it knows, and the rules forbid the one prior that would be new (EuroSAT-trained
generators). **[derivation]** Second, the DPI argument (Section 2) means a generator trained on our training images
only can add inductive bias, not information; GLaD's Table 4 says the inductive bias that matters is available from a
randomly initialised decoder. So "external information" is, on the evidence, not a route to a better 10-image set
here; "decoder structure as a low-frequency prior" is, and only for the mismatch gap.

---

## 4. The short-schedule capacity bound and the long-schedule limit

### 4.1 Five AdamW steps: what the evaluator can reach, whatever the images are

**In words.** Adam moves every weight by at most about the learning rate per step, regardless of how large the
gradient is. Five steps with a cosine schedule therefore put the trained weights inside a small box around the
starting weights, and the box depends only on the learner. The images decide where inside the box the evaluator ends
up — mostly through the *signs* of the moves — not how big the box is.

**The one formula.** With per-step learning rates η_t = 3.00, 2.71, 1.96, 1.04, 0.29 (×10⁻⁵), every weight satisfies

  |θ_5 − θ_0|_w ≤ Σ_t η_t = 9.0 × 10⁻⁵ for every coordinate w,

where θ_0 is the ImageNet checkpoint plus the random head and the sum runs over the five steps. This follows from
Kingma & Ba (2015, Section 2.1): the effective step |Δ_t| = α·|m̂_t/√v̂_t| is bounded by α in all but the sparsest
case, and after bias correction the first step is exactly α·sign(g₁). **[proven property of the update rule]**
AdamW's decoupled weight decay adds η_t·0.05·|w| per step, about 10⁻⁷ for a weight of size 0.02 — negligible.
**[derivation]** Two consequences, both ours and both measured: the head cannot leave its random start (budget 9·10⁻⁵
against a typical weight of 0.018, half a percent), so every bit of learning is the backbone rotating features onto
ten fixed random rows (`docs/research/vit_distillation_ideas.md`, §0); and the box oracle — the best accuracy of any
weight vector inside the box, found by direct optimisation under random crops — is 80.1 %, with 90.5 % of weights at
the box edge (JOURNAL, box-oracle run). **[empirical, ours]**

**The reachable set is smaller than the box, and the linearised picture says how.** The box bounds every coordinate
independently; five Adam steps cannot realise every sign pattern, because each step's gradient is a sum of rank-one
terms over 10 images × 197 tokens. The cleanest statement of what five tiny steps can do comes from Malladi et al.
(2022, Definition 3.2, Definition 4.4, Theorem 4.3): if training exhibits *kernel behaviour* (the network's change is
well approximated by its first-order expansion and the gradients do not change during training), then early-stage
Adam reduces to SignGD and the function change per step is −η_t · sign(χ_t) · K(ξ, ξ_t), with K the sign kernel
⟨sign ∇f(ξ; θ₀), sign ∇f(ξ_t; θ₀)⟩ and χ_t the loss derivative at the training input ξ_t. **[proven under kernel
behaviour; they verify it empirically for language-model fine-tuning, not for ViT-B on images]** Read for our
evaluator: after five steps the classifier is the pretrained function plus a signed sum of at most 50 kernel bumps
(10 images × 5 steps, each step seeing a different crop), each bump with a *fixed* height set by η_t. The images choose
where the 50 bumps sit; nothing else. The full-data five-step path is 160 real crops with Adam-normalised weights and
reaches 65.9 %; a chosen set of 50 bumps reaches 83.2 % with known crops and about 59 % with unknown head and crops.
**[derivation, using Malladi's theorem; the kernel-behaviour assumption for ViT-B at 9·10⁻⁵ total movement is
plausible but unverified — the D3 linearity check in `vit_distillation_ideas.md` was proposed and not run]**

**Does any data source escape the bound?** No. The box is a property of Adam and the schedule; the sign-kernel
picture is a property of the learner at θ₀. A generator produces images, which produce bumps of the same fixed
height. Soft labels would change which sign each bump carries per class, which is the one thing that would enlarge
the reachable set — and it is banned. **[derivation]**

**How the best point in the reachable set compares with 83.2 and 65.9.** For the seed-42 head and known crops the
reachable optimum is at least 83.2 (we found it) and at most 100; for random crops it is at most the box oracle 80.1,
and the general track (fixed head, random crops) sits at 72.2–74.7, within 6–8 points of a ceiling that is itself an
upper bound. For random heads the ceiling has not been measured (one `oracle_steps.py`-style run per seed, minutes,
Section 6). The 65.9 % real-gradient oracle is not a ceiling of anything; it is what 160 *random* bumps do.

### 4.2 Long schedules: where the problem turns into kernel regression, and what the theorems allow at ten points

**In words.** With enough steps the evaluator fits the ten images; what it then does on new images depends on which
of the many perfect fits the optimiser picks (its implicit bias). In the regime where the network stays close to its
starting weights, that pick is kernel ridge regression with the network's kernel, so the long-schedule limit of
Wang-style distillation is KIP. The theory for kernel ridge regression then asks a sharp question: how many points
does it take to reproduce the full-data solution, and can those points be images?

**What is proven for linear and kernel models.**

- Chen, Huang & Weng (NeurIPS 2024, Theorem 4.1 for linear ridge regression, Theorem 5.1 for kernel ridge regression
  with a finite-dimensional feature map φ): with m < k points (k classes) no distilled set reproduces the full-data
  weights W unless W's columns lie in the span of the distilled labels; with m ≥ k and full-rank labels there is an
  explicit closed-form distilled set in feature space, unique when m = k, and reproducing W exactly provided the
  distilled regularisation λ_S is small enough (λ_S ≤ 1/(4σ'₁²)). **[proven]** Corollary 4.1.1 picks, among the
  solutions, the one closest to m real images, with labels equal to the full-data model's predictions on them.
  **[proven]** So for a frozen backbone and a ridge-regression head, **ten feature vectors exist that reproduce the
  full-data probe exactly** — in feature space.
- The catch is Section 5.1–5.2 of the same paper: those are features, not images. If φ is surjective (invertible
  nets, full-rank fully-connected nets with surjective activations, random Fourier features with p ≤ d) the ten
  images can be computed (Theorem 5.1 with Examples 5.1–5.4). For an *injective, non-surjective* φ — their model of a
  deep network — Theorem 5.2 says one point per class is **in general not sufficient**, and Theorem 5.3 says k + 1
  points can suffice for a deep *linear* network under a rank condition. **[proven]** Their Theorem 6.1 then shows
  that KIP-type losses (KIP, FRePo, RFAD, RCIG) reach zero exactly when these feature conditions hold. **[proven]**
- Izzo & Zou (NeurIPS 2023 M3L workshop; I could open only the abstract on the NeurIPS page): a single point suffices
  for generalised linear models; for linear regression the distilled size is independent of the original n; for
  logistic regression the construction fails and for kernel regression distillation is in general impossible even to
  recover a single model. **[proven per the abstract; theorem statements not checked]**
- Maalouf et al. (NeurIPS 2023, Theorem 3, under Assumption 1): for a shift-invariant kernel approximated by random
  Fourier features there exists a distilled set of size s_φ + 1, with s_φ of order d_λ log d_λ where d_λ is the
  kernel's effective dimension at regularisation λ, whose in-sample prediction error is within a λ-dependent additive
  term of the full KRR solution. **[proven]** The size scales with the effective dimension of the kernel, not with
  the number of classes; at the regularisations in their Table 1 that is typically far more than ten points for
  image kernels. The point is that "ten per dataset" is only possible because Chen et al. ask for a *finite-dimensional*
  feature map and only for the weights W, not for the full kernel function.
- Wang et al. (2018, §3.3): one gradient step, arbitrary initialisation, linear regression: M ≥ D. **[proven]** This
  is the opposite corner (one step, all inits) and gives the opposite answer (as many points as the feature
  dimension), which tells you how much the "known learner, trained to convergence" assumptions are doing in Chen's
  result.
- KIP's own numbers show the gap between the kernel limit and a finite network: Nguyen, Novak, Xiao & Lee (NeurIPS
  2021, Table 1) reach 64.7 % on CIFAR-10 with one image per class *as kernel ridge regression*, and 49.9 % when the
  same images train a finite ConvNet (Table 2, −9.2 for the 1-image transfer); RFAD (Loo et al., NeurIPS 2022, Table
  1–2) 61.1 / 53.6. **[empirical]** The kernel surrogate is 10–15 points more optimistic than the learner it stands
  for at IPC 1.

**What this implies for ten images and a frozen or near-frozen ViT.** The frozen-feature case is Chen's linear
ridge regression with φ = the ViT's 768-dimensional CLS feature. Ten feature points that reproduce the full-data
probe exist and have a closed form. Whether ten 64×64 images can *realise* them is the Theorem 5.2 question: the ViT
maps a 12,288-dimensional pixel box into a 768-dimensional feature space, so surjectivity onto a given target is a
property of the specific targets, not of dimensions, and it is testable in minutes (Section 6, experiment 1). Our
k-means prototype classifier on the starting features (61.8 %, JOURNAL 2026-11-07 coverage init) is a weaker object
than the full-data ridge probe and not a ceiling. **[empirical, ours]** The near-frozen case (3,000 AdamW steps at
3·10⁻⁵ with cosine) moves each weight by up to about 0.045, two and a half times the head's initial scale, so the head
trains fully and the backbone leaves the kernel regime: the long-schedule limit is a feature-learning bilevel problem
whose inner solution is the min-displacement-from-init fit (Vicol et al. 2022, Theorem 3.1, proven for quadratics
only), and no theorem I found covers it. The in-flight Part A results say what the images are worth to such a
learner: `foden_v9` on unseen seeds 0 / 1 / 2 goes 44.0 / 42.6 / 50.0 (5 steps) → 75.1 / 73.6 / 77.5 (3,000 steps),
peaking at 77.7 / 76.4 / 80.5 between steps 50 and 300 and sliding slowly after; `gvardiol_v3` on seeds 0 / 1 / 2
goes 55.7 / 60.4 / 61.4 → 81.8 / 82.4 / 83.0 with an almost flat curve from step 25 on (81.6 / 81.5 / 83.2 at step
25); the real `haaland` start
at 5 steps on seeds 0–2 is 46.0 / 50.9 / 47.3, and the 3,000-step runs of both real starts had not finished.
**[empirical, ours, in-flight]** Three readings, the first two to be settled by the pending control runs: the images
contain a lot of transferable class content that the 5-step evaluator cannot extract (consistent with Hard Truths'
Appendix H.3 "compression–extraction trade-off": distilled sets keep improving with longer student training while
coresets saturate); the early peak-then-decline of `foden_v9` is the signature of a set tuned to one early trajectory
(Yang et al. 2024, Section 4.2–4.3: distilled data are fully "recognised" by iteration 150 and training then sits in a
flat region), whereas the flat curve of `gvardiol_v3` says a set optimised against sampled heads and crops encodes
content a fully trained head can use; and the 7-point gap between the two sets at 3,000 steps on the same unseen
seeds is the first direct measurement of what fitting the known evaluator costs once the evaluator is no longer
exploitable. **[inference]**

**What it means for the generator question at T = ∞.** In the kernel regime the question is whether the ten needed
feature-space points are in the image of the admissible pixel box. A generator's range is a subset of that box, so it
can only remove reachable feature points, never add them; its only possible contribution is to make the optimiser
find them. **[derivation]** In the feature-learning regime there is no theorem either way; the honest statement is
that the sign of the prior's effect is set by the mismatch argument of Section 3.3, not by the schedule.

---

## 5. The machine-teaching view of our two tracks

**In words.** Machine teaching is the inverse of machine learning: given a learner and a target, choose the smallest
or best training set that makes the learner produce the target. Our problem is machine teaching with a budget of ten
items, a target defined by test error rather than a parameter vector, and — for the robust track — a classroom of
learners rather than one. The field has names and some theorems for exactly these distinctions.

- **The formulation is ours.** Zhu (AAAI 2015, Eq. 9–11 and 14–17) writes teaching as a bilevel problem: minimise a
  teaching effort over training sets D subject to the learner's optimisation; relaxes exact teaching to a *teaching
  risk* ρ(A(D), θ*), and gives as one choice the learner's expected disagreement on test data (Eq. 14). Zhu, Singla,
  Zilles & Rafferty (2018, Eq. 9–11) give the budgeted form: minimise teaching risk subject to a teaching cost ≤ B.
  With cost = number of items, B = 10 and teaching risk = test error, that is dataset distillation word for word.
- **Our seed-42 track is the omniscient teacher of a clearbox student.** Zhu et al. 2018, §3.4: a *model-based*
  teacher knows the learning algorithm; for an SGD student that means "the initial parameter w₀, the loss or its
  gradient, and the learning rate". Liu et al. (ICML 2017, Section 4) call this the *omniscient teacher* and prove
  (Theorem 4) that for a convex loss satisfying a mild condition, a synthesis-based omniscient teacher brings an SGD
  student within ε of the target in O(log 1/ε) items, exponentially faster than random examples. **[proven for
  linear models and SGD]** Section 5 defines the *surrogate* teacher (sees only the student's outputs) and the
  *imitation* teacher (learns a copy of the student) as the less-informed cases — and the price of less information,
  in their analysis, is a slower rate, not impossibility, as long as the student is convex.
- **Our robust track is teaching many students at once.** Zhu et al. 2018, §3.6: with several students the teacher
  must use one set for all; "even if the teacher has perfect knowledge of each student's learning algorithm, it is in
  general impossible to perfectly teach all students"; the two formulations are the minimax risk over students (Eq.
  15–16) and the Bayes risk under a prior over students (Eq. 17–18). Our head-pool objective is Eq. 17 with the prior
  equal to the evaluator's own seed distribution over heads and crops; a backbone pool would extend the prior over
  architectures. Wang's M ≥ D (Section 3.3 of this report) and the Utility Boundary lower bound (Theorem 5.2) are the
  quantitative versions of "in general impossible". **[proven in their respective models]**
- **Constructive vs pool-based teaching is our pixel-vs-prior question, and the theory has a verdict for a known
  learner.** Zhu et al. 2018, §3.2 distinguish *synthetic/constructive* teaching (any item in feature space) from
  *pool-based* teaching (items from a finite pool) and name the *hybrid* — "start with a pool of candidate images, but
  for any image in the pool the teacher can perform mild synthesis by scaling, rotating, and cropping" — which is the
  competition's "optimised real images, no composites" setting. Liu et al. 2017, Definition 7 and Theorem 8: a
  rescalable pool-based omniscient teacher is exponentially teachable with a rate constant that degrades with the
  *pool volume* V(X) ∈ (0, 1], a measure of how well the pool spans the needed update directions; as V → 1 the rate
  approaches synthesis-based teaching, and with V < 1 "the rescalable pool-based teaching requires more samples than
  the synthesis-based teaching". **[proven for linear models with SGD]** Restricting the set to a generator's manifold
  is pool-based teaching with pool volume set by how well the manifold spans the evaluator's gradient directions. For
  a known learner it can only cost teaching efficiency; nothing in this theory gives it a gain. For many students the
  theory is silent; the empirical record (Section 3.3) is what says the restriction can buy robustness.
- **Teaching dimension is the formal notion of "information" the brief asked for.** Classic teaching dimension
  (Goldman & Kearns, via Liu & Zhu 2016, Section 2) is the smallest set that pins a version-space learner to a target.
  Liu & Zhu (2016, Theorem 1) extend it to regularised empirical-risk learners with a degree-of-freedom lower bound
  LB1 = d − rank(A) + 1, and Proposition 1 / Corollary 1 show the teaching dimension of homogeneous ridge regression
  is **one** (the item x₁ = aθ*, y₁ = (λ + ‖x₁‖²)/a teaches any target exactly). **[proven]** Chen et al.'s "k points
  for k classes" (Section 4.2 of this report) is the multi-output version. Liu et al. 2017 define the *iterative
  teaching dimension* as the number of items an omniscient teacher needs for an iterative learner — which depends on
  the optimiser, not only the model. For our evaluator the right object is therefore the budgeted teaching risk of a
  5-step (or 3,000-step) AdamW learner under the hybrid pool constraint; nobody has computed it for a deep network,
  and Section 4.1's sign-kernel picture is the closest thing to a first-order answer: the capacity is 50 fixed-height
  kernel atoms. The bit count of ten PNGs is irrelevant to it, as the brief suspected.

**What the theory says about robustness across learners.** For convex learners, less information about the student
slows teaching but does not block it (Liu et al. 2017, Section 5). For a classroom, exact teaching is impossible in
general and the right objective is minimax or Bayes risk (Zhu et al. 2018, §3.6). No theorem says pool-based sets are
more robust across students than constructive ones; that is an empirical regularity of the dataset-distillation
literature (real images lose almost nothing across architectures; constructed ones lose a lot), with the mechanism of
Section 3.3 (Ilyas; our F1) as the explanation.

---

## 6. Experiments that would settle the open points, ranked by information per GPU-hour

1. **Closed-form frozen-feature test (about 0.5 GPU-h, mostly CPU).** Fit the full-data ridge/logistic probe on
   frozen ViT CLS features of the 18,900 training images. Build Chen et al.'s ten feature points from the `haaland`
   start (Corollary 4.1.1: labels = full-data model's predictions on the ten real images, then the closest D), and
   confirm that a ridge head trained on those ten feature points reproduces the full-data probe on validation (it
   must, by Theorem 5.1). Then optimise ten images in the pixel box to hit those feature points, record the feature
   residual and the probe accuracy the realised images give. This answers, for the frozen-backbone limit, whether the
   ten "perfect" points are in the image of the pixel box (Theorem 5.2's question) and by how much the box misses.
   Repeat with the images constrained to the flow prior's range to see what the generator removes. Highest
   information per hour because it is the only experiment that directly tests a theorem's assumption in our setting.
2. **Part A completion (already running, about 2.5 min per run).** The three comparisons the brief lists, plus the
   curve. Specifically watch whether `none__real10` at 3,000 steps lands near `gvardiol_v3`'s 82: if it does, the
   distilled pixels are early-dynamics steering and the images' class content is their start's; if `gvardiol_v3`
   stays 10+ points ahead, the set carries content a long schedule can read and the "early dynamics" story in the
   paper draft is wrong for this setup. The same check for `foden_v9` against `haaland_start` (73–78 vs ?) tells
   whether seed-42 fitting became a handicap.
3. **Estimation gap in one evaluation (20 s).** Score `foden_v9` at seed 42 on its scoring pool (the training images
   it was fitted on) and compare with validation 83.23. A gap above 2 points means the estimation gap is real and a
   prior or a larger pool has something to fix; a gap below 1 point closes Section 3.2.
4. **Per-head ceilings (minutes each).** Box oracle and 5-step real-gradient oracle for seeds 0–2. Pins the
   short-schedule ceiling per head instead of assuming the seed-42 values; tells how far the robust track (58.8) is
   from what its own learners allow.
5. **Optimisation gap at seed 42 (about 4 h per run, 3 runs).** The `foden_v9` recipe from three other real starts
   (different `haaland`-style selections) and one noise start. The spread of the finals is the basin variability; if
   all land within a point of 83.2 the optimisation gap is small and the generator question is closed for the known
   evaluator; if they spread by 5 points there is a better basin to look for, and a parameterisation that changes
   the landscape is worth one run.
6. **Generator vs pixel at seed 42, equal compute (about 4 h).** The flow prior on the exact-crop track with a lower
   latent learning rate (the `__lr0.5x` arm), 2,000 iterations, scored at seed 42. Prediction, from Section 3.1:
   below `foden_v9`. A result above it would be the first same-learner generator win in the literature and would
   overturn the 85 % in Section 1.
7. **Kernel-behaviour check (minutes).** The D3 linearity test: compare the evaluator's logits after five steps with
   the first-order prediction from one JVP over validation. If the error is small, Section 4.1's 50-atom capacity
   picture is validated and the sign-kernel becomes a usable design tool (choose crops/images to place atoms); if
   large, the capacity argument stays a bound only.
8. **Which learners see the texture (about 1 GPU-h).** Ilyas-style: train the evaluator on `foden_v9` minus its
   start (the texture delta added to neutral images) and on the start alone, across the F1 panel. This separates
   "transferable off-manifold feature" from "learner-specific artefact" per architecture and would tell whether a
   manifold prior should target the stem or the whole network. Lower rank because it refines a mechanism rather
   than deciding a direction.

---

## 7. Annotated bibliography

Each entry: what it contributes to this question, and the exact place relied on. Venue/year/ID as verified on the
page I opened; where the brief's recollection differed, the correction is noted.

**Unrolled / bilevel**

- Maclaurin, Duvenaud & Adams. *Gradient-based Hyperparameter Optimization through Reversible Learning.* ICML 2015,
  arXiv 1502.03492. Section 3.3 "Optimizing training data": ten MNIST images with fixed labels 0–9 learned by
  backprop through training, validated on 10,000 images — the first distilled training set, three years before Wang.
- Wang, Zhu, Torralba & Efros. *Dataset Distillation.* arXiv 1811.10959 (2018). Section 3.3, Eq. 6–8: for linear
  regression with one GD step and arbitrary init, M ≥ D distilled points are necessary (confirms the brief's recollection;
  the statement is for *arbitrary* initialisation, not "random inits" in the sampled sense). Section 3.2 Eq. 4: the
  expectation-over-inits objective. Section 4.1 text: fixed vs random init 93.76 / 79.50 (MNIST, 10 images) and 54.03 /
  36.79 (CIFAR-10, 100 images).
- Feng, Vedantam & Kempe. *Embarrassingly Simple Dataset Distillation.* ICLR 2024, arXiv 2311.07025 (RaT-BPTT).
  Section 3 and Figure 3: meta-gradient instability from Hessian products over 120-step unrolls; Algorithm 1: random
  truncation window; Appendix C.2: window:unroll about 1:3, unroll 2–5× window; Table 1: CIFAR-10 IPC 1 53.2 vs MTT
  46.3, KIP 49.9, FRePo 46.8, RCIG 53.9. Fresh random init per outer step; Adam inner optimiser at 10⁻³.
- Deng & Russakovsky. *Remember the Past: Distilling Datasets into Addressable Memories for Neural Networks.* NeurIPS
  2022, arXiv 2206.02916. Section 4.2 and Table 8: full unrolled BPTT with momentum over 150–200 inner steps beats
  short no-momentum unrolls (40.5 → 49.1 at IPC 1 on CIFAR-10 in the ablation); Table 1: 66.4 at IPC 1 with shared
  bases — a factorised (composite) parameterisation, not admissible here.
- Vicol, Lorraine, Pedregosa, Duvenaud & Grosse. *On Implicit Bias in Overparameterized Bilevel Optimization.* ICML
  2022, arXiv 2212.14032. Theorem 3.1 (quadratic inner/outer): cold-start bilevel with exact hypergradients converges
  to the outer solution of minimum distance from the outer init — the formal version of our lock-in. Section 4.1:
  warm-start distillation leaks information into the inner weights (two learned points "teach" a ring classifier only
  through the trajectory).
- Bao, Wu, Li, Zhu & Zhang. *Stability and Generalization of Bilevel Programming in Hyperparameter Optimization.*
  NeurIPS 2021, arXiv 2106.04188 (the arXiv page names no venue; NeurIPS 2021 per the brief). Definition 1, Theorems 1–3: expected generalisation gap of unrolled differentiation of order
  T^κ/m, with Lipschitz/smoothness constants growing as (1+ηγ)^K and (1+ηγ)^{2K}; Appendix B worst case exponential in K.
- Metz, Freeman, Schoenholz & Kachman. *Gradients are Not All You Need.* arXiv 2111.05803 (2021). Section 2, Eq. 7–8:
  gradients through iterated maps are products of Jacobians; spectral radius > 1 gives exploding variance; black-box
  estimates can have lower variance (Figure 1). Section 3.2: the meta-learning case.
- Wu, Ren, Liao & Grosse. *Understanding Short-Horizon Bias in Stochastic Meta-Optimization.* ICLR 2018, arXiv
  1803.02021. Section 2.2, Theorems 1–3: greedy learning-rate schedules are optimal only for deterministic or spherical
  noisy quadratics; otherwise they decay too fast (introduction). About learning-rate meta-parameters, not data.

**Kernel / theory**

- Nguyen, Chen & Lee. *Dataset Meta-Learning from Kernel Ridge-Regression.* ICLR 2021, arXiv 2011.00050 (KIP).
  Section 2, Definitions 2–3 (ε-approximation of datasets by the loss of the trained model); Section 3, Eq. 7 (the KRR
  loss); Appendix Theorem 1 (linear kernel: gradient-descent KIP converges generically and reaches a least-squares
  classifier once the set has at least C points); Theorem 3 (the infimum of the KIP loss is a projection residual).
- Nguyen, Novak, Xiao & Lee. *Dataset Distillation with Infinitely Wide Convolutional Networks.* NeurIPS 2021, arXiv
  2107.13034. Table 1: CIFAR-10 IPC 1 KRR 64.7 (ConvNet NTK, learned labels); Table 2: the same images train a finite
  ConvNet to 49.9 (−9.2) — the kernel-to-network gap at IPC 1. Section 3.2: sampling kernels during KIP makes sets
  robust across the sampled kernels.
- Zhou, Nezhadarya & Ba. *Dataset Distillation using Neural Feature Regression.* NeurIPS 2022, arXiv 2206.00719
  (FRePo). Section 2.2: closed-form last-layer KRR on a partially trained network with a model pool, no unroll; no
  theorem relating it to the bilevel objective. Table 1: CIFAR-10 IPC 1 46.8 (KRR 47.9). Table 2: cross-architecture
  retention 65.5 → 57.7–61.9 vs MTT 64.4 → 34.2–49.2.
- Loo, Hasani, Amini & Rus. *Efficient Dataset Distillation using Random Feature Approximation.* NeurIPS 2022, arXiv
  2210.12067 (RFAD). NNGP via random finite networks, Platt-scaled cross-entropy; Table 1: CIFAR-10 IPC 1 KRR 61.1 (fixed
  labels), KIP 59.1 / 64.7; Table 2: finite-network transfer 53.6 vs KIP 49.9.
- Maalouf, Tukan, Loo, Hasani, Lechner & Rus. *On the Size and Approximation Error of Distilled Sets.* NeurIPS 2023,
  arXiv 2305.14113 (the proceedings title says "Distilled Datasets"). Assumption 1; Theorem 2 (RFF approximation of
  shift-invariant KRR with s_φ = Ω(d_λ log d_λ) features); Theorem 3: existence of a distilled set of size s_φ + 1 with
  explicit error bounds. Size is governed by the kernel's effective dimension, not by the class count.
- Chen, Huang & Weng. *Provable and Efficient Dataset Distillation for Kernel Ridge Regression.* NeurIPS 2024, no arXiv
  version found (opened the proceedings PDF; OpenReview id WI2VpcBdnd). Theorem 4.1 / 5.1: k points (one per class)
  are necessary and sufficient to recover the full-data ridge weights in feature space, with the λ_S ≤ 1/(4σ'₁²)
  condition; Corollary 4.1.1: closest-to-real solution; Section 5.1 Examples 5.1–5.4: surjective maps where the images
  can be computed; Theorem 5.2: for injective non-surjective deep nets one point per class is in general insufficient;
  Theorem 5.3: k + 1 can suffice for deep linear nets; Theorem 6.1: KIP-type losses reach zero exactly under these
  conditions. The brief's recollection ("one point per class recovers the full ridge solution, assuming a surjective
  feature map") is accurate.
- Izzo & Zou. *A Theoretical Study of Dataset Distillation.* NeurIPS 2023 M3L workshop (OpenReview id dq5QGXGxoJ); not
  on arXiv. **Abstract only** (the PDF was behind a bot wall): one point suffices for generalised linear models; linear
  regression distillation of size independent of n; impossibility for logistic regression constructions and for
  kernel regression in general. Theorem statements not verified.
- Malladi, Wettig, Yu, Chen & Arora. *A Kernel-Based View of Language Model Fine-Tuning.* ICML 2023, arXiv
  2210.05643. Definitions 3.2–3.4 (kernel behaviour, kernel analog, NTK), Definition 4.1–4.4 and Theorem 4.3: early-stage
  Adam = SignGD with the (asymmetric) sign kernel. Used for the 50-atom capacity derivation in Section 4.1.
- Kingma & Ba. *Adam: A Method for Stochastic Optimization.* ICLR 2015, arXiv 1412.6980. Section 2.1: |Δ_t| ≤ α except
  in the sparsest case, and the bias-corrected first step is α·sign(g₁); the "trust region" reading of α.
- *Utility Boundary of Dataset Distillation.* arXiv 2512.05817 (v3; the brief and our earlier notes call it ICML 2026,
  which the arXiv page does not confirm). Theorem 4.2 (single configuration), Theorem 5.1 / Corollary 5.3 (coverage
  law: required k grows linearly with the covering entropy of the configuration family), Theorem 5.2 (lower bound for
  any algorithm), Assumptions 4.1 and 5.1; Section 7 slopes (CIFAR-10: MTT 0.09, DC 0.15, DSA 0.19, DM 0.23).

**What distilled data encodes**

- Yang, Zhu, Deng & Russakovsky. *What is Dataset Distillation Learning?* ICML 2024, arXiv 2406.04284. Section 3: mixing
  distilled with real images can lower accuracy; clipping BPTT pixels to [0, 1] drops 58 → 44; Section 4.2 Figure 5:
  distilled data fully "recognised" by iteration 150 while real test accuracy keeps rising; Section 4.3: flat
  curvature region after about iteration 300; Appendix E Figure 24: continuing training on distilled data after real
  data adds < 2 % (BPTT, TM) or hurts (DM, GM); Appendix F Table 2: real-image init nearly doubles cross-architecture
  transfer; Appendix D: no out-of-class memorisation beyond random real.
- Ilyas, Santurkar, Tsipras, Engstrom, Tran & Madry. *Adversarial Examples Are Not Bugs, They Are Features.* NeurIPS
  2019, arXiv 1905.02175. Section 2 definitions; Section 3.2 Table 1 (D_rand 63.3 %, D_det 43.7 % on CIFAR-10 from
  non-robust features alone); Section 3.3 Figure 3 (transfer tracks how well an architecture learns the features);
  Section 4 Theorems 1–3 (Gaussian model).

**Generalisation of bilevel / meta objectives**

- Xu & Raginsky. *Information-theoretic analysis of generalization capability of learning algorithms.* NeurIPS 2017,
  arXiv 1705.07809. Theorem 1: expected generalisation gap ≤ √(2σ² I(S; W)/n) for σ-sub-Gaussian losses.
- Amit & Meir. *Meta-Learning by Adjusting Priors Based on Extended PAC-Bayes Theory.* ICML 2018, arXiv 1711.01244.
  Theorem 2 (Section 3.2): transfer-error bound with a per-task √((KL(Q‖P) + E KL(Q_i‖P) + log)/(2(m_i−1))) term and
  an environment √((KL(Q‖P) + log)/(2(n−1))) term; bounded loss, i.i.d. tasks.
- Rothfuss, Fortuin, Josifoski & Krause. *PACOH: Bayes-Optimal Meta-Learning with PAC-Guarantees.* ICML 2021, arXiv
  2002.05551. Theorem 2 (Section 4): KL terms weighted by (1/λ + 1/(nβ)) and 1/β, confidence term in n and m; bounded
  or sub-gamma losses; Proposition 1: closed-form PAC-optimal hyper-posterior.

**Machine teaching**

- Zhu. *Machine Teaching: An Inverse Problem to Machine Learning and an Approach Toward Optimal Education.* AAAI 2015
  (author PDF at pages.cs.wisc.edu; no arXiv). Eq. 1–2 and 9–11: teaching as a bilevel problem; Eq. 12–17: relaxation to
  a teaching risk, including expected disagreement on test data (Eq. 14); the "probing" idea for an unknown learner.
- Zhu, Singla, Zilles & Rafferty. *An Overview of Machine Teaching.* arXiv 1801.05927 (2018). Eq. 4–11: generic,
  cost-constrained and budget-constrained forms; §3.2 constructive vs pool-based vs hybrid teaching; §3.4 model-based
  (clearbox) vs graybox vs model-free students; §3.6 many students: minimax (Eq. 15–16) and Bayes risk (Eq. 17–18),
  with the remark that perfectly teaching all students is in general impossible; §4.1 teaching dimension as a special
  case.
- Liu, Dai, Humayun, Tay, Yu, Smith, Rehg & Song. *Iterative Machine Teaching.* ICML 2017, arXiv 1705.10470. Section 4:
  omniscient teacher, Eq. 3–4 (difficulty and usefulness of an example); Theorem 2 (teaching monotonicity); Theorem 4
  (exponential synthesis-based teaching); Definition 7 (pool volume) and Theorem 8 (rescalable pool-based teaching,
  rate degrading with pool volume); Section 5: surrogate and imitation teachers.
- Liu & Zhu. *The Teaching Dimension of Linear Learners.* arXiv 1512.02181 (JMLR 2016). Section 2: classic teaching
  dimension and its limits; Theorem 1 (LB1 = d − rank(A) + 1), Theorem 2 (regularisation lower bound), Proposition 1 /
  Corollary 1 (teaching dimension 1 for homogeneous ridge regression), Proposition 2 / Corollary 2 (⌈λ‖θ*‖²⌉ for SVM).

**Generative distillation and the empirical record**

- Cazenavette, Wang, Torralba, Efros & Zhu. *Generalizing Dataset Distillation via Deep Generative Prior.* CVPR 2023,
  arXiv 2305.01649 (GLaD). Frozen StyleGAN-XL, intermediate feature space F_n with W+ codes (Figure 3 layer ablation).
  Table 1: cross-architecture IPC-1 gains; Table 6 (Appendix D): same-architecture results mixed, MTT worse; Table 3–4:
  randomly initialised, Pokémon and FFHQ generators work about as well as the ImageNet one.
- Zhao & Bilen. *Synthesizing Informative Training Samples with GAN.* arXiv 2204.07513 (NeurIPS 2022 workshop)
  (IT-GAN). Frozen BigGAN, learned latents, distribution-matching loss (Eq. 2) plus a diversity regulariser (Eq. 3);
  Tables 1–2: whole-set and 25 %-storage comparisons against DM only; no result at 1–50 images per class.
- Wang, Gu, Zhou, Zhu, Jiang & You. *DiM: Distilling Dataset into Generative Model.* arXiv 2303.04707 (2023; ECCV 2024
  workshop). Conditional GAN with logit matching against a models pool; Table 2: CIFAR-10 51.3 / 66.2 / 72.6 at INPC
  1/10/50 vs MTT 46.3 / 65.3 / 71.6; Table 7: cross-architecture at INPC 10. Images re-sampled on the fly, 1,000-epoch
  students, budget in forward passes.
- Gu, Vahidian, Kungurtsev, Wang, Jiang, You & Chen. *Efficient Dataset Distillation via Minimax Diffusion.* CVPR 2024, arXiv 2311.15529. DiT fine-tuned with representativeness/diversity terms (Eq. 3–5);
  Table 1 (ImageWoof IPC 10/50) and Table 3 (ImageNette); no IPC 1; follows IDC's 2,000-epoch protocol on subsets and
  RDED's on ImageNet-1K.
- Su, Hou, Gao, Tian & Tang. *D⁴M: Dataset Distillation via Disentangled Diffusion Model.* CVPR 2024, arXiv
  2407.15138. Stable Diffusion v1-5 latents, k-means prototypes, training-time
  matching with teacher soft labels (Eq. 7–8); Table 2 vs SRe2L; explicitly no hard-label results ("prone to low
  accuracy").
- Yin, Xing & Shen. *Squeeze, Recover and Relabel.* NeurIPS 2023, arXiv 2306.13092 (SRe2L). Section 3 (three stages;
  soft labels per crop at τ = 20); Table 4: ImageNet-1K IPC 10/50 21.3 / 46.8 (ResNet-18); Table 2: shorter squeeze
  recovers better.
- Sun, Shi, Yu & Lin. *On the Diversity and Realism of Distilled Dataset: An Efficient Dataset Distillation
  Paradigm.* CVPR 2024 (the arXiv page itself names no venue), arXiv 2312.03526 (RDED). Realism-scored real crops, N = 4 stitched patches, FKD soft
  labels; Table 2: ImageNet-1K IPC 1/10/50 6.6 / 42.0 / 56.5 vs SRe2L 0.1 / 21.3 / 46.8; Table 8: label reconstruction is
  the largest single gain (15.2 → 42.1); Table 9: realism selection vs random/herding/k-means.
- Xu, Ghamisi & Weng. *Toward Realistic Remote Sensing Dataset Distillation with Discriminative Prototype-guided
  Diffusion.* IEEE TGRS 2026, arXiv 2601.15829 (ID confirmed; v3 Oct 2026). Stable Diffusion 2 + Text2Earth LoRA;
  UCM/AID/NWPU at IPC 5–20; Table IX: k-means coreset beats DPD at every IPC; no IPC 1, no EuroSAT.
- Cazenavette et al. *Dataset Distillation for Pre-Trained Self-Supervised Vision Models.* NeurIPS 2025, arXiv
  2511.16674 (Linear Gradient Matching). Random linear head per step, cosine gradient matching on frozen ViT-B features,
  linear probe to convergence; Table 1 (IPC 1: distilled 87.2 vs centroids 80.6 vs random 64.3 on ImageNet-100); Table
  3 ablation (pyramid and augmentation matter mostly cross-model).

**Evaluation-protocol critiques**

- Li et al. (52 authors). *DD-Ranking: Rethinking the Evaluation of Dataset Distillation.* arXiv 2505.13300 (v3, Sept
  2025). Section 2.2–2.3 (random images with soft labels beat distilled ones; augmentation removal collapses EDC/RDED);
  Section 3.2–3.3 (HLR, IOR, LRS, ARS defined); Table 3: under hard labels on CIFAR-10 IPC 1 the lowest HLR are DATM
  41.9 and MTT 42.2 — trajectory/unrolled methods, no generative method on top.
- Dey, Sahdev, Bhati, Mopuri & Babu. *Rethinking Dataset Distillation: Hard Truths about Soft Labels.* CVPR 2026 oral,
  arXiv 2604.18811 (ID confirmed). Table 1 (hard labels, ImageNet-1K IPC 10: random 5.10, SRe2L 2.82, D4M 5.68, Minimax
  6.32, RDED 14.34); Table 3 (CAD-Prune 12.57, CA2D 15.25); Section 4.1 (DCS: TM loss ≈ 0.999 for every set, no
  correlation); Appendix H.3 (compression–extraction trade-off: distilled sets keep improving with longer training,
  coresets saturate); Tables 6–8 (cross-architecture under hard labels).
- Mittal, Mehra & Kimball. *Rethinking Dataset Distillation for Classification: Do Distilled Sets Outperform Coresets?*
  arXiv 2606.18209 (v2, Nov 2026; ID confirmed). Tables 2–4 (hard labels, IPC 10/50: AUM/clustering coresets ≥ best DD
  on ImageNet-1K/100); Table 5 (compute); Appendix C.1 Table 7 (ViT-B/16 and Swin students, soft labels); Appendix
  C.2 Table 8 (IPC 1, ResNet-18/50: all methods 4.6–6.4).

**Surveys**

- Sachdeva & McAuley. *Data Distillation: A Survey.* TMLR 2023, arXiv 2301.04272. Section 2, Definitions 2–3
  (ε-approximate summary; the bilevel objective) and the "no free lunch" remark that transferability depends on the
  inductive bias of the learner in the objective; §2.1 the NTK side note; §2.5 factorisation; Section 5: the bilevel
  problem is NP-hard even with a linear inner problem (citing Vicente et al. 1994).
- Yu, Liu & Wang. *Dataset Distillation: A Comprehensive Review.* TPAMI 2023, arXiv 2301.07014. Section III-C4
  Propositions 1–3: for KRR, performance matching equals infinite-step parameter matching up to a constant;
  first-order distribution matching ≈ per-class gradient matching; second-order DM upper-bounds GM. Section III-D:
  generative parameterisations (IT-GAN Eq. 28, addressing matrices Eq. 29, HaBa/KFS Eq. 30).
- Lei & Tao. *A Comprehensive Survey of Dataset Distillation.* TPAMI 2023 (vol. 46 no. 1, 2024), arXiv 2301.05603.
  Section II-A Eq. 5 (expectation over data and init); Section III (meta-learning: BPTT and KRR) vs Section IV (data
  matching); IV-D: gradient matching as short-range parameter matching; Section IX-A: no theory relating budget to
  performance exists yet.

**Opened vs not opened.** Opened in full text (PDF or HTML): every paper above except Izzo & Zou (abstract only, via
the NeurIPS 2023 virtual page). Not opened and therefore not cited: Goldman & Kearns 1995 (classic teaching dimension;
taken from Liu & Zhu's and Zhu et al.'s summaries), Jacot et al. 2018 and Lee et al. 2019 (NTK; taken from KIP's and
Sachdeva's statements), Balles & Hennig 2017 (sign descent; Kingma & Ba and Malladi cover what was needed). Downloads
are in the scratchpad folder `partB_downloads/` and were never executed; extracted text and notes are in
`partB_notes/`.
