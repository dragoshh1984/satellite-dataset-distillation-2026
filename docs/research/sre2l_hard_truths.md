# SRe2L and "Hard Truths about Soft Labels": what transfers to our evaluator

Research pass, 2026-10-30. Both papers read in full (Hard Truths: arXiv HTML v1, incl. appendices; SRe2L:
arXiv PDF + the authors' code, VILA-Lab/SRe2L `recover/`, `*small_dataset/`, and zeyuanyin/tiny-imagenet
`train_rn18.sh`; RDED: LINs-lab/RDED `synthesize/`, `argument.py`, scripts). User direction: try the
methods **as published**, even where they overlap with things already tried; implement everything derived.

---

## 0. The plain version first

- **SRe2L** builds images without ever training a student on them. It trains one model on the full data
  ("squeeze"), then turns noise into images that this model classifies confidently *and* whose
  per-layer feature statistics look like the real data's ("recover"), and finally attaches soft
  labels from the same model ("relabel"). Almost all of its reported accuracy comes from the soft
  labels. Our evaluator only reads hard labels, so we can run squeeze + recover but not relabel.
- **Hard Truths** measures what SRe2L-style methods are worth once soft labels are taken away. Answer:
  very little. On ImageNet-1K at 10 images/class with hard labels, SRe2L gets 2.8% vs 5.1% for random
  real images. Only RDED (pick the most confidently classified crop of real images) beats random
  there. Two further claims matter for us. First, with hard labels the *difficulty* of the chosen
  samples must match the training budget: a tiny budget wants easy samples. Second, they score
  difficulty with a model trained under the same budget as the student (CAD-Prune), then build the
  set from the most confident crops of those samples (CA2D).
- **What this means for us.** We already live in the regime Hard Truths says is the honest one
  (hard labels, data quality matters). Our current recipe is a bilevel unroll of the exact
  evaluator, which is the opposite of SRe2L's "decoupled" shortcut. The papers predict SRe2L will do
  badly here, and RDED/CA2D-style selection will beat random real images. Whether they beat our
  evaluator-in-the-loop selection (`haaland`, 47.1% at step 0) is the open question. The cheapest
  useful thing in either paper may be the **DCS** check: correlate an objective with the official
  score over sets we already have, before spending GPU hours optimising it.

## 1. What each paper actually does (the parts we use)

### SRe2L (Yin, Xing & Shen, NeurIPS 2023, [2306.13092](https://arxiv.org/abs/2306.13092))
- **Squeeze.** Train a BN network on the full data. For 64×64 data (Tiny-ImageNet) the authors use
  ResNet-18 with conv1 → 3×3 stride 1 and no max-pool, from scratch: SGD 0.2, momentum 0.9, wd 1e-4,
  batch 256, 50 epochs (5 linear warm-up), cosine, RandomResizedCrop(64) + flip. A *shorter* squeeze
  recovers better (Tab. 2: 37.9 → 23.9 as the budget goes 50 → 400).
- **Recover.** Images start as N(0, 1) in normalised space. Adam lr 0.1 (Tiny), betas (0.5, 0.9),
  cosine to 0, 1k iterations (Tab. 7c; the released script uses 4k). Loss = CE(teacher(x̃), y) +
  α_BN · Σ_l (‖σ²_l(x̃) − RV_l‖₂ + ‖μ_l(x̃) − RM_l‖₂), α_BN = 1 (Tiny), first BN × 10 (code
  default). Each iteration applies one RandomResizedCrop + flip to the whole batch plus a ±4 px roll
  ("multi-crop optimisation"). Clip to valid pixels; keep the last iterate. No TV / ℓ2 prior.
- **Relabel.** FKD-style soft labels per crop at temperature 20. **Not usable**: baseline.py trains
  on hard labels from labels.csv.
- For ViTs the authors swap LayerNorm for BatchNorm ("BN-ViT") and train it from scratch. Not usable
  as-is: our teacher would have to be a from-scratch BN-ViT-B, and the evaluator is the pretrained
  LN ViT. The transferable part is the idea of matching per-layer statistics, which DCS tests below
  (`vit_stat`).

### Hard Truths (Dey, Sahdev et al., CVPR 2026 oral, [2604.18811](https://arxiv.org/abs/2604.18811))
- **Label regimes** (IN-1K, ResNet-18, Tab. 1): the HL (hard-label) column is ours.

  | method | HL IPC 10 | HL IPC 50 | SL+KD IPC 10 |
  |---|---|---|---|
  | random real | 5.10 | 28.52 | 28.82 |
  | SRe2L | 2.82 | 9.79 | 30.94 |
  | RDED | 14.34 | 38.49 | 32.10 |
  | EL2N-Best (tuned window) | 10.33 | 38.06 | 33.62 |
  | CAD-Prune (coreset) | 12.57 | 40.21 | — |
  | CA2D | **15.25** | **41.72** | — |

  With soft labels everything converges to the teacher; with hard labels sample quality decides.
- **Difficulty must match compute.** Easy samples win at low IPC / low compute, harder ones at high
  (Fig. 2c, Sorscher et al.). Fixed scores (EL2N-hardest, Dyn-Unc) fail across budgets.
- **CAD-Prune** (Eqs. 1–2). Train on the full data *with the downstream compute budget and LR
  schedule*; EL2N S = ‖p − onehot(y)‖₂ at each epoch; U_k = sample std of S over J consecutive epochs;
  CAD = mean of U_k over the W windows k = K−J−W … K−J−1 (IN-1K: J = 6, W = 2). Keep the highest-CAD
  samples, class-balanced. Ablation (Tab. 14): scoring with the compute-matched run beats scoring with
  an early checkpoint of a long run by **+9.3 / +7.5** points (IPC 50 / 100).
- **CA2D.** RDED's selection, but the candidate pool is the CAD-Prune coreset. RDED: per class, mipc
  candidates (300 in the IN-1K scripts), num_crop patches each (RandomResizedCrop, ratio 1, scale
  0.08–1), keep each image's lowest-CE patch under a full-data observer, keep the lowest-CE patches,
  stitch factor × factor of them per image. **Factor ≥ 2 is banned here** (a composite of several
  training images). Factor 1 is a published variant (Tab. 11, "CA2D (factor=1)").
- **DCS.** Spearman ρ between a distillation objective L(S) and the error of a model trained on S,
  over a library of precomputed sets. TM's objective scores ρ ≈ 0 on ResNet-18 (the loss sits at
  ≈ 0.999 for every set); SRe2L's and DWA's objectives show no correlation with generalisation.
- **Compression–extraction trade-off** (App. H.3). Distilled sets keep improving with longer
  student training, whereas coresets saturate. Squeezing more information into fewer images makes it
  slower to extract. Our student gets exactly 5 steps, so this argues for objectives that unroll
  those 5 steps (ours) over decoupled synthesis.

## 2. Mapping onto our evaluator

| paper component | usable? | what we run | deviation from the paper |
|---|---|---|---|
| SRe2L squeeze (Tiny config) | yes | `kroos`: ResNet-18-tiny from scratch, 50 ep | normalised by our train mean/std (they used Tiny's) |
| SRe2L recover | yes | `kroos`: 4k iters (released script); `kroos_v2`: 1k (Tab. 7c), same squeeze | none (IPC 1 → batch of 10, one per class) |
| SRe2L relabel | **no** | — | hard labels only; the run is SRe2L's HL row |
| BN-ViT | no | — | the evaluator is the pretrained LN ViT; statistic matching tested by DCS instead |
| CAD-Prune | yes | `griezmann`: compute-matched runs = the evaluator's 5 AdamW steps on random 10-image batches from the full train split, from θ0 | K = 5 steps → J = 3, W = 2 (paper J = 6); 8 runs averaged (paper: 1) |
| CA2D | factor 1 only | `griezmann_v2`: pool = top-300 CAD per class, 5 crops each, observer `saola` | factor 1; observer = our full-data ViT (98.7%) |
| RDED (CA2D's control) | factor 1 only | `vitinha`: random 300 per class, 5 crops | factor 1 |
| DCS | yes | `zubimendi`: 1,383 scored 10-image snapshots from 64 runs | error = 1 − official val acc (paper: test loss) |
| SL / SL+KD regimes | no | — | baseline.py has no soft-label path |

Each set is scored with the unmodified baseline.py (`scripts/eval_set.py`). For the selection arms the
references are the n = 10 starts we already know (official val at step 0):

| reference set (n = 10) | official val acc |
|---|---|
| random real, 5 sampling seeds (`kagu`) | 30.3% mean (25.4–36.4) |
| most typical per class (`mbappe` step 0) | 36.6% |
| evaluator-searched, 24 typical candidates/class (`haaland` = `salah_v14` step 0) | 47.1% |
| nested inner 10 of `bellingham_v4` (`odegaard_v3` step 0) | 45.0% |

## 3. What to expect, and what would change the plan

- `kroos` / `kroos_v2` (SRe2L, hard labels): the paper's own HL numbers put SRe2L **below random
  real**. Expect ≤ 30%. If it lands above typical (36.6%), SRe2L's statistic matching carries more
  signal on this small, low-resolution, 10-class problem than on IN-1K, and a SRe2L start for our
  unroll becomes worth a run.
- `vitinha` (RDED f1) and `griezmann_v2` (CA2D f1): expected above random. CA2D minus RDED isolates
  the effect of the CAD pool. The observer is near-saturated (median patch CE ≈ 1e-3 in the CPU smoke
  test), so "most confident patch" mostly picks among already-easy images. That is exactly the
  easy-sample bias Hard Truths criticises in RDED.
- `griezmann` (CAD-Prune coreset): with 5 steps the "still being learned" samples could be hard,
  atypical ones. That would conflict with the low-compute → easy finding unless the compute matching
  does its job. A low score here is still informative: it tells us whether high-CAD = useful at our
  budget.
- `zubimendi` (DCS): ρ > 0 for `vit_stat` or `rn_sre2l` would justify adding that term to the
  unroll's outer loss. ρ ≈ 0 says don't bother. `obs_ce` tests RDED's criterion on our own sets.
  Read the within-run ρ before the pooled ρ: across runs, recipe differences dominate.
- **Follow-ups (auto-queued as results land).** Any as-published set that beats typical (36.6%) at
  step 0 becomes the init of the `salah_v14` recipe (one change: `--init-from`; control `salah_v14`
  71.43 from the `haaland` start). The paper's question is whether *selection* beats our
  evaluator-in-the-loop selection after distillation, not only before it.

## 3b. Results and adaptations (2026-10-30)
As published: CAD-Prune 40.7%, RDED f1 38.9%, CA2D f1 35.5%, SRe2L 8.8–11.2% (n = 10; references above). DCS:
SRe2L's BN term within-run ρ −0.80 (wrong direction), RDED observer CE +0.52 (+0.15 with the step trend removed).
Adapted arms (one fix each, see JOURNAL 2026-10-30): compute-matched observer for RDED/CA2D (`vitinha_v3`,
`griezmann_v4`), SRe2L recover against the ViT with LayerNorm statistics (`kroos_v3`, from real images `kroos_v4`), CAD
band as a pre-filter of our evaluator search (`haaland_v2`), RDED observer CE as an outer-loss term (`camavinga`).

## 4. Sources
- Yin, Xing, Shen. Squeeze, Recover and Relabel. [arXiv 2306.13092](https://arxiv.org/abs/2306.13092); code [VILA-Lab/SRe2L](https://github.com/VILA-Lab/SRe2L); squeeze recipe [zeyuanyin/tiny-imagenet](https://github.com/zeyuanyin/tiny-imagenet).
- Dey, Sahdev, Bhati, Mopuri, Babu. Rethinking Dataset Distillation: Hard Truths about Soft Labels. [arXiv 2604.18811](https://arxiv.org/abs/2604.18811) (CVPR 2026 oral; no code released).
- Sun et al. On the Diversity and Realism of Distilled Dataset (RDED). [arXiv 2312.03526](https://arxiv.org/abs/2312.03526); code [LINs-lab/RDED](https://github.com/LINs-lab/RDED).
- Qin et al. A Label is Worth a Thousand Images in Dataset Distillation. NeurIPS 2024 (soft labels drive SRe2L's gains).
