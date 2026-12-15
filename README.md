# Distilling a land-cover dataset into 10 images — Team Kakapo

Our entry for the [Data-Centric Land Cover Classification Challenge 2026](https://www.kaggle.com/competitions/data-centric-land-cover-classification-challenge-26)
(MVEO workshop @ BMVC 2026).

**Result: 5th of 34 teams, score 0.79999** (leaderboard as of 2026-12-15; our public and private scores are identical).

| rank | team | score |
|---|---|---|
| 1 | Gordy Li | 0.82666 |
| 2 | Nguefack Uriel | 0.82480 |
| 3 | vinicius simm | 0.81925 |
| 4 | Lynch James | 0.80184 |
| **5** | **Kakapo** | **0.79999** |
| 6 | cris woz | 0.79900 |

This branch holds only the two solutions we submitted. Every other experiment of the campaign (about 170 runs,
the journal, the findings register and the full report) is on the [`experiments`](../../tree/experiments) branch.

## The task

The training set is 18,900 satellite tiles (64×64 RGB, 10 land-cover classes). You hand in a *tiny* training set. The
organisers train a fixed model on it — ViT-B/16 from ImageNet weights, 5 epochs of AdamW, seed 42
([`baseline.py`](third_party/challenge_2026_public/baseline.py), vendored unchanged) — and score

```
score = 0.5 · test accuracy + 0.5 · (1 − ln n / ln 18900)        n = number of training images
```

Fewer images is worth a lot: at n = 10 (one per class) the size term alone gives 0.383, while the full training set
scores only 0.494 at 98.7 % accuracy. So both our sets have exactly **10 images**, and the whole problem is: which 10
images make the evaluator learn the most in its five epochs?

## The idea in one paragraph

We do not pick the 10 images — we **optimise their pixels**. We built a copy of the organisers' training run that is
differentiable end to end, so we can ask "if this pixel were slightly brighter, would the model trained on these images
classify real tiles better?" and follow that gradient. This is *dataset distillation* (Wang et al. 2018,
[arXiv:1811.10959](https://arxiv.org/abs/1811.10959)): an inner loop trains the model on the synthetic images, an outer
loop scores the trained model on real images and pushes the error back through the training steps into the pixels.

```mermaid
flowchart LR
    T["train/<br/>18,900 real tiles"] --> E["ViT-B/16 embeddings<br/>24 most typical tiles per class"]
    E --> S["Selection<br/>try candidates inside the<br/>simulated evaluator, keep the best"]
    S --> D["Distillation<br/>optimise the pixels through<br/>the simulated training run"]
    T -. "real batches score every step" .-> D
    D --> P["10 PNGs, one per class"]
    P --> B["baseline.py (official, untouched)<br/>5 epochs, seed 42"]
    B --> C["test predictions → submission.csv"]
```

Test images are never used anywhere in this pipeline; validation is only used to report accuracy.

## One optimisation step

```mermaid
flowchart TB
    X["10 synthetic images (the only thing being learned)"]
    subgraph inner["Inner loop — a differentiable replica of baseline.py"]
        direction LR
        A["crop + flip<br/>augmentation"] --> W0["ViT-B/16<br/>ImageNet weights + new head"]
        W0 --> W5["5 AdamW steps<br/>(= 5 epochs of 10 images)"]
    end
    X --> A
    W5 --> L["Outer loss<br/>cross-entropy of the trained model<br/>on a batch of real training tiles"]
    R["real train batch<br/>512 – 2048 tiles"] --> L
    L == "gradient through all 5 training steps" ==> X
```

Details that mattered (all in [`src/landcover/dd2018.py`](src/landcover/dd2018.py) and
[`scripts/distill_dd2018.py`](scripts/distill_dd2018.py)):

- **Exact replica.** The inner loop repeats `baseline.py`'s schedule step for step: AdamW (lr 3e-5 cosine, weight decay
  0.05), the seed-42 batch order, the `RandomResizedCrop(224, 0.75–1)` + flips augmentation re-implemented
  differentiably. The simulated accuracy stays within about 1 point of the real evaluator.
- **Real starting images, chosen by the evaluator.** Starting from real tiles beats starting from noise. The 24 most
  typical tiles of each class (by ViT embedding) are candidates; a coordinate-ascent search swaps them in and out and
  keeps the set on which the simulated evaluator scores best on held-back *training* tiles
  ([`scripts/select_evaluator_search.py`](scripts/select_evaluator_search.py)).
- **Adam-ε curriculum.** With the evaluator's real ε = 1e-8, Adam behaves almost like sign-SGD and the objective is
  jagged. We start the simulated optimiser at ε = 1e-3 and anneal to 1e-8 over the first 90 % of the run.
- **Head-alignment loss.** The classifier head barely moves in 5 steps, so an extra term (weight 1, cosine scale 80)
  aligns the trained features of real tiles with the head's initial rows.
- Pixels are optimised with Adam (lr 0.01), kept in [0, 1] and quantised with a straight-through estimator so the
  saved 8-bit PNG is what was optimised.

## Two sets, two answers to "which evaluator?"

The evaluator is fixed down to its random seed. That leaves a choice: fit the images to *that exact run*, or to *any*
run of the same recipe. We submitted one of each.

```mermaid
flowchart LR
    subgraph A["Final A — evaluation-aware"]
        direction TB
        A1["head: the seed-42 head"]
        A2["crops + flips: the exact 50 draws<br/>baseline.py makes with seed 42"]
        A3["1 simulated run per step<br/>outer batch 2048"]
    end
    subgraph B["Final B — robust"]
        direction TB
        B1["head: random, from a pool of 16<br/>(one branch keeps the seed-42 head)"]
        B2["crops + flips: fresh random draws"]
        B3["4 simulated runs per step,<br/>pulled to agree with each other<br/>outer batch 512"]
    end
    A --> RA["83.1 % on seed 42<br/>45.2 % on other seeds"]
    B --> RB["68.0 % on seed 42<br/>58.8 % on other seeds"]
```

### Final A — the evaluation-aware set (our leaderboard score)

**Plain:** built for exactly one training run. It knows the evaluator's initial classifier head, its batch order, and
the precise crop and flip every image will get in every epoch, and optimises the pixels for that single trajectory.

**Precise:** 1 image per class, 2000 outer steps, outer batch 2048, exact-crop replay (`--evaluator-augs`) with
bit-exact resize and normalisation (`--exact-view`), 4-draw gradient accumulation for the first 200 steps, start =
evaluator-selected real tiles (47.1 % before optimisation). Validation accuracy on the official evaluator 83.09 %
(local score 0.7985), **Kaggle 0.79962**. About 6 s per step, roughly 4 h on one RTX 5090.

![Final A: starting images and result](docs/figs/final_A_images.png)

*Top: the 10 real starting tiles. Bottom: after 2000 steps. The tiles stay recognisable; what changes is a
high-frequency pattern tuned to one training trajectory.*

### Final B — the robust set

**Plain:** every simulated training run starts from a *random* classifier head and sees *random* crops, so the images
cannot memorise one run. They have to carry class information that any freshly initialised head picks up in five
epochs. One of the four runs per step keeps the official head, as a hedge toward the leaderboard seed.

**Precise:** nested distillation of 20 images (2 per class) in which the first image of each class is also trained to
work as a stand-alone set of 10 — that subset is what we submitted. 4 simulated runs per step (`--siamese-k 4`) with a
symmetric-KL consistency term between their predictions (weight 1), heads drawn from the 16 heads `baseline.py` would
create under seeds 1000–1015 (`--head-pool 16`), branch 0 anchored to the seed-42 head (`--head-pool-anchor`), 1000
steps, outer batch 512. Official evaluator 68.02 % (local score 0.7232), **Kaggle 0.72555**; mean over evaluator seeds
0–2 58.79 % (55.6 / 57.9 / 62.9). About 26 s per step, roughly 7 h.

![Final B: starting images and result](docs/figs/final_B_images.png)

*Top: the real starting tiles. Bottom: after 1000 steps — stronger colour contrast and a grid-like texture at the ViT
patch scale (16 px), layout unchanged.*

### Last touch: contrast × 0.95

Lowering the contrast of all 10 images by 5 % (one fixed transform per image, [`scripts/apply_contrast.py`](scripts/apply_contrast.py))
gave a marginal gain on both sets — about one test image each, well inside noise, but it is the file our leaderboard
score comes from.

## Results

| set | n | val acc, official seed 42 | val acc, seeds 0–2 | other architectures | local score | Kaggle | Kaggle, contrast × 0.95 |
|---|---|---|---|---|---|---|---|
| Final A — evaluation-aware | 10 | 83.09 % | 45.18 % | 43.73 % | 0.7985 | 0.79962 | **0.79999** |
| Final B — robust | 10 | 68.02 % | 58.79 % | 53.87 % | 0.7232 | 0.72555 | 0.72604 |

"Other architectures" = mean of ResNet-50, ConvNeXt-T and Swin-T, each trained on the 10 images with the same 5-epoch
recipe at its own learning rate, three seeds.

![Accuracy by evaluator](docs/figs/robustness.svg)

Final A scores higher on the leaderboard because the leaderboard is seed 42, and loses almost half its accuracy as soon as the
seed changes. Final B gives up 15 points on seed 42 and is 14 points better on any other seed and 10 points better on
other architectures. The organisers' stated goal is a post-challenge study across seeds, architectures and
augmentations; Final B is the set we would defend there, Final A is the one that placed.

![Accuracy during distillation](docs/figs/distillation_curves.svg)

*Official-evaluator accuracy of the current images every 50 steps
(`solutions/*/official.jsonl`). Final A keeps climbing to 2000 steps; Final B flattens by step ~400.*

## What is in this branch

```
solutions/
  final_A_evaluation_aware/   images/ (10 PNG + labels.csv), images_contrast95/, submission.csv,
  final_B_robust/             submission_contrast95.csv, config.json (all distiller arguments),
                              official.jsonl (accuracy during the run); B also has eval_seed{0,1,2}.json
scripts/
  setup_data.sh               download + verify the competition data
  build_dataset_overview.py   EDA page; also builds the ViT embedding cache the selection needs
  select_evaluator_search.py  pick the real starting images inside the simulated evaluator
  distill_dd2018.py           the distiller (then scores the result with baseline.py)
  eval_set.py                 score any folder of images with baseline.py
  apply_contrast.py           the contrast × 0.95 post-process
src/landcover/                simulator (dd2018.py), evaluator wrapper (evalset.py), selection, embeddings
third_party/challenge_2026_public/   the official baseline, verbatim
```

`distill_dd2018.py` still carries the flags of the other experiments; the commands below use only what the two
solutions need.

## Reproduce

Needs a CUDA GPU (we used one RTX 5090, 32 GB), `uv`, and a Kaggle account that has accepted the competition rules.

```bash
uv sync
scripts/setup_data.sh                               # → /kaggle/input/competitions/<slug>, or $LANDCOVER_DATA
uv run python scripts/build_dataset_overview.py     # ViT embeddings → outputs/dataset_overview/cache/
```

**Final A**

```bash
uv run python scripts/select_evaluator_search.py --out outputs/runs/final_A/selection
uv run python scripts/distill_dd2018.py --out outputs/runs/final_A \
    --init-from outputs/runs/final_A/selection/images \
    --ipc 1 --iters 2000 --seed 0 --outer-batch 2048 --outer-chunk 64 \
    --eps-start 1e-3 --eps-anneal-frac 0.9 --head-align 1.0 --head-scale 80 \
    --evaluator-augs --exact-view --accum 4 --accum-until 200
```

**Final B**

```bash
uv run python scripts/select_evaluator_search.py --out outputs/runs/final_B/selection --ipc 2
uv run python scripts/distill_dd2018.py --out outputs/runs/final_B \
    --init-from outputs/runs/final_B/selection/images \
    --ipc 2 --nested-ipc 1 --iters 1000 --seed 1 --outer-batch 512 --outer-chunk 32 --store cpu \
    --eps-start 1e-3 --eps-anneal-frac 0.9 --head-align 1.0 --head-scale 80 \
    --siamese-k 4 --siamese-weight 1 --head-pool 16 --head-pool-anchor --sim-head-seeds 0 1 2
```

Each run writes the 10 images to `<out>/images/` and the official evaluation to `<out>/eval/` (`result.json`,
`submission.csv`). To score or submit an existing set, including the ones in `solutions/`:

```bash
uv run python scripts/eval_set.py --candidate solutions/final_A_evaluation_aware/images --out outputs/runs/check_A
uv run python scripts/apply_contrast.py --candidate solutions/final_A_evaluation_aware/images --out outputs/runs/A_c95
# Kaggle file = baseline.py's test predictions + one extra row with the training-set size
( tr -d '\r' < outputs/runs/check_A/submission.csv; echo "__num_train_images__,10" ) > submission.csv
```

Checked at wrap-up: scoring the images in `solutions/` with the commands above gives 83.09 % / 0.7985 (Final A) and
68.02 % / 0.7232 (Final B) and reproduces both submitted CSVs row for row. The selection and distillation runs were
not repeated: their commands are the ones recorded in the run logs, with only the output paths renamed. GPU arithmetic
is not bit-reproducible, so a fresh distillation should land within a few tenths of a point, not on identical pixels.

## Rules we worked under

- The evaluator (`baseline.py`) is fixed and vendored verbatim; we never edit it.
- Distillation uses `train/` only. Test images and labels are never used; public EuroSAT copies and
  EuroSAT-fine-tuned checkpoints are off limits (the challenge data is EuroSAT-RGB, so they contain the test labels).
- Host rulings: real or optimised training images are allowed, composites of several training images are not.
  Every image here descends from exactly one real tile.

## How we worked

Two people and Claude (Anthropic's Claude Code) as the working partner: it wrote and tested the simulator, distiller
and evaluation scripts, kept the GPU queue running and logged every run; research directions, decision rules and the
final picks were the team's.
