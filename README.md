# satellite-dataset-distillation-2026 — Team Kakapo

Our entry for the [Data-Centric Land Cover Classification Challenge 2026](https://www.kaggle.com/competitions/data-centric-land-cover-classification-challenge-26)
(MVEO @ BMVC 2026): distil the 18,900-image training set (64×64 RGB, 10 classes) into as few
synthetic images as possible. Score = 0.5·accuracy + 0.5·(1 − ln n / ln 18900). The accuracy comes from
fine-tuning ImageNet ViT-B/16 on those images with the fixed official recipe.

## Layout
- `third_party/challenge_2026_public/` — official baseline/evaluation code, vendored verbatim (see `UPSTREAM`). **Do not edit.**
- `src/landcover/` — project code (dataset metadata, overview template).
- `scripts/` — entry points.
- `outputs/` — generated artefacts (git-ignored).

## Setup
```bash
uv sync
scripts/setup_data.sh   # downloads + verifies data at /kaggle/input/competitions/<slug> (override: LANDCOVER_DATA)
```
Full setup details and the rules for agents working in this repo: [`CLAUDE.md`](CLAUDE.md).

## Dataset overview
```bash
uv run python scripts/build_dataset_overview.py      # ~2 min first run (GPU), cached after
google-chrome outputs/dataset_overview/index.html
```
An interactive page with class/split counts, a score explorer, feature distributions, relationships between
features, a ViT-embedding map, a class atlas, an image browser and near-duplicates.

## Official evaluation
```bash
uv run python third_party/challenge_2026_public/baseline.py train --data <distilled_dir> --output outputs/runs/<name>
```
The submission needs the extra row `__num_train_images__,<n>`.
