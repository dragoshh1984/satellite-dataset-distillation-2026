# satellite-dataset-distillation-2026 — Team Kakapo

Entry for the [Data-Centric Land Cover Classification Challenge 2026](https://www.kaggle.com/competitions/data-centric-land-cover-classification-challenge-26):
distil 18,900 64×64 RGB images (EuroSAT, 10 classes) into as few as possible.
Score = 0.5·acc + 0.5·(1 − ln n / ln 18900); acc from the fixed official ViT-B/16 fine-tune.

## Setup
```bash
uv sync
scripts/setup_data.sh   # data → /kaggle/input/competitions/<slug> (override: LANDCOVER_DATA)
```
Rules and details for agents: [`CLAUDE.md`](CLAUDE.md). Log: [`docs/JOURNAL.md`](docs/JOURNAL.md).

## Overview page
```bash
uv run python scripts/build_dataset_overview.py   # → outputs/dataset_overview/index.html
uv run python scripts/serve_overview.py           # http://localhost:8765 — Ideas edits save to src/landcover/ideas.json
```
Views: **Our data** · **EuroSAT** (notes) · **Papers** · **Models & datasets** · **Ideas** (editable).
Papers/resources only, no data needed: [`docs/research.html`](docs/research.html) (`--research-only`).
Challenge brief (task, score, evaluator, data, rules, literature, directions): [`docs/challenge_brief.html`](docs/challenge_brief.html).

## Evaluate
```bash
uv run python third_party/challenge_2026_public/baseline.py train --data <dir> --output outputs/runs/<name>
```
