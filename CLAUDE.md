# Agent guide — satellite-dataset-distillation-2026 (Team Kakapo)

Kaggle: https://www.kaggle.com/competitions/data-centric-land-cover-classification-challenge-26
(MVEO @ BMVC 2026, deadline 2026-11-15). Task: dataset distillation — synthesize a tiny training set;
score = 0.5·test accuracy + 0.5·(1 − ln n_train / ln 18900).

## First-time setup (do this exactly, in order)
1. Python env: `uv sync` (Python ≥3.12; torch/torchvision come from the PyTorch cu130 index set in
   `pyproject.toml` — on a GPU/driver that cannot run CUDA 13, change that index, e.g. to cu128, and re-sync).
2. Kaggle credentials: the kaggle CLI must be authenticated (`~/.kaggle/kaggle.json` or `KAGGLE_API_TOKEN`)
   and the account must have accepted the competition rules on the website. If not, stop and ask the human.
3. Data: `scripts/setup_data.sh`. It downloads, unzips and verifies into the **canonical path**
   ```
   /kaggle/input/competitions/data-centric-land-cover-classification-challenge-26/
   ├── train/  (18,900 png)   train.csv       filename,label
   ├── validation/ (4,050)    validation.csv  filename,label
   ├── test/   (4,050)        test.csv        filename,(empty)
   ├── classes.json           ["class_00", … "class_09"]  — label order, keep as strings
   └── sample_submission.csv
   ```
   If `/kaggle` is not writable, either create it (`sudo mkdir -p /kaggle && sudo chmod 777 /kaggle`) or
   put the data elsewhere and `export LANDCOVER_DATA=/your/path` — every script reads that variable,
   so never hardcode another path. Do not copy data into the repo (`data/` is git-ignored).
4. Smoke check: `uv run python scripts/build_dataset_overview.py` (~2 min on GPU first time) →
   `outputs/dataset_overview/index.html` (interactive EDA page; images load via an `img` symlink to the data).

## Hard rules (from the competition)
- Evaluation model is fixed: `third_party/challenge_2026_public/baseline.py` (ViT-B/16, `IMAGENET1K_V1`,
  fixed hyperparameters). It is vendored verbatim (commit in `UPSTREAM`) — **never edit it**.
- Distillation may use `train/` (and optionally `validation/`) only. **Never use test images/features** in the
  distillation pipeline; the EDA page shows test only for shift checks.
- Submission = test predictions + a sentinel row `__num_train_images__,<n>`; 4,052 rows incl. header.
  Header is `filename,label` (host-confirmed on the forum; `sample_submission.csv` wrongly says `filename,class`).
- Host forum rulings: real training images (as-is or optimised) are allowed; **composites/grids of several
  training images are not**; 64×64 PNG preferred; re-check runs baseline.py with seed 42.
- The data is **EuroSAT-RGB** (exact per-class counts). Never use public EuroSAT copies or EuroSAT-fine-tuned
  checkpoints — they contain our test labels. Watch-list in the "Models & datasets" view.

## Layout
- `src/landcover/` — library code (`metadata.py`: per-image stats, ViT embeddings, neighbours), page template,
  `research_view.js` + `research_catalogue.json` (papers / models / datasets content), `ideas.json`
  (team idea list; edited live via `scripts/serve_overview.py`).
- `scripts/` — entry points (`setup_data.sh`, `build_dataset_overview.py`).
- `third_party/challenge_2026_public/` — official baseline (read-only).
- `outputs/` — generated artefacts, git-ignored; caches live under `outputs/*/cache`.
- `docs/JOURNAL.md` — what was done and why; append an entry for every meaningful change/experiment.
