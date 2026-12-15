# Agent guide — satellite-dataset-distillation-2026 (Team Kakapo)

Kaggle: https://www.kaggle.com/competitions/data-centric-land-cover-classification-challenge-26
(MVEO @ BMVC 2026, closed 2026-11-15; we placed 5th of 34, 0.79999). Task: dataset distillation — synthesize a tiny
training set; score = 0.5·test accuracy + 0.5·(1 − ln n_train / ln 18900).

**This branch (`main`) holds only the two submitted solutions** — see `README.md`. The full campaign (all experiment
scripts, run records, queue, `docs/JOURNAL.md`, `docs/RESEARCH_FINDINGS.md`, the solution report) lives on the
`experiments` branch. New experiments belong there, not here.

## Setup (in order)
1. `uv sync` (Python ≥3.12; torch/torchvision come from the PyTorch cu130 index set in `pyproject.toml` — on a
   GPU/driver that cannot run CUDA 13, change that index, e.g. to cu128, and re-sync).
2. Kaggle credentials: the kaggle CLI must be authenticated (`~/.kaggle/kaggle.json` or `KAGGLE_API_TOKEN`) and the
   account must have accepted the competition rules. If not, stop and ask the human.
3. Data: `scripts/setup_data.sh` → `/kaggle/input/competitions/data-centric-land-cover-classification-challenge-26/`
   (`train/` 18,900 png, `validation/` 4,050, `test/` 4,050, their CSVs, `classes.json`). Elsewhere:
   `export LANDCOVER_DATA=/your/path` — every script reads that variable; never hardcode another path. Do not copy
   data into the repo.
4. `uv run python scripts/build_dataset_overview.py` builds the ViT embedding cache that the selection step needs
   (`outputs/dataset_overview/cache/vit_emb.npy`).

## Hard rules
- The evaluation model is fixed: `third_party/challenge_2026_public/baseline.py` (ViT-B/16, `IMAGENET1K_V1`, fixed
  hyperparameters), vendored verbatim (commit in `UPSTREAM`) — **never edit it**.
- Distillation may use `train/` (and optionally `validation/`) only. **Never use test images/features.**
- The data is **EuroSAT-RGB**. Never use public EuroSAT copies or EuroSAT-fine-tuned checkpoints — they contain the
  test labels.
- Submission = test predictions + a sentinel row `__num_train_images__,<n>`; 4,052 rows incl. header `filename,label`.
- Host rulings: real training images (as-is or optimised) are allowed; composites/grids of several training images
  are not; 64×64 PNG.
- `solutions/` holds the exact submitted images, configs and CSVs — do not regenerate or overwrite them.

## Layout
- `solutions/` — Final A (`foden_v9__acc4u200`, evaluation-aware) and Final B (`gvardiol_v4`, robust).
- `scripts/` — `setup_data.sh`, `build_dataset_overview.py`, `select_evaluator_search.py`, `distill_dd2018.py`,
  `eval_set.py`, `apply_contrast.py`.
- `src/landcover/` — `dd2018.py` (differentiable evaluator replica), `evalset.py` (runs baseline.py on a candidate
  set), `selection.py`, `metadata.py`; the other modules are imported by the distiller for flags the two solutions do
  not use.
- `outputs/` — generated artefacts, git-ignored.
