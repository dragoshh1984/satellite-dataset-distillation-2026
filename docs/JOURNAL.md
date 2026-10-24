# Journal

## 2026-10-24 — init
- Data downloaded to `/kaggle/input/competitions/data-centric-land-cover-classification-challenge-26` (18,900 train / 4,050 val / 4,050 test, all RGB 64×64).
- Vendored the official baseline `mveo/challenge_2026_public@b2c5d00` into `third_party/` (hyperparameters are fixed by the rules).
- Built the interactive dataset overview (`scripts/build_dataset_overview.py`), which uses frozen ViT-B/16 IMAGENET1K_V1 CLS embeddings (the same backbone and preprocessing as the evaluation).
- First observations: train per class 1400–2100 (not perfectly balanced); no exact duplicates; near-duplicate pairs (cos ≥ 0.97) are almost all in class_09 (homogeneous water-like texture); kNN label agreement is lowest for class_03 (0.65) and class_08 (0.65); no train→test shift on hand-crafted features (KS ≤ 0.02).
- Format quirks: sample_submission header is `filename,class` while the docs and baseline use `filename,label`.
- Added `scripts/setup_data.sh` + `CLAUDE.md`/`AGENTS.md` so teammates' agents reproduce the same data layout; data path overridable via `LANDCOVER_DATA`.

## 2026-10-24 — research views + dataset specifics
- Overview page now has three views: Our data · Papers · Models & datasets. Content from the two PDFs in `docs/`, re-researched and updated (58 papers, 34 encoders, 14 generators, 25 datasets; catalogue in `src/landcover/research_catalogue.json`). `--research-only` writes a light `docs/research.html`.
- Dataset identified as **EuroSAT-RGB** (per-class totals match exactly; exact 70/15/15 stratified split, so the test class mix is known). Class names (AnnualCrop…SeaLake) are inferred, not official.
- Encoding signature measured on all 27k images: haze floor (median min 35), 27% of images touch 255 (fixed 0–2750 stretch), blue>red TOA cast, no JPEG blocking. External/synthetic images should reproduce these.
- Forum rulings recorded: header `filename,label`; composites of several training images banned (rules out RDED-style stitching).
- Key literature takeaway: with hard labels, coresets are the bar to beat (Hard Truths CVPR'26; DPD's own table). Plan: random frontier → TypiClust/k-medoids on ViT features → refine selected images → generative arm last.

## 2026-10-24 — EuroSAT notes + editable ideas
- New views: **EuroSAT** (short facts / issues / open questions from the paper and a 2026 label-error study) and **Ideas** (editable; `scripts/serve_overview.py` saves to `src/landcover/ideas.json`, plain-file mode saves to the browser only).
- I-01: haze denoising / debiasing — should maybe be addressed.
