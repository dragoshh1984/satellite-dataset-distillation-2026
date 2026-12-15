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

## Research goal (HARD CONSTRAINT, user 2026-11-06)

"The goal of the challenge goes beyond simply optimizing a solution for a specific network architecture or set of
conditions - it is about research! Once the challenge is over, the idea is to conduct further experiments (eg. varying
network architectures, random seeds, data augmentations, etc), compare the winning approaches against existing methods,
and use the findings to produce a research paper."

- Every new arm targets sets robust to unseen evaluator seeds, architectures and augmentations. Verdict = mean over
  evaluator seeds 0–2; seed 42 is context only. The seed-42 leaderboard entry (`foden_v9`) is settled.
- **Findings register:** `docs/RESEARCH_FINDINGS.md` holds every paper-relevant finding (claim in plain words,
  exact evidence, caveats, status supported/tentative/open, what would change it). Update it whenever a scored run or a
  diagnostic changes what we believe; the JOURNAL stays the day-by-day log.
- Default recipe trains against random classifier heads (`--head-pool` / `--head-pool-fresh`), currently `gvardiol_v3`.
  Do not use seed-42-only recipes (`modric_v7`, `salah_v14`) for new work.

## Hard rules (from the competition)
- Evaluation model is fixed: `third_party/challenge_2026_public/baseline.py` (ViT-B/16, `IMAGENET1K_V1`,
  fixed hyperparameters). It is vendored verbatim (commit in `UPSTREAM`) — **never edit it**.
- Distillation may use `train/` (and optionally `validation/`) only. **Never use test images/features** in the
  distillation pipeline; the EDA page shows test only for shift checks.
- Submission = test predictions + a sentinel row `__num_train_images__,<n>`; 4,052 rows incl. header.
  Header is `filename,label` (host-confirmed on the forum; `sample_submission.csv` wrongly says `filename,class`).
- **Post-competition oracle control (user, 2026-11-17):** recovered test labels (`outputs/oracle_test/test_labels.csv`, from public
  EuroSAT via `scripts/oracle_test_labels.py`) may be used only for explicitly labelled oracle/control experiments under
  `outputs/oracle_test/` and runs named `oracle__*` (distiller flag `--real-pool test-oracle`); never in a non-oracle run or a
  reported robustness number.
- Host forum rulings: real training images (as-is or optimised) are allowed; **composites/grids of several
  training images are not**; 64×64 PNG preferred; re-check runs baseline.py with seed 42.
- **Team rule (user, 2026-10-29; threshold raised 2026-11-05): never submit a set whose local competition score is ≥ 0.81.**
  Strong sets are held back and revealed only late in the competition; flag them to the user instead.
- The data is **EuroSAT-RGB** (exact per-class counts). Never use public EuroSAT copies or EuroSAT-fine-tuned
  checkpoints — they contain our test labels. Watch-list in the "Models & datasets" view.

## Run naming (user rule, 2026-11-06; replaces the footballer rule and the global rare-animal rule for this repo)
- New runs get **self-complete descriptive names**: `<recipe>__<init>[__<change>]` (double underscore between slots,
  hyphens inside a slot), under `outputs/runs/<name>/`. No footballer or animal names.
  - recipe: `hpool16k2` = head pool 16, siamese K = 2, ipc 2 + nested 1, 1000 it (the `gvardiol_v3` recipe);
    new recipes get a new code defined here. Eval-only generative baselines (no distillation, `scripts/generative_baseline.py`): `genpool__flow-n4096` (1 per class, same pool and rule as the `genpool20` init below), `genproto__flow-*` (decoded class-mean latent), `gengauss__flow-*` (sampled from the class's diagonal latent Gaussian).
  - init: `real20`, `noise-gauss20` (`-iseed<k>` = noise drawn with seed k), `shufreal20`, `cov-<dist>20` (coverage-pretrained), `hagn-<dist>20`
    (head-agnostic pretrained), `genpool20` (`outputs/init_sets/genpool_n20_s0`: 4096 unconditional flow-prior samples, top-2 per class by ImageNet-ViT class-mean margin, `scripts/generative_baseline.py --mode pool`; `genpool20-iseed<k>` = same rule, pool drawn with `--seed k` → `outputs/init_sets/genpool_n20_s<k>`), `mix<α·100>-gauss20` (α·real20 + (1−α)·gaussian, `scripts/make_mix_init.py`), `cont-real20` (continue from `hpool16k2__real20`'s final 20 images), `rot<K>-gauss20` (from a
    rotating-classes stage 1).
  - change (only when one knob differs from the plain recipe): e.g. `rot10-stage1`, `bpool-vit-rn50`, `lr2x`, `it200`, `it500` (500-iteration screening run), `sgld005` (Langevin σ_t = 0.005·sqrt(lr_t/lr) per step), `kick08` (N(0, 0.08²) kick; one at step 0 unless combined), `wr4` (4 cosine warm restarts), `lowres32` (`--param lowres --lowres-size 32`), `pyr` (`--param pyramid`, grids 4/8/16/32/64), `gblur2` (`--grad-blur 2`), `dct16` (`--param dct --dct-keep 16`), `lr4x` (lr × 4), `wu200` (`--warmup 200`), `pyr-c2f150` (pyramid, levels > 8 frozen until step 150), `radam` (`--optim radam`), `br-s<k>` (memory-graph branch: `--seed k --stop-at 100 --state-every 10`), `acc4u100` (`--accum 4 --accum-until 100`; generally `acc<A>u<U>` = `--accum A --accum-until U`), `bpool-r34-norm` / `bpool-r34-pcg` (`--bpool-arch resnet34 --bpool-weight 0.5 --bpool-mix norm|pcgrad`: a ResNet-34 evaluator unrolled next to the ViT each step, gradients merged unit-normalised / with PCGrad conflict projection; RN50 stays a held-out judge; `-lr3e4` = `--bpool-lr 3e-4`, the real ResNet-34's best lr; `-w100` = `--bpool-weight 1.0`), `dino-nn25` / `dino-anc25` / `dino-dist25` (`--dino-mode nn|anchor|dist --dino-share 0.25`: DINOv2-B/14 realism prior — pull toward the nearest same-class real image / a fixed random same-class real anchor / the class's real feature distribution (RBF-MMD), its gradient rescaled to 25 % of the update; `-gb<σ>` = `--dino-grad-blur σ`: the prior's gradient Gaussian-blurred with σ px before rescaling, so it can only change coarse structure), consensus variants of `acc4u200` (control = `__it500-acc4u200`; docs/RESEARCH_gradient_consensus.md): `-and75` (`--accum-combine and --accum-agree 0.75`: AND-mask, a pixel moves only if ≥ 75 % of the draws share its sign), `-vote` (`--accum-combine vote`: per-pixel majority sign × mean magnitude), `-gaf` (`--accum-combine gaf --gaf-tau τ`: drop draws whose cosine distance to the other draws' sum exceeds τ), `-vmi03` (`--accum-neighbour 0.03`: every second draw at images + N(0, 0.03²)), `-fresh` (`--head-pool-fresh`: a new random head every draw instead of the pool of 16), `-di50` (`--inner-area-min 0.5`: wider random crops in the simulated evaluator), `-tn01` (`--theta-noise 0.01`: each draw's evaluator starts from weights + 1 % relative noise), `-gblur1` (`--grad-blur 1`); `accs8x50-4x100-2x200` (`--accum-schedule 8:50,4:100,2:200`: 8 draws to step 50, 4 to 100, 2 to 200, then 1 — same total draws as acc4u200), `rot90e5` (`--rot90-every 5 --rot90-adam rotate`: 4 plain updates, then one that starts by rotating the images 90°; Adam moments rotated too), `rot90e5-adamkeep` (same, Adam moments not rotated), `tilt-hard` (`--outer-sampling tilt --tilt hard --tilt-mix 0.5`), `tilt-easy8` (`--tilt easy --tilt-power 8 --tilt-mix 0.25`), `icutmix05` (`--inner-cutmix 0.5`: CutMix between synthetic images inside the simulated evaluator's training, half of its steps), `ocutmix-sc05` (`--outer-cutmix-sc 0.5`: same-class CutMix of the real images that score each update, half of them),
    `flow8` (`--param flow --flow-ckpt outputs/flow_prior/w64/ckpt.pt --flow-steps 8`: image = G(z) with a frozen flow-matching prior, Adam on z, z0 = G⁻¹(init)), `flow8-t05` / `-t025` / `-t075` (`--flow-t-start 0.5|0.25|0.75` with `--flow-steps 4|6|2`: same 1/8 Euler grid, but the optimised state is the flow's state at time t*, decoded by the remaining steps — GLaD's intermediate-layer idea), `it2000`, `s2` (distillation seed).
  - Example: `hpool16k2__cov-gauss20`, `hpool16k2__noise-gauss20__rot10-stage1`.
- Existing runs (footballer / animal names) keep their names; the journal maps them to configs.

## Status updates while runs are queued (user rule, 2026-10-26)
- Whenever any experiment is running or queued, post a status update every **5 min** (use **10 min** when runs are
  long, e.g. > 1 h each), without being asked. Stop when the queue is empty.
- Format: a table per run with columns step | official val acc | competition score | simulator val acc, then one
  line per run with state (training / queued / done), current step / total and an ETA.
- From 2026-10-26 (user): updates every **10 min**; each tick also checks the queue is healthy (runner alive, logs
  growing, no crash), reads the results, and **pushes what looks worth pushing**: if the user has not given other
  directions, append follow-up runs to the queue (one change vs the parent, at most 2 auto-added pending) and say so.
- GPU queue: `scripts/run_queue.sh` pops `<name>\t<command>` lines from `outputs/queue/pending.tsv` (editable while
  it runs), starts the official-eval watcher per run, logs to `outputs/queue/history.tsv`.

## Layout
- `src/landcover/` — library code (`metadata.py`: per-image stats, ViT embeddings, neighbours), page template,
  `research_view.js` + `research_catalogue.json` (papers / models / datasets content), `ideas.json`
  (team idea list; edited live via `scripts/serve_overview.py`).
- `docs/*.html` — short concept explainers, listed in the catalogue's `explainers`; after adding one run
  `scripts/make_explainer_thumbs.py` (previews in `docs/thumbs/`) and rebuild the overview.
- `scripts/` — entry points (`setup_data.sh`, `build_dataset_overview.py`).
- `third_party/challenge_2026_public/` — official baseline (read-only).
- `outputs/` — generated artefacts, git-ignored; caches live under `outputs/*/cache`.
- `docs/JOURNAL.md` — what was done and why; append an entry for every meaningful change/experiment.
