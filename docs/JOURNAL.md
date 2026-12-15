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

## 2026-10-26 — `saola`: full-data reference run (upper bound)
- Unmodified `third_party/challenge_2026_public/baseline.py train` with defaults (ViT-B/16 IMAGENET1K_V1, 5 epochs, AdamW 3e-5, wd 0.05, bs 32, seed 42) on all 18,900 train images. The sha256 of baseline.py was checked after the run.
- Val acc per epoch: 0.9649 / 0.9795 / 0.9815 / 0.9852 / **0.9872** (best = last, still rising). Train loss 0.176 → 0.011.
- Competition score at n = 18,900: 0.5·0.9872 + 0 = **0.4936**. This is the accuracy ceiling to compare distilled sets against; the score floor any small set must beat.
- Run dir `outputs/runs/saola/` (log, history.json, best.pt, test submission.csv without the special n row).

## 2026-10-26 — `olm`: Dataset Distillation (Wang et al. 2018), 1 image/class
- Method: `src/landcover/dd2018.py` + `scripts/distill_dd2018.py`. Paper's Algorithm 1, **fixed-init** variant. θ0 is the evaluator's own seed-42 init (verified identical to baseline.py's head). The inner loop is a differentiable replica of baseline.py's 5 AdamW steps (cosine per-epoch LR) with its augmentation (differentiable RandomResizedCrop + flips). Outer loss is real-train CE with the eval transform. Backprop through training is done step by step from stored (θ, m, v), as in the paper's reference code. Noise init as in the paper; Adam lr 0.01 on pixels, 1000 outer steps, outer batch 256, seed 0; 1.4 s/step, 16 GB.
- Deviations (forced by the fixed evaluator): the paper's learned inner LR η is not learnable here. Pixels are projected to [0, 1] and passed through a straight-through 8-bit quantisation.
- Checks: hypergradient matches finite differences within ~1% when Adam ε is smoothed to 1e-3. At the real ε = 1e-8 the objective is near-non-smooth (early Adam ≈ sign-SGD) and FD agreement is only rough. On the 5 `kagu` sets, simulator val acc is within 0–4 pts of baseline.py.
- Control `kagu` (1 random real image/class, 5 sampling seeds; `scripts/eval_set.py`): val acc 0.304 / 0.308 / 0.364 / 0.286 / 0.254 (mean 0.303), score 0.535 ± 0.02.
- **Result (official baseline.py on `outputs/runs/olm/images`): val acc 0.4272, score 0.5967** (n = 10). Simulator said 0.432. Sim val acc by outer step: 0.07 → 0.31 (100) → 0.40 (500) → 0.43–0.45 (≥750, plateau-ish, noisy).
- Images look like high-frequency adversarial-style noise with faint class structure (field stripes, roads, roofs); see `outputs/runs/olm/contact_sheet.png` (top: olm, bottom: kagu seed 0).
- Risk: the images are tuned to the exact seed-42 init + trajectory. Robustness to the host's GPU / nondeterminism is untested.

## 2026-10-26 — `kakariki`: control, 10 random real images/class (n = 100)
- `scripts/eval_set.py --random-per-class 10`, sampling seeds 0–4: val acc 0.695 / 0.714 / 0.731 / 0.737 / 0.705 (mean 0.716); score 0.614 / 0.623 / 0.632 / 0.635 / 0.619 (mean 0.624). This already beats `olm` (0.597).
- dd2018 code generalised to n > 32. It replays the evaluator's exact seed-42 batch order through baseline.loader (verified identical with 2 workers). AdamW steps = 5 × ceil(n/32), the trajectory is stored on CPU, and each step's HVP is chunked. FD check passes for n = 10 and n = 100 (within 0.3% along the gradient, ε smoothed to 1e-3). A unpacking-order NaN bug was found and fixed before any run used the new path.

## 2026-10-26 — `tuatara`: Wang 2018, 10 images/class (n = 100), stopped at step 713 / 800
- Same method as `olm`, with ipc 10 → 20 evaluator steps (exact seed-42 batch order), inner chunk 32, ~11 s/step. Official baseline.py scored a snapshot every 50 steps (`scripts/watch_official_eval.py` → `official.jsonl`).
- Official val acc: 0.620 (50) → 0.735 (100) → 0.816 (200) → 0.846 (350) → 0.867 (600) → **0.869 (650, 700)**. Competition score (val) 0.701 vs the `kakariki` random control at 0.624. The simulator tracked the official evaluator within ≈1 pt (slightly optimistic late).
- Stopped by user decision: at n = 100 the score ceiling is 0.766 (100% acc), so it cannot reach the 0.83 / 0.82 goals. Feasibility: 0.83 needs n ≤ 28 even at 100% acc (≤ 25 at the full-data 98.7%); at n = 20 it needs 96.4%, at n = 10 89.4%.
- Next: `takahe` = same method at 2 images/class (n = 20); control `kokako` = 2 random real images/class.

## 2026-10-26 — `takahe`: Wang 2018, 2 images/class (n = 20); control `kokako`
- Control `kokako` (2 random real/class, seeds 0–4): val acc 0.384 / 0.366 / 0.435 / 0.356 / 0.403 (mean 0.389); competition score mean 0.542.
- `takahe`: noise init, 1000 outer steps, seed 0. With n ≤ 32 it is still 5 evaluator steps (one batch per epoch), at ~2.3 s/step. Official val acc 0.284 (50) → 0.379 (250) → 0.458 (500) → 0.491 (800), then flat to 1000. **Final 0.4914, competition score 0.5936.** The simulator stayed within ±1.5 pts.
- vs `olm` (n = 10, 0.427 / 0.597): accuracy +6.4 pts but competition score −0.003, because doubling n costs 0.035. Under 0.82/0.83, n = 20 needs 94.4% / 96.4%; this method plateaus at ~49%.
- Hypothesis (untested): for n ≤ 32 the evaluator gives only 5 AdamW steps at lr ≤ 3e-5. The 100-image run got 20 steps and reached 87%, so the step budget, not image count, may be the main limit.

## 2026-10-26 — `pedri`: Wang 2018 + learned soft labels, 2 images/class (n = 20), stopped at step ~360 / 1000
- New option `--soft-labels` (`scripts/distill_dd2018.py`, `train_backward` returns label gradients; FD check 0.4187 vs 0.4188). Per-image label logits are learned jointly with the pixels (Adam lr 0.01), initialised as 0.5·one-hot + 0.5·train class prior. Simulator-only diagnostic: baseline.py takes hard labels, so the official score uses each soft label's argmax.
- Note: class counts proportional to the train distribution round to exactly 1/class (n = 10) and 2/class (n = 20), so "counts matching the distribution" equals the earlier runs.
- Official val acc (argmax labels): 0.272 (50) → 0.311 (100) → 0.349 (150) → 0.383 (200) → 0.333 (250) → 0.385 (350, last). Simulator with soft labels was 7–10 pts higher (0.451 at 200). Labels barely moved (own-class prob 0.55 → 0.56, no argmax flips).
- Hard-label reference `takahe` at the same steps: 0.379 (250), final 0.491. Stopped by user decision; next is `pedri_v2` = same with 1 image/class.

## 2026-10-26 — `pedri_v2`: Wang 2018 + learned soft labels, 1 image/class (n = 10)
- Variant of `pedri` with ipc 1. Noise init; soft-label init 0.5·one-hot + 0.5·prior; 1000 steps; seed 0.
- **Final official val acc (argmax labels) 0.389, competition score 0.578.** Hard-label `olm` reached 0.427 / 0.597, so this is −3.8 pts, outside the ~2-pt noise floor.
- Soft-label simulator val acc peaked ≈ 0.49 (650–850) vs `olm`'s simulator 0.43–0.45, so soft labels are worth ≈ +5–8 pts *if they could be used*. baseline.py can't use them, and the images optimised for soft targets transfer worse to hard labels.
- Label dynamics: no argmax ever flipped. Own-class prob ended 0.50–0.80 per image (mean 0.53, entropy 1.58). Mass leaks mostly to plausible confusions, e.g. class_00 → class_08 0.12, class_02 → class_07 0.10.
- Conclusion for the queue: go back to hard labels. Soft labels are dropped as a submittable direction (diagnostic value only).

## 2026-10-26 — `mbappe`: Wang 2018, hard labels, 1 image/class, **typical-image init**
- New in `src/landcover/selection.py`: TypiClust typicality (1 / mean cosine distance to the 20 nearest same-class images on frozen ViT CLS; train only, from the overview embedding cache) and 10-NN label agreement. `--init typical` starts each class from its most typical train image. Otherwise identical to `olm` (1000 steps, Adam 0.01 on pixels, outer batch 256 random, seed 0).
- Official val acc: 0.366 (step 0 = unoptimised typical images, vs 0.303 mean for random real) → 0.434 (150) → dip to 0.409 (250) → 0.474 (400) → 0.514 / 0.473 alternating (450–550) → 0.541 (700) → **0.550 at 1000, competition score 0.658**. The simulator ended at 0.559 (within 1 pt).
- **vs `olm` (noise init, 0.427 / 0.597): +12.3 pts acc, +0.061 score**, far beyond the ~2-pt noise floor (single seed each). Typical init is kept for the next variants.

## 2026-10-26 — `mbappe_v2`: `mbappe` + class-balanced outer batches + cleaned outer pool
- Variant of `mbappe`: `--outer-sampling balanced` (25–26 real images per class per step) and `--min-agreement 0.5` (outer pool = 17,070 / 18,900 train images whose 10-NN ViT label agreement ≥ 0.5). Everything else identical (typical init, seed 0).
- Official val acc: 0.396 (50) → 0.440 (100) → 0.490 (550) → **collapse to 0.411 at 600** (simulator fell the same 9 pts, so the drop was real) → recovered to 0.478 at 800–1000. **Final 0.4785, competition score 0.622.**
- vs parent `mbappe` 0.550 / 0.658: **−7.1 pts**. Change dropped from the stack (rule: keep only if > +2 pts). Single seed each, so the sign could flip with seeds, but −7 pts is 3.5× the noise floor. Plausible cause (untested): removing ambiguous images and forcing balance shifts the outer objective away from the real validation mix, which keeps the ambiguous cases.
- Next: `mbappe_v3` = `mbappe` config + Adam-ε curriculum (1e-3 → 1e-8 over the first 70% of steps).

## 2026-10-26 — `mbappe_v3`: `mbappe` + Adam-ε curriculum (best 10-image set so far)
- Variant of `mbappe` (typical init, random outer batches, full pool; `mbappe_v2`'s outer-set changes were dropped). New `--eps-start 1e-3`: the simulator's inner AdamW uses ε annealed log-linearly from 1e-3 to the evaluator's 1e-8 over the first 70% of outer steps, then the exact recipe. Motivation: FD checks showed the exact objective is near-non-smooth (early Adam ≈ sign-SGD).
- Official val acc: 0.476 (50) → 0.553 (100) → 0.611 (200) → **peak 0.641 at 500** (ε ≈ 1e-7) → gave back ~3 pts as ε reached 1e-8 (0.603 at 750) → **final 0.6136, competition score 0.690**. The simulator tracked within ≈1 pt once ε was exact; during the smooth phase it ran ~3 pts optimistic.
- vs parent `mbappe` 0.550 / 0.658: **+6.4 pts, +0.032 score**. Kept (> +2 pts; single seed).
- This matches the 100-image `tuatara` score (0.701 at 86.9% acc) with 10 images. Still far from 0.83 (needs 89.4% at n = 10).
- The step-500 snapshot (0.641) is in `snapshots/iter_0500`. Picking it would be selection on validation, so it is optimistically biased.
- Ideas suggested by the curve (untested): a longer smooth phase, or a slower final anneal; multi-seed robustness before any submission.

## 2026-10-26 — Round 3 queued: methods that fit the fixed ViT evaluator
Four new directions, each built on `mbappe_v3`'s recipe (typical init + ε curriculum) unless noted; all smoke-tested in `outputs/smoke_runs/`:
- **`haaland`** — `scripts/select_evaluator_search.py`: choose 1 real image per class by coordinate ascent over the 24 most typical per class, scoring every candidate set with the exact simulated evaluator (seed-42 init, 5 steps, ε = 1e-8) on a fixed probe of 2048 **train** images (validation is not used for the choice); 2 augmentation draws per set, 2 sweeps. Then the `mbappe_v3` distillation starts from the chosen set (`--init-from`).
- **`kane`** — `scripts/distill_sign_match.py`: match the sign pattern of Adam's update. At a point on the synthetic set's own trajectory, maximise the |g_real|-weighted agreement Σ w·tanh(g_syn/τ)·sign(g_real). One double-backward per step instead of the 5-step unroll; 2000 iters.
- **`musiala`** — `--param lowres`: learn a 32×32 residual δ, image = clamp(init + upsample(δ)). The first version (low-res image itself) blurred the start (simulator 34.5% → 28.7%), so it was changed to a residual.
- **`salah`** — `--head-align 1.0 --head-scale 20`: extra outer loss pulling θ_T's real-image CLS features toward the evaluator's fixed initial head rows (CE on 20·cosine).
- Infra: `scripts/run_queue.sh` + `outputs/queue/pending.tsv` (file-based GPU queue; `mbappe_v5` moved into it from the round-2 script). Status ticks are now every 10 min and may auto-queue follow-ups (user rule).

## 2026-10-26 — `mbappe_v4`: `mbappe_v3` + longer smooth phase (new best 10-image set)
- One change vs `mbappe_v3`: `--eps-anneal-frac 0.9`, so Adam ε reaches the evaluator's 1e-8 at step 900 instead of 700. Same seed 0.
- Official val acc: 0.572 (150) → 0.613 (300) → 0.636 (450) → 0.645 (600, peak) → flat 0.634–0.642 through the exact-ε phase → **final 0.6412, competition score 0.704**. Unlike v3, no drop once ε reached 1e-8 (v3 lost ~3 pts between steps 500 and 750). Simulator ran ~1.5 pts above official throughout.
- vs parent `mbappe_v3` 0.6136 / 0.690: **+2.8 pts, +0.014**. Kept (> +2 pts), but only just above the noise floor on a single seed. `mbappe_v5` (v3 with seed 1) will tell how large the seed noise really is.
- Beats the 100-image `tuatara` (0.701) with 10 images.
- Follow-ups: pending `haaland`/`musiala`/`salah` now use the v4 recipe (`--eps-anneal-frac 0.9`). Auto-queued `mbappe_v6` = v4 + `--eps-start 1e-2` (stronger smoothing at the start), because the smooth phase is what has paid off twice.

## 2026-10-26 — `mbappe_v5`: `mbappe_v3` repeated with seed 1 (noise floor)
- Identical to `mbappe_v3` except `--seed 1` (outer-batch sampling and augmentation draws; init and evaluator unchanged).
- Official val acc: 0.464 (50) → 0.549 (150) → 0.613 (350, peak) → sag as ε → 1e-8 (single-snapshot dip 0.554 at 650, not seen by the simulator) → **final 0.6007, competition score 0.683**.
- **Seed spread at the final step: 61.36 (seed 0) vs 60.07 (seed 1) = 1.3 pts**; seed mean 60.7%. With only 2 seeds this is a rough estimate, but it supports the 2-pt keep/drop bar. Separately, individual official snapshots can swing ~4 pts (step 650), so a single snapshot is not a result.
- `mbappe_v4` (64.1%, seed 0) is +2.8 over v3 seed 0 and +3.4 over the v3 seed mean. Auto-queued `mbappe_v7` = v4 with seed 1 to confirm it before more runs build on it.

## 2026-10-27 — `haaland`: evaluator-in-the-loop selection of the real starting images, then the `mbappe_v4` recipe
- Selection (`scripts/select_evaluator_search.py`, 24 most typical candidates per class, probe = 2048 non-candidate train images, 2 aug draws, 2 sweeps, ~40 min): probe acc 35.1% (most typical set) → 46.7% after sweep 1 → 49.3% after sweep 2 (later swaps of the same class still helped, so the choices interact). **Chosen real images, unoptimised: official val 47.1%, competition score 0.619**, vs 36.6% for the most typical and 30.3% for random. The probe gain mostly transferred to validation, which played no part in the choice.
- Distillation from that set with `mbappe_v4`'s recipe (typical → chosen init, `--eps-start 1e-3 --eps-anneal-frac 0.9`, seed 0): 0.492 (50) → 0.615 (200) → 0.652 (550) → flat 0.650–0.652 from 700 on → **final 0.6519, competition score 0.709**. Best final of any run so far.
- vs parent `mbappe_v4` 0.6412: **+1.1 pts**, below the 2-pt keep bar (seed spread measured at 1.3 pts), so inconclusive. Distillation absorbs most of the 10.5-pt head start (+1–2 pts from step 200 on). The curve is the flattest so far (no sag at exact ε).
- Recommendation: replicate with seed 1 before building on it; the selection alone is a real-image result in its own right.

## 2026-10-27 — `kane`: sign-matching distillation (new engine, no unroll)
- `scripts/distill_sign_match.py`: typical init, 2000 steps, Adam 0.01 cosine on pixels, real batch 256; objective = |g_real|-weighted tanh sign agreement of the synthetic gradient with the real one, at a random point on the synthetic set's own 5-step trajectory. About 1.4–2.8 s per step.
- Weighted sign agreement 0.65 → 0.76 (the objective was optimised). Official val acc: 0.366 (0) → 0.434 (100) → plateau 0.43–0.45 (200–700) → 0.511 (1300, peak) → **final 0.5022, competition score 0.634**.
- vs `mbappe_v4` (unrolled, same init) 0.641: **−13.9 pts**. Better sign agreement only loosely tracks accuracy. Hypothesis (untested): one-step sign matching ignores the 5-step sequence, the random head and the batch order, which the unroll models exactly.
- Not dead. Next formulations, if wanted: polish `kane`'s images with the unrolled recipe (`kane_v2`), or match multi-step sign patterns. Both are parked in `outputs/queue/deferred.tsv`: the 2 auto-queue slots are taken (`mbappe_v6`, `mbappe_v7`), and `haaland` showed that a better start (+10.5 pts) leaves only ~+1 after unrolled distillation, so `kane_v2` (start 50.2%) has little expected upside.

## 2026-10-27 — `musiala`: `mbappe_v4` recipe with a smooth (32×32 residual) parametrisation
- One change vs `mbappe_v4`: `--param lowres --lowres-size 32`, i.e. image = clamp(typical init + bilinear-upsampled 32×32 δ); δ starts at 0.
- Official val acc: 0.489 (50) → 0.603 (250) → 0.628 (300) → dip to 0.600 (550) → 0.635 (650, peak) → 0.617–0.631 → **final 0.6244, competition score 0.695**. The simulator ran 2–4 pts above official (vs ~1.5 for `mbappe_v4`), so the smooth images did not carry over better to the real evaluator.
- vs parent `mbappe_v4` 0.6412: **−1.7 pts**, within the noise floor (seed spread 1.3 pts). Not kept: the smooth change neither helps nor clearly hurts. It remains an option if robustness to the host's hardware or seed becomes the concern.

## 2026-10-27 — `salah`: `mbappe_v4` recipe + head-aware outer loss
- One change vs `mbappe_v4`: `--head-align 1.0 --head-scale 20`. Extra outer term = CE of 20·cos(CLS feature of θ_T on real images, evaluator's fixed initial head rows), added to the usual outer CE (outer loss ≈ 2× at start).
- Official val acc: 0.489 (50) → 0.552 (100) → 0.613 (250) → 0.632 (350) → 0.660 (650, peak; highest snapshot of any run) → 0.647–0.654 → **final 0.6546, competition score 0.710**. Best final so far (`haaland` 0.6519). Simulator about 1 pt above official.
- vs parent `mbappe_v4` 0.6412: **+1.3 pts**, below the 2-pt keep bar (seed spread 1.3 pts), so inconclusive. It led `mbappe_v4` by ~1–1.5 pts at most snapshots from step 250, a consistent but small edge.
- Two independent ~+1 changes now (`haaland` = better real init, `salah` = head-aware loss). Auto-queued `salah_v2` = `salah` + `haaland`'s chosen images as init, to test whether they add up.

## 2026-10-27 — `mbappe_v6`: `mbappe_v4` + stronger initial smoothing (ε from 1e-2)
- One change vs `mbappe_v4`: `--eps-start 1e-2` instead of 1e-3 (same anneal to 1e-8 at step 900).
- Official val acc: 0.364 (50) → 0.454 (150) → 0.536 (300) → 0.566 (500) → 0.591 (700, peak) → **final 0.5844, competition score 0.675**. Much slower start than v4 (−11 pts at step 250); it partly caught up once ε dropped below about 1e-4, then plateaued.
- vs parent `mbappe_v4` 0.6412: **−5.7 pts**, about 4× the seed spread. Not kept; ε-start stays at 1e-3. Plausible reason: with ε = 1e-2 the simulated optimiser is far from the evaluator's sign-like Adam, so early progress optimises the wrong training dynamics.
- Untested next schedule idea: keep ε_start = 1e-3 and vary only the length of the final exact-ε phase (e.g. anneal-frac 0.8 / 0.95).

## 2026-10-27 — `mbappe_v7`: `mbappe_v4` repeated with seed 1
- Identical to `mbappe_v4` except `--seed 1`.
- Official val acc: 0.443 (50) → 0.529 (150) → 0.593 (300) → 0.625 (500) → 0.636 (750) → flat 0.631–0.636 through the exact-ε phase → **final 0.6358, competition score 0.701**.
- **`mbappe_v4` recipe over 2 seeds: 64.12 / 63.58, mean 63.85, spread 0.5 pts.** The `mbappe_v3` recipe: 61.36 / 60.07, mean 60.7. So the longer smooth phase gives **+3.1 pts on the 2-seed mean**, the first change confirmed across seeds. The flat finish at exact ε repeated too.
- Seed spread so far: 0.5–1.3 pts. `haaland` (+1.1) and `salah` (+1.3) over `mbappe_v4` are single-seed and within that range. Queued their seed-1 repeats (`haaland_v2`, `salah_v3`) to compare 2-seed means.

## 2026-10-27 — `salah_v2`: head-aware loss + `haaland`'s chosen real images (new best, kept)
- One change vs `salah`: init = `haaland`'s evaluator-selected real images (`--init-from outputs/runs/haaland/selection/images`) instead of the most typical. Recipe otherwise `mbappe_v4` + `--head-align 1.0 --head-scale 20`, seed 0.
- Official val acc: 0.471 (0) → 0.596 (150) → 0.625 (200) → 0.646 (300) → 0.665 (500) → **0.671 (650, peak)** → flat 0.666–0.670 through the exact-ε phase → **final 0.6674, competition score 0.717**. Simulator ~1.3 pts above official.
- vs `mbappe_v4` 0.6412: **+2.6 pts**; vs the `mbappe_v4`-recipe 2-seed mean 63.85: **+2.9**. Kept, the first change since `mbappe_v4` to clear the 2-pt bar. vs `salah` (+1.3 single) and `haaland` (+1.1 single), the two ~+1 effects roughly add up.
- Single seed: `salah_v4` (seed 1) queued to confirm. The seed-1 repeat of `salah` (`salah_v3`, typical init) was already running when this result came in and was left alone. `haaland_v2` moved back to deferred: its question is now covered by `salah_v2` vs `salah`. Also auto-queued `salah_v5` = `salah_v2` with `--head-align 2.0` (the head term's weight is untuned).

## 2026-10-27 — `salah_v3`: `salah` repeated with seed 1
- Identical to `salah` (typical init, `mbappe_v4` recipe + head-align 1.0 / scale 20) except `--seed 1`.
- Official val acc: 0.595 (150) → 0.619 (200) → 0.637 (300) → 0.661 (600, peak) → flat 0.653–0.658 → **final 0.6570, competition score 0.712**.
- **Head-aware loss over 2 seeds: 65.46 / 65.70, mean 65.58**, vs the same recipe without it (`mbappe_v4` / `mbappe_v7`) mean 63.85: **+1.7 pts, same sign and similar size on both seeds** (seed spreads 0.2 and 0.5). Just under the 2-pt bar, but repeatable. It is part of the current best (`salah_v2`, 66.7%), whose seed-1 repeat `salah_v4` is running.

## 2026-10-27 — `salah_v4`: `salah_v2` repeated with seed 1 (best recipe confirmed)
- Identical to `salah_v2` (haaland-selected init, `mbappe_v4` recipe, head-align 1.0 / scale 20) except `--seed 1`.
- Official val acc: 0.471 (0) → 0.620 (200) → 0.651 (300) → 0.661 (550) → 0.666 (750) → flat → **final 0.6684, competition score 0.717**.
- **Best recipe over 2 seeds: 66.74 / 66.84, mean 66.79, spread 0.1 pts.** vs `mbappe_v4` recipe mean 63.85: **+2.9**; vs `salah` (typical init) mean 65.58: **+1.2** from the haaland init. Confirmed as the current best.
- Auto-queued two single-knob variants of `salah_v2`: `salah_v6` = `--outer-batch 512` (the late plateau may be noise in the outer gradient) and `salah_v7` = `--head-scale 40` (sharper cosine logits; `salah_v5`, running, tests the head weight).

## 2026-10-27 — `salah_v5`: `salah_v2` with head-align weight 2.0
- One change vs `salah_v2`: `--head-align 2.0` (was 1.0). Seed 0.
- Official val acc: 0.471 (0) → 0.626 (200) → 0.653 (400) → 0.670 (500) → **0.678 (700, peak)** → flat 0.673–0.678 → **final 0.6765, competition score 0.721**. Best single run so far.
- vs parent `salah_v2` 0.6674: **+0.9 pts**; vs the best-recipe 2-seed mean 66.79: +0.9. Under the 2-pt bar but ahead at nearly every snapshot from step 300. Not kept yet. Auto-queued `salah_v8` (= this with seed 1) to check it; if the 2-seed mean holds ≈ +1, weight 2.0 becomes the default.
- `salah_v6` (outer batch 512) runs at ~4.6 s/step (vs ~2.1), about 75 min per run.

## 2026-10-27 — `salah_v6`: `salah_v2` with outer batch 512
- One change vs `salah_v2`: `--outer-batch 512` (was 256 real images per outer step). Seed 0. ~3.4 s/step average (vs ~2.1).
- Official val acc: 0.471 (0) → 0.627 (200) → 0.651 (300) → 0.660 (400) → 0.673 (550) → plateau 0.673–0.678 (600–800) → **0.681 (900)** → **final 0.6805, competition score 0.723**. Best single run so far; plateaued at the same step as the others, only higher.
- vs parent `salah_v2` 0.6674: **+1.3 pts**; vs the 2-seed best-recipe mean 66.79: +1.3. Under the 2-pt bar, single seed. `salah_v5` (head weight 2.0) gave +0.9 the same way.
- Auto-queued `salah_v9` = both changes stacked (weight 2.0 + outer batch 512): if the two ~+1 effects add up as `haaland` + `salah` did, it should clear the bar.

## 2026-10-27 — Survey round (user request): plug-ins from "The Evolution of Dataset Distillation" (Liu & Du 2025, arXiv 2502.05673)
Read §2.1–2.3 and filtered against our constraints (hard labels only, no composites, fixed ViT evaluator, 5 steps). Not applicable: soft labels / relabelling / LADD (baseline.py takes hard labels), PoDD posters (composites banned), committee / multi-backbone, generative priors (heavy; realism matters little for a fixed evaluator). Implemented three as options in `scripts/distill_dd2018.py` (default off; with all off the code path is unchanged):
- `--dm-weight`: distribution matching / class-centre concentration (DM, DSDM, CMI; the survey's suggested DM + bilevel hybrid). Cosine distance of each synthetic image's θ0 CLS feature (train view) to its class's mean real-train CLS feature at θ0.
- `--theta-noise`: model augmentation / weight perturbation (Zhang et al.; flatness in FTD/EDC). Each outer step the simulated evaluator starts from θ0 + noise, per-tensor norm = σ‖θ0‖. Aim: images robust to small evaluator mismatch (our simulator runs 1–2 pts optimistic).
- `--supcon-weight`: supervised contrastive at IPC=1 (DATM-CLR, MIM4DD). Real CLS features at θ_T classified against the synthetic images' θ_T features as prototypes (cosine / 0.1); gradients reach the images directly and through θ_T.
Queued on the confirmed best recipe (`salah_v2`, 2-seed mean 66.8%): `rodri` (dm 1.0), `wirtz` (θ-noise 0.01), `kimmich` (supcon 0.25; at weight 1.0 its image gradient was ~4× the rest in the smoke test).

## 2026-10-27 — `salah_v7`: `salah_v2` with head-scale 40
- One change vs `salah_v2`: `--head-scale 40` (cosine-logit scale of the head-aware term; was 20). Seed 0.
- Official val acc: 0.583 (100) → 0.639 (200) → 0.670 (400) → 0.681 (600) → 0.685–0.687 (850–1000) → **final 0.6867, competition score 0.726**. Best single run. Fastest start of any run (+4.8 over `salah_v2` at step 100); simulator ~1–2 pts above official.
- vs parent `salah_v2` 0.6674: **+1.9**; vs `salah_v2`/`salah_v4` 2-seed mean 66.79: +1.9. Just under the 2-pt bar on one seed.
- Of the three ~+1 knobs on `salah_v2` (head weight 2.0 +0.9, outer batch 512 +1.3, head scale 40 +1.9), this is the strongest. Swapped the queued seed-1 repeat of weight 2.0 (`salah_v8`, now in deferred) for `salah_v10` = this run with seed 1.

## 2026-10-27 — `rodri` (survey: distribution matching, `--dm-weight 1.0` on `salah_v2`)
- One change vs `salah_v2`: an extra outer term pulling each synthetic image's θ0 CLS feature toward its class's mean real-train feature (cosine distance 0.29 → 0.145, flat from step ~500).
- Official val acc: 0.572 (100, +3.7 vs parent) → 0.616 (200) → 0.650 (400) → 0.651–0.656 (450–850) → **final 0.6602, competition score 0.713**. Simulator–official gap narrowed to ~0.5–1 pt.
- vs parent `salah_v2` 0.6674: −0.7; vs 2-seed mean 66.79: −0.8 (inside the 0.1–1.3 seed spread). vs best `salah_v7` 0.6867: −2.7.
- Reading: neutral on one seed. Faster start, lower plateau — consistent with the pull toward class centres costing some within-class variety late on. Follow-up `rodri_v2` (`--dm-weight 0.3`) parked in deferred to stay within the auto-queue limit.

## 2026-10-27 — Stratified outer sampling (user: "can you make a better stratification?"), run `pogba`
- What is stratified: the real train images drawn each outer step to score θ_T (the distillation objective). Until now: uniform random draws (256). `--outer-sampling balanced` (equal per class) was tried in `mbappe_v2` together with agreement pruning and lost 7 pts — it changes the class mix away from val's.
- New `--outer-sampling strata`: strata = class × k-means(8) clusters of the frozen-ViT embedding per class (`selection.class_clusters`), n_h = max(1, round(B·W_h)), loss weights W_h / n_h. Same expected objective as uniform (val is an exact stratified 15% of the same pool), lower variance.
- Measured before running (probe on all 18,900 train images at θ_T of the haaland init and of `salah_v7`; within-strata share of variance, proportional allocation, lower = less noise):

| strata | n strata | loss value (init / trained) | head-gradient proxy (init / trained) |
|---|---|---|---|
| uniform (current) | 1 | 1.000 / 1.000 | 1.000 / 1.000 |
| class | 10 | 0.408 / 0.711 | 0.568 / 0.558 |
| class × 4 clusters | 40 | 0.328 / 0.627 | 0.504 / 0.496 |
| class × 8 clusters | 80 | 0.311 / 0.589 | 0.477 / 0.471 |
| class × 16 clusters | 160 | 0.285 / 0.538 | 0.452 / 0.447 |
| class × 10-NN agreement band | 30 | 0.373 / 0.628 | 0.557 / 0.547 |
| class × 8 clusters × band | 229 | 0.295 / 0.535 | 0.466 / 0.459 |

- Chose class × 8 clusters: ~0.47 of the gradient-proxy variance, i.e. a 256 batch behaves like ~540 uniform draws at the same cost; 16 clusters adds little and leaves ~1.6 draws per stratum. Agreement bands add almost nothing on top of clusters. Caveat: the proxy is the head-weight gradient only; the backbone gradient's between-strata share is not measured.
- Smoke: control (`--outer-sampling random`) reproduces the earlier outer loss exactly (4.317839622497559); strata mode runs, 80 strata, 255 draws/step.
- `pogba` = `salah_v2` + `--outer-sampling strata --strata-k 8`, queued next. Comparison: `salah_v2` 66.8 (2-seed mean) and `salah_v6` (uniform 512 draws, 2× cost) 68.0.

## 2026-10-27 — `wirtz` (survey: weight-perturbation model augmentation, `--theta-noise 0.01` on `salah_v2`)
- One change vs `salah_v2`: each outer step the simulated evaluator starts from θ0 + noise (per-tensor norm 1% of ‖θ0‖), so the images cannot fit one exact initialisation.
- Official val acc (watcher OOM'd at step 0 while a CPU/GPU probe of mine shared the GPU; restarted, so official points start at 150): 0.589 (150) → 0.635 (250) → 0.647 (400) → 0.661 (500) → 0.654–0.662 (550–950) → **final 0.6593, competition score 0.713**. Simulator–official gap ~0.5–1.6 pts, not clearly narrower than the parent's.
- vs parent `salah_v2` 0.6674: −0.8; vs 2-seed mean 66.79: −0.9 (inside the seed spread). vs best `salah_v7` 0.6867: −2.7.
- Reading: neutral on one seed; tracked the parent within ~1 pt at every checkpoint. Possible follow-ups: `wirtz_v2` (`--theta-noise 0.003`) parked in deferred (auto-queue limit). The perturbation is only on the start point; the real evaluator's mismatch with the simulator may be in the augmentation / numerics instead, which this cannot cover.

## 2026-10-27 — `pogba` result (stratified outer sampling on `salah_v2`)
- Official val acc: 0.519 (50) → 0.567 (100, +3.2 vs parent) → 0.609 (200) → 0.649 (400) → 0.653–0.661 (500–1000) → **final 0.6605, competition score 0.713**.
- vs parent `salah_v2` 0.6674: −0.7; vs 2-seed mean 66.79: −0.7 (inside seed spread). vs `salah_v6` (uniform 512, the comparison it was meant to match) 0.6800: −2.0. vs best `salah_v7` 0.6867: −2.6.
- Reading: the ~2× lower outer-batch variance (head-gradient proxy) did not turn into accuracy on one seed. Like `rodri`, faster start (+2–3 pts at 50–100), same or slightly lower plateau. Untested explanations: (a) the proxy misses the backbone gradient's variance structure; (b) what helped `salah_v6` is more *distinct* real images per step, not lower variance; (c) `salah_v6`'s +1.3 is partly seed luck (no repeat yet). Separating test `pogba_v2` (strata + outer batch 512, vs `salah_v6`) parked in deferred.

## 2026-10-27 — `kimmich` (survey: supervised contrastive at IPC=1, `--supcon-weight 0.25` on `salah_v2`)
- One change vs `salah_v2`: real images' θ_T CLS features classified against the 10 synthetic images' θ_T features as prototypes (cosine / 0.1); contrastive loss 0.66 (100) → 0.49 (end). ~3 s/step (2× parent).
- Official val acc: 0.523 (50) → 0.560 (100) → 0.605 (200) → 0.639 (400) → 0.658 (500) → 0.655–0.666 (550–950) → **final 0.6654, competition score 0.716**.
- vs parent `salah_v2` 0.6674: −0.2; vs 2-seed mean 66.79: −0.3. vs best `salah_v7` 0.6867: −2.1. Neutral on one seed.

## 2026-10-27 — Survey round summary (+ stratification)
| run | change on `salah_v2` (66.8, 2 seeds) | final val acc | competition score | Δ |
|---|---|---|---|---|
| `rodri` | distribution matching to class centres (DM/CMI) | 66.0 | 0.713 | −0.8 |
| `wirtz` | weight-perturbation model augmentation | 65.9 | 0.713 | −0.9 |
| `kimmich` | supervised contrastive at IPC=1 (DATM-CLR) | 66.5 | 0.716 | −0.3 |
| `pogba` | stratified outer sampling (class × 8 clusters) | 66.0 | 0.713 | −0.7 |
- All four within the seed spread; none clears +1 (the follow-up bar) or +2 (the keep bar). Three of four start faster (+2–4 pts at step 50–100) and plateau at the parent's level: the extra terms speed early optimisation but do not move the end point, which is set by the unrolled objective itself.
- Not killed; parked follow-ups in `outputs/queue/deferred.tsv`: `rodri_v2` (dm 0.3), `wirtz_v2` (noise 0.003), `pogba_v2` (strata + 512). Gains so far came from evaluator-specific changes (init selection, head-aware loss, ε curriculum), not generic DD plug-ins.
- Auto-queued `salah_v11` = `salah_v7` (head-scale 40, best single 68.7) + outer batch 512 (`salah_v6`'s +1.3 knob): stacks the two strongest ~+1 knobs.

## 2026-10-27 — `salah_v10`: `salah_v7` (head-scale 40) with seed 1 → **new base recipe**
- One change vs `salah_v7`: `--seed 1`.
- Official val acc: 0.593 (100) → 0.652 (200) → 0.673 (400) → 0.681 (550–650) → 0.690 (700) → 0.688–0.692 (750–950) → **final 0.6896, competition score 0.728** (best single run). Ahead of `salah_v7` at every checkpoint from 100.
- Head-scale 40, 2 seeds: 68.67 / 68.96 → mean **68.8** vs `salah_v2`/`salah_v4` mean 66.79: **+2.0** (seed spreads 0.3 and 0.1). Clears the keep bar → **base recipe is now `salah_v2` + `--head-scale 40`** (`salah_v7`/`salah_v10`).
- Auto-queued `salah_v12` = new base with `--head-scale 80` (the 20→40 step gave +2; test whether sharper still helps). Already pending: `salah_v11` = new base + outer batch 512.

## 2026-10-27 — `salah_v9`: `salah_v2` + head-align 2.0 + outer batch 512
- Two changes vs `salah_v2` (stacks `salah_v5` and `salah_v6`). Seed 0, ~3.5 s/step.
- Official val acc: 0.528 (50) → 0.568 (100) → 0.628 (200) → 0.656 (400) → 0.653–0.663 (450–950) → **final 0.6590, competition score 0.713**.
- vs `salah_v6` (512 alone) 0.680: −2.1; vs `salah_v5` (weight 2.0 alone) 0.677: −1.8; vs `salah_v2` mean 66.79: −0.9; vs new base (scale 40) 68.8: −2.9.
- Reading: the two ~+1 knobs do not add; together they land at the old base. Both put more weight on the real-image signal per step; a plausible reading is that doubling the head term while also halving its noise overshoots. Not pursued further: the head term is now set by the new base (scale 40); `salah_v11` (new base + 512) tests the batch knob on its own.

## 2026-10-27 — `salah_v11`: new base (head-scale 40) + outer batch 512 → best single run, 70.0%
- One change vs the new base (`salah_v7`/`salah_v10`): `--outer-batch 512` (real images per outer step; was 256). Seed 0, ~3.5 s/step (2× cost).
- Official val acc: 0.512 (50) → 0.603 (100) → 0.663 (200) → 0.684 (400) → 0.689 (550) → 0.697 (700) → 0.698–0.701 (750–950) → **final 0.7000, competition score 0.733** (best). Ahead of both base seeds at every checkpoint from 100.
- vs new base 2-seed mean 68.8: **+1.2**; vs `salah_v10` 68.96: +1.0. Below the 2-pt keep bar on one seed, but the same knob gave +1.3 on the old base (`salah_v6`), so it has now helped twice. Seed-1 repeat `salah_v13` queued (after `salah_v12`).

## 2026-10-27 — `salah_v12`: new base with head-scale 80 → best single run, 70.3%
- One change vs the new base (`salah_v7`/`salah_v10`, scale 40): `--head-scale 80`. Seed 0, ~1.5 s/step (base cost).
- Official val acc: 0.595 (100) → 0.651 (200) → 0.682 (400) → 0.689 (500) → 0.698 (650) → 0.703 (750) → 0.703–0.704 (800–950) → **final 0.7035, competition score 0.735** (best; beats `salah_v11` 0.700 at half its cost).
- vs new base 2-seed mean 68.8: **+1.5**; ahead of both base seeds at every checkpoint from 400. Scale 20 → 40 → 80: 66.8 (2 seeds) → 68.8 (2 seeds) → 70.3 (1 seed); still rising.
- Auto-queued `salah_v15` = this with seed 1 (≈+1.5 → repeat before relying on it). Already pending: `salah_v14` = scale 80 + outer batch 512 (do the two ~+1.2–1.5 knobs add?). Next on the scale axis if it repeats: 160.

## 2026-10-27 — `salah_v13`: `salah_v11` (scale 40 + outer batch 512) with seed 1
- One change vs `salah_v11`: `--seed 1`.
- Official val acc: 0.546 (50) → 0.589 (100) → 0.646 (200) → 0.678 (400) → 0.685–0.687 (500–750) → 0.690–0.692 (850–900) → **final 0.6946, competition score 0.730**.
- Outer batch 512 on the scale-40 base, 2 seeds: 70.00 / 69.46 → mean **69.7** vs base 68.8: **+0.9** (and +1.3 on the old base). Consistent but below the 2-pt keep bar, at 2× compute; not adopted into the base. Head-scale 80 (`salah_v12`, 70.3, 1 seed, base cost) is the stronger lever; `salah_v14` tests 80 + 512.
- Auto-queued `salah_v16` = scale-40 base with `--head-scale 160` (continue the 20 → 40 → 80 axis).

## 2026-10-27 — Kaggle submission: `salah_v7` (user: "submit our 5th best solution")
- Ranking by local competition score on validation (all evaluated runs): 1 `salah_v12` 0.735, 2 `salah_v11` 0.733, 3 `salah_v13` 0.730, 4 `salah_v10` 0.728, **5 `salah_v7` 0.726** (val acc 0.6867, n = 10).
- File: `outputs/submissions/salah_v7.csv` = `outputs/runs/salah_v7/eval/submission.csv` (baseline.py test predictions from that run's official eval, best epoch 5) + sentinel row `__num_train_images__,10` (baseline.py does not write it). Checked: header `filename,label`, 4,052 rows, all 4,050 test ids once, 10 classes present.
- Kaggle ref 57700694, submitted 2026-10-27 12:16 UTC. **Public score 0.72196** vs local val competition score 0.7264: offset −0.0045, i.e. public-test accuracy ≈ 67.8% vs 68.7% on val (−0.9 pts; first real-vs-proxy offset measured for a distilled set).

## 2026-10-27 — Cascade 200 → 20 → 10 (user idea; `bellingham` series)
- User proposal: distil large, then go down step by step (1000 → 500 → 200 → 20 → 10), each smaller set distilled from the larger one. Chosen variant (user, from 3 options): **200 → 20 → 10, each stage started from the previous stage's images but always scored on the full real train set**.
- Why not 1000/500: the evaluator trains 160 steps at n = 1000 (80 at 500, 35 at 200, 5 at ≤ 32); the stored training path is ~1 GB per step (θ, m, v of ViT-B in fp32) → ~160 GB RAM and ~14 h per run at 1000. Why not the previous stage as the target: it can only hold less information than the 18,900 real images, which are free to sample.
- Score math (size term at n): 10 → 0.383, 20 → 0.348, 200 → 0.231. The 200 stage is only a starting point (needs > 100% accuracy to beat 0.736); 20 needs 77.6% to beat today's best 0.736.
- New in `scripts/select_evaluator_search.py`: `--pool-from <candidate dir>` (candidates = that dir's images, probe may use any train image) and `--ipc k` (k slots per class, coordinate ascent per slot, exact batch schedule for 10·k images). Default (train typical candidates, ipc 1) unchanged.
- Stages (recipe = base + head-scale 80, i.e. `salah_v12`'s): `bellingham` n = 200 (20/class, typical init, 600 outer steps); `bellingham_v2` = select 2/class from it in the simulator, then distil at n = 20; `bellingham_v3` = select 1/class from that, then distil at n = 10. `bellingham_v3` differs from `salah_v12` (70.3) only in its starting images. Preceded by `bellingham_smoke` (n = 200 for 2 steps + both selection modes on tiny probes).
- **Goal clarified by user:** measure accuracy *retention* — the cascade must lose less accuracy going down than distilling the smaller set directly. Design, each pair differing only in where the candidate images come from (same simulator selection, same distillation recipe, 1000 steps):

| n | cascade | direct control |
|---|---|---|
| 200 | `bellingham` (typical 20/class → distil; 1000 steps, raised from 600 so the top stage gets as high as it can) | — (start point; real typical 200 = its step-0 official eval) |
| 20 | `bellingham_v2` (select 2/class from `bellingham`'s 200 → distil) | `bellingham_v4` (select 2/class from the 24 most typical real images per class → distil) |
| 10 | `bellingham_v3` (select 1/class from `bellingham_v2` → distil) | `salah_v12` 70.3% (select 1/class from real → distil; seed-1 repeat `salah_v15` queued) |

- Report per n: accuracy, drop from the stage above, and cascade − direct. Upper reference: full data 98.7% (`saola`).

## 2026-10-27 — `salah_v14`: head-scale 80 + outer batch 512 → best, 71.4%
- One change vs `salah_v12` (scale 80): `--outer-batch 512`. Seed 0, ~3.5 s/step.
- Official val acc: 0.542 (50) → 0.624 (100) → 0.669 (200) → 0.693 (400) → 0.706 (550) → 0.712 (650) → 0.708–0.715 (700–950) → **final 0.7143, competition score 0.740** (best).
- vs `salah_v12` 70.35: +1.1 (the batch knob gave +0.9 on the scale-40 base, 2 seeds) → the two knobs add. vs scale-40 base mean 68.8: +2.6.

## 2026-10-27 — `saka` (user idea): confusability-weighted separation between synthetic classes
- New `--sep-weight` / `--sep-k` in `scripts/distill_dd2018.py`: extra term Σ_{a≠b} w_ab · cos(f̄_a, f̄_b), f̄_c = mean θ0 CLS feature of class c's synthetic images (train-view augmentation), w_ab = symmetrised share of class-a real train images' 10 nearest neighbours (frozen ViT embedding, the overview analysis) that belong to class b, normalised to sum 1. Pushes apart the synthetic images of classes that are mixed in the real data, ~not at all for well-separated pairs.
- Related prior: `kimmich` (real-vs-synthetic supervised contrastive) was neutral (−0.3). This one is synthetic-vs-synthetic and weighted by confusability.
- `saka` = `salah_v12` recipe (scale 80, batch 256) + `--sep-weight 1.0`; compare to `salah_v12` 70.35. Queued before the cascade (~35 min delay to it).
- Cascade smoke (`bellingham_smoke`): n = 200 runs at ~20 s/outer step (not the 10 s estimated), 11 GB GPU; simulator val 70.3% at step 0 (typical 200 real) → 76.8% after 2 steps. `bellingham` at 1000 steps ≈ 5.5 h.
- **200-stage target (user):** the 200 set must reach at least the accuracy the 10-image goal needs: **≥ 89.4%** official val (0.83 at n = 10; 87.4% for 0.82). Added `--outer-batch 512` to `bellingham` (cheap at n = 200, where the 35-step unroll dominates; +0.9–1.1 at n = 10). Gate: the 20/10 stages only descend from a 200 set that reached the target or has plateaued; if `bellingham` ends below 89.4% and still rising, it is continued (`--init-from` its images, more steps) before `bellingham_v2`, and v2's `--pool-from` is pointed at the continued set.

## 2026-10-27 — `saka` result (separation weight 1.0 on the `salah_v12` recipe)
- Separation term fell 0.31 → 0.06 within ~300 steps (synthetic class features pushed almost orthogonal). Top-weighted pairs: class_03/class_08 0.058, class_05/class_08 0.037, class_02/class_06 0.031, class_00/class_06 0.027, class_03/class_05 0.025.
- Official val acc: 0.487 (50) → 0.585 (100) → 0.598 (250, −5.8 vs parent) → 0.646 (400) → 0.666 (550) → 0.670–0.677 (600–1000) → **final 0.6736, competition score 0.720**.
- vs `salah_v12` 0.7035: **−3.0** (gap 2.5–3 pts over the last 400 steps, beyond seed spread). vs best `salah_v14` 0.7143: −4.1.
- Reading: at weight 1.0 the term over-separates — it keeps the class features far apart even where the evaluator's objective wants them closer to the real class structure. Not a verdict on the idea: `saka_v2` (weight 0.3) queued after the cascade. If that also lags, next formulation: hinge — only penalise a synthetic pair whose cosine exceeds the cosine of the two classes' real-train centres.

## 2026-10-27 — `bellingham` result (cascade stage 1: n = 200, 20/class)
- Recipe: typical-real init (20/class), scale-80 head-aware + Adam-ε curriculum, outer batch 512, 1000 steps, ~21 s/step (5 h 58 min wall).
- Official val acc: 0.702 (0) → 0.828 (50) → 0.881 (100) → 0.902 (150) → 0.920 (200) → 0.935 (250) → 0.940 (300) → 0.949 (400) → 0.951 (500) → 0.954 (550) → 0.958 (700) → 0.961 (850–900) → **final 0.9602 (competition score 0.711)**.
- **User target met:** ≥ 89.4% (the accuracy 10 images need for 0.83) crossed at step 150; final +6.6 above it, 2.7 below full data (`saola` 0.987). Plateau 96.0–96.1 from step 850.
- Distillation gain over its own init: +25.8 (real typical 200 → 70.2%). Simulator tracked official within ±0.5 throughout (35-step unroll).
- Next: `bellingham_v2` selects 2/class from these 200 in the simulator, then distils n = 20; `bellingham_v4` is the direct-20 control.

## 2026-10-27 — `bellingham_v2` result (CASCADE n = 20: 2/class selected from `bellingham`'s 200, then distilled)
- Selection (`select_evaluator_search.py --pool-from outputs/runs/bellingham/images --ipc 2`, 2 sweeps, 2048 probe): probe acc 0.256 (first 2/class) → 0.413 (sweep 1) → 0.444 (sweep 2). Official val of the selected 20 before distillation: **0.402** (score 0.549). The jointly-distilled 200 do not decompose: 2/class lifted out score below a real-image start (`haaland` n = 10 started 0.471).
- Distillation (scale-80 recipe, 1000 steps, ~2.4–4.3 s/step): official 0.581 (50) → 0.638 (100) → 0.673 (200) → 0.706 (400) → 0.714 (450) → 0.722 (600) → plateau 0.720–0.725 (650–1000) → **final 0.7212, competition score 0.709**.
- Retention: 200 → 20 drop **−23.9** (0.960 → 0.721). Direct-20 control `bellingham_v4` running. vs 10-image same recipe `salah_v12` 0.7035: +1.8 acc but −0.026 competition score (size term 0.348 vs 0.383). vs best `salah_v14` 0.740: −0.031.
- n = 20 would need 0.792 to beat 0.740 — not reached. Single seed.

## 2026-10-28 — `bellingham_v4` result (DIRECT n = 20 control: 2/class selected from 24 typical real images/class, then distilled)
- Selection (evaluator-in-the-loop, 2 sweeps, 2048 probe): probe acc 0.373 → 0.527 (sweep 1) → 0.541 (sweep 2). Official val of the selected 20 real images: **0.486** (cascade's selected 20: 0.402).
- Distillation (same recipe as `bellingham_v2`): 0.550 (50) → 0.627 (100) → 0.678 (200) → 0.712 (400) → 0.721 (500) → 0.729 (750) → 0.733 (850–1000) → **final 0.7328, competition score 0.714**.
- **Retention at n = 20: cascade − direct = 0.7212 − 0.7328 = −1.2** (inside the 0.1–1.3 single-seed band). The cascade started 8.4 pts lower (0.402 vs 0.486), out-climbed direct until step ~100, then ran level/slightly below. The 96.0% of the 200-stage is not carried through a 10× cut: jointly-distilled images do not decompose into good small subsets.
- vs best `salah_v14` 0.740: −0.026 (n = 20 needs 0.792). Single seed.

## 2026-10-28 — `bellingham_v3` result (CASCADE n = 10: 1/class selected from `bellingham_v2`'s 20, then distilled)
- Selection (pool = 2/class, 2 sweeps, seconds per class): probe 0.559 → 0.623. Official val of the selected 10 before distillation: **0.603** (direct `haaland` start 0.471: +13.2).
- Distillation (scale-80 recipe, same as `salah_v12`): 0.604 (50) → 0.632 (100) → 0.663 (200) → 0.683 (450) → 0.693 (550) → 0.700 (750) → **final 0.6958, competition score 0.731**.
- **Retention at n = 10: cascade − direct = 0.6958 − 0.7035 (`salah_v12`) = −0.8** (single seed, inside noise). Head start +13.2 at step 0 → +1.6 at 150 → ±0.3 from 450 on. Drop 20 → 10: −2.5 (0.721 → 0.696); direct 20 → 10: −3.0 (0.733 → 0.704).
- **Cascade summary (200 → 20 → 10):** 0.960 → 0.721 → 0.696 vs direct 0.733 (20) / 0.704 (10). The cascade does not retain more than direct at either level with this recipe; its advantage exists only before distillation (0.603 vs 0.471 at n = 10), and the ε-curriculum distillation converges both inits to ~70%.
- Follow-up auto-queued: `bellingham_v6` = `bellingham_v3` init without `--eps-start` curriculum (tests whether a gentler start keeps the cascade's head start).

## 2026-10-28 — `bellingham_v6` result (cascade-10 init, NO ε curriculum)
- Same init as `bellingham_v3` (official 0.603 at step 0), scale-80 head-aware recipe without `--eps-start`.
- Official val: 0.603 (0) → 0.564 (200) → 0.603 (300) → 0.616 (450) → 0.628 (850) → final 0.6286.
- vs `bellingham_v3` (with curriculum) 0.696: about −7. Hypothesis "the ε curriculum erases the cascade's head start" is **not supported**: without it, distillation barely moves even a good init. The ~70% end point at n = 10 is set by the distillation objective, not by the init. Single seed.

## 2026-10-28 — new options in `distill_dd2018.py`: nested subsets and a teacher target (user approved)
- `--nested-ipc K --nested-weight λ`: each outer step also trains the first K images per class *alone* under their own evaluator schedule (n = 10K → 5 steps) and adds λ·(their outer loss) to the gradient; the subset becomes the primary candidate in `<out>/images` (what the watcher scores), the full set goes to `<out>/full_set/images`; log gains `sim_full_val_acc`, `nested_loss`. Goal: a big set that *contains* a good small set (fixes "jointly distilled images do not decompose").
- `--teacher-ckpt PATH --teacher-mix α --teacher-temp T`: outer per-image loss becomes (1−α)·CE + α·T²·KL(teacher ‖ student) at temperature T; teacher log-probs computed once on all real train images. Teacher = `bellingham`'s 200-image evaluator model (96.0% val; trained by baseline.py on distilled train-only images, val used only for its epoch choice). Submitted labels stay hard.
- `real_loss()` factored out of the outer loop (CE + head-align); behaviour unchanged when the new options are off.
- Queued: `odegaard_smoke` (2 iters each) → `odegaard` (n = 20 init `bellingham_v4` selection, nested 1/class, primary = the 10-subset; compare `salah_v12` 0.7035 for the 10 and `bellingham_v4` 0.733 for the 20; confounder: different 10-image init than `haaland`) → `yamal` (`salah_v12` recipe + teacher, α 0.5, T 2; compare 0.7035).

## 2026-10-28 — `saka_v2` result (separation weight 0.3 on the `salah_v12` recipe)
- Official val: 0.499 (50) → 0.590 (100) → 0.642 (200) → 0.667 (300) → 0.689 (450) → 0.694 (550) → 0.698 (700, 850) → **final 0.6941, competition score 0.730**.
- vs `salah_v12` 0.7035: **−0.9** (within ±0.6 of it from step 300 on; inside seed noise). vs `saka` (weight 1.0) 0.6736: +2.1. vs best 0.740: −0.010.
- Reading: at 0.3 the confusability-weighted separation is neutral; at 1.0 it hurts. No evidence it adds information the outer loss lacks. Not stacked. Single seed.
- Smoke `odegaard_smoke` passed (nested: sim subset 0.472 / full 0.515 at step 0, nested_loss logged; teacher: `bellingham` model train acc 0.9669). Smoke dirs deleted.

## 2026-10-28 — `odegaard` result (NESTED distillation: 20 images with a stand-alone 10 inside)
- Config: `salah_v12` recipe (scale 80, ε curriculum, head-align 1.0), `--ipc 2 --nested-ipc 1 --nested-weight 1`, init `bellingham_v4` selection (20 real images), 1000 iters, seed 0. ~4.2 s/step (two simulator unrolls).
- Official val, 10-image subset: 0.450 (0) → 0.535 (50) → 0.635 (150) → 0.679 (300) → 0.694 (500) → 0.704 (600) → 0.710 (850) → **final 0.7089, competition score 0.7375**.
- Full 20 (official, `full_set/eval`): **0.7351, competition score 0.715**.
- vs direct runs: 10-subset vs `salah_v12` 0.7035 → **+0.5**; full 20 vs `bellingham_v4` 0.733 → **+0.2**. vs best (`salah_v14` 0.714 / 0.740): −0.5.
- Reading: training the 10 inside the 20 costs **neither** set anything — this fixes the "jointly distilled sets do not decompose" problem from the cascade (cascade 20 → 10 selection started at 60%, needed re-distillation, ended −0.8 vs direct). Gains are inside seed noise (0.1–1.3), so: no accuracy win yet, but one run now yields both sizes. Confounder: the 10-subset starts from a different real init than `haaland` (official 45.0% vs 47.1% at step 0). Single seed.
- Implication for a 200 → 10 cascade: nesting (200 ⊃ 20 ⊃ 10) is the version of the cascade that does not lose accuracy at the hand-off; it is not, on this evidence, a route above ~71% at n = 10.
- Queue gotcha: a non-distillation line (`odegaard_full20`, a plain `eval_set.py` call) hung the runner for ~20 min, because the runner `wait`s on the official watcher and the watcher only exits after scoring a run's final iteration. Released by giving the watcher a 1-iteration config (it re-scored the same 20 images: 0.7351 again, so the evaluator is deterministic). Rule: only distillation runs go through `pending.tsv`; one-off evals go in the same line as a run (`… && eval_set.py …`).

## 2026-10-28 — `yamal` result (TEACHER target on the `salah_v12` recipe)
- Config: `salah_v12` recipe + `--teacher-ckpt outputs/runs/bellingham/eval/best.pt --teacher-mix 0.5 --teacher-temp 2` (outer per-image loss = 0.5·CE + 0.5·T²·KL(teacher‖student); teacher = the 200-image `bellingham` evaluator model, 96.7% train acc). Same init (`haaland`), seed 0, 1000 iters, ~1.8 s/step.
- Official val: 0.471 (0) → 0.525 (50) → 0.590 (100) → 0.646 (200) → 0.681 (400) → 0.687 (500) → 0.701 (650–750) → **final 0.7020, competition score 0.734**.
- vs `salah_v12` 0.7035: **−0.15** (within ±0.9 at every 50-step reading). vs best `salah_v14` 0.714: −1.2.
- Reading: at mix 0.5 / T 2, the teacher's soft targets give the outer loss nothing the hard labels did not; the distilled images converge to the same place. It does not refute teacher guidance — the CE half may dominate the direction. Single seed.
- Both cascade-improvement ideas (`odegaard` +0.5, `yamal` −0.15) are inside noise; neither clears the +2 stacking bar, so no 200-stage run is proposed. Auto-queued one reformulation each (below).
- Auto-queued: `yamal_v2` = `yamal` with `--teacher-mix 1.0` (teacher-only target, tests whether the soft labels carry signal once CE is removed); `odegaard_v2` = `odegaard` + `--outer-batch 512` (the one change that gave `salah_v14` its +1.0).

## 2026-10-28 — `salah_v15` result (seed-1 repeat of `salah_v12`) → noise floor
- Config: identical to `salah_v12` (haaland init, ε curriculum, head-align 1.0, scale 80) except `--seed 1`.
- Official val: 0.471 (0) → 0.539 (50) → 0.642 (200) → 0.661 (300) → 0.684 (500) → 0.687 (600) → 0.691 (900) → **final 0.6909, competition score 0.7285**.
- vs `salah_v12` (seed 0) 0.7035: **−1.3**. Two-seed mean of the recipe 0.697 ± 0.009 (half-range).
- Consequence: the seed-to-seed spread of the official final is ~1.3 pts (simulator: 0.703 vs 0.718). Every single-seed delta seen this week is inside that: `salah_v14` +1.0, `odegaard` +0.5, `saka_v2` −0.9, `yamal` −0.15. `salah_v14` remains the best submitted-quality set, but "outer batch 512 helps" is not established. Stacking bar of +2 stands; a +1 needs ≥ 2 seeds per arm.

## 2026-10-28 — `salah_v16` result (head-align scale 160 vs 80)
- Config: `salah_v12` with `--head-scale 160`. Seed 0.
- Official val: 0.471 (0) → 0.475 (50) → 0.582 (150) → 0.636 (300) → 0.656 (400) → 0.670 (650) → 0.655 (700) → 0.680 (750) → 0.668 (900) → **final 0.6677, competition score 0.717**.
- vs `salah_v12` 0.7035: **−3.6** (outside the 1.3-pt seed spread); vs best `salah_v14` 0.714: −4.7.
- Reading: doubling the cosine-head temperature slows early progress and plateaus lower, with noisier official readings. Scale 80 stays. Scale history: 20 → 40 → 80 helped, 160 hurts — 80 is near the optimum on this sweep. Single seed.

## 2026-10-28 — `yamal_v2` result (teacher-ONLY target, mix 1.0)
- Config: `yamal` with `--teacher-mix 1.0` (outer per-image loss = T²·KL(teacher‖student) at T 2; no hard-label CE). Seed 0.
- Official val: 0.471 (0) → 0.477 (50) → 0.582 (100) → 0.656 (300) → 0.678 (400) → 0.690 (600) → 0.702 (800) → 0.699 (900) → **final 0.6985, competition score 0.732**.
- vs `salah_v12` (labels only) 0.7035: −0.5; vs `yamal` (50/50) 0.7020: −0.35; vs best 0.714: −1.6. All inside the 1.3-pt seed spread.
- Reading: CE-only, 50/50 and teacher-only targets all converge to ~0.70 — the outer *target* is not what caps n = 10. The teacher (96% val) knows much more than any 10-image student can absorb in 5 evaluator steps; the bottleneck is how much 10 images × 5 AdamW steps can move ViT-B/16, not the signal they are trained toward. Teacher guidance: no further variants proposed. Single seed each.

## 2026-10-28 — `odegaard_v2` result (NESTED + outer batch 512) — new best by a hair
- Config: `odegaard` + `--outer-batch 512` (20 images, stand-alone 10 inside, init `bellingham_v4` selection). Seed 0. ~5.3 s/step, 1 h 36 min.
- Official val, 10-image subset: 0.450 (0) → 0.573 (150) → 0.654 (200) → 0.670 (350) → 0.693 (450) → 0.703 (550) → 0.715 (700) → 0.715 (800, 850) → 0.717 (950) → **final 0.7148, competition score 0.7405**.
- Full 20 (official, `full_set/eval`): **0.7370, competition score 0.716** — best 20-image set so far (direct `bellingham_v4` 0.733, `odegaard` 0.735).
- vs parent `odegaard` 0.7089: +0.6; vs `salah_v12` 0.7035: +1.1; vs previous best `salah_v14` (0.7143 / 0.7402): **+0.05 pts acc, +0.0003 score — a tie**. All inside the 1.3-pt seed spread; not kept as "better", but it is the best measured 10-image set and also yields the best 20.
- Pattern: outer batch 512 gave +1.0 on the direct recipe (`salah_v14` vs `salah_v12`) and +0.6 on the nested one — consistent sign twice, still sub-noise each time. Worth a seed-1 pair (`salah_v14` and `odegaard_v2` at `--seed 1`) before it is called real.
- Artifact `competition_score.html` updated (best tile 71.5% / 0.740).

## 2026-10-28 — queued `salah_v18` (user approved): outer batch 2048
- `salah_v14` recipe with `--outer-batch 2048` (4× the real images scored per outer update; gradient already accumulates over 64-image chunks, so only time grows). Compare `salah_v14` 0.7143 and its seed-1 repeat `salah_v17`. If it clears the noise, next: average the outer gradient over several inner unrolls (augmentation draws) per update.

## 2026-10-28 — `salah_v17` result (seed-1 repeat of `salah_v14`, outer batch 512) → batch effect confirmed small
- Config: `salah_v14` with `--seed 1`.
- Official val: 0.471 (0) → 0.507 (50) → 0.582 (100) → 0.654 (200) → 0.681 (350) → 0.694 (450–600) → 0.702 (650) → 0.705 (800) → 0.707 (950) → **final 0.7064, competition score 0.736**.
- Two-seed paired comparison (outer batch 512 vs 256, same seed): seed 0 `salah_v14` 0.7143 vs `salah_v12` 0.7035 → +1.1; seed 1 `salah_v17` 0.7064 vs `salah_v15` 0.6909 → +1.55. Means 0.710 vs 0.697 → **+1.3**, same sign on both seeds, but each delta is about the seed spread. Reading: the bigger outer batch is a real but small gain (~+1), not a +2 stacker. Kept as the default (it costs only time). `salah_v18` (2048) tests whether the trend continues.

## 2026-10-28 — fewer images than classes + full-data teacher (user idea; queued `lewandowski`, `lewandowski_v2` — renamed from `musiala`, which an older run already used)
- Question: at n = 5 the 0.83 target needs only 82.3% (vs 89.4% at n = 10); can a full-data teacher's posterior let 5 images cover 10 classes?
- Constraint (checked in baseline.py): the evaluator builds a 10-way head from classes.json and trains with plain `CrossEntropyLoss` on the hard labels in labels.csv. A teacher's posterior therefore cannot be passed through labels; it can only shape the pixels via the outer loss. CE on 5 present classes pushes the absent classes' logits down at every step, so by default absent classes are never predicted (cap ≈ 50%). Published wins for "fewer samples than classes" (Sucholutsky & Schonlau 2021, 'Less Than One'-Shot) and teacher-driven DD (Qin et al. 2024, "A Label is Worth a Thousand Images") rely on the student training with soft labels, which this evaluator does not allow.
- Break-even: n = 5 matches the current best 0.7405 at 64.4% val acc → with present classes at ~85%, absent classes need ~44%.
- New option `--image-classes i,j,…` in `distill_dd2018.py` (default all; unchanged behaviour otherwise): synthetic images only for the listed classes, outer loss still over real images of all classes; logs `sim_missing_acc` / `sim_present_acc`. Init filtered from `haaland` selection.
- Arms (both `salah_v14` recipe: scale 80, ε curriculum, outer batch 512; seed 0; classes kept 0,2,4,6,8 — arbitrary first split):
  - `lewandowski`: hard-label CE outer target. Question: can pixels alone make absent classes predictable?
  - `lewandowski_v2`: + `--teacher-ckpt outputs/runs/saola/best.pt --teacher-mix 1.0 --teacher-temp 2` (full-data teacher, 98.7%).
- Read: `sim_missing_acc` ≈ 0 → the absent-class route is closed for this evaluator; > ~20% → worth tuning (split choice, teacher temperature).

## 2026-10-28 — queued oracle probe: what can the evaluator's 5 steps buy? (user approved)
- Why: n = 10 and n = 20 both land ~72–74% while n = 200 reaches 96%. baseline.py gives any set of ≤ 32 images exactly 5 AdamW steps (bs 32 × 5 epochs; 200 images → 35 steps). At lr 3e-5 with near-sign Adam steps, each weight moves ≤ ~1.5e-4 in total, so the hypothesis is that the step budget, not the images, caps n ≤ 32.
- Probe `scripts/oracle_steps.py`: evaluator init, the evaluator's 5 AdamW steps and LRs, but each step uses the mean CE gradient over all 18,900 real train images (eval view). Logs val acc per step to `outputs/oracle/steps5.jsonl`. Not a strict bound (a distilled batch can beat the real gradient for val accuracy) but it calibrates ~72%.
- Runs at the head of the `salah_v18` queue line (before its distillation, GPU otherwise idle), ~5 min.

## 2026-10-28 — `odegaard_v3` result (seed-1 repeat of `odegaard_v2`: nested + outer batch 512) — NEW BEST
- Official val, 10-image subset: 0.450 (0) → 0.611 (100) → 0.668 (200) → 0.688 (300) → 0.702 (400) → 0.716 (600) → 0.718 (700) → 0.720 (800–950) → **final 0.7217, competition score 0.7439** (new best; previous 0.7405).
- Full 20 (official): **0.7464, competition score 0.721** — best 20-image set.
- Two-seed means: nested + batch 512 = 0.718 (0.7148, 0.7217) vs direct + batch 512 = 0.710 (`salah_v14` 0.7143, `salah_v17` 0.7064) → nesting +0.8; vs direct batch 256 0.697 → +2.1 overall. Each step is small; together they now clear +2 over the original recipe on a two-seed mean.
- Artifact `competition_score.html` updated (72.2% / 0.744).

## 2026-10-28 — oracle probe result: 5 steps on the FULL real-data gradient
- `scripts/oracle_steps.py` (evaluator init, evaluator's 5 AdamW steps and LRs, mean CE gradient over all 18,900 train images, eval view). Val acc per step: 0.072 (0) → 0.316 → 0.535 → 0.609 → 0.648 → **0.659** (5).
- Our distilled 10 images reach 0.722 — **6.3 pts above** the best-informed real gradient. So the distilled images already produce a better-than-real gradient for the 5-step evaluator; the 5-step / lr 3e-5 budget is the binding constraint (n = 10 and n = 20 both have 5 steps; n = 200 has 35 and reaches 0.96).
- Implication: 0.83 at n = 10 needs 89.4%, i.e. +24 pts over the oracle and +17 over our best. Not a proof of impossibility (the oracle is not an upper bound), but the gap is large. Remaining levers act on how much each of the 5 steps moves the model.

## 2026-10-28 — `salah_v18` result (outer batch 2048 vs 512)
- Config: `salah_v14` with `--outer-batch 2048`. Seed 0. ~6–7 s/step (1 h 55 min).
- Official val: 0.471 (0) → 0.529 (50) → 0.605 (100) → 0.667 (200) → 0.693 (350) → 0.704 (500) → 0.717 (650) → 0.714 (800) → 0.719 (900) → **final 0.7165, competition score 0.741**.
- vs `salah_v14` (512, same seed) 0.7143: **+0.2**; vs best `odegaard_v3` 0.7217: −0.5. Batch curve on seed 0: 256 → 0.7035, 512 → 0.7143, 2048 → 0.7165 — the gain saturates after 512. Not kept as a separate step; 512 stays the default (4× cheaper per step). Single seed.

## 2026-10-28 — `lewandowski` result (5 images, classes 0/2/4/6/8 only, hard-label CE)
- Config: `salah_v14` recipe + `--image-classes 0,2,4,6,8 --init-from outputs/runs/haaland/selection/images`; outer loss over real images of all 10 classes. Seed 0, 1000 iters (45 min). Smoke tests passed and were removed.
- Official val (all 10 classes): 0.272 (0) → 0.333 (100) → 0.393 (300) → 0.421 (550, peak) → **final 0.415, competition score 0.626**.
- Simulator split at the end: missing classes 0 → **27.7%** (pixels alone do move absent classes off zero); present classes 51.6 → **59.2%** (far below the ~85% the plan assumed — 5 steps spread over 10 classes weaken the present classes too).
- vs break-even for n=5 (64.4% needed to match 0.744): −23 pts. vs best `odegaard_v3` (0.744): −0.118. Single seed.
- Read: hard labels alone give missing-class accuracy in the "worth tuning" band (>20%), but the present-class ceiling caps the route well short of break-even. `lewandowski_v2` (full-data teacher) is the test of whether soft structure lifts both.

## 2026-10-28 — `lewandowski_v2` result (5 images + full-data teacher)
- Config: `lewandowski` + `--teacher-ckpt outputs/runs/saola/best.pt --teacher-mix 1.0 --teacher-temp 2` (teacher train acc 0.998). Seed 0, 1000 iters (44 min).
- Official val: 0.272 (0) → 0.362 (100) → 0.408 (300) → 0.420 (500) → 0.426 (800, peak) → **final 0.4237, competition score 0.630**.
- vs `lewandowski` (no teacher) 0.415: **+0.9** (early lead +3.6 at step 150, shrank to ~+1). Simulator end: missing 26.3% (vs 27.7%), present 61.4% (vs 59.2%).
- vs break-even for n=5 (64.4%): −22 pts; vs best `odegaard_v3` 0.744: −0.114. Single seed, delta within noise floor (~1.3).
- Read: the teacher's soft targets speed up the start but do not move the plateau. Both missing (~27%) and present (~60%) classes are capped; with 5 evaluator steps the head can't separate 10 classes from 5 images. The fewer-images-than-classes route needs ~+22 pts — not reachable by tuning this formulation. Next formulation if revisited: 9 images (one class missing). Break-even for 0.744 at n=9 is 71.1% val acc (computed), vs 72.2% at n=10 — the dropped class would have to cost < 1.1 pts overall. With a missing class at ~27% instead of ~70%, it costs ~4 pts (10% of val × ~43 pts) unless the other 9 gain; low expected upside, not queued.

## 2026-10-28 — Trajectory matching (`palmer`), step 1: ceiling probe (`scripts/tm_ceiling.py`)
- User approved the trajectory-matching build. Code added: `src/landcover/trajectory.py` (real-data experts from θ0, checkpoint experts, box projection) and `distill_dd2018.py --tm-expert real:M|<best.pt> --tm-weight --tm-box --ce-weight` (outer loss += w·‖θ_T − θ*‖²/‖θ0 − θ*‖², MTT-normalised). Smoke-tested (2 iters, both CE+TM and pure TM); the `real:25` expert reproduces the probe's numbers.
- Reach of the evaluator: AdamW's per-step move is ≤ ~lr per weight, so after 5 steps |θ_5 − θ0| ≤ B = Σ lr_t = 9.0e-5. `odegaard_v3`'s θ_5 sits at that limit on **46%** of weights (max |Δ| = B): the step budget binds per weight.
- Experts (AdamW 3e-5, batch 32, from the evaluator init) and the val acc of their **box projection** θ0 + clip(θ* − θ0, ±B) — the minimiser of the TM loss over everything 5 steps can reach:

  | expert | expert val acc | projection, box B (reachable) | projection, box 2B (not reachable) | cos(θ_5 distilled, expert) |
  |---|---|---|---|---|
  | real_5 | 54.1% | 51.6% | 54.1% | 0.26 |
  | real_10 | 77.0% | 62.9% | 75.1% | 0.32 |
  | **real_25** | 88.7% | **68.0%** | 85.8% | 0.33 |
  | real_50 | 94.1% | 64.0% | 87.1% | 0.30 |
  | real_100 | 95.9% | 61.2% | 87.1% | 0.28 |
  | real_591 (1 epoch) | 97.4% | 45.5% | 80.5% | 0.19 |
  | saola (5 epochs) | 98.7% | 33.8% | 69.4% | 0.16 |

  Distilled `odegaard_v3` θ_5 (simulator, same probe): 73.5%.
- Read: **pure trajectory matching to a real-data expert is capped at ~68% here**, below the 72–73.5% the current CE objective already reaches — clipping a far expert to the reachable box throws away the part of its displacement that mattered. Falsifier: TM as an auxiliary term (regulariser) could still help, and a better *reachable* target would change the picture. Next: `scripts/box_oracle.py` optimises θ directly inside the box on real-train CE (upper bound for any 5-step set, and a reachable TM target).

## 2026-10-28 — Trajectory matching, step 2: box oracle (`scripts/box_oracle.py`) and the `palmer` arms
- Optimised θ = θ0 + δ directly, |δ| ≤ B = 9.0e-5 per weight (what the evaluator's 5 steps can reach), Adam on δ (lr 0.05·B), real-train CE with train augmentation, batch 256 (chunks of 64), 300 steps (~4 min). Checkpoint selected on a 4096-image train probe, never on val.
- Val acc: 7.2% (θ0) → 75.0% (50) → 77.0% (100) → 79.1% (200) → **80.1% (300, still rising)**; train probe 80.6%; 90.5% of weights end at the box edge (sign-like, i.e. the shape an AdamW trajectory with consistent gradient signs produces).
- Read: **there is a point the 5 steps can reach that scores ~80% (competition score ≈ 0.783 at n = 10), +8 pts over our best 72.2%.** Not a strict bound either way (AdamW may not reach every box point; the optimiser may not have found the box optimum). This point is a *reachable* trajectory-matching target, unlike the real-data experts (≤ 68% after projection).
- Queued (user-approved TM direction), both = `salah_v14` recipe + `--tm-expert outputs/tm_ceiling/box_x1/box_oracle.pt`:
  - `palmer`: CE + 1.0·TM (TM as an extra outer term). Compare `salah_v14` 71.4%.
  - `palmer_v2`: pure TM (`--ce-weight 0`, which also drops the head-align term).

## 2026-10-28 — Eigen-image start (`saliba`, user idea), queued
- User question: are real-image starts that good; try an eigenfaces-style start. Evidence so far: noise init `olm` 42.7% vs typical real init `mbappe` 55.0% (+12.3, old recipe); among real starts the evaluator-chosen `haaland` set beats typical by only ~+1.2 (2-seed mean) — distillation absorbs most of a head start.
- New `--init-eigen K` in `distill_dd2018.py`: each start image → its class mean + projection onto the top-K principal components of that class's train pixels (`torch.pca_lowrank`, 12,288-dim pixel space); K = 0 is the class mean. Previews (CPU, from the `haaland` start) in `outputs/eigen_preview/` (start, k0, k4, k16, k64 strips). Mean |pixel change| vs start: 0.066 (k0), 0.041 (k4), 0.036 (k16), 0.028 (k64).
- Observation: class means are almost flat colour, and the top components are low-frequency blobs. Unlike faces, land-cover tiles are not aligned (a field or road can sit anywhere), so pixel PCA gives Fourier-like texture-free components; the eigen start keeps colour and coarse layout and drops fine texture.
- Rule risk (not settled): a class-mean image is a pixel blend of every image in the class; the host's forum ruling bans "composites of several training images". The final images are optimised, but check with the host before submitting a set that started this way.
- Queued after the TM arms: `saliba` = `salah_v14` + `--init-eigen 0` (class mean start); `saliba_v2` = `--init-eigen 16`. Compare `salah_v14` 71.4% (same recipe, real start) and the step-0 official score vs 47.1% (real start unoptimised).

## 2026-10-28 — Local-binary-pattern start (`rice`, user idea), queued
- New `--init-lbp codes|colour [--lbp-amp]` in `distill_dd2018.py` (`lbp_codes`: 8-neighbour radius-1 LBP, bit = neighbour ≥ centre, replicate padding; a flat image gives 255 everywhere — checked). Built from each start image alone, so no cross-image blending (no composite-rule issue, unlike the eigen class mean).
  - `codes`: per-channel LBP code map / 255 — texture only; colour and brightness are discarded (mean pixel 0.60 vs 0.32 for the real start).
  - `colour`: the image's own mean colour + 0.25·(grey LBP/255 − 0.5) — its texture pattern on its flat colour.
- Preview (CPU): `outputs/lbp_preview/all.png` (rows: real start, codes, colour). The two starts are complements of the eigen start: eigen keeps colour/layout and drops texture; LBP keeps texture and drops colour.
- Queued after `saliba`/`saliba_v2`: `rice` = `salah_v14` + `--init-lbp codes`; `rice_v2` = `--init-lbp colour --lbp-amp 0.25`. Compare `salah_v14` 71.4% and step-0 official vs 47.1%.

## 2026-10-28 — `palmer` result (salah_v14 + 1.0·TM toward the box oracle)
- One change vs `salah_v14`: outer loss += 1.0·‖θ_T − θ*‖²/‖θ0 − θ*‖², θ* = box oracle (80.1% val, reachable box). Seed 0, 1000 iters (47 min, ~2.2–3 s/step).
- Official val: 0.471 (0) → 0.542 (50) → 0.617 (100) → 0.663 (200) → 0.697 (500) → 0.706 (700) → **final 0.7030, competition score 0.7346**. Tracked `salah_v14` within ~1 pt at every step.
- TM loss 0.964 → 0.906 (step 150) → back up to ~0.97 by the end: at weight 1 the CE gradient dominates and pulls θ_T away from the oracle; the TM term steered nothing.
- vs `salah_v14` 0.7143: **−1.1** (inside noise); vs best `odegaard_v3` 0.7217: −1.9. Single seed. Not kept. The weight question is what `palmer_v2` (pure TM) and `palmer_v3` (weight 10) answer.

## 2026-10-28 — `palmer_v2` result (pure TM toward the box oracle)
- One change vs `palmer`: `--ce-weight 0` (no real-image CE and no head-align term; outer loss = TM only). Seed 0, 1000 iters (25 min, ~1 s/step).
- Official val: 0.471 (0) → 0.514 (100) → 0.533 (250) → noisy plateau 0.49–0.545 from 300 on → **final 0.5294, competition score 0.648**.
- TM loss 0.964 → 0.784 (150) → flat ~0.80 for the rest: the images bring θ_5 only ~10% closer to θ* in distance (√0.80 ≈ 0.89 of the start distance remains), and that partial move does not carry the oracle's accuracy.
- vs `salah_v14` 0.7143: **−18.5**; vs best: −19.2. Single seed.
- Read: plain-L2 matching to an 80% reachable point does not work as the sole objective here. Hypothesis (untested): L2 weights all 86M parameters equally, while accuracy depends on a small subset (head, late blocks, high-curvature directions); a Fisher- or gradient-weighted TM, or TM on the head + last blocks only, is the next formulation. `palmer_v3` (CE + 10·TM) is running.

## 2026-10-28 — `palmer_v3` result (salah_v14 + 10·TM) and TM round summary
- One change vs `palmer`: `--tm-weight 10`. Seed 0, 1000 iters (46 min).
- Official val: 0.471 (0) → 0.546 (50) → 0.609 (100) → 0.640 (200) → 0.645 (450) → 0.662 (600) → **final 0.6640, competition score 0.715**. TM loss 0.96 → 0.81 (250) → drifted to ~0.83–0.84.
- vs `salah_v14` 0.7143: **−5.0**; vs best: −5.8. Single seed.
- TM round (target = box oracle, 80.1%): weight 1 → 70.3% (−1.1, TM loss unchanged); weight 10 → 66.4% (−5.0); TM only → 52.9% (−18.5). Monotone: the more the images are pulled toward θ* in plain L2, the lower the accuracy. Plain-L2 matching to this target is not useful as formulated. Not dead: next formulations (need new code, user's call) are importance-weighted TM (diagonal Fisher / |g| weights), or TM restricted to the head + last blocks.

## 2026-10-28 — `saliba` result (eigen start, K = 0 = class-mean image)
- One change vs `salah_v14`: `--init-eigen 0`, each start image replaced by its class's mean train image (near-flat colour). Seed 0, 1000 iters (46 min).
- Official val: **0.061 at step 0** (below chance; the real start is 0.471) → 0.464 (50) → 0.562 (100) → 0.637 (200) → 0.672 (350) → 0.696 (550) → **final 0.7017, competition score 0.734**.
- vs `salah_v14` 0.7143: **−1.3** (at the noise floor); vs best 0.7217: −2.0. Gap to the real start: −41 (0) → −6 (100) → −2.2 (300) → ~−1 from 550 on. Single seed.
- Read: a 41-pt worse start ends inside the noise of the real start. Together with noise init (`olm`, −12 under an older, weaker recipe) and `bellingham_v3`/`v6`, this says the current recipe's end point is set by the objective, not the start, as long as the start has the class colour. Rule caveat stands (class mean = blend of all class images; check with the host before submitting).

## 2026-10-28 — `saliba_v2` result (eigen start, K = 16)
- One change vs `saliba`: `--init-eigen 16` (class mean + projection of the `haaland` start onto the class's top-16 pixel PCs). Seed 0, 1000 iters (46 min).
- Official val: 0.123 (0) → 0.466 (50) → 0.563 (100) → 0.643 (200) → 0.676 (400) → 0.702 (650) → **final 0.7007, competition score 0.7335**.
- vs `salah_v14` (real start) 0.7143: **−1.4**; vs `saliba` (K = 0) 0.7017: −0.1; vs best 0.7217: −2.1. Single seed.
- Eigen round read: both eigen starts end ~1.3–1.4 below the real start (at the noise floor, same sign twice), and K makes no difference after step 50. Low-rank pixel PCA of unaligned tiles carries colour, not texture; the distillation recovers almost all of the gap but not quite.

## 2026-10-28 — `rice` result (LBP start, codes = texture only)
- One change vs `salah_v14`: `--init-lbp codes` (per-channel 8-neighbour LBP code map of the `haaland` start, /255; colour and brightness discarded). Seed 0, 1000 iters (46 min).
- Official val: 0.080 (0) → 0.345 (50) → 0.433 (100) → 0.538 (200) → 0.599 (350) → 0.619 (500) → 0.637 (700, peak) → **final 0.6277, competition score 0.697**.
- vs `salah_v14` 0.7143: **−8.7**; vs `saliba` (class-mean colour, no texture) 0.7017: −7.4; vs best: −9.4. Single seed.
- Read: the only start so far that does not recover. Removing colour costs ~7 pts more than removing texture; the 5-step evaluator relies on the start's colour statistics, which the pixel optimisation does not rebuild from a texture-only start within 1000 steps. `rice_v2` (LBP texture on the image's own mean colour) tests whether putting colour back closes the gap.

## 2026-10-29 — `rice_v2` result (LBP texture on the image's own colour) and starts summary
- One change vs `rice`: `--init-lbp colour --lbp-amp 0.25` (each start image's own mean colour + 0.25·(grey LBP/255 − 0.5)). Seed 0, 1000 iters (46 min).
- Official val: 0.096 (0) → 0.512 (50) → 0.584 (100) → 0.646 (200) → 0.678 (400) → 0.694 (550) → 0.701 (650) → **final 0.6993, competition score 0.733**.
- vs `salah_v14` 0.7143: **−1.5**; vs `rice` (no colour) 0.6277: **+7.2**; vs best: −2.2. Single seed.
- Starts round (all `salah_v14` recipe, seed 0): real 71.4 | class mean 70.2 | mean + 16 PCs 70.1 | LBP + own colour 69.9 | LBP codes only 62.8. Every start that carries the right colour lands within 1.2–1.5 pts of the real start (same sign each time, at the noise floor); the one without colour loses 8.7. The end point is set by the objective; the start only needs class colour statistics. No start beats the real `haaland` selection.

## 2026-10-29 — Next round (user: "the rest I want tried"; image size looked up on the forum)
- **Forum, image size** (host Keiller Nogueira, threads 749047 / 751469 / 752811): 64×64 is *preferred and given priority in the post-challenge checks*, larger images only with a scientific justification; pixel count does not enter the score. Re-checks run baseline.py with the official seeds "over multiple runs"; a few tenths of a point is the tolerance. Not pursued: the priority rule makes bigger images a ranking risk.
- **Forum, open risk** (thread 752384, 2026-10-26): the host floated replacing "5 epochs" by a fixed ~3,000 gradient steps; two participants asked to keep the rules; no final ruling. If adopted, a 10-image set would get 3,000 steps instead of 5 and every set here would need re-tuning. Watch the thread.
- Kaggle: `odegaard_v3` submitted (`outputs/submissions/odegaard_v3.csv`, n = 10, local val 0.7217 / 0.744).
- **Exact evaluator augmentation** (`dd2018.evaluator_augs`, `distill_dd2018.py --evaluator-augs`): baseline.py's crops/flips are fixed by seed 42 + 2 workers. Recovered by passing coordinate-ramp probe images (R = 4x, G = 4y) through the unmodified `baseline.Images` + `baseline.loader` and reading the crop box/flips back from the ramps. Check on the `haaland` start: torchvision replay with the recovered params equals the loader output exactly (max diff 0); the simulator's differentiable view differs by 0.29/255 mean (random augmentation: 10.5/255). The draws depend only on n, image size and train.csv row order. With `--workers 0` all 50 crops change, so the gain (if any) is specific to the default setting the host uses; the host's row order must match ours (filenames sort in the same order).
- Queue: `odegaard_v4` (3rd seed of the best recipe), `foden` (salah_v14 + exact augs; + robustness evals with workers 0), `palmer_v4` (TM weighted per parameter by the diagonal batch Fisher at θ*, `--tm-fisher 64`), `dias` (half of validation moved into the real pool, `--add-val-frac 0.5`; judged on the other half with `scripts/score_holdout.py`, which runs baseline.py predict), `odegaard_v5` (best recipe, 3,000 instead of 1,000 outer steps).

## 2026-10-29 — `odegaard_v4` result (3rd seed of the best recipe)
- One change vs `odegaard_v3`: `--seed 2` (nested 20 → 10, 1000 iters). 96 min.
- Official val (10-image subset): 0.450 (0) → 0.605 (100) → 0.665 (200) → 0.695 (500) → 0.713 (700) → 0.718 (900) → **final 0.7190, competition score 0.7426**. 20-image full set: 0.7405 / 0.718.
- Three seeds of the recipe: 0.7148 (seed 0), 0.7217 (seed 1), 0.7190 (seed 2) → **mean 0.7185, sample s.d. 0.0035, range 0.69 pts**. The recipe is reproducible; `odegaard_v3` is a typical draw, not a lucky one. Delta vs best: −0.27 (noise).
- `odegaard_v3` on Kaggle public: **0.74493** vs local val 0.7442 (offset +0.0007 score, +0.2 acc pts).
- Early `foden` reading (exact evaluator crops): official 0.7435 at step 100 vs `salah_v14` 0.624 at the same step — already above the best. Auto-queued `foden_v2` (= `odegaard_v3` recipe + `--evaluator-augs`) at the front of the queue.

## 2026-10-29 — Two tracks (user: "pursue this in parallel as well; we decide later if it's forbidden")
- **Exact-crop track** (`--evaluator-augs`, `foden*`): tuned to the evaluator's fixed seed-42 crops. Rule status undecided (user call, later); robustness to other crops measured by the chained workers-0 evals.
- **General track** (random augmentation, everything else): stays the comparison baseline and the fallback if the exact-crop track is ruled out.
- Queue interleaves them: `foden_v2` (exact, best nested recipe) → `palmer_v4` (general) → `foden_v3` (exact, `foden` with 2000 instead of 1000 outer steps; its curve was still rising at 550) → `dias` (general) → `odegaard_v5` (general, 3000 steps).

## 2026-10-29 — Decision: two final submissions (user)
- **Submission A, "evaluator-aware"** (`foden` line): biased to the known evaluator (exact seed-42 crops). Best now `foden` ≈ 0.807 val.
- **Submission B, "general"**: a real dataset-distillation method that should hold up under any seed/crops — aims at a new DD state of the art. Best now `odegaard_v3` 0.7217 (3-seed mean 0.7185 ± 0.0035). No evaluator-specific tricks allowed in this track; to support a SOTA claim it should also be scored under other seeds / worker counts.

## 2026-10-29 — `foden` result (exact evaluator crops) — new best on the evaluator-aware track
- One change vs `salah_v14`: `--evaluator-augs` (inner loop replays the 5 × 10 crops/flips baseline.py draws with seed 42 and 2 workers). 33 min (2.2 s/step, half of `salah_v14`'s cost: no random-augmentation variance).
- Official val: 0.471 (0) → 0.663 (50) → 0.744 (100) → 0.776 (200) → 0.793 (300) → 0.800 (400) → 0.809 (550) → plateau 0.806–0.815 → **final 0.8146, competition score 0.7904**. Simulator tracks official within 0.5 pt throughout (the replay is exact).
- vs `salah_v14` 0.7143: **+10.0**; vs general-track best `odegaard_v3` 0.7217: +9.3. Above the 0.77 hold-back line → not submitted (user rule). Single seed.
- Box-oracle "ceiling" (80.1 %, random crops) is exceeded: it was a ceiling for random augmentation only.
- Repeat of the default eval (`eval_w2`): 0.8146 again (exactly reproducible).
- **Robustness: with `--workers 0` (different crops, same init) `foden` scores 0.4222** (epochs 0.151 → 0.261 → 0.355 → 0.411 → 0.422). The images are fitted to those exact 50 crops and collapse under others — far below the general track. `salah_v14` under workers 0: pending (epoch 3 = 0.639, still running).
- Consequence: submission A is only as safe as the host reproducing the default loader exactly (seed 42, 2 workers, train.csv order, same torchvision crop sampling). Hedge queued: `foden_v4` = `foden` + `--evaluator-augs-prob 0.5` (half the outer steps use random crops) with the same w2/w0 evals, to see how much of the gain survives with a usable floor.

## 2026-10-29 — Development stays on the fixed evaluator init (user)
- User: given the time left, develop the method against the fixed seed-42 θ0; generalise across inits/seeds only once the method is settled. The seed-0…4 robustness check of the general track is deferred.
- Research pass started (user request): ViT-specific dataset distillation, data-free/model-inversion for ViTs, ViT knowledge distillation, Siamese/self-distillation, few-step fine-tuning of pretrained transformers → `docs/research/vit_distillation_ideas.md`.
- `salah_v14` under `--workers 0` (control for the robustness check): **0.7116** vs 0.7143 with the default 2 workers (−0.3, noise). So the general track is crop-agnostic, while `foden` loses 39 pts (0.8146 → 0.4222) under the same change.

## 2026-10-29 — Research pass: ViT-oriented distillation ideas → `docs/research/vit_distillation_ideas.md`
- Thesis (hypothesis, unmeasured): 10 images × 5 steps have enough capacity (`foden` 81.5 % with known crops; box oracle 80.1 %), and teacher/DM/SupCon/separation targets were all neutral, so the ~9.5-pt general-track gap is mostly **augmentation-draw variance**: one random inner draw per outer step → noisy hypergradient, and images whose induced update loses sign consistency when crops/flips change. Head is effectively frozen (step budget 9e-5 vs mean |w| 0.018 ≈ 0.5 %), which explains the head-align win.
- Ranked: diagnostics D1 (val spread of `odegaard_v3` over 16 simulated crop/flip draws, split flips-only vs crops-only), D2 (hypergradient noise: aug draw vs real batch), D3 (which parameter groups carry Δθ, linearity) → 1. Siamese trajectories (two inner unrolls with independent draws, mean CE + λ·sym-KL between the two trained models on the same real batch; prior med) → 2. flip-symmetric images (prior med-low; rule check) → 3. function-space KD to the box oracle → 4–8 lower priors. Not recommended: DeiT distillation token, TinyViT, MaskedKD, DINO anti-collapse machinery, RDED/CDA (soft labels / stitching).

## 2026-10-29 — `foden_v2` result (best nested recipe + exact evaluator crops)
- One change vs `odegaard_v3`: `--evaluator-augs` (both the 20-image set and the nested 10 use their own exact crop tables). 96 min.
- Official val (10-image subset): 0.450 (0) → 0.650 (50) → 0.708 (100) → 0.774 (200) → 0.790 (350) → 0.805 (500) → 0.804 (700) → 0.812 (850) → **final 0.8143, competition score 0.7902**. 20-image full set: 0.8190 / 0.757.
- vs `odegaard_v3` 0.7217: **+9.3**; vs `foden` (direct recipe + exact crops) 0.8146: **−0.03, identical**. With known crops, nesting adds nothing: both recipes converge to ~81.5 %. Held back (≥ 0.77). Single seed.

## 2026-10-29 — `palmer_v4` result (Fisher-weighted TM toward the box oracle)
- One change vs `palmer`: `--tm-fisher 64` — the TM distance is weighted per parameter by the diagonal batch Fisher at θ* (64 real batches of 32, eval view), normalised to mean 1; CE + 1·TM. 47 min.
- Official val: 0.471 (0) → 0.502 (50) → 0.586 (100) → 0.641 (250) → 0.675 (450, peak) → 0.655 (700) → 0.611 (750) → 0.636 (900) → **final 0.6378, competition score 0.7020**.
- TM loss (weighted): 0.57 (50) → 0.46–0.48 (250–550) → 0.51 (600) → 0.58 (750) → ~0.53 (end). Unlike plain TM (`palmer`, stuck ≈ 0.93–0.96) the weighted term does move — but accuracy falls with it, and both get worse once the ε curriculum reaches the exact evaluator ε (≈ step 600–750).
- vs `salah_v14` 0.7143: **−7.7**; vs `palmer` 0.7030: −6.5; vs general best 0.7217: −8.4. Single seed.
- Read: parameter-space closeness to the box oracle (plain or Fisher-weighted) is anti-correlated with accuracy under the exact 5-step AdamW; next formulation in this family is function-space matching (research idea 3: KL to the oracle's logits), not tried.

## 2026-10-29 — `foden_v4` result (hedge: exact crops on half the outer steps, random on the other half)
- One change vs `foden`: `--evaluator-augs-prob 0.5`. 47 min.
- Official val: 0.471 (0) → 0.648 (50) → 0.679 (100) → 0.717 (200) → 0.755 (300) → 0.765 (400) → 0.772 (600) → 0.779 (650) → **final 0.7733, competition score 0.7697**. Default eval repeated (`eval_w2`): 0.7733.
- **Different crops (`--workers 0`): 0.7030** (epochs 0.200 → 0.429 → 0.629 → 0.691 → 0.703).
- Robustness table (default → workers 0): `salah_v14` 0.7143 → 0.7116; `foden` 0.8146 → 0.4222; **`foden_v4` 0.7733 → 0.7030**.
- Read: the hedge keeps 5.9 of `foden`'s 10 pts on the official crops while its floor under other crops stays within ~1 pt of the general recipe (−0.9 vs `salah_v14` under workers 0). It dominates the general set whenever the host reproduces the default loader and costs ~1 pt if not. Above 0.77 → held back. Single seed.

## 2026-10-29 — `foden_v3` result (`foden` with 2000 instead of 1000 outer steps)
- One change vs `foden`: `--iters 2000` (cosine LR on pixels and ε curriculum stretch with it). 88 min.
- Official val: 0.657 (50) → 0.721 (150) → 0.778 (300) → 0.790 (400) → 0.801 (600) → 0.810 (1000) → 0.818 (1350) → 0.820 (1650) → **final 0.8205, competition score 0.7933**. Slower than `foden` early (stretched schedule), level from ~600, +0.5 above from ~1600 on.
- vs `foden` 0.8146: **+0.6** (inside noise, but consistent over the last 400 steps); vs general best 0.7217: +9.9. Held back (≥ 0.77). Single seed. Robustness (workers 0) not measured for this set; expected to behave like `foden` (fragile).
- Read: doubling the outer steps buys ~0.5 pt on the exact-crop track — more steps help a little, not a lot.

## 2026-10-29 — `dias` result (half of validation moved into the real pool)
- One change vs `salah_v14`: `--add-val-frac 0.5` (2025 val images, fixed split seed 1234, added to the 18,900 train images in the outer pool; other 2025 held out, listed in `outputs/runs/dias/val_holdout.csv`). 46 min.
- Official val (contaminated — half of it was in the pool): final 0.7044 / 0.735. Simulator on the held-out half tracked `salah_v14`'s official curve within ±1 pt all run.
- **Held-out half (2025 images, unmodified baseline.py predict, `scripts/score_holdout.py`): `dias` 0.7012, `salah_v14` 0.7141, `odegaard_v3` 0.7269.** → −1.3 vs its control (≈ noise floor), no gain. Single seed.
- Read: +11 % real images in the outer pool does not help, consistent with outer batch 512 → 2048 giving only +0.2: the real-data side of the objective is not the bottleneck. Keep validation for evaluation.

## 2026-10-29 — D1 diagnostic and Siamese trajectories built; queued with two hedge mixes (user: "go ahead")
- `scripts/aug_spread.py` (D1 of docs/research/vit_distillation_ideas.md): re-trains the simulated evaluator on one set
  under 16 independent augmentation draws in three conditions (both / flips only / crops only), plus the official
  seed-42 draw; reports mean, s.d., min, max and the official draw's rank. Head seed stays 42.
- `distill_dd2018.py --siamese-k K --siamese-weight λ`: each outer step runs K inner unrolls with independent
  crop/flip draws from the same θ0; outer loss = mean of the K real-batch losses (CE + head-align)
  + λ · mean pairwise symmetric KL between the K trained models on the same real batch. Each branch is pulled
  back through its own trajectory. Also applies to the nested subset. Default K = 1 runs the original code
  path unchanged. Logs `siam_kl`, `siam_agree` (argmax agreement between branches), per-branch loss.
  General track only (refuses `--evaluator-augs`). Compiled; the CPU checks of the draw tables and the sym-KL
  formula pass. The GPU path is not smoke-tested yet (GPU busy with `odegaard_v5`): the first `modric` steps
  serve as the smoke test. Expected peak memory ≈ 21 GB (one trajectory = 15.8 GB peak).
- Queue after `odegaard_v5`:
  - `modric`: D1 on `odegaard_v3` first (→ outputs/diagnostics/d1_odegaard_v3.json), then `odegaard_v3`
    recipe + K = 2, λ = 1.
  - `modric_v2`: same with λ = 0 (2-draw expectation only; isolates the consistency term).
  - `foden_v5` / `foden_v6`: `foden_v4` hedge with exact crops on 25 % / 75 % of outer steps, each with the
    default repeat and the workers-0 check.

## 2026-10-29 — `odegaard_v5` result (`odegaard_v3` recipe, 3000 instead of 1000 outer steps)
- One change vs `odegaard_v3`: `--iters 3000` (pixel cosine LR and ε curriculum stretch with it). 4 h 46 min.
- Official val: 0.450 (0) → 0.562 (100) → 0.659 (300) → 0.681 (500) → 0.700 (850) → 0.710 (1000) → 0.716 (1050)
  → level with v3 from ~1250 (71.3–72.6 band) → 0.729 (2600) → **final 0.7284, competition score 0.7473**.
  20-image full set: 0.7496.
- vs `odegaard_v3` 0.7217: **+0.7**, inside the noise floor (1.3) and below the +2 bar; vs 3-seed mean 71.85: +1.0. Single seed.
- Simulator read 1.2–1.5 pts above official late in the run (v3: ~0.5).
- Read: more steps on the general track buy ~0.5–1 pt, the same small gain as `foden_v3` on the exact track.
  Not submitted (inside noise; below the 0.77 hold-back line, so it could be submitted if wanted).

## 2026-10-29 — D1: spread of `odegaard_v3` over augmentation draws (`scripts/aug_spread.py`, simulator)
- 16 draws per condition, head seed 42, seed 0. Official seed-42 draw (simulator): **0.7205**.
  | condition | mean | s.d. | min | max | official rank (of 17) |
  |---|---|---|---|---|---|
  | crops + flips random | 0.7290 | 0.39 pt | 0.7212 | 0.7358 | 17 (worst) |
  | flips only (full image) | 0.7393 | 0.15 pt | 0.7365 | 0.7412 | 17 |
  | crops only (no flips) | 0.7263 | 0.29 pt | 0.7195 | 0.7309 | 16 |
- Read:
  1. The draw spread is small (s.d. 0.4 pt) — well under the research note's 1.5-pt gate for "draw variance is the gap".
  2. The official draw is the *worst* of all 17 for this set: −0.85 vs the random-draw mean. The general set
     is about 0.8 pt unlucky on the evaluator's draw.
  3. Removing crops raises accuracy by +1.0 (flips-only mean); removing flips does not (−0.3). Crops, not flips,
     cost accuracy; the flip-symmetric idea (direction 2) is not supported.
- Implication for Siamese (direction 1): its premise (large draw variance) is weak by this test; the research gate
  would rank it down. Kept queued (user approved) — it can still help by fitting the set to the *average* draw.
  D2 (hypergradient noise source) not run.

## 2026-10-29 — `modric` / `modric_v2` first attempt: CUDA OOM (plumbing)
- Both died at the first outer step in the second branch's outer forward: 30.6 GB in use (two 5-step trajectories
  on GPU + two outer graphs at chunk 64). My 21 GB estimate was wrong.
- Fix (numerically identical): `--store cpu --outer-chunk 32`. Re-queued same names after `foden_v6`
  (failed stdout kept as `stdout_oom.log`).

## 2026-10-29 — `foden_v5` result (hedge with exact crops on 25 % of outer steps)
- One change vs `foden_v4`: `--evaluator-augs-prob 0.25` (was 0.5). 47 min.
- Official val: 0.614 (50) → 0.655 (100) → 0.702 (200) → 0.723 (300) → 0.744 (400) → 0.761 (550) → flat 0.752–0.761
  → **final 0.7617, competition score 0.7639**. Default eval repeated (`eval_w2`): 0.7617.
- **Different crops (`--workers 0`): 0.6993.**
- Hedge curve (default → workers 0): 0 % (`salah_v14`) 0.7143 → 0.7116; **25 % 0.7617 → 0.6993**;
  50 % (`foden_v4`) 0.7733 → 0.7030; 100 % (`foden`) 0.8146 → 0.4222.
- Read: 25 % gives −1.2 on the official crops vs 50 % and *no* extra safety (69.9 vs 70.3 under other crops, inside
  noise). Between 0 and 50 % the floor under other crops sits ~1 pt below the general set, whatever the mix;
  the collapse only appears near 100 %. `foden_v4` (50 %) dominates `foden_v5`. Single seed.
  0.764 is under the 0.77 hold-back line, but it is an evaluator-specific set: not submitted without the user.

## 2026-10-29 — `foden_v6` result (hedge with exact crops on 75 % of outer steps)
- One change vs `foden_v4`: `--evaluator-augs-prob 0.75`. 47 min.
- Official val: 0.651 (50) → 0.724 (150) → 0.760 (300) → 0.778 (400) → 0.790 (600) → 0.793 (900)
  → **final 0.7919, competition score 0.7790**. Default eval repeated (`eval_w2`): 0.7919.
- **Different crops (`--workers 0`): 0.6852.**
- Hedge curve (default → workers 0): 0 % 0.7143 → 0.7116; 25 % 0.7617 → 0.6993; 50 % 0.7733 → 0.7030;
  **75 % 0.7919 → 0.6852**; 100 % 0.8146 → 0.4222.
- Read: vs 50 %, +1.9 on the official crops for −1.8 under other crops. The floor starts to give way between 50 and
  75 %, then collapses towards 100 %. 50 % and 75 % are the two sensible hedges; the choice depends on how sure we
  are that the host reproduces the default loader. Held back (≥ 0.77). Single seed.

## 2026-10-30 — `modric` result (Siamese trajectories: K = 2 independent draws, λ = 1 sym-KL)
- One change vs `odegaard_v3`: `--siamese-k 2 --siamese-weight 1` (+ `--store cpu --outer-chunk 32`, numerically
  identical). 3 h 45 min (12.9 s/step, 11.9 GB peak).
- Official val: 0.450 (0) → 0.564 (50) → 0.629 (100) → 0.679 (200) → 0.692 (300) → 0.703 (400) → 0.722 (550)
  → 0.730 (700) → 0.733 (800) → **final 0.7296, competition score 0.7479**. 20-image full set: 0.7602 (v3 0.7540).
- vs `odegaard_v3` 0.7217: **+0.8** (positive at all 20 checkpoints; +4.1 at 50, +0.1 at 400, +1.0–2.2 from 550);
  vs `odegaard_v5` 0.7284 (3000 steps): +0.1. Inside the noise floor (1.3), below the +2 bar. Single seed.
- Branch agreement 0.93–0.98, `siam_kl` 0.001–0.003 against an outer loss ≈ 4: at λ = 1 the consistency term is
  ~0.05 % of the loss, so this run mainly tests the 2-draw expectation, not the consistency term. `modric_v2`
  (λ = 0) isolates it.
- Read: 2 draws per step ≈ 3× the steps (both ≈ +0.7–0.8 at similar compute: 3.75 h vs 4.8 h). Consistent with D1:
  draw variance is small, so averaging it buys a little.

## 2026-10-30 — auto-queued `modric_v3` (= `modric`, seed 2)
- Why: `modric`'s +0.8 over `odegaard_v3` is inside the 1.3-pt noise floor. Seed 2 has a same-seed control without
  Siamese (`odegaard_v4`, 0.7190), so the paired delta at seed 2 says whether the gain repeats. ~3.75 h, after `modric_v2`.

## 2026-10-30 — `modric_v2` result (Siamese K = 2, λ = 0: two-draw averaging only)
- One change vs `modric`: `--siamese-weight 0` (no agreement penalty). 3 h 45 min.
- Official val: 0.450 (0) → 0.551 (50) → 0.612 (100) → 0.684 (200) → 0.690 (300) → 0.706 (400) → 0.712 (500)
  → 0.720 (600) → 0.728 (700) → 0.726 (800) → 0.724 (900) → **final 0.7296, competition score 0.7479**.
  20-image full set 0.7602. Simulator 0.7452 (`modric` 0.7398).
- Final official val and full-set acc are **identical to `modric`** (2955/4050 and 3079/4050 correct). Checked: the
  images differ (different md5, different simulator acc) — a coincidence of counts, not a plumbing bug.
- vs `modric` (λ = 1): ±0 final, within ±0.8 at every checkpoint. vs `odegaard_v3` 0.7217: +0.8. Single seed.
- Read: at λ = 1 the sym-KL term (~0.002) contributes nothing; the `modric` gain (+0.8, inside the 1.3 noise floor)
  comes from averaging two augmentation draws per outer step. Testing the consistency term itself needs λ in the
  hundreds (KL × λ comparable to the CE loss ≈ 4). `modric_v3` (seed 2) now tests whether the +0.8 repeats.

## 2026-10-30 — auto-queued `modric_v4` (= `modric`, λ = 300)
- Why: `modric` (λ = 1) and `modric_v2` (λ = 0) tied exactly — sym-KL ≈ 0.002 × λ = 1 is ~0.05 % of the outer loss,
  so the agreement penalty was never tested. λ = 300 makes it ≈ 0.6 against CE ≈ 4 (~15 %). Seed 1, so it pairs
  with `modric` / `modric_v2`. ~3.75 h, after `modric_v3`.

## 2026-10-30 — `modric_v3` result (`modric` at seed 2) — new general best
- One change vs `modric`: `--seed 2`. Seed-paired control: `odegaard_v4` (same recipe, seed 2, no Siamese).
- Official val: 0.450 (0) → 0.568 (50) → 0.629 (100) → 0.684 (200) → 0.705 (300) → 0.713 (400) → 0.717 (500)
  → 0.720 (600) → 0.729 (700) → 0.735 (750, peak) → 0.733 (800–850) → **final 0.7316, competition score 0.7489**.
  20-image full set 0.7642 (`odegaard_v4` 0.7405). Simulator 0.740.
- vs `odegaard_v4` 0.7190: **+1.26** (positive at all 20 checkpoints, +1.3 to +2.6 from step 100). vs `modric` 0.7296:
  +0.2. New general best (prev. 0.7296 / 0.7479), +0.001 competition score.
- Seed-paired Siamese deltas: seed 1 +0.79 (`modric` − `odegaard_v3`), seed 2 +1.26 → mean **+1.0**, both positive,
  each below the +2 bar / near the 1.3 noise floor. Two-seed means: Siamese 73.06 vs plain 72.04. 20-image full set:
  +0.6 (seed 1), +2.4 (seed 2). Read: two-draw averaging gives a small but consistent gain.

## 2026-10-30 — `modric_v4` (λ = 300) early read + auto-queued `modric_v5` (λ = 30)
- `modric_v4` official val at step 50: **0.271** vs `modric` 0.564 / `modric_v2` 0.551 (same seed). Not plumbing:
  grad-norm at step 1 is 369 vs 17 (`modric`), 29 vs 2.7 at step 10, ~6–10× through step 90; branch CE 4.8 vs 3.4 at
  step 90. The sym-KL value is small (λ·KL ≈ 0.3), but its gradient w.r.t. the images is ≫ the CE gradient, and
  Adam normalises the total step, so the update direction is dominated by "make the two draws agree" instead of
  "fit the real data". Agreement itself did not rise (0.87–0.93, same as `modric`). CE is still falling; the run
  continues to 1000 (never stopped).
- Queued `modric_v5` = `modric` with λ = 30 (one change; seed 1) — a middle point of the weight sweep (0 / 1 / 30 / 300)
  so the consistency term is tested at a strength where it is neither negligible nor dominant. Next formulation if
  that also hurts: KL warm-up (λ ramped from 0) or a stop-gradient KL (one branch as target).

## 2026-10-30 — `modric_v4` result (Siamese K = 2, λ = 300)
- One change vs `modric`: `--siamese-weight 300`. Seed 1.
- Official val: 0.450 (0) → **0.271 (50)** → 0.348 (100) → 0.427 (200) → 0.488 (300) → 0.523 (400) → 0.537 (500)
  → 0.555 (600) → 0.559 (700) → 0.565 (800) → 0.572 (900) → **final 0.5704, competition score 0.6683**.
  20-image full set 0.6269 (`modric` 0.7602). Plateaued from ~step 600.
- vs `modric` (λ = 1) 0.7296: **−15.9**; vs `modric_v2` (λ = 0) 0.7296: −15.9; vs initial real images 0.450: +12.
- Mechanism (see early read above): the sym-KL gradient was 6–20× the CE gradient, so with Adam's normalised step
  the first ~50 updates pushed the images toward branch agreement and off the real-image manifold (val fell
  0.450 → 0.271). Agreement never rose above `modric`'s (0.87–0.93). It never caught up: branch CE at steps 300 / 600 / 900
  was 3.58 / 3.23 / 3.07 vs `modric` 2.78 / 2.54 / 2.36 (same steps), and val accuracy plateaued from ~step 600.
- Read: λ = 300 is far too strong for this formulation — a weight-sweep point, not a verdict on consistency
  regularisation. λ = 30 (`modric_v5`, running) is the middle point. If it also hurts: λ warm-up or stop-grad KL.

## 2026-10-30 — Submitted `modric_v3`; queued the approved follow-ups (user: "Yes to all")
- Kaggle: `modric_v3` submitted (`outputs/submissions/modric_v3.csv`, n = 10, local val 0.7316 / 0.7489; general track,
  below the 0.77 hold-back line). Checked: evaluated images = final images (md5), 4,050 test rows + sentinel.
- Code: `distill_dd2018.py` gains `--siamese-warmup-frac f` (λ ramped linearly from 0 over f·iters, logged as
  `siam_lambda`) and `--siamese-stopgrad` (consistency = mean_k KL(sg(p̄) || p_k), p̄ = mean of the K branch
  distributions, instead of the pairwise symKL; `siam_kl` still logs the pairwise symKL). Stop-grad term checked on CPU
  against `F.kl_div` (equal to 1e-8). Compile-checked; first real run is a plumbing test. `modric_v5` (running) has
  the old code loaded and is unaffected.
- Queue, in order (seed 1 and the `modric` recipe unless stated):
  1. `modric_v6` = `modric`, seed 0 — third seed pair; control `odegaard_v2` (seed 0) 0.7148. ~3.75 h.
  2. `modric_v7` = `modric`, K = 4 draws — does averaging more draws help more? ~7 h (2× inner work).
  3. `modric_v8` = `modric`, 3,000 outer steps — combine the two gains seen (2 draws, longer distillation). ~11 h.
  4. `modric_v9` = `modric_v5` (λ = 30) + `--siamese-warmup-frac 0.5`. ~3.75 h.
  5. `modric_v10` = `modric_v5` (λ = 30) + `--siamese-stopgrad`. ~3.75 h.
- Kaggle public: `modric_v3` **0.74690** (local 0.7489 → offset −0.002); `odegaard_v3` 0.74493 (local 0.7440 → +0.001).
  Public gain +0.0020, local gain +0.0049: the same direction, and both offsets are within a few tenths of a point.

## 2026-10-30 — `modric_v5` result (Siamese K = 2, λ = 30)
- One change vs `modric`: `--siamese-weight 30` (λ = 1 → 30). Seed 1. Middle point of the weight sweep 0 / 1 / 30 / 300.
- Official val: 0.528 (50) → 0.587 (100) → 0.643 (200) → 0.669 (300) → 0.683 (400) → 0.684 (500) → 0.693 (600)
  → 0.699 (700) → 0.699 (800) → 0.700 (900) → **final 0.7020, competition score 0.7341**. 20-image full set 0.7291
  (`modric` 0.7602, `modric_v4` 0.6269). Flat from ~step 700 at about 0.70.
- vs `modric` (λ = 1) 0.7296: **−2.8** (below at every checkpoint, 2.5–4.2 behind); vs `modric_v4` (λ = 300): +13.2;
  vs general best `modric_v3` 0.7316: −3.0. Single seed; the gap is ~2× the 1.3-pt noise floor and consistent along the curve.
- Weight sweep at seed 1 (final official val): λ = 0 → 0.7296, λ = 1 → 0.7296, λ = 30 → 0.7020, λ = 300 → 0.5704.
  The gain from two draws comes from averaging the two branch CE losses; the symmetric-KL agreement term adds nothing
  at λ ≤ 1 and costs accuracy as it grows. No step-50 collapse at λ = 30 (0.528 vs `modric` 0.564), so the damage is a
  steady drag, not the early knock-off seen at λ = 300.
- Next formulations of the agreement term are already queued: `modric_v9` (λ = 30 warmed up over the first half) and
  `modric_v10` (λ = 30, stop-grad KL toward the mean prediction). Both are first GPU runs of new code → plumbing tests.

## 2026-10-30 — SRe2L + "Hard Truths about Soft Labels": as-published arms queued (user: "try them pretty much as they are"; "yes to all experiments you derive")
- Write-up: `docs/research/sre2l_hard_truths.md` (both papers read in full, plus the SRe2L / RDED code). Short version:
  SRe2L's gains come from soft labels, which baseline.py cannot take; with hard labels the Hard Truths paper puts SRe2L
  below random real images on IN-1K (2.8% vs 5.1% at IPC 10), and only RDED-style confident-crop selection (and their
  CA2D = RDED on a compute-aware CAD-Prune pool) beats random.
- New scripts (CPU smoke-tested in `outputs/smoke_runs/{kroos,griezmann,griezmann_v2,vitinha,dcs}_smoke`; not run on GPU yet):
  - `scripts/sre2l.py` — squeeze (ResNet-18-tiny from scratch, authors' Tiny-ImageNet recipe) + recover (CE + BN-statistic
    matching, multi-crop, jitter); relabel skipped (hard labels).
  - `scripts/cad_prune.py` — CAD-Prune scores from compute-matched runs (= the evaluator's 5 AdamW steps on random
    10-image train batches from θ0; EL2N at θ0…θ5; J = 3, W = 2; 8 runs averaged) and the top-1-per-class coreset.
  - `scripts/rded_crops.py` — RDED / CA2D patch selection at factor 1 (factor ≥ 2 = composite of several training
    images, banned); observer `saola`.
  - `scripts/dcs.py` — Distillation Correlation Score over our 1,383 official-scored 10-image snapshots (64 runs, `dias`
    excluded): SRe2L's statistic loss on the θ0 ViT (`vit_stat`), RDED's observer CE (`obs_ce`), SRe2L's ResNet objective.
- `scripts/watch_official_eval.py`: exits when config.json has no `iters` (selection/recovery runs have no snapshots;
  before, the watcher would wait forever and stall the queue).
- Queue, inserted ahead of `modric_v7` (≈ 1 h of GPU in total): `griezmann` (CAD-Prune coreset), `griezmann_v2` (CA2D f1),
  `vitinha` (RDED f1, CA2D's control), `kroos` (SRe2L, 4k recover), `kroos_v2` (SRe2L, 1k recover, same squeeze),
  `zubimendi` (DCS). Each set is scored as-is with baseline.py; references at n = 10: random real 30.3%, typical 36.6%,
  `haaland` 47.1%.
- Planned follow-up (auto-queue): sets above typical become the init of the `salah_v14` recipe (one change, control 71.43).

## 2026-10-30 — `modric_v6` result (Siamese K = 2, λ = 1, seed 0): new general best 73.43% / 0.7502
- Change vs parent `modric`: seed 1 → 0 (third seed of the Siamese recipe). Same-seed control: `odegaard_v2` (plain nested
  recipe, seed 0, 71.48).
- Curve (official val acc, n = 10; `odegaard_v2` / `modric` at the same step): 0 45.0 · 100 62.8 (58.2 / 62.9) · 300 70.3
  (66.2 / 69.2) · 500 72.6 (70.1 / 71.2) · 800 73.6 (71.5 / 73.3) · 1000 **73.43** (71.48 / 72.96). Flat at 73.4–73.6
  from step 750; simulator 73.6 at step 1000. Full 20-image set: 75.33 (`modric` 76.02, `modric_v3` 76.42, `odegaard_v2` 73.7).
- Three seeds, Siamese vs plain (final official val):

  | seed | plain (`odegaard_*`) | Siamese λ = 1 (`modric*`) | Δ |
  |---|---|---|---|
  | 0 | 71.48 (`v2`) | 73.43 (`modric_v6`) | +1.95 |
  | 1 | 72.17 (`v3`) | 72.96 (`modric`) | +0.79 |
  | 2 | 71.90 (`v4`) | 73.16 (`modric_v3`) | +1.26 |
  | mean ± sd | 71.85 ± 0.35 | **73.18 ± 0.24** | **+1.33 ± 0.58** |

  Paired t-test over seeds: t = 3.96, df = 2, p ≈ 0.06 (two-sided). All three pairs positive. The gain is about one noise
  floor (1.3) and below the +2 bar, but it is consistent across seeds.
- New general local best: `modric_v6` 73.43% / 0.7502 (was `modric_v3` 73.16 / 0.7489); below the 0.77 hold-back line.
  Not submitted (the user decides; `modric_v3` is the current Kaggle submission, public 0.7469).

## 2026-10-30 — SRe2L / Hard Truths round: results (`griezmann`, `griezmann_v2`, `vitinha`, `kroos`, `kroos_v2`, `zubimendi`)
All sets scored as-is with the unmodified baseline.py (n = 10, single run each, so ±1.3 noise). References: random real 30.3%
(25.4–36.4 over 5 draws), typical 36.6%, `haaland` 47.1%.

| run | method (as published) | official val acc | competition score |
|---|---|---|---|
| `griezmann` | CAD-Prune coreset, top-1 CAD per class (8 compute-matched 5-step runs, J = 3, W = 2) | **40.69** | 0.5865 |
| `vitinha` | RDED factor 1, random pool of 300/class, 5 crops, observer `saola` | 38.91 | 0.5776 |
| `griezmann_v2` | CA2D factor 1 (RDED on the top-300 CAD pool) | 35.51 | 0.5606 |
| `kroos` | SRe2L squeeze + recover 4k, hard labels | 11.23 | 0.4393 |
| `kroos_v2` | SRe2L, recover 1k, same squeeze | 8.77 | 0.4269 |

- Matches the paper's hard-label picture: SRe2L is at chance (the paper had it below random on IN-1K). The squeeze was fine
  (ResNet-18-tiny 96.9% val after 50 epochs, no divergence); the recovered images reach teacher acc 1.0 with CE ≈ 0.05–0.08
  but the BN term stays large (34 / 73). They are adversarial for a ResNet, not land-cover images for a ViT.
- CAD-Prune (40.7) and RDED f1 (38.9) beat random and typical, but stay 6–8 points below our evaluator-searched start
  `haaland` (47.1). CA2D at factor 1 (35.5) did *not* beat RDED: with a saturated observer (patch CE ≈ 2–4e-4 everywhere)
  the "most confident crop" pick is close to arbitrary, and restricting the pool to high-CAD images then hurts. RDED's chosen
  crops are large (side 49–64 px of 64), so they are near-whole images.
- DCS (`zubimendi`; 1,380 snapshots, 63 runs; Spearman ρ between objective and error, > 0 = lower objective ↔ better set):

  | objective | pooled ρ | within-run mean ρ | runs with ρ > 0 |
  |---|---|---|---|
  | `obs_ce` (RDED's observer CE, `saola`) | 0.32 | **0.52** | 95% |
  | `rn_ce` (squeezed ResNet CE) | 0.35 | 0.46 | 87% |
  | `vit_stat` (SRe2L stat matching on the θ0 ViT) | 0.03 (p = 0.33) | −0.22 | 27% |
  | `rn_bn` (SRe2L BN term) | 0.11 | **−0.80** | 2% |
  | `rn_sre2l` (CE + BN) | 0.12 | −0.80 | 2% |

  Within a run, as our sets get better their BN/LN statistics move *away* from the real-data statistics: SRe2L's prior
  points the wrong way for this evaluator. Observer CE tracks quality, but caveat: within-run ρ is partly the shared trend
  over distillation steps (both improve monotonically), so it is not yet evidence that adding an observer-CE term to the
  outer loss would help; the pooled ρ (0.32) is the less confounded number.
- Auto-queued (planned follow-up; the two sets above typical as `--init-from` of the `salah_v14` recipe, control
  `salah_v14` 71.43 from `haaland`): `griezmann_v3` (CAD-Prune start) and `vitinha_v2` (RDED f1 start). Placed ahead of
  `modric_v8`; they ask the paper's real question: does a better published selection survive distillation?

## 2026-10-30 — SRe2L / Hard Truths adapted to our evaluator: six arms queued (user: "Yes apply these and try")
The as-published round showed *why* each method fell short; these arms each fix one failure. All CPU smoke-tested
(`outputs/smoke_runs/{vitinha_v3,kroos_v3,kroos_v4}_smoke`); `camavinga` / `haaland_v2` use GPU-only code paths
(observer term checked on CPU in isolation), so their first run is a plumbing test.

| run | change vs parent | parent / control | fixes |
|---|---|---|---|
| `vitinha_v3` | RDED observer = mean CE of 8 compute-matched students (θ5 of the CAD-Prune runs) instead of `saola` | `vitinha` 38.91 | saturated observer (patch CE ≈ 3e-4 everywhere → arbitrary crop choice); smoke CE ≈ 2.2–2.5 |
| `griezmann_v4` | same observer, CAD pool (= CA2D with a compute-matched observer) | `griezmann_v2` 35.51 | same |
| `kroos_v3` | SRe2L recover against `saola` (ViT-B, 97.5% val) through the eval view; BN term → LayerNorm-input mean/var vs real train stats under `saola` (4,096 images, first LN × 10); no squeeze | `kroos_v2` 8.77 (1k recover) | ResNet teacher ≠ evaluator architecture |
| `kroos_v4` | `kroos_v3` started from the `haaland` real images instead of N(0, 1) | `kroos_v3`; `haaland` 47.09 | noise start; tests SRe2L's objective as a refinement of real images |
| `haaland_v2` | evaluator search candidates = 24 most typical *within the mid CAD band* (within-class quantile 0.25–0.75), then the `salah_v14` recipe from it | step 0: `haaland` 47.09; final: `salah_v14` 71.43 | CAD-Prune as a pre-filter rather than the whole selection. `haaland`'s current picks span CAD quantiles 0.03–0.91 and only 32% of its candidates sit in the band; the filter replaces ≈ 70% of the candidates |
| `camavinga` | `salah_v14` recipe + `--observer-ce 1.0`: CE of `saola` on each synthetic image's own label (train view, fresh crop/flip per step) added to the outer loss | `salah_v14` 71.43 | the one objective DCS found positive. Step-controlled gate first: within-run partial ρ (iteration removed) 0.15, positive in 70% of 63 runs; cross-run ρ at step 1000 = 0.24. Observer CE on distilled sets is not saturated (mean 0.75), on `haaland` 0.003 |

Code (all new options default off, existing runs unchanged):
- `distill_dd2018.py`: `--observer-ce`, `--observer-ckpt` (default `saola`).
- `select_evaluator_search.py`: `--cad-scores`, `--cad-band LO HI`.
- `rded_crops.py`: `--observer-mode checkpoint|compute-matched`, `--observer-runs`, `--observer-seed`, `--chunk`.
- `sre2l.py`: `--teacher resnet|vit`, `--teacher-ckpt`, `--real-sample`, `--init-from`; `LNFeatureHook`, `ln_real_stats`.
- `cad_prune.py`: the compute-matched run moved into `compute_matched_runs()` (shared with rded_crops); CPU regression on
  the old smoke config is bit-identical (EL2N max diff 0.0, CAD equal).
- Side finding from the step-controlled DCS: across runs at a fixed step, `vit_stat` (SRe2L statistic matching on θ0)
  correlates *positively* with quality (ρ 0.34 at step 1000), while within a run it is negative (−0.22). Better recipes
  end closer to real statistics, but optimising one run moves away from them. Not acted on yet.

Queue: `griezmann_v3`, `vitinha_v2` (already queued), then these six (≈ 2 h 15 min of GPU), then `modric_v8–v10`.

## 2026-10-31 — `modric_v7` result (Siamese K = 4, λ = 1, seed 1): new general best 74.69% / 0.7565
- Change vs parent `modric` (K = 2, seed 1, 72.96): `--siamese-k 4`. Twice the inner unrolls per outer step → 25.7 s/step
  vs ≈ 13 (7 h 20 min for 1,000 steps).
- Curve (official val acc, n = 10; `modric` at the same step): 50 59.7 (56.4) · 100 65.0 (62.9) · 200 68.5 (67.9) · 400 72.4
  (70.3) · 500 73.3 (71.2) · 650 73.9 (72.5) · 800 74.2 (73.3) · 950 74.7 (73.0) · 1000 **74.69** (72.96). Ahead at every
  checkpoint (+0.6 to +3.3); still rising slowly at the end. Simulator 75.6 at step 1000. Full 20-image set 77.19
  (`modric` 76.02, `modric_v6` 75.33).
- Δ vs parent +1.73; Δ vs previous general best `modric_v6` (73.43, seed 0) +1.26. Single seed; the +2 bar is not met
  against the parent, and K = 2 seeds span 72.96–73.43, so the K effect is between about +1.3 and +1.7. New general local best,
  below the 0.77 hold-back line; not submitted (the user decides).
- Auto-queued `modric_v11` = `modric_v7` with seed 0 (vs `modric_v6` 73.43, same seed, K = 2): a second seed for K = 4
  before spending more on it. Placed before `modric_v8` (3,000-iteration K = 2), ≈ 7 h 20 min.

## 2026-10-31 — `griezmann_v3` result (CAD-Prune coreset as the start of the `salah_v14` recipe)
- Change vs control `salah_v14` (71.43, start = `haaland`, 47.09 at step 0): `--init-from outputs/runs/griezmann/selection/images`
  (CAD-Prune top-1 per class, 40.69 at step 0).
- Curve (official val acc; `salah_v14` at the same step): 0 40.7 (47.1) · 50 56.3 (54.2) · 100 61.5 (62.4) · 300 68.1
  (68.0) · 500 69.6 (70.1) · 800 70.7 (70.8) · 1000 **70.96** (71.43). Simulator 72.1.
- Δ vs control −0.47 (inside the 1.3 noise floor); Δ vs general best `modric_v7` −3.73. Single seed.
- Reading: the 6.4-point head start of our evaluator-searched start is gone by step 50. The distillation recipe, not the
  starting selection, sets where the run ends, at least for starts in the 40–47% range. So the paper's selection does not
  survive as an advantage after distillation, but neither does ours. `vitinha_v2` (RDED start) is the second data point.

## 2026-10-31 — Adapted SRe2L / Hard Truths arms: results (`vitinha_v2`, `kroos_v3`, `kroos_v4`, `vitinha_v3`, `griezmann_v4`)
| run | change | official val acc | competition score | control |
|---|---|---|---|---|
| `vitinha_v2` | `salah_v14` recipe, start = RDED set `vitinha` (38.9) | 70.84 | 0.7373 | `salah_v14` 71.43 (−0.59) |
| `kroos_v3` | SRe2L recover with the ViT teacher `saola` + LayerNorm-stat matching, N(0,1) start | 12.07 | 0.4435 | `kroos_v2` 8.77 (+3.3) |
| `kroos_v4` | `kroos_v3` started from `haaland` (47.09) | 20.94 | 0.4878 | `haaland` 47.09 (−26.2) |
| `vitinha_v3` | RDED, observer = mean of 8 compute-matched 5-step students | 31.38 | 0.5400 | `vitinha` 38.91 (−7.5) |
| `griezmann_v4` | CA2D (CAD pool), same compute-matched observer | 31.75 | 0.5418 | `griezmann_v2` 35.51 (−3.8) |
- `vitinha_v2` curve vs `salah_v14`: 0 38.9 (47.1) · 50 55.8 (54.2) · 250 66.7 (67.6) · 500 70.1 (70.1) · 1000 70.84 (71.43).
  With `griezmann_v3` (70.96), that is two different paper selections as starts, both inside noise of our own start.
- `kroos_v4` is a plumbing finding, not a verdict: the LN-matching loss *rose* from 96.9 (iter 0) to 144.6 (iter 100) and
  ended at 126.4; teacher accuracy on the set fell from 1.0 to 0.9. The objective is not being minimised at
  `--recover-lr 0.1` (the ResNet-tuned SRe2L default) on the ViT. `kroos_v3` likewise ended at teacher acc 0.5 on its own
  images. Next: `kroos_v5` = `kroos_v4` with `--recover-lr 0.01` (auto-queued, ~1 min).
- Compute-matched observer (RDED/CA2D): CE spread is now informative (patch CE 0.96–1.83 instead of ≈3e-4), but the
  chosen patches are crops with side 37–63 px of 64 and score below the whole-image pickers. Reading: at our 5-step
  budget, cropping away context loses more than "realism" ranking gains; random-pool RDED loses most.
- Single seed each; none near the general best `modric_v7` 74.69.

## 2026-10-31 — `haaland_v2` (mid-CAD candidate band) and `kroos_v5` (SRe2L ViT recover at lr 0.01)
- `haaland_v2`: the evaluator search with candidates limited to within-class CAD quantile 0.25–0.75, then the `salah_v14` recipe.
  Selection: 47.31 official (`haaland` 47.09), probe 48.9 (49.3), only 1 of 10 images shared with `haaland`.
  Distillation curve (`salah_v14` at the same step): 50 50.0 (54.2) · 100 58.4 (62.4) · 200 65.8 (66.9) · 500 69.1 (70.1)
  · 750 67.4 (70.9, one-checkpoint dip) · 900 69.7 (71.4) · 1000 **69.83 / 0.7322** (71.43). Δ −1.60 (at the edge of the
  1.3 noise floor); single seed. A different but equally good selection, and slightly behind after distillation.
- `kroos_v5` = `kroos_v4` with `--recover-lr 0.01`: the LN-matching loss now falls (96.9 → 81.2 at 100 → 70.8 at 500 → 73.8),
  teacher acc stays 1.0. Official **37.31 / 0.5696** (`kroos_v4` lr 0.1: 20.94; start `haaland`: 47.09). Recovery now
  optimises but still moves the set away from what the 5-step evaluator learns from: lr 0.1 −26, lr 0.01 −10, relative to the
  start. The LN/BN statistic is anti-aligned with evaluator error within runs (DCS within-run ρ −0.22 for `vit_stat`), so
  this matches the gate. Not queuing more `kroos` variants; the next formulation that could change it is CE-only
  recovery (`--r-bn 0`) as a start for the `salah_v14` recipe, but starts have not mattered (`griezmann_v3`, `vitinha_v2`,
  `haaland_v2` all within noise).
- Summary of the selection-as-start arms vs `salah_v14` 71.43: `griezmann_v3` 70.96 · `vitinha_v2` 70.84 · `haaland_v2` 69.83.

## 2026-10-31 — `camavinga` result (`salah_v14` + `--observer-ce 1.0`, observer `saola`)
- Change vs control `salah_v14` (71.43): adds CE of the full-data ViT `saola` on train-view renders of the set, weight 1.
- Curve (`salah_v14` at the same step): 50 54.5 (54.2) · 250 67.1 (67.6) · 500 70.3 (70.1) · 700 71.0 (71.0) · 1000
  **71.26 / 0.7394** (71.43). Δ −0.17; single seed.
- Plumbing, not a verdict: `observer_ce` averaged 0.0039 over the run (max 0.29, last 10 steps ≈ 0.0015). `saola` is
  near-certain on these images, so the term contributes almost no gradient, and the run is effectively `salah_v14` again.
  (The DCS mean of 0.75 was on older distilled sets; these sets stay realistic enough for `saola`.) A test of the idea needs a
  non-saturated observer, e.g. the compute-matched 5-step students used in `rded_crops.py`; not queued (that needs new code,
  and it overlaps what the inner loop already optimises).

## 2026-10-31 — Submitted `modric_v7` (user: "Submit modric_v7 to Kaggle")
- Kaggle: `outputs/submissions/modric_v7.csv` (ref 57829919), n = 10, general track; local val 74.69 / 0.7565, below
  the 0.77 hold-back line. Checked: evaluated images = final images (md5, 10/10), 4,050 test rows = test.csv set,
  sentinel `__num_train_images__,10`, same format as `modric_v3.csv`.
- **Public 0.75555** (previous submission `modric_v3`: public 0.7469). Offset public − local val score: −0.0010
  (`modric_v3`: 0.7469 − 0.7489 = −0.0020). Local val keeps tracking public within about 0.002.

## 2026-10-31 — `modric_v11` result (Siamese K = 4, seed 0): K = 4 confirmed on a second seed, 74.72 / 0.7567
- Change vs control `modric_v6` (K = 2, seed 0, 73.43): `--siamese-k 4`. Same recipe as `modric_v7` with seed 0.
- Curve (official val acc; `modric_v6` at the same step): 50 59.6 (56.1) · 100 65.6 (62.8) · 250 70.9 (68.6) · 500 72.8
  (72.6) · 650 74.5 (72.6) · 850 75.0 (73.4) · 1000 **74.72** (73.43). Ahead at every checkpoint (+0.2 to +3.5), flat
  74.1–75.0 from step 600 on. Simulator 75.2. Full 20-image set 76.84 (`modric_v7` 77.19, `modric_v6` 75.33).
  Isolated grad-norm spikes at steps 878 (3.7) and 968 (2.8), with normal loss.
- Δ vs control +1.29; vs previous best `modric_v7` (seed 1) +0.03, a tie. New nominal general best, below the 0.77
  hold-back line; not submitted (`modric_v7` is the Kaggle submission, public 0.75555).
- K = 4 vs K = 2, paired by seed: seed 0 +1.29 (74.72 vs 73.43) · seed 1 +1.73 (74.69 vs 72.96); mean +1.51; K = 4 seeds
  agree within 0.03. Two pairs only. The +2 bar is not met, but both pairs are above the 1.3 noise floor and the sign is
  the same at every checkpoint of both runs.
- Auto-queued `modric_v12` = K = 4, seed 2 (control `modric_v3`, K = 2 seed 2, 73.16) for a third pair (enables the paired
  t-test), after `modric_v9` / `modric_v10`. ≈ 7 h 20 min.

## 2026-11-01 — `modric_v8` result (`modric` + `--iters 3000`, K = 2, seed 1): 74.72 / 0.7567, ties K = 4
- Change vs control `modric` (K = 2, seed 1, 1000 iters, 72.96): `--iters 3000` (lr and ε schedules stretched 3×).
- Curve (official val acc): 100 57.9 · 250 64.9 · 500 69.8 · 1000 71.8 (`modric` final 72.96) · 1500 73.3 · 2000 74.1 ·
  2500 74.4 · 2850 74.8 (best) · 3000 **74.72 / 0.7567**. Behind `modric` at the same step until ≈ 1200 (stretched schedule),
  passes its final at 1200, plateau 74.1–74.8 from 1800 on. Simulator 75.8. Full 20-image set 76.91.
- Δ vs control +1.76; vs best `modric_v11` / `modric_v7` (K = 4, 1000 iters) 0.00 / +0.03, a tie. Single seed.
- Cost: 11 h 13 min vs 7 h 22 min for a K = 4 1000-iter run, so K = 4 reaches the same score cheaper. Whether the two
  gains stack is open.
- Grad-norm tail grows as ε anneals toward 1e-8: median 0.65 (steps 1000–1500) → 1.2 (2500–3000); spikes >10 at 2805,
  2807 (14.6), 2832, all with normal loss and no accuracy dip. No outer grad clipping exists; a clip is a candidate
  addition for long runs, not queued.
- Auto-queued `modric_v13` = `modric_v7` (K = 4, seed 1) + `--iters 3000`, after `modric_v12`: tests whether longer
  distillation adds on top of K = 4. ≈ 22 h.

## 2026-11-01 — `modric_v9` result (`modric_v5` λ = 30 + `--siamese-warmup-frac 0.5`): 70.25 / 0.7343
- Change vs control `modric_v5` (K = 2, λ = 30, seed 1, 70.20): λ ramps linearly 0 → 30 over the first 500 steps.
  First GPU run of the warmup code; the ramp ran as designed (λ = 30·t/500, 30.0 from step 501).
- Curve (official val; `modric_v5` / `modric` λ = 1 at the same step): 100 60.8 (58.7 / 62.9) · 200 67.4 (64.3 / 67.9) ·
  500 68.7 (68.4 / 71.2) · 800 70.6 (69.9 / 73.3) · 1000 **70.25 / 0.7343** (70.20 / 72.96). Simulator 71.0.
  Full 20-image set 72.86 (`modric_v5` 72.91).
- Δ vs control +0.05; vs `modric` −2.71; vs best (74.7) −4.5. Single seed.
- Reading: the warmup helps only while λ is small (+3.1 at step 200) and the gap closes as λ reaches 30. So the
  weight value is what costs accuracy, not the early start. Agreement rises to 0.95–0.97 while accuracy stays flat.
- Weight sweep at K = 2, seed 1, finals: λ 0 (`modric_v2`) 72.96 · λ 1 (`modric`) 72.96 · λ 30 70.20 (warm 70.25) ·
  λ 300 57.04. λ = 0 and λ = 1 are identical, so at the λ that works the agreement term contributes nothing. The K = 4
  gain (+1.5, 2 seeds) is then likely from averaging more unroll draws per step, not from agreement.
- Auto-queued `modric_v14` = `modric_v7` (K = 4, seed 1) with `--siamese-weight 0`, before `modric_v13`: it tests
  whether K = 4 without the agreement term keeps the +1.7 (compare `modric_v7` 74.69, `modric_v2` K = 2 λ = 0 72.96).
  ≈ 7 h 20 min.

## 2026-11-01 — `modric_v10` result (`modric_v5` λ = 30 + `--siamese-stopgrad`): 73.70 / 0.7516
- Change vs control `modric_v5` (K = 2, λ = 30, seed 1, 70.20): consistency = mean_k KL(sg(p̄) ‖ p_k), each branch pulled
  toward the detached mean prediction instead of the pairwise symmetric KL. First GPU run of the code; ran clean.
- Curve (official val; `modric_v5` / `modric` λ = 1 at the same step): 50 57.1 (52.8 / 56.4) · 100 61.9 (58.7 / 62.9) ·
  200 68.4 (64.3 / 67.9) · 500 71.7 (68.4 / 71.2) · 900 73.9 (70.0 / 72.9) · 1000 **73.70 / 0.7516** (70.20 / 72.96).
  Above `modric_v5` at every checkpoint; level with or above `modric` from step 200 on. Simulator 74.1. Full 20-image set
  75.63 (`modric` 76.02, `modric_v5` 72.91).
- Δ vs control +3.50; vs `modric` (λ = 1, pairwise) +0.74, inside the 1.3 noise floor; vs best (K = 4, 74.7) −1.0. Single seed.
- Reading: the λ = 30 penalty in `modric_v5` comes from the symmetric pairwise form (both branches pulled toward each
  other), not from consistency as such. With a detached mean target, λ = 30 costs nothing and may help slightly.
- Auto-queued (before `modric_v13`):
  1. `modric_v15` = `modric_v10` with seed 0 (control `modric_v6`, K = 2 λ = 1 seed 0, 73.43): checks whether the +0.7
     over λ = 1 is real.
  2. `modric_v16` = `modric_v7` (K = 4, seed 1) with λ = 30 + `--siamese-stopgrad`: checks whether the stop-grad
     consistency stacks on K = 4 (compare `modric_v7` 74.69 and `modric_v14`, K = 4 λ = 0).

## 2026-11-01 — `modric_v12` result (`modric_v3` + K = 4, seed 2): 74.54 / 0.7558 — third paired seed for K = 4 vs K = 2
- Change vs control `modric_v3` (K = 2, λ = 1, seed 2, 73.16): `--siamese-k 4`. Same recipe as `modric_v7` / `modric_v11`.
- Curve (official val; `modric_v3` / `modric_v11` at the same step): 50 57.4 (56.8 / 59.6) · 150 66.1 (66.4 / 68.6) ·
  200 69.0 (68.4 / 68.9) · 400 72.3 (71.3 / 72.4) · 600 73.9 (72.0 / 74.0) · 800 74.6 (73.3 / 74.6) · 950 74.67 ·
  1000 **74.54 / 0.7558** (73.16). Behind the control until step 150, ahead from step 200 on, ≥ +1.0 from step 550.
  Simulator 75.3. Full 20-image set 76.81 (`modric_v3` 76.42).
- Δ vs control +1.38; vs best (74.72) −0.18 (tie).
- **3-seed paired comparison, K = 4 vs K = 2 (λ = 1, 1000 iters):** seed 0 74.72 vs 73.43 (+1.29), seed 1 74.69 vs
  72.96 (+1.73), seed 2 74.54 vs 73.16 (+1.38). Mean Δ +1.47 ± 0.23 (sd), paired t-test t = 10.9, df = 2, p ≈ 0.008.
  K = 4 mean 74.65 ± 0.10, K = 2 mean 73.18 ± 0.24. The gain is consistent across seeds and well above the seed
  spread; it is below the +2 bar on its own, but it is the current general recipe. Cost: about 2× wall-clock (7.3 h vs 3.7 h).
- No new follow-ups: the queue already holds the K = 4 decomposition (`modric_v14` λ = 0), stacking (`modric_v16`
  stop-grad λ = 30) and length (`modric_v13` 3000 iters).

## 2026-11-01 — Robustness without seed-42 knowledge: three new options + evaluator-seed sweep (queued)
- Question (user): use what the exact-crop track exploits, but in a general form that is not "cheating".
  Fair = the evaluator's recipe (model, 5 AdamW steps, LR, crop range 0.75–1, flips); exploit = its random numbers
  (seed 42's 50 crops and seed 42's head init). Note: the general track already trains from the seed-42 head (θ0),
  so it is crop-robust (`salah_v14` 71.43 → 71.16 under `--workers 0`) but its seed-robustness was never measured.
- Test: `baseline.py --seed S` (unmodified) changes head init + crops + order together. "General" = higher mean over
  seeds the method never trained on. Queued `seed_sweep`: seeds 0, 1, 2 on `modric_v7`, `modric`, `salah_v14`,
  `foden_v4`, `foden` → `outputs/runs/<set>/eval_seed{0,1,2}/history.json`.
- Code (`src/landcover/dd2018.py`, `scripts/distill_dd2018.py`; all off by default, default path unchanged; only wired
  for the Siamese path, `--siamese-k ≥ 2`):
  - `--siamese-strat`: the K crop/flip draws per (epoch, image) are Latin-hypercube stratified across branches
    (`stratified_aug_tables`; K = 2 antithetic, K = 4 every flip pair once). CPU check: marginals match `sample_aug`
    (mean/sd of width, centre, flip rate equal to 3 decimals).
  - `--head-pool N`: each branch starts from the head `baseline.py --seed 1000+j` would use (j random per branch per
    step; `dd2018.head_init`, verified bit-identical to `evaluator_init` for seed 42). Seeds 0–2 and 42 stay unseen.
    `--head-align` uses that branch's own head rows.
  - `--siamese-worst M`: task loss = mean over the M worst of K branches (chosen on a no-grad pass of the same outer
    batch); consistency term unchanged.
  - `--sim-head-seeds S…`: logs `sim_val_acc_s<S>` (simulator with the seed-S head, random crops) every eval.
- Queued (each + its own seed sweep `eval_seed{0,1,2}`): `dembele` (2-step smoke of all options →
  `outputs/smoke_runs/dembele`), `olise` = `modric` + `--siamese-strat` (control `modric` 72.96, reference K = 4
  `modric_v7` 74.69), `gvardiol` = `modric` + `--head-pool 16` (judge on seed-sweep mean vs `modric`, not on seed 42
  alone), `valverde` = `modric_v7` + `--siamese-worst 2` (control `modric_v7`).

## 2026-11-01 — `modric_v14`: K = 4 with the consistency term off (λ = 0), seed 1
- Change vs `modric_v7`: `--siamese-weight` consistency λ 1 → 0 (K = 4 branches still averaged). Purpose: split the
  K = 4 gain (+1.47 ± 0.23 over K = 2) into "more draws averaged" vs "agreement term".
- Curve (official val acc, n = 10) vs `modric_v7` / `modric` (K = 2, λ = 1) at the same step: 250 69.7 / 70.3 / 68.9,
  500 72.3 / 73.3 / 71.2, 750 73.8 / 74.0 / 73.2, 1000 **74.25** / 74.69 / 72.96. Competition score 0.7543.
  Full set (n = 20): 76.44 vs 77.19 / 76.02.
- Δ vs `modric_v7` −0.44 (n = 10), −0.75 (n = 20); Δ vs `modric` +1.29 (n = 10). Single seed; both deltas are within
  the ~1.3 noise floor, but the K = 2 → K = 4 gap is reproduced almost fully without the agreement term.
- Reading: most of the K = 4 gain comes from averaging four draws; the agreement term adds at most ~0.5 at λ = 1.
  The branches agree on their own (siam_kl ≈ 0.0016, agreement 95 % with λ = 0). Not a kill of the term:
  `modric_v16` (stop-grad λ 30) tests whether a much stronger term adds on top of K = 4.
- Best unchanged: general track 74.7 / 0.757 (`modric_v7`/`v8`/`v11`).

## 2026-11-01 — `seed_sweep` result: every set collapses when `baseline.py --seed` ≠ 42
- `baseline.py train --seed S` (unmodified; S changes head init + crops + order) on each set's 10-image `eval_data`.
  Best val acc (%), seed 42 = the official number:

  | set | track | seed 42 | seed 0 | seed 1 | seed 2 | mean 0–2 | drop |
  |---|---|---|---|---|---|---|---|
  | `modric_v7` | general | 74.69 | 43.83 | 44.72 | 54.20 | 47.58 | −27.1 |
  | `modric` | general | 72.96 | 41.46 | 41.11 | 52.44 | 45.00 | −28.0 |
  | `salah_v14` | general | 71.43 | 40.37 | 41.93 | 47.56 | 43.28 | −28.2 |
  | `foden_v4` | exact 50 % hedge | 77.33 | 43.28 | 43.90 | 49.41 | 45.53 | −31.8 |
  | `foden` | exact crops | 81.46 | 42.57 | 41.28 | 50.02 | 44.63 | −36.8 |

- Reading: the "general" track is crop-robust (`salah_v14` 71.43 → 71.16 under `--workers 0`) but **not head-init-robust**:
  all sets lose ~27–37 pts once the 10-way head starts from a different random init. With 5 AdamW steps at lr 3e-5 the
  head barely moves, so the images are tuned to the seed-42 head θ0 that every distillation run starts from. Ranking
  is preserved on the seed mean (`modric_v7` best, K = 4 > K = 2 by +2.6), seed 2 is ~8 pts easier for every set.
- The official check is seed 42 (host ruling), so leaderboard numbers are valid; but "general" here means
  crop-general, not evaluator-general. `gvardiol` (`--head-pool 16`, train against heads of seeds 1000+) is now the
  key test; judge it on the seed 0–2 mean (bar: +2 over `modric` 45.0), reporting its seed-42 cost.
- Plumbing: the sweep line hung the runner on its official watcher (known gotcha); released at 23:35 by writing an
  `iters`-less `outputs/runs/seed_sweep/config.json`, so the watcher exits.

## 2026-11-01 — Coarse-to-fine: distil against class pairs, then refine to 10 hard labels (user idea; queued `gyokeres`, `gyokeres_v2`)
- Question (user): group classes, distil, then refine the hard labels. Not tried in this form before (nearest:
  `pedri_v2` soft labels → argmax, −3.8; `lewandowski` 5 images for 10 classes, 41.5 %).
- New option `--class-groups groups.json` (`scripts/distill_dd2018.py`; default path unchanged — identity mapping,
  10-way head): the inner evaluator gets a len(groups)-way head (seed-42 init of that size), and synthetic labels,
  outer real targets and val labels are mapped to their group. Real-image sampling stays class-balanced over the 10
  fine classes. Candidates are saved with fine labels, so stage 2 can `--init-from` them (the official watcher's
  10-class number on stage 1 is a diagnostic only). Not wired with soft labels / teacher / tm / dm / sep / supcon.
- New `scripts/class_groups.py`: pairs classes greedily by symmetric train confusion C[a,b] + C[b,a] of `modric_v7`'s
  official eval model (10 distilled images, seed 42) over all train images. Train only — no val/test read.
- Queued after `gvardiol`, both on the `modric` recipe (K = 2, λ 1, nested 2 → 1, seed 1):
  - `gyokeres`: class_groups.py → 2-step smoke (`outputs/smoke_runs/gyokeres`) → stage 1, 5 groups, 500 iters.
  - `gyokeres_v2`: stage 2, `--init-from outputs/runs/gyokeres/full_set/images`, 10 classes, 1000 iters + full set
    + seed sweep 0–2. Control `modric` 72.96 (seed 42) / 45.0 (seed 0–2 mean); bar +2.
- Confound: stage 2 has had 500 extra distillation steps before it starts. If it gains, a 1500-iter direct run
  separates "better start" from "more steps".

## 2026-11-02 — Coarse-to-fine with groups from the full-data ViT's representation (user: "do something like this without asking - queue it"; queued `gyokeres_v3`, `gyokeres_v4`)
- Change vs `gyokeres`/`gyokeres_v2`: only the grouping source. `scripts/class_groups.py --method centroid` pairs
  classes by cosine similarity of class-mean CLS features of `saola` (ViT-B/16 trained on all of train, 98.7 % val;
  our own model, no EuroSAT checkpoint), default = the final-norm CLS feature entering the head (`--block k` takes
  encoder block k's CLS token instead). Train images only. `saola`'s confusion is near zero, so feature similarity,
  not confusion, is the usable signal there.
- `gyokeres_v3` = stage 1 (5 groups, 500 iters), `gyokeres_v4` = stage 2 (10 classes, 1000 iters, init from
  `gyokeres_v3/full_set`) + full set + seed sweep 0–2. Same recipe/seed as `gyokeres*`; control `modric` and the
  confusion-grouped `gyokeres_v2`. Guard in the queue line: if the saola groups equal `gyokeres`'s, it falls back to
  `--block 6` (mid-network CLS). A CPU pre-computation was stopped: it doubled `gvardiol`'s step time (13 → 27 s).

## 2026-11-02 — `gvardiol` at step 200 + two follow-ups queued (`gvardiol_v2`, `gvardiol_v3`)
- `gvardiol` (`modric` + `--head-pool 16`) so far: unseen-head simulator mean (seeds 0–2) 48.5 (0) → 47.7 (50) →
  48.9 (100) → 54.3 (150) → 54.8 (200); official seed 42 (also unseen here) 45.0 → 40.1 → 43.3 → 46.0 (150) vs `modric`
  66.0 at 150. Branch agreement 16 % → 38 % (vs ~90 % with a shared head). In progress; plumbing-stage read only.
- New option `--head-pool-anchor` (branch 0 always starts from the seed-42 head; default off, path unchanged).
- Queued before `olise`, one change each vs `gvardiol`:
  - `gvardiol_v2` = + `--head-pool-anchor`: hedge — keep the official seed while training against unseen heads.
    Judge on both seed 42 and the seed 0–2 mean.
  - `gvardiol_v3` = `--siamese-weight 0`: tests whether the consistency term (forcing two unrelated heads to agree)
    fights the task loss under a head pool.

## 2026-11-02 — `gvardiol` result (`modric` + `--head-pool 16`): +12 on unseen evaluator seeds, −24 on seed 42
- Change vs `modric` (K = 2, λ 1, nested 2 → 1, seed 1): each branch starts from a head drawn from `baseline.py
  --seed 1000…1015` instead of the seed-42 head. Seeds 0–2 and 42 are all unseen.
- Curve, official seed 42 (n = 10) vs `modric`: 45.0 / 45.0 (0) → 40.1 / 56.4 (50) → 46.0 / 66.0 (150) →
  49.1 / 70.3 (400) → 49.2 / 72.9 (900) → **49.41 / 72.96 (1000)**, competition score 0.630. Full set (n = 20) 57.33.
  Simulator unseen-head mean (seeds 0–2) 48.5 → 54.3 (150) → 57.7 (900) → 58.3 (1000); plateau from ~step 300.
- `baseline.py --seed S` (unmodified) on the final 10 images:

  | set | seed 42 | seed 0 | seed 1 | seed 2 | mean 0–2 | mean of all 4 |
  |---|---|---|---|---|---|---|
  | `gvardiol` | 49.41 | 53.16 | 56.81 | 61.31 | **57.09** | 55.17 |
  | `modric` | 72.96 | 41.46 | 41.11 | 52.44 | 45.00 | 52.00 |
  | `modric_v7` (K = 4) | 74.69 | 43.83 | 44.72 | 54.20 | 47.58 | 54.36 |

- Reading: the head pool works as intended — +12.1 on the seed 0–2 mean (bar +2; single distillation seed) — and
  the official seed costs −23.6. Seed 42 now behaves like any other unseen head (49.4 vs 53–61), so the remaining
  gap is the general difficulty of an unseen head, not seed-42 tuning. Ranked by the 4-seed mean, `gvardiol` is
  the most evaluator-robust set (+3.2 over `modric`). Not submittable as a leaderboard improvement (seed 42 is the
  official check), but it is the honest "general" number.
- Follow-ups already queued: `gvardiol_v2` (+ `--head-pool-anchor`, keep seed 42 in one branch — the hedge) and
  `gvardiol_v3` (λ 0). Agreement between differently-headed branches stayed ~45–60 % all run.

## 2026-11-02 — `gyokeres` stage 1 done (5 confusion pairs, 500 iters)
- Groups (train confusion of `modric_v7`'s eval model): (3,8) 0.29, (0,6) 0.22, (1,2) 0.08, (4,7) 0.08, (5,9) 0.01.
- 5-group simulator acc (seed-42 head) 57.0 (0) → 79.0 (50) → 84.6 (200) → 86.8 (500); unseen heads s0/s1/s2 at 500:
  66.7 / 62.9 / 71.7. The 10-class official check (diagnostic only) fell 45.0 → 33.2 (0.549): the images now
  encode the pairs, not the within-pair split.
- Stage 2 (`gyokeres_v2`) therefore starts from 33.2 % (10-class) instead of `modric`'s 45.0 %; judged at its end
  against `modric` 72.96 / seed-sweep mean 45.0.

## 2026-11-02 — `gyokeres_v2` result (coarse-to-fine stage 2: 10 classes, init = `gyokeres` stage-1 set)
- Change vs `modric`: images start from the 5-group stage-1 set (500 extra steps) instead of `bellingham_v4` selection;
  otherwise the same recipe B, 1000 iters, seed 1.
- Curve (official, seed 42): 33.2 (0) → 59.8 (50) → 64.1 (100) → 68.4 (200) → 71.1 (350) → 72.0 (500) → 72.6 (700)
  → 73.0 (900) → **72.96 / 0.748 (1000)**. `modric` at the same steps: 45.0 → 56.4 → 62.9 → 67.9 → 70.3 → 71.2 → 73.0
  → 72.9 → 72.96. Early lead (+3.4 at 50) faded to 0 by step 450; tied thereafter.
- Final: **72.96 vs `modric` 72.96 (Δ 0.00)**; vs best general `modric_v7` 74.69 (−1.7). Full set 75.43 (`modric` 76.02).
- Evaluator-seed sweep 0/1/2: 41.04 / 39.80 / 47.28, mean **42.7** (`modric` 45.0, −2.3; `gvardiol` 57.1).
- Reading: the confusion-pair pre-stage neither helps nor hurts the seed-42 score; it does not improve robustness
  either (slightly lower, within the seed-sweep spread). Single seed; confounded by 500 extra steps (which did not help).
- Next in this line (already queued): `gyokeres_v3`/`v4` with groups from `saola` centroid features. The guard did not
  trigger — groups [[2,5],[3,8],[0,6],[4,7],[1,9]] (3 of 5 pairs shared with the confusion groups; cosine pair scores
  0.06…−0.07, i.e. the head-input centroids are nearly orthogonal, so these pairs are weakly similar).

## 2026-11-02 — `gyokeres_v3` stage 1 done (5 `saola`-centroid pairs, 500 iters)
- Groups (cosine of class-mean head-input features of `saola`, ViT-B/16 trained on all train): [2,5] [3,8] [0,6] [4,7] [1,9];
  3/5 pairs shared with `gyokeres` (confusion). Guard (identical groups → block 6) did not trigger.
- 5-group simulator (seed-42 head) 62.5 (0) → 82.0 (50) → 85.7 (200) → **87.2 (500)**; unseen heads s0/s1/s2 at 500:
  67.9 / 65.1 / 57.8 (`gyokeres` 66.7 / 62.9 / 71.7). 10-class official check (diagnostic): 45.0 → 25.4 (50) → **35.2 (500)**
  vs `gyokeres` 33.2.
- Stage 2 = `gyokeres_v4` (started 11:27, init from this full set); judge vs `modric` 72.96 / 45.0 and `gyokeres_v2` 72.96 / 42.7.

## 2026-11-02 — `gyokeres_v4` result (coarse-to-fine stage 2 from `saola`-centroid groups)
- Change vs `gyokeres_v2`: stage-1 groups from `saola` head-input centroids instead of `modric_v7` confusion.
  Same recipe B, 1000 iters, seed 1, init = `gyokeres_v3` full set (10-class check 35.2 vs 33.2).
- Curve (official): 35.2 (0) → 59.7 (50) → 68.3 (200) → 71.3 (500) → 72.8 (700) → 72.8 (900) → **72.99 / 0.748 (1000)**;
  tracks `gyokeres_v2` and `modric` within ±1 at every eval point after 200.
- Final vs `modric` 72.96: **+0.03**; vs `gyokeres_v2` 72.96: +0.03; vs best general `modric_v7` 74.69: −1.7.
  Full set 75.56 (`modric` 76.02, `gyokeres_v2` 75.43).
- Evaluator seeds 0/1/2: 41.01 / 40.84 / 52.05, mean **44.6** (`modric` 45.0, `gyokeres_v2` 42.7, `gvardiol` 57.1).
- Reading: neither grouping source changes the outcome — the coarse-to-fine pre-stage is neutral on seed 42 and on
  evaluator-seed robustness at this recipe. Single seed each. Not a kill: untested formulations are a soft-label
  bridge (group → fine with label smoothing), stage-2 with head pool (`gvardiol` recipe), or groups >2 classes.

## 2026-11-02 — `gvardiol_v2` result (head pool + seed-42 anchor branch)
- Change vs `gvardiol`: `--head-pool-anchor` — siamese branch 0 always trains against the seed-42 head θ0, branch 1
  against a random pool head (seeds 1000+). Same recipe otherwise (K=2, pool 16, seed 1, 1000 iters).
- Curve (official seed 42): 45.0 → 52.0 (50) → 57.5 (100) → 63.6 (200) → 66.4 (400) → 67.4 (500) → 68.2 (800)
  → **68.22 / 0.724 (1000)**; `gvardiol` at the same steps 40.1 → 43.3 → 45.7 → 49.1 → 49.3 → 48.8 → 49.41.
- Evaluator seeds 0/1/2: 52.00 / 53.65 / 60.67, mean **55.4** (`gvardiol` 57.1, −1.7; `modric` 45.0; `modric_v7` 47.6).
  4-seed mean (42,0,1,2): **58.6** (`gvardiol` 55.2, `modric_v7` 54.4, `modric` 52.0) — best of any set so far.
- Full set 70.91 (`gvardiol` 57.33). vs best general seed-42 `modric_v7` 74.69: −6.5.
- Reading: the anchor recovers +18.8 on seed 42 at a cost of −1.7 on unseen seeds (≈ noise floor). Single seed.
  The trade between seed-42 fit and robustness is now much better than either parent.
- Follow-up queued: `gvardiol_v4` = `gvardiol_v2` + `--siamese-k 4` (anchor + 3 pool heads per step; K=4 gave
  +1.47 ± 0.23 on the non-pool recipe). Placed ahead of `olise`.

## 2026-11-02 — `gvardiol_v3` result (head pool, siamese consistency weight λ = 0)
- Change vs `gvardiol`: `--siamese-weight 0` (no KL between the K=2 branches; each branch still trains on its own
  random pool head). Same recipe otherwise (pool 16, no anchor, seed 1, 1000 iters).
- Curve (official seed 42): 45.0 → 41.4 (50) → 43.6 (100) → 47.6 (200) → 50.8 (300) → 49.8 (400) → 50.7 (500)
  → 53.8 (550) → 52.4 (600) → 53.3 (700) → 53.2 (800) → **52.96 / 0.648 (1000)**; `gvardiol` 49.41 at 1000.
  Ahead from ~step 500 on; sim unseen-head mean ahead by +0.5…+2.2 from step 450 on.
- Evaluator seeds 0/1/2: 55.70 / 60.37 / 61.41, mean **59.16** (`gvardiol` 53.16 / 56.81 / 61.31 = 57.09, **+2.07**;
  `gvardiol_v2` 55.4). Best seeds-0–2 mean of any set. 4-seed mean (42,0,1,2) 57.61 (`gvardiol_v2` 58.6 still best).
- Full set 57.19 (`gvardiol` 57.33). vs best general seed-42 `modric_v7` 74.69: −21.7.
- Reading: dropping the branch-consistency term helps robustness by ~+2 (right at the bar) and seed 42 by +3.5.
  Single seed; seed-0 gain (+2.5) and seed-1 gain (+3.6) carry it, seed 2 flat.
- Follow-up queued: `gvardiol_v5` = `gvardiol_v2` (anchor) + `--siamese-weight 0` — combines the two wins;
  ahead of `olise`, after the running `gvardiol_v4`.

## 2026-11-03 — `gvardiol_v4` result (anchor + head pool, K = 4 branches)
- Change vs `gvardiol_v2`: `--siamese-k 4` (branch 0 = seed-42 head θ0, branches 1–3 = random pool heads), λ = 1.
  Same recipe otherwise (pool 16, seed 1, 1000 iters). ~2× slower per step (25.9 s vs 12.9 s).
- Curve (official seed 42): 45.0 → 53.4 (50) → 58.6 (100) → 63.4 (200) → 64.3 (300) → 66.1 (400) → 66.5 (500)
  → 66.4 (600) → 67.6 (700) → 67.5 (800) → 67.9 (900) → **68.02 / 0.723 (1000)**; `gvardiol_v2` 68.22 at 1000.
  Sim unseen-head mean ahead of `gvardiol_v2` at every checkpoint after 0 (+1.5…+4.4).
- Evaluator seeds 0/1/2: 55.60 / 57.88 / 62.89, mean **58.79** (`gvardiol_v2` 52.00 / 53.65 / 60.67 = 55.44, **+3.35**;
  `gvardiol_v3` 59.16, −0.4). 4-seed mean (42,0,1,2) **61.10** — new best (`gvardiol_v2` 58.6, `modric_v7` 54.4).
- Full set 70.79 (`gvardiol_v2` 70.91). vs best general seed-42 `modric_v7` 74.69: −6.7.
- Reading: more pool heads per step keeps the seed-42 fit (−0.2) and buys +3.4 on unseen seeds (above the +2 bar).
  Single seed. Best seed-robust set so far by the 4-seed mean.
- Follow-up: none queued yet — `gvardiol_v5` (anchor, K=2, λ=0) is running; if λ=0 helps there, the natural next
  is `gvardiol_v6` = `gvardiol_v4` + λ=0 (decide when `gvardiol_v5` lands, ~10:45).

## 2026-11-03 — `gvardiol_v5` result (anchor + head pool, K = 2, λ = 0)
- Change vs `gvardiol_v2`: `--siamese-weight 0` (no KL between the anchored and the pool branch).
- Curve (official seed 42): 45.0 → 53.1 (50) → 58.5 (100) → 64.1 (200) → 66.5 (300) → 67.6 (400) → 67.6 (500)
  → 68.1 (600) → 68.7 (700) → 69.2 (800) → 69.3 (900) → **69.48 / 0.730 (1000)**; `gvardiol_v2` 68.22 at 1000.
- Evaluator seeds 0/1/2: 51.98 / 54.52 / 62.30, mean **56.27** (`gvardiol_v2` 55.44, +0.8; `gvardiol_v4` 58.79).
  4-seed mean 59.57 (`gvardiol_v2` 58.6, `gvardiol_v4` 61.10 still best).
- Full set 71.48 (`gvardiol_v2` 70.91). vs best general `modric_v7` 74.69: −5.2.
- Reading: λ = 0 is neutral-to-slightly-positive once the anchor is in (+1.3 seed 42, +0.8 unseen; both under the
  +2 bar) — unlike without the anchor (`gvardiol_v3`, +2.1 unseen). Single seed.
- Follow-up: did NOT queue `gvardiol_v6` (= `gvardiol_v4` + λ=0): expected gain ≈ this run's +1, below the bar,
  for ~7 GPU-hours. Option kept open.

## 2026-11-03 — SIGReg (LeJEPA) probe, code, and queue changes
- User asks: use SIGReg-style regularisation, including "distilled data better spread"; remove out-of-date queue items;
  add seed sweeps to the queued `modric_*` runs.
- Queue: `modric_v15` (K = 2 stop-grad replication, superseded by K = 4) and `modric_v13` (old non-pool recipe,
  3000 iters, ~20 h) moved to `outputs/queue/deferred.tsv` (restorable). `modric_v16` got `--sim-head-seeds 0 1 2`
  + seed-0/1/2 sweep. Order now: `vinicius_smoke` → `gvardiol_v7` → `vinicius` → `vinicius_v2` → `vinicius_v3` →
  `modric_v16` → `valverde`.
- Code (off by default; default path unchanged):
  - `src/landcover/sigreg.py`: sliced Epps–Pulley statistics (random unit projections, ECF distance with
    w(t) = exp(−t²/2), trapezoid on t ∈ [0, 4], 17 knots), `sigreg` (vs N(0,1)), `sliced_cf_distance` (two-sample),
    `Whitener` (ZCA). CPU check: N(0, I) n = 2000 → 0.0006, n = 160 → 0.006 (finite-sample floor ≈ 1/n), 3× scale
    → 0.52, collapsed → 0.41; two-sample same 0.007 vs shifted 0.35; gradients flow.
  - `scripts/distill_dd2018.py`: `--sigreg-weight W --sigreg-target {gauss,real,class}` (+ `--sigreg-proj`,
    `--sigreg-augs`): head-free term on the synthetic images' θ0 CLS features (train-view draws, L2-normalised,
    whitened with real-train θ0 statistics). gauss = whole set vs N(0, I) (literal SIGReg, isotropic spread);
    real = whole set vs real train (coverage); class = each class's images vs that class's real features. Logs
    `sigreg_loss`, `sigreg_grad_norm`, `grad_norm_before_sigreg` (loss-scale audit).
  - `--head-pool-fresh` (`dd2018.random_head`): each branch gets a newly drawn head from nn.Linear's default init
    instead of the 16 fixed seeds; CPU check vs `head_init(10, 42)`: same bound 1/√768 = 0.0361, std 0.0208 vs 0.0209.
- Probe (`scripts/sigreg_probe.py` → `outputs/sigreg_probe/probe.json`; CPU, θ0 features, 16 draws/image, 512
  projections; 12 sets with seed sweeps). Spearman ρ vs the seed-0–2 mean (permutation p):
  d_class −0.66 (p 0.03) · d_real −0.49 (0.11) · mean class-mean cosine −0.43 (0.17) · sigreg (isotropy) +0.36 (0.25).
  nc_acc = 100 for every set (uninformative).
  - Reading: sets whose per-class feature clouds sit closer to the real class distribution are more seed-robust.
    Literal isotropic spread does not track robustness (wrong sign, n.s.).
  - Confound: the 5 head-pool sets (`gvardiol*`) have both low d_class (0.63–0.70) and high robustness, the non-pool
    sets 0.84–0.90 and low robustness. Within the 5 `gvardiol*` sets the ranking still roughly holds (ρ ≈ −0.7, n = 5).
    `foden` (exact crops) breaks the pattern (lowest d_class 0.54, seeds-0–2 mean 44.6). Correlational only; the
    runs test causation.
- Queued runs (all on the `gvardiol_v5` recipe: anchor, K = 2, λ = 0, seed 1; judge on the seed-0–2 mean,
  control `gvardiol_v5` 56.27, plus seed 42 69.48):
  `gvardiol_v7` = `--head-pool-fresh` instead of `--head-pool 16`; `vinicius` = `--sigreg-weight 1 --sigreg-target
  class`; `vinicius_v2` = same, target real; `vinicius_v3` = same, target gauss. W = 1 is provisional: set from the
  smoke's `sigreg_grad_norm` / `grad_norm_before_sigreg` before `vinicius` starts.

## 2026-11-03 — `olise` result (`modric` + `--siamese-strat`): 73.01 / 0.748 — neutral
- Change vs `modric` (K = 2, λ = 1, seed-42 head only): the two crop/flip draws per image are stratified
  (antithetic) instead of independent.
- Curve (official seed 42; `modric` same step): 50 55.3 (56.4) · 200 67.9 (67.9) · 400 71.2 (70.3) · 600 72.3 (72.4)
  · 800 72.5 (73.3) · 900 73.5 (72.9) · 1000 **73.01 / 0.748** (72.96). Simulator 74.2. Full 20-image set 75.75 (76.02).
- Evaluator seeds 0/1/2: 43.26 / 39.01 / 49.63, mean 43.97 (`modric` 41.46 / 41.11 / 52.44, mean 45.00, −1.0).
- Δ vs `modric` +0.05 on seed 42, −1.0 on the seed-0–2 mean: both inside noise. vs best general `modric_v7` 74.69:
  −1.7. Single seed.
- Reading: with 2 draws, stratifying them does not change what the set learns; the K = 4 gain (`modric_v7`) comes
  from more draws, not from better-spread draws. No follow-up queued.
- `vinicius_smoke` (2 iters each, `outputs/smoke_runs/vinicius/`): all three targets and `--head-pool-fresh` (K = 4)
  run; memory 12.0 GB (K = 2) / 22.5 GB (K = 4, fresh heads, class). SIGReg image-gradient norm at W = 1:
  gauss 0.20–0.23, real 0.19–0.25, class 0.56–0.61. The meta-gradient is 7–22 at iters 0–1 but its median over a full
  `gvardiol_v5` run is 0.85–1.8, so at W = 1 the term is ~15–25 % (gauss/real) and ~35–60 % (class) of the update.
  Weights: `vinicius` (class) 0.5, `vinicius_v2` (real) 1, `vinicius_v3` (gauss) 1 (matched gradient share, not W).
- Plumbing: `vinicius_smoke` exited 0 at ~14:29, but the runner then waits on the official-eval watcher, which polls
  `outputs/runs/vinicius_smoke` and never sees a final checkpoint (the smoke writes to `outputs/smoke_runs/`). Killed
  the watcher at 14:45 (verified gone); `gvardiol_v7` started 14:45:21. ~16 GPU-minutes lost. For future smoke lines:
  expect this and kill the watcher, or run smokes outside the queue.

## 2026-11-03 — `gvardiol_v7` result (`gvardiol_v5` + `--head-pool-fresh`): 67.48 / 0.720; seeds 0–2 mean 57.93
- Change vs `gvardiol_v5` (anchor, K = 2, λ = 0, seed 1): branch 1 starts from a freshly drawn head every step
  (nn.Linear default init) instead of one of 16 fixed seeds (1000–1015). Branch 0 stays the seed-42 anchor.
- Curve (official seed 42; `gvardiol_v5`): 50 48.7 (53.1) · 100 54.7 (58.5) · 200 63.3 (64.1) · 400 65.6 (67.6) ·
  600 66.5 (68.1) · 800 67.2 (69.2) · 1000 **67.48 / 0.720** (69.48). Simulator seeds-0–2 mean ahead from step 350 on
  by 0.2–3.0 (1000: 58.9 vs 56.9).
- Evaluator seeds 0/1/2: 53.48 / 58.42 / 61.88, mean **57.93** (`gvardiol_v5` 56.27, +1.66; `gvardiol_v3` 59.16;
  `gvardiol_v4` 58.79). 4-seed mean 60.32 (`gvardiol_v5` 59.57; best `gvardiol_v4` 61.10). Full set 69.83 (71.48).
- Δ vs `gvardiol_v5`: −2.0 on seed 42, +1.7 on unseen seeds — the same trade-off as dropping the anchor, smaller;
  both under the +2 bar. Single seed.
- Reading: the 16-seed pool is not a hard limit; unlimited heads buy a little extra robustness at a small seed-42
  cost. Not queued: `gvardiol_v4` + `--head-pool-fresh` (K = 4, ~7 h) — expected gain below the bar; option open.

## 2026-11-03 — `vinicius` result (`gvardiol_v5` + SIGReg class target, W = 0.5): 69.53 / 0.731; seeds 0–2 mean 55.88
- Change vs `gvardiol_v5`: `--sigreg-weight 0.5 --sigreg-target class` (per-class sliced-CF distance between the set's
  θ0 train-view features and that class's real features, ZCA-whitened against real train). Everything else identical.
- Curve (official seed 42; `gvardiol_v5`): 50 53.1 (53.1) · 100 58.8 (58.5) · 200 63.6 (64.1) · 400 66.6 (67.6) ·
  600 68.3 (68.1) · 800 68.8 (69.2) · 1000 **69.53 / 0.731** (69.48). Level with the control at every checkpoint.
- Evaluator seeds 0/1/2: 51.11 / 55.68 / 60.84, mean **55.88** (`gvardiol_v5` 56.27, −0.4). 4-seed mean 59.29 (59.57).
  Full set 71.26 (71.48). Δ vs control within noise on every axis; single seed.
- Mechanism check: sigreg_loss 0.51 → 0.375 (the term was being optimised), but its gradient share fell from ~8 % to
  ~3 % of the meta-gradient by step 850 — too weak to move the set. This run cannot answer whether class-wise
  distribution matching helps. Queued `vinicius_v4` = same with `--sigreg-weight 2` (expected ~15–30 % share), ahead of
  `vinicius_v2`/`vinicius_v3`.

## 2026-11-04 — `vinicius_v4` result (`vinicius` with `--sigreg-weight 2`): 68.67 / 0.726; seeds 0–2 mean 56.18
- Change vs `vinicius`: SIGReg class-target weight 0.5 → 2. Gradient share 23–25 % to step 500, fading to ~10 % by 900
  (vs 8 % → 3 % in `vinicius`); sigreg_loss 0.43 → 0.258 (vs 0.375 floor in `vinicius`) — the term clearly bit.
- Curve (official seed 42; `gvardiol_v5`): 50 52.1 (53.1) · 100 58.1 (58.5) · 200 63.3 (64.1) · 400 66.3 (67.6) ·
  600 67.5 (68.1) · 800 67.9 (69.2) · 1000 **68.67 / 0.726** (69.48). ~1 pt behind from step 300 on.
- Evaluator seeds 0/1/2: 52.77 / 55.95 / 59.83, mean **56.18** (`gvardiol_v5` 56.27; `vinicius` 55.88). 4-seed mean
  59.30 (59.57). Full set 69.06 (71.48, −2.4). Single seed.
- Simulator seeds-0–2 mean at 1000: 58.5 vs real 56.2 (offset −2.3); it read +1 over the control for most of the run,
  the real sweep shows 0 — simulator deltas of ~1 between these arms are not trustworthy.
- Reading: pulling the set's θ0 feature distribution toward each class's real distribution (strongly enough to move it)
  does not change robustness to the evaluator seed and costs ~1 on seed 42 / ~2 on the full set. Within this recipe the
  probe's d_class correlation does not look causal. `vinicius_v2` (real target) / `vinicius_v3` (gauss) still run as
  queued — different targets, they complete the arm set.

## 2026-11-04 — `vinicius_v2` result (`gvardiol_v5` + SIGReg real target, W = 1): 69.63 / 0.731; seeds 0–2 mean 56.25
- Change vs `gvardiol_v5`: `--sigreg-weight 1 --sigreg-target real` (sliced-CF distance between the whole set's θ0
  train-view features and all real-train features, ZCA-whitened).
- Curve (official seed 42; `gvardiol_v5`): 50 53.3 (53.1) · 100 59.3 (58.5) · 200 63.3 (64.1) · 400 67.0 (67.6) ·
  600 68.9 (68.1) · 800 69.4 (69.2) · 1000 **69.63 / 0.731** (69.48).
- Evaluator seeds 0/1/2: 52.42 / 54.69 / 61.63, mean **56.25** (`gvardiol_v5` 56.27). 4-seed mean 59.59 (59.57).
  Full set 71.68 (71.48). Identical to the control on every axis; single seed.
- Mechanism: gradient share only ~7 % → 3 %. sigreg_loss starts at 0.045 (the real-image init already matches the real
  distribution), rises to ~0.12 as distillation moves the set, then the weak term pulls it back to ~0.08. So the set
  drifts away from the real distribution only mildly under this recipe, and holding it there does nothing measurable.
- With `vinicius_v4` (class target, 25 % share) also null, distribution-matching via SIGReg is not a lever for
  seed-robustness in the anchor/pool recipe. `vinicius_v3` (gauss target) runs as queued to complete the arm set;
  no further SIGReg weight sweeps queued. Untried: SIGReg replacing stop-grad inside the consistency loss (option 3).

## 2026-11-04 — `vinicius_v3` (SIGReg, gauss target, W = 1) — null, completes the SIGReg arm set
- **Change vs control `gvardiol_v5`:** `--sigreg-target gauss --sigreg-weight 1` (isotropic N(0, I) in the real-whitened
  θ0 CLS space). Same anchor/pool recipe, seed, 1000 iters, n = 10.
- **Curve:** official val tracked the control within ±1 pt at every checkpoint (step 200: 62.0 vs 64.1; 500: 68.3 vs
  67.6; 950: 69.5). SIGReg loss 0.096 → 0.078, gradient share 6 % → 4 % (the term fades as the set settles).
- **Final (best = last-but-one, step 950):** seed 42 69.51 / 0.731; seeds 0/1/2 52.69 / 57.21 / 61.56 (mean 57.15);
  4-seed mean 60.24; full set 71.21.
- **Delta vs control:** seed 42 +0.03; seeds 0–2 mean +0.88; 4-seed +0.67; full set −0.27. All inside the ~1.3 noise
  floor (single distillation seed). vs `vinicius_v2` (real target): +0.9 seeds 0–2, −0.1 seed 42.
- **vs bests:** general `modric_v7` 74.69 −5.2; robust `gvardiol_v4` 4-seed 61.1 −0.9.
- **Read:** all four SIGReg arms (class W 0.5 / 2, real W 1, gauss W 1) sit on the control. The gauss target gives the
  largest seeds 0–2 number of the four, but +0.9 is below the bar and would need a second distillation seed to
  separate from noise. Not killed; option 3 (SIGReg replacing stop-grad in the consistency loss) remains untried and
  awaits the user.

## 2026-11-04 — `modric_v16` (`modric_v7` + stop-grad consistency λ = 30) — null on K = 4
- **Change vs parent `modric_v7`:** `--siamese-weight 30 --siamese-stopgrad` (K = 4, seed 1, 1000 iters, n = 10 unchanged).
- **Curve:** tracked `modric_v7` within ±1 pt at every 50-step checkpoint (step 100: 64.1 vs 65.0; 400: 72.1 vs 72.4;
  750: 74.5 vs 74.0; 950: 74.4 vs 74.7). Peak official 74.54 at step 750; final (step 1000) 74.37 / 0.7549.
- **Final scored set (step 1000):** seed 42 74.37; seeds 0/1/2 43.68 / 43.68 / 53.70 (mean 47.0); full set 76.42.
- **Delta vs parent (= general best `modric_v7`):** seed 42 −0.32; seeds 0–2 mean −0.4 (v7: 43.83 / 44.72 / 54.20, mean
  47.6); full set −0.77. All inside the ~1.3 noise floor; single distillation seed.
- **Read:** stop-grad consistency at λ = 30 does not stack on K = 4 — either the K = 4 inner loop already supplies what
  it adds, or λ = 30 is off-optimum for K = 4. Not killed; a λ sweep on K = 4 was not queued
  (the curve shows no direction to push). Next: `valverde` (`modric_v7` + `--siamese-worst 2`).

## 2026-11-04 22:10 — `valverde` stopped by the user (incomplete)
- `valverde` (`modric_v7` + `--siamese-worst 2`) was killed at step 509/1000 on the user's "stop everything"; runner,
  official-eval watcher and overview server stopped too. Queue empty. No seed sweep / full-set eval.
- Partial curve vs `modric_v7` (seed 42 official): step 50 55.6 vs 59.7; 200 66.6 vs 68.5; 350 70.7 vs 71.6;
  450 71.7 vs 73.2; 500 71.7 vs 73.3 — behind by 1–2.5 pts throughout after step 50. Inconclusive (unfinished, single seed); not killed.

## 2026-11-05 — `valverde` (`modric_v7` + `--siamese-worst 2`) — below the control on every axis
- **Change vs parent `modric_v7`:** `--siamese-worst 2` (task loss averaged over the 2 worst of the K = 4 crop/flip draws
  instead of all 4). Fresh rerun from step 0 (started 2026-11-04 22:59, ended 07:30); seed, 1000 iters, n = 10 unchanged.
- **Curve:** behind `modric_v7` at every checkpoint — gap −1.3 to −2.0 through step 650, narrowing to −0.9 at 700, then
  −1.0 to −1.5 to the end (step 500: 71.9 vs 73.3; 700: 72.8 vs 73.7; 950: 73.2 vs 74.7). The stopped first attempt
  (`valverde_stopped`) matched the rerun within ±1 pt through step 500, so the curve reproduces.
- **Final scored set (step 1000):** seed 42 73.23 / 0.7493; seeds 0/1/2 42.52 / 39.70 / 51.26 (mean 44.49); full set 75.53.
- **Delta vs parent (= general best `modric_v7`):** seed 42 −1.46; seeds 0–2 mean −3.1 (per seed −1.3 / −5.0 / −2.9);
  full set −1.66. Seed 42 and full set are just outside the ~1.3 noise floor; seeds 0–2 is clearly below. Single
  distillation seed.
- **Read:** concentrating the task loss on the worst augmentations makes the set worse, most of all under the evaluator
  seeds it was not distilled for — the opposite of the robustness it was meant to buy. Plausible mechanism: worst-of-K
  over-weights crops that drop the class evidence, so the images get optimised for uninformative views. Not killed;
  no follow-up queued (a milder M = 3 would most likely interpolate back to `modric_v7`). Bests unchanged.

## 2026-11-05 — Submitted `foden_v3` (user: "Also submit our best solution"; hold-back line raised to 0.81)
- User rule change: the hold-back threshold is now **local competition score ≥ 0.81** (was ≥ 0.77). CLAUDE.md updated.
- Best set below 0.81: `foden_v3` (exact-crop / evaluator-aware track, n = 10), local val 82.05 / 0.7933.
- Kaggle: `outputs/submissions/foden_v3.csv` (ref 58018695) = `outputs/runs/foden_v3/eval/submission.csv` + sentinel
  `__num_train_images__,10`. Checked: 4,052 rows, header `filename,label`, 4,050 test rows = test.csv set, evaluated
  images = final images (md5, 10/10).
- **Public 0.79604** (previous `modric_v7` 0.75555). Offset public − local: **+0.0027** (`modric_v7` −0.0010,
  `modric_v3` −0.0020). The exact-crop gain carries over to Kaggle's own seed-42 evaluation.
- Direction (user): "full evaluation aware" — the exact-crop track becomes the main line; the simulator is to match
  baseline.py in every detail.

## 2026-11-05 — Bit-exact simulator views (`--exact-view`); queued `foden_v7`, `foden_v8`
- Goal (user: "full evaluation aware … everything fit for the evaluation"): remove the last known gap between the
  simulator and baseline.py on the exact-crop track. Already exact before: θ0 (seed-42 head), AdamW, cosine LRs,
  batches, the 50 crop/flip draws (`--evaluator-augs`). Approximate before: the image resampling.
- Measured gaps of the float views: train view (grid_sample) 0.29/255 mean vs the loader; eval view
  (`eval_view`, float interpolate) 0.29/255 mean, max 1/255, vs `WEIGHTS.transforms()` (uint8 resize).
- Code (`src/landcover/dd2018.py`; off by default, every existing recipe unchanged):
  - `pil_resize`: Pillow's BILINEAR resample (22-bit fixed-point coefficients, horizontal pass → round to uint8 →
    vertical pass → round), in float64 so the integer arithmetic is exact, straight-through gradients on the roundings.
  - `exact_train_view` (integer crop → `pil_resize` to 224 → flips) and `exact_eval_view` (`pil_resize` to 256 →
    centre crop 224); `evaluator_aug_params(n)` = the evaluator's draws as an integer (5, n, 6) table; `train_view`
    dispatches on the table shape; `accuracy(..., exact=True)`.
  - `scripts/distill_dd2018.py --exact-view` (needs `--evaluator-augs`): integer tables for the inner loop, exact eval
    view for the real outer batches and for `sim_val_acc`.
- Checks: train view vs the unmodified baseline loader on `foden_v3`'s images, all 50 crops: **max |diff| 0**
  (Pillow-order check: vertical-first gives 1.7 M mismatches, horizontal-first 0). Eval view vs `WEIGHTS.transforms()`:
  0 mismatches. Gradients finite on CPU and CUDA. Smoke (`outputs/smoke_runs/foden_v7_smoke`, init = `foden_v3`'s
  images): step-0 `sim_val_acc` **0.82049 = official 0.82049** (float simulator had 0.8244). 2.3 s/step (unchanged).
  Remaining unmodelled: attention kernel (MATH backend here vs the evaluator's SDPA choice) and GPU float noise.
- Queued (control `foden_v3` 82.05 / 0.7933; hold back if ≥ 0.81):
  - `foden_v7` = `foden_v3` + `--exact-view` (2000 iters).
  - `foden_v8` = `foden_v7` + `--iters 4000`.

## 2026-11-05 — Porting general-track gains to the evaluator-aware track (user: "queue up stuff from the non evaluation aware to the evaluation aware as well"); queued `foden_v9`
- Already in `foden` (= `salah_v14` + exact crops): head-aware loss, head-scale 80, outer batch 512, `haaland` starts,
  ε smoothing curriculum. Already ported: nested 20 → 10 (`foden_v2` 81.43 vs `foden` 81.46, null); more outer steps
  (`foden_v3` 2000 iters +0.6; `foden_v8` 4000 iters queued).
- Siamese K (`modric_v7`, the main general-track gain, +3.3 over `salah_v14`-era recipes): not portable as is — it averages
  the hypergradient over independent crop draws, and with exact crops every branch sees the same crops (the code refuses
  `--siamese-k > 1` with `--evaluator-augs`). Its mechanism, variance reduction, maps to the only stochastic part left on
  this track: the real outer batch. → **`foden_v9` = `foden_v7` + `--outer-batch 2048`** (general track: 512 → 2048 gave
  +0.2 when crop noise dominated). Queued ahead of `foden_v8`.
- Not ported: stop-grad / worst-of-K / stratified draws / SIGReg / coarse-to-fine / observer CE / coreset starts (null on
  the general track) and head pool / SIGReg spread (built for evaluator-seed robustness, against this track's aim).

## 2026-11-05 — `foden_v7` result (`foden_v3` + `--exact-view`): 82.42 / 0.7952
- One change vs `foden_v3`: bit-exact train/eval views (PIL resampling). 2000 iters, seed 0, 92 min.
- Curve (official seed-42 val acc) vs `foden_v3` at the same step: 200 74.9 / 74.9 · 500 79.6 / 79.5 · 1000 81.5 / 81.0 ·
  1500 81.7 / 81.4 · 1800 82.0 / 82.1 · 1950 82.47 / 82.10 · **2000 82.42 / 82.05**. Level to step ~900, then
  +0.2 to +0.5 ahead most checkpoints.
- **Final: 82.42 / 0.7952** (best epoch 5). Δ vs `foden_v3` **+0.37**, inside the ~1.3 noise floor; single seed.
- Simulator = official at every checkpoint (max gap 0.07 pt; float simulator ran +0.3 to +0.5 above). The objective the
  distiller optimises is now the evaluator's own number.
- Best on the exact-crop track (by a hair). Below the 0.81 hold-back line; not submitted (no user OK yet).

## 2026-11-05 — `foden_v9` result (`foden_v7` + `--outer-batch 2048`): 83.23 / 0.7993 — best on the exact-crop track
- One change vs `foden_v7`: outer real batch 512 → 2048 (the general track's variance-reduction gain, ported: with exact
  crops the outer batch is the only noise in the hypergradient). 2000 iters, seed 0, 3 h 44 min (6.1 s/step vs 2.2).
- Curve (official seed-42 val acc) vs `foden_v7` at the same step: 150 75.0 / 73.0 · 400 80.3 / 78.4 · 800 82.4 / 81.1 ·
  1200 82.6 / 81.7 · 1400 82.9 / 81.1 · 1700 83.2 / 81.8 · **2000 83.23 / 82.42**. Ahead at **all 39 checkpoints**
  from step 100 (mean lead +1.20, min +0.35, max +2.27).
- **Final: 83.23 / 0.7993** (best epoch 5; epochs 17.3 → 45.1 → 74.5 → 81.9 → 83.2). Δ vs `foden_v7` **+0.81**,
  vs `foden_v3` **+1.18**. The end-point delta is inside the ~1.3 noise floor, but the lead is systematic over the whole
  run; single distillation seed. Simulator = official throughout (max gap 0.07).
- Read: on the exact-crop track the outer batch matters more than on the general track (+0.2 there, where crop noise
  dominated). Below the 0.81 hold-back line; not submitted (no user OK).
- Follow-up queued: `foden_v10` = `foden_v9` with `--seed 1` (replicate; decides whether 2048 is adopted as the base).

## 2026-11-05 — Host reply on evaluation-aware building (thread 755322) + leaderboard
- Our question (2026-11-03): may we optimise for baseline.py's fixed seed 42, its exact crops/flips, and fit the set to it
  even if it does worse elsewhere; will the private LB use exactly the public baseline.py and seed?
- Host (Keiller Nogueira, 2026-11-05 10:49): no yes/no. "The goal of the challenge goes beyond simply optimizing a solution
  for a specific network architecture or set of conditions — it is about research! Once the challenge is over, the idea is
  to conduct further experiments (eg. varying network architectures, random seeds, data augmentations, etc), compare the
  winning approaches against existing methods, and use the findings to produce a research paper."
- Still standing (thread 749047, 2026-10-19): the re-check runs baseline.py with default settings incl. seed 42, tolerance
  a few tenths. So ranking = seed 42; exact-crop sets are not ruled out, but the post-challenge study will vary seeds /
  augmentations / architectures, where they collapse (`foden` 81.5 → 44.6 mean over seeds 0–2).
- Public LB (2026-11-05 17:30): 1 Nguefack Uriel 0.8248 · 2 vinicius simm 0.8188 · 3 Lynch James 0.8018 · 4 cris woz
  0.7968 · **5 Kakapo 0.7960** (`foden_v3`). 0.8248 at n = 10 needs ≈ 88.4 % accuracy; our local best is 83.2 (`foden_v9`,
  ≈ 0.799–0.802 public by the observed offset).

## 2026-11-05 — Plan: robust objective (expectation over evaluator seeds and backbones) → `docs/NEXT_STEPS_robust_objective.md`
- User: move the model toward a distribution of initial weights and possibly other backbones; start after the current queue,
  from the best-scoring recipe. Plan: §1 λ-weighted seed-42 anchor vs head pool (`gvardiol_v8/v9`, new flag
  `--head-pool-anchor-weight`), §2 cross-architecture check of existing sets (new `scripts/eval_cross_arch.py`, ImageNet
  checkpoints only), §3 exact transform with random integer crops for the robust track, §4 backbone pool only if §2 shows a
  collapse. Exact-crop track stays the ranking entry.

## 2026-11-05 — Submitted `foden_v9`; standing rule: submit new bests (user: "If we have a new best or close to we should submit it")
- Kaggle: `outputs/submissions/foden_v9.csv` (ref 58030051), n = 10, local 83.23 / 0.7993. Same checks as `foden_v3`
  (4,052 rows, test set match, sentinel, md5 10/10). **Public 0.79950** (offset +0.0002; `foden_v3` +0.0027).
  Leaderboard: 4th (above cris woz 0.7968; 3rd Lynch James 0.8018).
- Standing rule from now on: a finished set that is a new best or close to it (within ~0.002 competition score of the
  best) is submitted without asking, unless its local competition score is ≥ 0.81 (held back, flagged).

## 2026-11-05 — `foden_v8` result (`foden_v7` + `--iters 4000`): 81.43 / 0.7902 — no gain from doubling the steps
- Final eval (seed 42, n = 10): **81.43 / 0.7902** (best epoch 5). `foden_v7` 82.42 / 0.7952 (−0.99), `foden_v3` 82.05
  (−0.62), `foden_v9` 83.23 (−1.80). Not submitted (not within 0.002 of the best).
- Curve vs `foden_v7` at the same fraction of the schedule (v8 step 2k ↔ v7 step k): ahead early (+1.7 at 25 %), level
  from ~50 %, behind by ~0.9 at the end. Peak 82.27 at steps 2650 / 2800. Two sharp transient drops: 78.10 at 2900 and
  77.68 at 3450, each recovered within 100–150 steps; the simulator dipped identically (gap ≤ 0.08 throughout), so
  the images really changed. Hypothesis (unverified): the pixel step size tuned for 2000 iters is too large late in a
  longer schedule — consistent with the oscillation; a check would be the image-change norm per step around the drops.
- Reading: more iters at outer batch 512 is not the lever on this track; batch 2048 (`foden_v9`) was. §0 rule in
  `docs/NEXT_STEPS_robust_objective.md` ("queue batch 2048 + 4000 iters if v8 beats v7 by ≥ 0.5") is not met.

## 2026-11-05 — Exact-crop track stopped (user); `foden_v10` killed at step ~600
- User: "we can stop on the evaluation hyper aware training." `foden_v10` (seed-1 replicate of `foden_v9`) killed at
  step ~600 / 2000; its last official checkpoint (step 600): 80.35 / 0.7848 — level with `foden_v7` (batch 512,
  80.12 at 550) and −1.5 vs `foden_v9` (81.63 at 550). So the batch-2048 gain of `foden_v9` (+0.81 over `foden_v7`)
  is **not confirmed on a second seed** at this point; inconclusive (margin within ~1.2× the noise floor).
- Final standing of the exact-crop track: `foden_v9` 83.23 / 0.7993 (Kaggle public 0.79950, 4th); `foden_v7` 82.42;
  `foden_v3` 82.05 (public 0.79604); `foden_v8` (4000 iters) 81.43. Runner and status cron stopped; queue empty.
- Next: the robust objective, `docs/NEXT_STEPS_robust_objective.md` (§1 λ-weighted head-pool anchor first).

## 2026-11-05 — Class-free init campaign: design grilled, arm 2 (`tchouameni`) queued
- Plan: `docs/NEXT_STEPS_classfree_init.md` (3 arms: basis `tchouameni`, head-agnostic `rudiger`, meta-init `gundogan`;
  user decisions recorded node by node). Distributions: `docs/research/init_distributions.md`. Literature bar for a
  general (random-seed) evaluation: `docs/research/SOTA_bar_robust_2026-11-05.md` — 60 / 66 / 73 % acc
  (0.683 / 0.713 / 0.748) conservative / central / optimistic at n = 10; 40 PDFs under `docs/research/papers/`.
- New code: `scripts/make_init_set.py` (gaussian / covgauss / spectrum / lowres / deadleaves generators + shuffled-real
  control; stats cache `outputs/init_stats/train_stats.pt`, train/ only), `scripts/learn_init_repulsion.py` (arm 2:
  NT-Xent on θ0 pre-head features over train-view augs, repulsion only), distiller `--keep-snapshot` (copies the
  candidate at given iters to `images_step<it>/`, forces a save at that iter). Smoke: `outputs/smoke_runs/classfree_init/`
  (contact sheet `sheet.png`; both recipes load the generated inits; snapshot verified).
- Init sets: `outputs/init_sets/<dist>_n{10,20}_s0_p0[_rep]`, `shuffledreal_n{10,20}_p0` (haaland / bellingham_v4 with
  permuted labels, perm seed 0). Repulsion (100 it, lr 0.005): mean feature cosine 0.79 → 0.06–0.12, RMS pixel drift
  0.03–0.05.
- Queue (22 lines, `outputs/queue/pending.tsv`): controls `salah_v19` (gaussian, B), `salah_v20` (shuffled-real, B),
  `modric_v17` (gaussian, A), `modric_v18` (shuffled-real, A); then per distribution B-opt / B-raw-500 / A-opt /
  A-raw-500 (`tchouameni` … `_v18`; mapping table in the plan). Every full run: eval + seeds 0–2 + `probe500/`
  (step-500 snapshot eval + seeds 0–2). Yardstick: seeds 0–2 mean vs `salah_v14` 43.3 (B) / `modric_v7` 47.6 (A).

## 2026-11-05 — `salah_v19` result (recipe B, Gaussian-noise init, class-free control): 67.98 / seeds 0–2 mean 41.25
- Seed 42 **67.98** (`salah_v14` real init 71.43, −3.45); seeds 0/1/2 = 39.85 / 40.20 / 43.70, mean **41.25** (real 43.28,
  −2.0); 4-seed mean 47.93 (real 50.32). probe500 (step-500 snapshot): seed 42 65.93, seeds 0–2 mean 40.42.
- Reading: starting from noise instead of selected real images costs ~3.5 on seed 42 and ~2 on unseen seeds under
  recipe B, i.e. the real-image init is worth about one noise floor on the robustness yardstick. This is the baseline
  every learned class-free init on recipe B must beat; the real control (43.28 + 2 = 45.3) is the bar.

## 2026-11-06 — `salah_v20` result (recipe B, real images with shuffled labels): 70.15 / seeds 0–2 mean 41.40
- Seed 42 **70.15** (real `salah_v14` 71.43, −1.28; Gaussian `salah_v19` 67.98, +2.17); seeds 0/1/2 = 39.70 / 41.85 /
  42.64, mean **41.40** (real 43.28, −1.88; Gaussian 41.25, +0.15); 4-seed 48.59. probe500: seed 42 68.20, mean 0–2
  40.23 (Gaussian probe 65.93 / 40.42).
- Reading: realistic pixels with the wrong class recover almost all of the seed-42 score but none of the unseen-seed
  advantage — on seeds 0–2 shuffled-real ≈ noise. The real control's +2 on unseen seeds comes from correctly labelled
  real content, not from realism per se. Implication for arm 2: a class-free init is judged against ≈ 41.3 (both
  class-free controls) and must reach 45.3 to clear the bar; realism alone is not expected to get it there.
- (The probe500 seed-42 eval read 61.04 mid-run on the previous tick; the final history gives 68.20.)

## 2026-11-06 — `modric_v17` result (recipe A, Gaussian-noise init, class-free control): 72.44 / seeds 0–2 mean 43.18
- Nested 10-image set: seed 42 **72.44** (real `modric_v7` 74.69, −2.25); seeds 0/1/2 = 40.94 / 42.79 / 45.80, mean
  **43.18** (real 47.6, −4.4); 4-seed 50.49. Full 20-image set (seed 42) 74.64. probe500: seed 42 70.67, mean 0–2 42.01.
- Reading: on recipe A the cost of starting from noise is small on seed 42 (−2.3) but large on unseen seeds (−4.4,
  ≈ 3× the noise floor) — larger than on recipe B (−2.0). Bar for a learned class-free init on A stays 47.6 + 2 = 49.6;
  the noise floor to beat is 43.2. Run took 7 h 25 min distil + 3 min evals (≈ 26 s/step).

## 2026-11-06 — `modric_v18` result (recipe A, shuffled-real init, class-free control): seeds 0–2 mean 40.72
- Init = `bellingham_v4`'s 20 real images with labels re-drawn by perm seed 0 (`outputs/init_sets/shuffledreal_n20_p0`).
  Nested 10-image set: seed 42 **71.88**; seeds 0/1/2 = 39.65 / 39.83 / 42.69, mean **40.72**; 4-seed 48.51.
  Full 20-image set (seed 42) 74.67. probe500: seed 42 69.33, mean 0–2 39.06.
- vs real control `modric_v7` (47.58 mean): −6.9. vs Gaussian control `modric_v17` (43.18): −2.5 (~2× noise floor).
- Reading (with `salah_v20` on recipe B: 41.40 vs noise 41.25 vs real 43.28): on both recipes realistic-but-mislabelled
  pixels are no better than noise on unseen evaluator seeds; the real control's robustness edge comes entirely from
  label-matched content. Implication for arm 2 (repulsion, no class signal): its realistic target is beating the noise
  control (43.2 A / 41.3 B), not the real-control bar (49.6 / 45.3). Arms 3 and 1 involve the class-specific
  distillation in their objective and are not bounded by this control. Run took 7 h 23 min including evals.

## 2026-11-06 — `tchouameni_v2` result (arm 2, recipe B, Gaussian + repulsion): seeds 0–2 mean 42.50 (+1.25 vs noise)
- First learned class-free init. Init = `gaussian_n10_s0_p0` after `scripts/learn_init_repulsion.py` (100 iters, lr 0.005,
  τ 0.1, 2 views; NT-Xent 2.88 → 0.005, mean off-diagonal feature cosine 0.977 → 0.120) → `gaussian_n10_s0_p0_rep`;
  then `salah_v14` recipe B exactly, 1000 iters.
- seed 42 **67.70**; seeds 0/1/2 = 41.11 / 39.73 / 46.67, mean **42.50**; 4-seed 48.80. probe500: seed 42 66.37, mean 0–2 42.21.
- vs Gaussian raw control `salah_v19` (41.25 mean, probe500 40.42): **+1.25** on the yardstick (≈ the 1.3 noise floor,
  one seed set → inconclusive, not a gain yet); probe500 +1.79. vs real control `salah_v14` (43.28): −0.78; bar 45.3 not met.
  vs shuffled-real `salah_v20` (41.40): +1.10. Seed 42 is flat vs noise (−0.28) — any effect shows on unseen seeds only,
  mostly seed 2 (46.67 vs 43.70).
- Reading: repulsion did what it was built for (features went from near-identical to near-orthogonal) and nudges the
  unseen-seed mean up by about the noise floor; the step-500 probe shows the same sign. Need the other distributions
  (and recipe A `tchouameni`) before saying whether this is real. Runtime 49 min distil + evals.

## 2026-11-06 — two new class-free-init formulations implemented (coverage, rotating classes)
- Why: arm 2's repulsion pretraining saturates in 100 steps / 5 s (images trivially separable), so it cannot encode
  the data; user wants "general" images that carry classification information and real training-scale pretraining.
- Gate (CPU, cached θ0 features, train only): k-means vs labels NMI 0.583 (k 10) / 0.592 (k 20); matched cluster→class
  accuracy 61.6 % / 71.9 %. → unlabeled structure is class-informative.
- New `scripts/learn_init_coverage.py`: NT-Xent + nearest-prototype classification of unlabeled real features against
  k-means pseudo-labels; matched or random class assignment afterwards. CPU smoke (6 steps, outputs/smoke_runs/
  coverage_smoke_n10): true-label val accuracy of the prototypes 6.5 % → 32.9 %. Full 3000-step CPU run started for
  `gaussian_n10_s0_cov` (12 threads; GPU run slowed ~26 → 26–32 s/step on some steps — watching).
- Distiller: new opt-in `--relabel-every K` / `--relabel-seed` (re-permute images over label slots every K steps,
  Adam state moved along). Default off → queued arm-2 runs unchanged. Compile-checked only (distiller is GPU-only);
  not run yet — GPU reserved for arm 2.
- Plan: docs/NEXT_STEPS_classfree_init.md, "Next arms".

## 2026-11-06 18:41 — arm 2 repurposed: coverage + rotating classes replace repulsion (user)
- User: arm 2 should be run with the new pretraining. Stopped `tchouameni` (recipe A, repulsion) at ~404/1000 (seed-42
  69.21 vs noise 69.85 at step 400; no multi-seed evals; partial dir kept). Killed the CPU coverage job (GPU now free,
  0.19 s/step there). Saved the old queue (`outputs/queue/pending_arm2_repulsion_backup_2026-11-06.tsv`), wrote the new
  22-line queue (generator `$CLAUDE_JOB_DIR/tmp/gen_queue_cov.py`), recipe B block first. Table in the plan,
  "Repurposed arm 2". New run families: `szoboszlai` (coverage init), `xhaka` (rotating classes, 2-stage).
- GPU smoke of coverage n = 20 (40 it, outputs/smoke_runs/coverage_smoke_n20_gpu): prototype true-label val acc
  61.1 % after 40 steps; class-major labels.csv written correctly (2 per class).
- Pre-stop CPU coverage run (n = 10, 150 it before kill): val acc of prototypes 6.5 → 59.9 %, held-out pseudo-label acc
  90.9 %, mean cos 0.98 → 0.11.

## 2026-11-06 19:36 — `szoboszlai_v2` (recipe B from coverage-pretrained gaussian init): best class-free start so far
- Init `outputs/init_sets/gaussian_n10_s0_cov`: 3000 it coverage pretraining (k-means k = 10 on train θ0 features,
  nearest-prototype CE + 0.5 NT-Xent), final prototype val acc 61.75 % (ceiling 61.6 % matched k-means), mean cos −0.008.
  Classes by Hungarian matching. Trained directly (step 0) the init scores 30.2 % seed-42 (noise 8.2, real 47.1).
- Recipe B, 1000 it, everything else identical to `salah_v19`. Seed 42 67.85 | seeds 0/1/2 42.49 / 41.60 / 50.12 |
  **mean 44.74** | 4-seed 50.52 | probe500 s42 66.35, mean 44.28.
- vs controls (mean 0–2): noise `salah_v19` 41.25 (**+3.49**, ≈ 2.7× noise floor), repulsion `tchouameni_v2` 42.50
  (+2.24), shuffled-real `salah_v20` 41.40 (+3.34), real `salah_v14` 43.28 (+1.46). Bar (real + 2 = 45.28) missed by 0.54.
  Probe500 already +3.86 over noise probe (40.42). Single distillation seed; seed-42 curve level with noise after
  step ~300, so the gain shows only on unseen evaluator seeds.
- Caveat: recipe B trains against the seed-42 head only (fixed init, DD2018 sense); user asked why — random-head
  recipe (`--head-pool`) proposed for the recipe-A block, awaiting user OK.

## 2026-11-06 19:41 — class-free-init campaign moved to the general recipe only (user)
- User: aim only for the general (unseen evaluator seed) task; the leaderboard score is established. All remaining runs
  use G = `gvardiol_v3` recipe (head pool 16, K = 2, no anchor). Real control `gvardiol_v3` 59.16 mean 0–2.
- Stopped `xhaka` (recipe B rotating stage 1) at ~step 70 (exit 143). New 11-line queue (plan, section
  "General-recipe arm"): noise control `gvardiol_v11` → coverage `szoboszlai_v11` → rotating `xhaka_v5/_v6` →
  coverage on 4 other distributions `szoboszlai_v12–_v15` → rotating K = 50 `xhaka_v7/_v8` → shuffled-real `gvardiol_v12`.

## 2026-11-06 ~20:10 — research-robustness plan agreed (grill with user) → `docs/NEXT_STEPS_research_robustness.md`
- Goal is research robustness (seeds × architectures × augmentations); seed 42 is context only. Yardstick = (a) ViT
  mean seeds 0–2 and (b) panel mean (RN50 / ConvNeXt-T / Swin-T × seeds 0–2, evaluation-only, never trained on);
  win = ≥ 2 on one without losing > 1.3 on the other. Run names now `<recipe>__<init>[__<change>]` (CLAUDE.md).
- New `scripts/eval_cross_arch.py` (baseline.py imported, not edited; backbone swapped, fresh Linear head; no ckpt /
  test predictions). Check: `--archs vit_b_16` seed 0 on `gvardiol_v3` reproduces its `eval_seed0` curve exactly
  (26.57 / 40.37 / 49.11 / 53.88 / 55.70; loss identical). Lane `scripts/run_panel.sh` over `outputs/cross_arch/sets.tsv`.
- New control `none__real10`: the 10 undistilled real images (nested subset of `bellingham_v4` selection, the start of
  `gvardiol_v3`). ViT seeds 0/1/2 46.15 / 49.28 / 50.44, mean **48.62** (seed 42 45.04) → `hpool16k2` distillation
  adds +10.5 on the ViT mean.
- Queue rewritten (12 lines; old general queue backed up as `pending_general_v1_backup_2026-11-06.tsv`):
  cov-gauss → hfreshk2 → rot10 → hpool16k4 → [head-agnostic] → rot50 → cov ×4 → shufreal. Aliases
  `hpool16k2__real20` → `gvardiol_v3`, `hpool16k2__noise-gauss20` → `gvardiol_v11`.

## 2026-11-06 ~20:50 — panel lrs frozen (fallback rule), head-agnostic init coded and queued
- At baseline.py's lr 3e-5 the panel archs barely train in 5 steps: undistilled real `none__real10` RN50 12.5 %,
  ConvNeXt-T 19.3 %, Swin-T 26.7 % (ViT 48.6 %); `gvardiol_v3` 12.6 / 19.4 / 23.0 — uninformative. LR sweep on
  `none__real10` only → frozen RN50 1e-3 (32.2 %), ConvNeXt-T 3e-4 (57.9 %), Swin-T 3e-4 (52.2 %). Panel re-run with
  these (`PANEL_LR` in `eval_cross_arch.py`); 3e-5 results archived in `outputs/cross_arch_lr3e-5_archive`.
- `scripts/learn_init_headagnostic.py`: per step D (head, class-permutation) draws, 5-step unroll each, loss = share
  of the probe-feature shift that varies across draws (scale-free); gradients via chunked VJP + `dd2018.train_backward`.
  Smoke (2 it, probe 32, outputs/smoke_runs/headagnostic_smoke): runs, ~16 s/it with 2 draws next to training. Needed
  math-only SDPA (double backward). Queued at slot 5 as `hpool16k2__hagn-gauss20` (300 it, 3 draws, probe 128).
- Panel gate (frozen lrs): `none__real10` ViT 48.63 / panel 47.46 (RN50 32.2, ConvNeXt-T 57.9, Swin-T 52.2);
  `gvardiol_v3` ViT 59.16 / panel **54.48** (26.8 / 67.4 / 69.2). Distillation transfers (+7.0 panel) → no backbone
  pool. ResNet-50 is the exception: −5.4 vs the undistilled images.

## 2026-11-06 ~21:20 — ResNet-50 BatchNorm diagnostic (user question: is RN50 too big?)
- Size: ResNet-50 25.6 M params vs ViT-B/16 86.6 M, ConvNeXt-T 28.6 M, Swin-T 28.3 M — not big. Only BN net in the panel.
- (a) Panel recipe (BN train mode, lr 1e-3), RN50 seeds 0–2: `none__real10` 33.5/33.2/30.1, `gvardiol_v3` 29.9/23.6/27.0,
  `gvardiol_v4` 30.0/26.1/29.3, `salah_v19` 37.6/30.0/32.3. BN running-stat drift after training (mean rel. change of
  running_mean 0.060–0.079; mean |log var ratio| 0.096–0.107) is the same for real, noise and distilled sets →
  the size of the drift does not explain the distilled deficit.
- (b) BN frozen in eval mode (ImageNet stats, affine still trained): at lr 1e-3 every set collapses to chance (11–19 %)
  — uninformative. At lr 1e-4: `none__real10` 45.5/56.2/37.0 (mean 46.2), `gvardiol_v3` 48.6/45.9/42.5 (mean 45.7);
  at 3e-4: 37.2 vs 36.3. With frozen BN the deficit shrinks from −5.4 to −0.5 (within the ±8-pt seed spread), but the
  distilled set still gains nothing on RN50, whereas it gains +9.5/+17.0 on ConvNeXt-T/Swin-T.
- Read: batch-statistic BN on a 10-image batch makes RN50 a weak, noisy learner in this recipe and accounts for part of
  the deficit (confounded with lr); the rest is that ViT-distilled images carry no ResNet-specific benefit. Panel recipe
  unchanged (host's re-test would train RN50 normally). Script: `$CLAUDE_JOB_DIR/tmp/bn_diag.py`, results
  `outputs/smoke_runs/bn_diag/`.

## 2026-11-06 22:30 — "● Live" tab on the overview page (user request)
- `scripts/build_live_page.py` → `outputs/dataset_overview/live/index.html`, shown in the overview's new "● Live" tab
  (iframe, reloaded on each visit; template + `research_view.js` edited, page rebuilt with `--device cpu`). Content: lane
  status + queue, results table (ViT s0–2 / mean, panel per arch / mean, Δ vs real and noise), and per campaign run a
  curve of sim val acc on unseen heads vs the real (`gvardiol_v3`) and noise (`gvardiol_v11`) controls, all checkpoints,
  and a step slider showing the scored 10 images next to the controls' images at the same step (from `start` = init).
  Images served via symlinks `outputs/dataset_overview/{runs,init_sets}`. Rebuilt by the 10-min status tick.

## 2026-11-06 23:30 — plateau probe (user idea: images lock into a pattern after ~step 100; Brownian / SGLD?)
- Measured on `gvardiol_v11` (noise start): mean |Δpixel| per 50 steps 0.069 (0–50) → 0.013 (750–800); distance from
  step 0 saturates 0.091 (100) → 0.141 (800) → late moves mostly cancel (oscillation). grad_norm does not vanish
  (0.52–0.93, highest late), outer loss flat 3.4 → 3.1 after step 200. Note: the distiller's image lr is cosine-annealed
  0.01 → 0 over --iters, so late steps are small by design (lr ≈ 0.001 at step 800).
- New distiller flags (default off): `--langevin-sigma σ` (N(0, σ²) added to pixels after each Adam step),
  `--kick-every K --kick-sigma s` (perturbation at it % K == 0, incl. 0), `--noise-seed`. Smoke (3 it,
  outputs/smoke_runs/plateau_flags): kicks applied at 0 and 2, runs clean.
- Queued at the front (after the noise control), all continuing `gvardiol_v3`'s final 20 images for 200 steps with a
  fresh lr cosine 0.01 → 0 and eps 1e-8: `hpool16k2__cont-real20__it200` (= warm restart), `…-sgld005`, `…-kick08`.
  Compare vs `gvardiol_v3` itself (ViT 59.16 / panel 54.48).
- Bug fixed in the queue: rotating stage-2 lines started from `<stage1>/images` (the nested 10, not class-major
  20 → load error); now `<stage1>/full_set/images`.

## 2026-11-06 23:55 — plateau arms pushed up (user: "want this done asap")
- Distiller: `--langevin-sigma` now SGLD-scaled, σ_t = σ·sqrt(lr_t/--lr) (noise anneals with the cosine lr; the
  three probe lines keep their names, their σ now follows that schedule too). New `--lr-restarts N`
  (CosineAnnealingWarmRestarts, T_0 = iters/N; default 1 = unchanged). Smoke (outputs/smoke_runs/plateau_flags, 4 it,
  restarts 2 + kick-every 2 + σ 0.005): lr 0.01→0.005→restart, kicks at 0 and 2, σ_t logged. `--param lowres` smoke
  with the hpool16k2 recipe clean (outputs/smoke_runs/plateau_lowres).
- Queue now: noise control (running) → 3 probes (200-it continuations of gvardiol_v3, ~03:30) → 4 full 1000-it arms
  from real20: `hpool16k2__real20__sgld005`, `__wr4`, `__wr4-kick08`, `__lowres32` (~19:30 Sat) → cov-gauss20 …
  Control for all: `hpool16k2__real20` (gvardiol_v3, ViT 59.16 / panel 54.48). Single distillation seed → anything
  within ~2 points gets a replicate before a call.

## 2026-11-07 00:10 — noise control finished: `hpool16k2__noise-gauss20` (= `gvardiol_v11`)
- Same recipe as `gvardiol_v3` (hpool16k2, 1000 it), start = 20 Gaussian-noise images instead of 20 real ones.
- ViT seeds 0/1/2: 52.00 / 55.46 / 58.35, mean **55.27** vs real start 59.16 (**−3.89**). Step-500 probe 53.83
  (51.09 / 54.22 / 56.17). Context only: seed 42 49.06; full 20-image set (seed 42) 51.48.
- Simulated unseen-head curve tracked ~2–3.8 points under the real start from step ~550 on; it plateaued ~55–56.6.
- So the real start is worth ~4 ViT points with this recipe; this is the gap the class-free inits (coverage, rotating,
  head-agnostic) have to close. Panel (RN50 / ConvNeXt / Swin) running now; appended to sets.tsv by hand.

## 2026-11-07 00:25 — screening budget: 500 iterations (user decision)
- Question (user): can we decide faster than 1000 iterations, e.g. from the trend / a second derivative?
- Evidence on the existing 1000-it head-pool runs: the ranking at step 500 already matches the final ViT ranking within
  noise, and the paired gap to the control is stable from step 250; the level still rises +0.7 … +2.9 after 500.
  Second derivative rejected (checkpoint noise ±0.7 > late gains ~0.3 per 50 steps).
- Change: init/recipe arms renamed `…__it500` and run 500 iterations (full cosine to 500), against the new control
  `hpool16k2__real20__it500` (queued before them). Plateau arms and rotating stage-1 keep their length. Step-500 probe
  evals removed from all queued lines. Backup `outputs/queue/pending_before_it500_2026-11-07.tsv`.
- 00:35 follow-up (user: "can't we cut at 500? do what it needs"): plateau arms and rotating stage-1 also cut to 500
  iterations (plateau arms renamed `hpool16k2__real20__it500-*`, restart/kick period 125); added noise control
  `hpool16k2__noise-gauss20__it500`; queue order probes → real500 → plateau ×4 → noise500 → init/recipe arms.
  `scripts/build_live_page.py`: per-run controls (it500 runs vs the it500 controls, falling back to gvardiol_v3/v11).
- 00:20 panel for `gvardiol_v11` (noise start): RN50 29.4 / ConvNeXt-T 61.3 / Swin-T 62.1, mean **50.91** vs real start
  54.48 (−3.57; RN50 +2.6, ConvNeXt −6.1, Swin −7.1). Noise start loses on both yardstick numbers by ~3.6–3.9.

## 2026-11-07 01:00 — plateau probe 1 finished: `hpool16k2__cont-real20__it200` (lr restart only)
- 200 more iterations from `gvardiol_v3`'s final 20 images, Adam lr back to 0.01 (cosine → 0), ε 1e-8 from step 0.
- Sim (unseen heads, mean s0–2): 59.80 (start) → 51.29 (50) → 51.65 → 52.65 → 53.42 (200).
- ViT seeds 0/1/2: 47.93 / 53.41 / 55.75, mean **52.36** vs the set it started from 59.16 (**−6.80**); below the noise
  start too (55.27). Panel queued.
- Reading: a full-size restart (0.01 per pixel per step at ε = 1e-8) throws the set out of its basin and 200 steps of
  re-annealing do not bring it back. It does not say small perturbations are useless — it is the control for probes 2–3
  (same restart + SGLD / + kick), which carry the same jolt. Relevant to the queued `it500-wr4*` arms: restarts back to
  the full 0.01 may cost more than they explore; a lower restart peak would be the next formulation if they lose.
- 01:10 panel for probe 1: RN50 26.2 / ConvNeXt-T 58.9 / Swin-T 57.0, mean **47.38** (−7.10 vs real start; ≈ undistilled none__real10 47.46).

## 2026-11-07 01:50 — plateau probe 2 finished: `hpool16k2__cont-real20__it200-sgld005` (restart + SGLD)
- Same as probe 1 plus N(0, σ_t²) on the pixels after every step, σ_t = 0.005·sqrt(lr_t/0.01) (logged 0.0048 early).
- Sim: 59.80 → 50.91 (50) → 49.45 → 50.63 → 49.47 (200); probe 1 at the same steps 51.29 / 51.65 / 52.65 / 53.42.
- ViT seeds 0/1/2: 45.51 / 51.01 / 53.23, mean **49.92** — −2.44 vs probe 1 (its direct control), −9.24 vs the start set.
- Reading: on top of a full restart, Langevin noise of this size adds damage, not exploration; noise at ~half the Adam
  step size is not averaged out by 200 steps. Single seed, and confounded by the restart jolt; the queued
  `hpool16k2__real20__it500-sgld005` tests SGLD from the start of a normal run (no restart) and is the cleaner read.
  Next formulation if that also loses: σ an order smaller (0.0005) or noise only in the first half.
- 02:00 panel for probe 2: RN50 20.0 / ConvNeXt-T 54.7 / Swin-T 56.4, mean **43.70** (−3.68 vs probe 1, −10.78 vs real start; below undistilled 47.46). RN50 hit hardest.

## 2026-11-07 02:40 — plateau probe 3 finished: `hpool16k2__cont-real20__it200-kick08` (restart + one kick)
- Sim: 59.80 → 49.78 (50) → 50.90 → 51.98 → 52.54 (200). ViT seeds 0/1/2: 48.27 / 51.26 / 53.31, mean **50.95**
  (−1.41 vs probe 1, −8.21 vs the start set).
- Probe summary (all 200-it continuations of `gvardiol_v3`, lr back to 0.01): restart 52.36 · + SGLD 49.92 ·
  + kick 50.95, vs 59.16 for the untouched set. Every perturbation of a converged set at full step size loses; the
  extra noise/kick ranks below the bare restart. Single seed, 200 it; this answers "perturb a finished set", not
  "keep the set moving from the start" — that is the queued `hpool16k2__real20__it500-{sgld005,wr4,wr4-kick08,lowres32}`
  vs `hpool16k2__real20__it500`. Next formulations if those also lose: restart peak 0.001–0.003, σ ≤ 0.0005.
- 02:50 panel for probe 3: RN50 22.8 / ConvNeXt-T 58.4 / Swin-T 63.7, mean **48.30** (+0.92 vs probe 1 on the panel, −1.41 on ViT — within noise of the restart; −6.18 vs real start).

## 2026-11-07 04:40 — 500-iteration real control finished: `hpool16k2__real20__it500`
- `gvardiol_v3` recipe and start, `--iters 500` (cosine lr and ε fully annealed by 500), no step-500 probe.
- Sim (unseen heads, mean s0–2) tracked `gvardiol_v3` within ±1 at every checkpoint; 57.64 at step 500.
- ViT seeds 0/1/2: 52.59 / 56.10 / 58.05, mean **55.58** — 3.58 below the 1000-it real start (59.16) and level with the
  1000-it noise start (55.27). So the second 500 iterations are worth ~3.6 ViT points at this recipe: halving the
  budget lowers the level noticeably, which is why every `__it500` arm is read only against this control (and the
  coming `hpool16k2__noise-gauss20__it500`), never against the 1000-it table. Sim overstated ViT by 2.1 here vs ~0.9
  for gvardiol_v3. Panel running.
- 04:50 panel for `hpool16k2__real20__it500`: RN50 30.5 / ConvNeXt-T 62.0 / Swin-T 64.5, mean **52.34** (−2.14 vs 1000-it real; RN50 +3.7, transformers/ConvNeXt −5). it500 bar: ViT 55.58 / panel 52.34.

## 2026-11-07 06:40 — plateau arm finished: `hpool16k2__real20__it500-sgld005` (SGLD from the start, no restart)
- `hpool16k2__real20__it500` + N(0, σ_t²) on the pixels after every step, σ_t = 0.005·sqrt(lr_t/0.01).
- Sim trailed the real500 control at every checkpoint from 50 on (−0.4 … −2.3); 54.75 at 500 vs 57.64.
- ViT seeds 0/1/2: 50.57 / 55.09 / 59.28, mean **54.98** vs control 55.58 (**−0.60**, within the ~±1–2 seed noise;
  wider seed spread 8.7 vs 5.5). Sim overstated the gap (−2.9) — the official 3-seed number is the verdict.
- Reading: SGLD at σ0 = 0.005 neither helps nor clearly hurts at 500 it on ViT; panel pending. Not a win (needs ≥ +2).
  Next formulation if the panel is also flat: smaller σ (0.001) for a longer run, or noise only in the first half.
- 06:50 panel for `it500-sgld005`: RN50 24.2 / ConvNeXt-T 64.8 / Swin-T 62.1, mean **50.40** vs real500 52.34 (**−1.94**; RN50 −6.3, ConvNeXt +2.8, Swin −2.4). Loses on both numbers (−0.60 ViT, −1.94 panel); not a win, borderline on the panel.

## 2026-11-07 08:40 — plateau arm finished: `hpool16k2__real20__it500-wr4` (4 warm restarts)
- `hpool16k2__real20__it500` with `--lr-restarts 4` (cosine 0.01 → 0 every 125 it).
- Sim vs real500 at the same step: +0.5 (50), +1.5 (100), −2.1 (150, after restart 1), −1.3 (200), +0.3 (250), −2.1
  (300, after restart 2), −2.0 (350), −5.8 (400, after restart 3), −7.1 (450), −6.7 (500: 50.97 vs 57.64).
- ViT seeds 0/1/2: 45.26 / 50.74 / 51.16, mean **49.05** vs control 55.58 (**−6.53**). Clear loss.
- Reading: each return to lr 0.01 costs more the more settled the images are (≈ −2 early, ≈ −6 at 375) and the last
  cycle's 125 steps do not recover it — consistent with the 200-it probes (restarting a converged set: −6.8).
  Restart peak 0.01 is too high for this objective. Next formulation, if any: restart peak 0.001–0.003, or
  restarts only in the first half. The queued `it500-wr4-kick08` carries the same restarts (+ kicks) → expect it
  below this run; it still runs as the planned arm (it isolates the kick on top of restarts).
- 08:50 panel for `it500-wr4`: RN50 22.5 / ConvNeXt-T 55.0 / Swin-T 52.5, mean **43.30** vs real500 52.34 (**−9.04**; below undistilled 47.46). Loses on both numbers.

## 2026-11-07 10:25 — Live page: all experiments with descriptions and per-checkpoint image strips (user request)
- `docs/live_run_notes.json` (new): per run "what / result / verdict" text, rendered on the Live tab. Edited by hand
  when a run finishes.
- `scripts/build_live_page.py`: an "All experiments" index (verdict pill + what it changes + link to the card); every
  run card (controls included) shows its note and an "Every checkpoint" table (rows = step, columns = the 10 scored
  images), open by default for non-control runs; the slider/GIF stay. Legend falls back to the run name when a
  control has no alias.

## 2026-11-07 10:40 — queue reordered noise-first + random-init seeds (user)
- User: the recent experiments were all real-start; where are the random-init runs? Correct: every run since
  `gvardiol_v11` started from real images (plateau probes and arms were put on the real start without flagging it).
- New init sets `gaussian_n20_s1_p0`, `gaussian_n20_s2_p0` (`make_init_set.py --dist gaussian --n 20 --seed k`).
- Queue: noise500 control × init seeds 0/1/2 → all noise-start init arms → shuffled-real → real-start recipe arms and
  `real20__it500-lowres32` last (lowres stays real: its 32×32 residual cannot remove per-pixel noise).

## 2026-11-07 10:50 — noise-start queue runs back to 1000 steps (user)
- User: runs that oscillate more should run 1000 steps; chose "all queued noise-start runs".
- 13 noise-start / label-free lines: distill `--iters 500` → `1000`, `__it500` dropped from names (incl. stage-2 init
  paths). The 500-step noise control was removed: at 1000 steps it is `gvardiol_v11` exactly. Pretraining iters
  (coverage 3000, head-agnostic 300) unchanged. Real-start recipe screens stay at 500.

## 2026-11-07 10:40 — `hpool16k2__real20__it500-wr4-kick08` finished (ViT)
- Config: `hpool16k2__real20__it500` + `--lr-restarts 4 --kick-every 125 --kick-sigma 0.08 --noise-seed 0`.
- ViT seeds 0/1/2: 45.11 / 50.10 / 52.05 → mean 49.09. vs real500 control (55.58): −6.49; vs `it500-wr4` (49.05):
  +0.04. Sim curve ran 2–4 below wr4 between kicks (step 400: 47.31 vs 50.96) but the final cycle closed the gap.
- Reading: kicks add no damage beyond the restarts at the end, and no gain; the restarts themselves cost ~6.5.
  Next formulations (not queued): restart peak 0.001–0.003, kick σ ≤ 0.01, or perturb only in the first half.
- Panel lane relaunched for it (PID 615767). Next in queue: `hpool16k2__noise-gauss20-iseed1` (1000 it, started 10:35).
- 10:50 panel for `it500-wr4-kick08`: RN50 18.7 / ConvNeXt-T 48.0 / Swin-T 54.0 → mean 40.27 (−12.07 vs real500,
  −3.03 vs wr4). Lowest panel of the campaign; kicks hurt cross-architecture transfer more than ViT.

## 2026-11-07 11:20 — Live page: image-motion curves (user: "diff over the images over steps")
- `build_live_page.py::image_motion`: per snapshot, mean |Δpixel| (0–255) of the 10 scored images vs the previous
  snapshot (rescaled to 50 steps) and vs step 0; cached in `snapshots/motion.json`. Each card plots both for the run
  and its controls and states the "settle step" (change < 25 % of its peak from then on).
- Readings (1000-it controls). Real `gvardiol_v3`: change per 50 steps 12.7 (0→50) → 6.8 (50→100) → 4.1 (step 500) →
  0.05 (step 1000); distance from start 14.0 at 100, 18.0 at 300, 19.2 final. Noise `gvardiol_v11`: 17.7 → 13.3 →
  5.5 → 0.05; distance 23.2 / 32.1 / 35.8.
- The drop the user saw is real: change halves between the first and second 50 steps. After that it falls roughly
  with the cosine lr. Distance from start flattens by ~300 while the images keep moving: net 300→1000 displacement
  10.7 (real) / 16.1 (noise) grey levels against a summed path of ~38 / ~55. They wander sideways and partly back and
  forth around a fixed distance from the start, rather than freezing.

## 2026-11-07 12:35 — patch-level image parametrisations (user request), 3 arms queued first
- Distiller (backup `tmp/distiller_before_param.py`): `--param pyramid` (+`--pyr-sizes`, default 4 8 16 32 64; image =
  clamp(init + Σ bilinear-up(δ_k))), `--param dct` (+`--dct-keep K`; image = clamp(Mᵀ(DCT(init) + pad(δ))M), orthonormal
  DCT-II, checked M Mᵀ = I to 2e-6), `--grad-blur σ` (separable Gaussian on the pixel gradient before Adam; pixels only).
  Grad norm now sums over all parameter tensors. `--sigreg-weight` refused for pyramid/dct.
- Smoke (outputs/smoke_runs/param_{pixels,pyr,dct,dct16,gblur}, 4 it, noise s0, outer batch 64): all run clean.
  Change after 4 steps, mean |Δ| grey levels / share that survives 4×4 patch averaging: pixels 3.35 / 33 %;
  pyramid 9.15 / 87 %; gblur2 3.39 / 80 %; full DCT 2.82 / 26 % (moves mostly fine detail → not queued);
  dct16 0.71 / 84 % at lr 0.01 → queued at lr 0.04 to match the pixel step size.
- Queue (front): `hpool16k2__noise-gauss20__pyr`, `…__gblur2`, `…__dct16-lr4x` (1000 it, init gaussian_n20_s0),
  then iseed2 and the rest. Live page compares them to gvardiol_v3 / v11 automatically.

## 2026-11-07 14:40 — `hpool16k2__noise-gauss20-iseed1` finished (ViT); `__pyr` started
- Noise start drawn with seed 1 (gaussian_n20_s1_p0), otherwise = gvardiol_v11. ViT seeds 0/1/2: 51.60 / 55.68 /
  58.20 → mean 55.16 (seed-0 init: 55.27, Δ −0.11; vs real gvardiol_v3: −4.00). Sim curve within ±1.1 of seed 0 at all
  21 checkpoints, final 950-step 56.75 vs 56.62. First read: the Gaussian init draw is not a meaningful noise source;
  iseed2 will give the 3-point spread. Panel relaunched for it.
- `hpool16k2__noise-gauss20__pyr` started 14:33: config param = pyramid, sizes 4/8/16/32/64, step 22, grad norm 1.10,
  12.9 s/step (≈ pixel runs), no errors.
- 14:50 panel for `noise-gauss20-iseed1`: RN50 33.7 / ConvNeXt-T 61.4 / Swin-T 60.9 → 52.01 (seed-0 init 50.91: +1.10,
  mostly RN50 +4.3). Two init seeds: ViT 55.27 / 55.16, panel 50.91 / 52.01.
- 14:50 `__pyr` step 50: sim 44.23 vs 32.27 for gvardiol_v11 at step 50 (+12.0); images moved 44.1 grey levels in the
  first 50 steps (pixels: 17.7).

## 2026-11-07 17:20 — VGG diagnostic: is the ResNet-50 gap batch norm or the classic-CNN stem? (user)
- `eval_cross_arch.py` gains `vgg16` / `vgg16_bn` (diagnostic only, not in the panel). Same baseline.py recipe.
  lr chosen on `none__real10` only (sweep 1e-5…1e-3, seeds 0–2, `outputs/smoke_runs/vgg_diag/lrsweep_*`):
  vgg16 3e-4 = 49.36 (1e-4: 49.28), vgg16_bn 3e-4 = 48.59. Scores in `outputs/smoke_runs/vgg_diag/main/`.
- Mean over seeds 0–2 (Δ vs undistilled `none__real10`):
  | set | VGG-16 (no norm) | VGG-16-BN | RN50 | ConvNeXt-T | Swin-T |
  | none__real10 | 49.36 | 48.59 | 32.23 | 57.89 | 52.25 |
  | gvardiol_v3 (real start) | 33.70 (−15.7) | 46.84 (−1.8) | 26.81 (−5.4) | 67.42 (+9.5) | 69.21 (+17.0) |
  | gvardiol_v11 (noise s0) | 24.74 (−24.6) | 34.58 (−14.0) | 29.40 (−2.8) | 61.28 (+3.4) | 62.06 (+9.8) |
  | noise-gauss20-iseed1 | 28.30 (−21.1) | 33.14 (−15.5) | 33.70 (+1.5) | 61.42 (+3.5) | 60.92 (+8.7) |
- Read: VGG-16 has no batch norm and is hurt the most, so batch norm is not the cause; the BN variant is hurt less.
  Both classic small-filter CNNs lose versus 10 undistilled real images while the patchify-stem / LayerNorm nets
  (ConvNeXt, Swin) gain. Supports the user's stem hypothesis: ViT-distilled images do not carry what a classic CNN
  stem uses, and noise starts are worse for it. Seed spread is large (VGG-16 on v3: 19.7–43.2), so treat the sizes
  as rough; the sign is consistent across 3 distilled sets. Pyramid set to be added when it finishes.

## 2026-11-07 18:35 — findings register for the paper (user request)
- New `docs/RESEARCH_FINDINGS.md`: F1 stem gap (classic-CNN evaluators do not gain from ViT-distilled images, BN not
  the cause), F2 noise-init draw irrelevant (tentative), F3 pixels wander but do not freeze, F4 restarts/kicks cost
  more than they explore, F5 more/coherent movement does not raise the simulated score (tentative). CLAUDE.md
  "Research goal" now points to it; plan Results section links it.

## 2026-11-07 18:55 — early-step lock-in: metric (F6) + two fixes queued (user)
- Metric in RESEARCH_FINDINGS F6: cos(x_t − x_0, x_T − x_0) and projected share of the final change. Pixels: share
  0.41–0.42 at step 100, 0.62–0.65 at 200; pyramid 0.67 at 100.
- Distiller (backup tmp/distiller_before_warmup.py): `--warmup W` (LinearLR from lr/W, then cosine over iters − W;
  single cycle only), `--optim radam`, `--pyr-fine-start S --pyr-coarse-max 8` (pyramid levels > 8 get grad = None
  before S, so Adam skips them and their state starts at unfreeze). Smoke `outputs/smoke_runs/early_{wu,radam,c2f}`
  (6 it): clean; lr ramps 1/3 → 1 over 3 steps; fine levels frozen for steps 0–2.
- Queued at the front (after the running `__gblur2`): `hpool16k2__noise-gauss20__wu200`,
  `hpool16k2__noise-gauss20__pyr-c2f150` (1000 it, noise s0). Backup `pending_before_early_arms_2026-11-07.tsv`.

## 2026-11-07 18:50 — `hpool16k2__noise-gauss20__pyr` finished (ViT)
- ViT seeds 0/1/2: 53.21 / 55.58 / 57.09 → 55.29; vs gvardiol_v11 (pixels, same start) +0.02; vs real −3.87.
  Same final score despite 2.5× more movement and +12 sim at step 50 (F5). Panel relaunched; VGG diagnostic queued
  behind it. `__gblur2` running (step 28, clean).
- 18:55 VGG diagnostic for `__pyr` (lr 3e-4): VGG-16 32.2 / 24.6 / 30.1 → 28.95 (gvardiol_v11 24.74, +4.2);
  VGG-16-BN 44.1 / 30.5 / 37.7 → 37.46 (34.58, +2.9). Inside the init-seed spread seen on noise starts (iseed1:
  28.30 / 33.14), so not a demonstrated stem fix; still −20 / −11 vs undistilled real.
- 19:00 `__pyr` panel done: RN50 33.4 / ConvNeXt 57.7 / Swin 60.5 → 50.53 (vs gvardiol_v11 −0.38, vs real −3.95).
  Results row filled; F5 updated.

## 2026-11-07 22:40 — `hpool16k2__noise-gauss20__gblur2` finished (ViT)
- ViT seeds 0/1/2: 48.07 / 51.56 / 48.91 → 49.51; vs gvardiol_v11 −5.76, vs real −9.65. Sim curve −6 at step 100,
  plateau ~50 from step 450 (pixels kept climbing to ~56). Blurring the gradient (σ 2) with unchanged Adam/lr slows
  and caps the fit; the pyramid reparametrisation did not. Panel relaunched. F5 updated. Next: `__wu200`.
- 22:50 `__gblur2` panel: RN50 20.6 / ConvNeXt 54.1 / Swin 51.4 → 42.06 (vs gvardiol_v11 −8.85, vs real −12.42). Worse on
  every evaluator incl. RN50, so smoother gradients do not help classic CNNs (F1/F5). `__wu200` at step 58, clean.

## 2026-11-07 23:45 — memory graph stage 0 + gradient accumulation queued (user)
- Distiller (backup tmp/distiller_before_graph.py): `--state-every`, `--stop-at`, `--resume-state`, `--accum/--accum-until`.
  Watcher stops at `stop_at` (backup tmp/watch_before_stopat.py). Smoke `outputs/smoke_runs/graph_{a,b,c,d}` (8 it):
  resume from it_0004 reproduces the straight run exactly (max |Δpixel| 0); stop-at keeps the 8-step schedule; accum 2
  doubles step time (≈ 36 vs 18 s).
- Queued after `__pyr-c2f150` (backup `pending_before_graph_2026-11-07.tsv`): `__br-s{2..5}` (stage 0, 100 steps,
  heads 0–2 + 1016–1031) and `__acc4u100`. New `scripts/analyze_branches.py`. Stage-1 rule in the plan.
- 23:40 Incident: my graph smoke runs (23:25–23:35, ~14 GB) shared the GPU with `__wu200`; its watcher's step-250
  official (seed-42) eval hit CUDA OOM and the watcher exited. Training unaffected. Watcher restarted by hand (resumes
  from official.jsonl; step-250 official point lost, context only). Lesson: no GPU smoke runs while a run + watcher are
  live unless memory is checked first.

## 2026-11-08 02:45 — `hpool16k2__noise-gauss20__wu200` finished (ViT)
- ViT 51.75 / 54.89 / 58.30 → 54.98; vs gvardiol_v11 −0.29 (tie), vs real −4.18. Lock-in metric (F6): share of final
  change done by step 100 = 0.10 (vs 0.41 without warmup), by 200 = 0.39 (vs 0.65) — warmup removes early dominance,
  the score is unchanged. Panel relaunched (PID 1861461). `__pyr-c2f150` started cleanly (fine levels frozen, step 28).
- 02:50 `__wu200` panel: RN50 33.1 / ConvNeXt 57.4 / Swin 61.7 → 50.73 (vs gvardiol_v11 −0.18). Tie on both yardsticks.

## 2026-11-08 06:30 — `hpool16k2__noise-gauss20__pyr-c2f150` finished (ViT)
- ViT 52.47 / 54.72 / 57.63 → 54.94; vs gvardiol_v11 −0.33, vs __pyr −0.35, vs real −4.22: tie. Coarse-only phase (4/8
  grids, steps < 150) reached sim 26; after unfreeze it caught up by step 300. Second early-step formulation that ties
  (with __wu200). Panel relaunched. Stage-0 branch `__br-s2` started 06:25.
- 06:40 `__pyr-c2f150` panel: RN50 32.0 / ConvNeXt 55.6 / Swin 62.8 → 50.15 (vs gvardiol_v11 −0.76). Tie on both.

## 2026-11-08 08:25 — 90° rotation arms (user)
- New distiller flags `--rot90-every N` (rotate all pixel images 90° before updates N-1, 2N-1, …) and
  `--rot90-adam {rotate,keep}`. Backup `tmp/distiller_before_rot90.py`. CPU check: with Adam rotated the trajectory equals
  a never-rotated run whose loss sees rot90 of the image (max |Δ| 0); `keep` differs (0.12). No GPU smoke yet (branch
  `__br-s5` live).
- Queued after `__acc4u100`: `hpool16k2__noise-gauss20__rot90e5` and `__rot90e5-adamkeep` (backup
  `outputs/queue/pending_before_rot90_2026-11-08.tsv`).
- 08:20 user: rot90 arms moved to the front of the queue (start after `__br-s5`, ~08:35), `__acc4u100` behind them. First 10 steps checked live instead of a GPU smoke.

## 2026-11-08 08:40 — memory graph stage 0 result; tilted outer sampling arms (user)
- Branches `br-s2…s5` (same noise start, outer seeds 2–5, 100 steps): heads 0–2 44.61 / 44.59 / 44.60 / 44.71; select
  spread 1.64, confirm spread 1.68, selected `br-s2` ≠ confirm-top `br-s5` → stage-1 rule not met, nothing queued.
  Displacements between branches: cos 0.31 at step 100, relative distance 1.18. Different patterns, same quality →
  F6 updated (`docs/RESEARCH_FINDINGS.md`). Summary `outputs/branches/noise-gauss20_stage0/summary.json`.
- Gate for hard/easy outer sampling (`tmp/hard_gate.py`, val only, predictions of the 3 evaluator seeds' best.pt;
  `outputs/smoke_runs/hard_gate/summary.json`): val agreement bands < 0.5 / 0.5–0.9 / 1.0 = 13 / 25 / 62 % of val.
  `gvardiol_v11` acc 26.6 / 46.5 / 64.8 per band, share of errors 0.21 / 0.30 / 0.49; `gvardiol_v3` 28.4 / 47.5 / 70.2,
  0.23 / 0.32 / 0.45. Half the errors are on clear (agreement 1) images → room for both arms. Overall 55.24 / 59.07
  reproduces the ViT means (eval path checked).
- New `--outer-sampling tilt --tilt {hard,easy} --tilt-power γ --tilt-mix ε` (class shares kept exactly, loss not
  re-weighted). Backup `tmp/distiller_before_tilt.py`. Strength matched: hard (γ 1, ε 0.5) P(agree = 1) 0.62 → 0.45,
  P(agree < 0.5) 0.10 → 0.21; easy (γ 8, ε 0.25) 0.62 → 0.79, 0.10 → 0.03.
- Queued after `__rot90e5-adamkeep`: `hpool16k2__noise-gauss20__tilt-hard`, `__tilt-easy8` (backup
  `outputs/queue/pending_before_tilt_2026-11-08.tsv`). `__rot90e5` started 08:34.

## 2026-11-08 08:58 — unseen-augmentation evaluators; inner CutMix arm (user)
- `scripts/eval_cross_arch.py --augs {baseline,rot90,color,cutmix}` (backup `tmp/eval_cross_arch_before_aug.py`); panel
  lane runs ViT-B/16 × {rot90, color, cutmix} × seeds 0–2 for every set after the main panel (`run_panel.sh`, backup
  `tmp/run_panel_before_aug.sh`). ~28 s per cell, ~4 min per set. Smoke `outputs/smoke_runs/aug_eval/none__real10`:
  44.4 / 42.3 / 32.1 (seed 0). Panel lane relaunched 08:58 (PID 2357320).
- `src/landcover/dd2018.py`: `sample_cutmix` + `mix` through batch_loss_terms / batch_grad / train_forward /
  train_backward (backup `tmp/dd2018_before_cutmix.py`). Distiller `--inner-cutmix P` (training unrolls only, own RNG).
  CPU check `tmp/cutmix_grad_test.py`: train_backward = direct autograd (rel. err 0.0 with CutMix, 1.5e-8 without).
- Queued `hpool16k2__noise-gauss20__icutmix05` after `__tilt-easy8` (backup `pending_before_cutmix_2026-11-08.tsv`).
- 09:20 user: real same-class CutMix in the objective. Distiller `--outer-cutmix-sc P` (backup
  `tmp/distiller_before_ocutmix.py`): per outer step, each real image with probability P gets a box from a same-class
  train image (own RNG `omix`); all outer views (main, nested, worst-branch, single-run paths) read it via `real01`.
  CPU logic check `tmp/ocutmix_test.py`: partners same class, 53 % of images mixed at P 0.5, mean pasted area 0.32
  (border clipping), box/outside pixels exact, chunk offsets exact. Logs `ocutmix_area`. Queued
  `hpool16k2__noise-gauss20__ocutmix-sc05` after `__icutmix05` (backup `pending_before_ocutmix_2026-11-08.tsv`).
- 09:25 user: "If any succeed we should modify next in queue as well". Stacking rule written into the plan (section
  "Stacking rule"): a win (≥ 2.0 on ViT, panel or unseen-aug mean, no loss > 1.3 on another) is added to every compatible
  queued arm not yet started; the winner becomes their control.
- 09:50 unseen-aug controls: gvardiol_v11 rot90/colour/CutMix 52.7 / 53.1 / 41.4 → 49.08; gvardiol_v3 56.0 / 56.0 / 44.6 → 52.19; none__real10 46.2 / 43.4 / 40.4 → 43.34.
- 10:00 user: CutMix arms first. Queue order now `__icutmix05`, `__ocutmix-sc05`, `__rot90e5-adamkeep`, `__tilt-hard`, `__tilt-easy8`, then the rest (backup `pending_before_cutmix_first_2026-11-08.tsv`).
- 10:15 user: stop `__rot90e5` at step 500, run `__rot90e5-adamkeep` next, then CutMix. Helper `tmp/stop_rot90_at500.sh`
  (background) waits for the step-500 snapshot, kills the distiller by PID 2328192 (runner then stops its watcher and
  pops the next line), scores the step-500 set like `gvardiol_v11/probe500` (eval_set.py + baseline.py seeds 0–2 →
  `<run>/probe500/`), and registers `gvardiol_v11@500` and `hpool16k2__noise-gauss20__rot90e5@500` for the panel and
  the unseen-augmentation evaluators. `__rot90e5-adamkeep` now first, with `--stop-at 500` (same 1000-step schedule,
  stops at 500 → like-for-like with both @500 sets); backup `pending_before_adamkeep_first_2026-11-08.tsv`.
- 10:45 Augmented panel complete: 22 sets × 9 cells, no errors. GPU smoke of the new flags (tilt, inner CutMix,
  outer same-class CutMix) next to the live run failed on memory even capped at 8 GB (`set_per_process_memory_fraction`;
  the cap protected `__rot90e5`, which kept training). Moved to the queue instead: `smoke__newflags` is now the first
  line (runs in the GPU gap after `__rot90e5` stops, ~2 min; script `outputs/smoke_runs/newflags/smoke_newflags.py`,
  outputs `outputs/smoke_runs/newflags/{a,b}`; writes an empty config.json so the runner's watcher exits).
  Backup `pending_before_smoke_2026-11-08.tsv`. Checked before `__icutmix05` starts (~13:45).

## 2026-11-08 11:30 — `__rot90e5` stopped at 500; @500 ViT
- Stopped by the helper at 11:26 (exit 143, as intended); the runner moved on to `smoke__newflags`.
- ViT @500 (step-500 set, baseline.py seeds 0–2): 51.09 / 54.64 / 57.14 → **54.29**; `gvardiol_v11@500` 51.09 / 54.22 /
  56.17 → 53.83: **+0.46, tie**. Sim score caught up from −2.2 (step 100) to level from step 300 (53.54 vs 53.35 at 400).
- Both @500 sets registered; panel lane relaunched (PID 2576202) for RN50/ConvNeXt/Swin and the rot90/colour/CutMix ViTs.
- Smoke `smoke__newflags` part a (tilt hard + inner + outer CutMix) running cleanly: outer_loss 7.3 → 6.3, finite grads,
  `ocutmix_area` 0.11–0.19 of all outer pixels (expected ≈ 0.5 × 0.32 = 0.16), 8.7 GB.
- 11:40 `smoke__newflags` passed (exit 0): part a (tilt hard + inner + outer CutMix) and part b (tilt easy γ 8, mix 0.25: P(agree = 1) 0.794, P(< 0.5) 0.033) ran 6 steps each, outer loss falling (a 7.28 → 6.28, b → 5.80), 8.7 GB. `__rot90e5-adamkeep` started 11:35, first rotation logged at step 4. Panel @500: `gvardiol_v11@500` RN50 28.1 / ConvNeXt 60.1 / Swin 64.7 → 50.94, aug 50.9 / 51.8 / 40.2 → 47.63; `rot90e5@500` 32.9 / 57.1 / 58.8 → 49.59 (aug pending).
- 11:50 `rot90e5@500` unseen-aug: rot90 / colour / CutMix 54.0 / 52.4 / 40.4 → 48.89 vs `gvardiol_v11@500` 50.9 / 51.8 /
  40.2 → 47.63. Rot90 evaluator per seed 50.0 / 54.8 / 57.1 vs 48.3 / 50.9 / 53.7 (+1.7 / +3.9 / +3.4). Stacking rule:
  no win (ViT +0.46, panel −1.35, aug mean +1.26) → queue unchanged. New finding F7 (tentative) in RESEARCH_FINDINGS.

## 2026-11-08 13:40 — `__rot90e5-adamkeep` done (500 steps)
- ViT seeds 0–2: 46.99 / 50.81 / 51.21 → **49.67**; vs `gvardiol_v11@500` 53.83 (**−4.16**), vs `rot90e5@500` 54.29 (−4.62).
  Sim at 500: 50.82 vs 55.42 (v11) / 54.93 (rot90e5). Behind from step 50 (25.1 vs 32.3) and never closed below ~3.7.
- Reading: rotating the pixels without rotating Adam's first/second moments leaves momentum pointing in the old frame;
  every rotation is followed by updates partly undoing it. Rotating the state is what makes rot90 a pure frame change (F7).
- Panel lane relaunched for this set. Runner moved to `__icutmix05` (13:36).
- 13:50 `adamkeep` panel: RN50 24.6 / ConvNeXt 52.1 / Swin 54.9 → 43.85 (−7.09 vs v11@500); unseen-aug rot90 / colour / CutMix 50.7 / 48.3 / 36.5 → 45.17 (−2.46). Worse on every evaluator, including the rot90 one.

## 2026-11-08 17:40 — `__icutmix05` done (1000 steps)
- ViT seeds 0–2: 50.42 / 54.91 / 56.27 → **53.87** vs `gvardiol_v11` 52.00 / 55.46 / 58.35 → 55.27 (**−1.40**; lower on all 3).
  Sim lagged v11 by 2–3 from step 100 to 1000 (54.10 vs 56.62 at 950). Note: no step-500 probe for queue runs (earlier
  status said there would be — wrong); the comparison is final vs final.
- Panel lane relaunched (main panel + rot90/colour/CutMix ViTs). Verdict waits on panel and the CutMix-evaluator column.
- Runner started `__ocutmix-sc05` 17:33.
- 17:50 `icutmix05` panel: RN50 32.7 / ConvNeXt 58.4 / Swin 54.5 → 48.56 vs v11 50.91 (−2.35). Unseen-aug rot90 / colour /
  CutMix 50.7 / 51.9 / 44.2 → 48.94 vs 49.08. CutMix evaluator per seed 38.0 / 43.9 / 50.7 vs 38.4 / 41.5 / 44.3 (+2.8 mean,
  but seed 0 −0.4: spread is large). Stacking rule: no win → queue unchanged. Pattern matches F7: training under a
  transform buys robustness to that transform in the evaluator and costs elsewhere (Swin −7.6).

## 2026-11-08 21:30 — `__ocutmix-sc05` done (1000 steps)
- ViT seeds 0–2: 49.68 / 53.83 / 55.58 → **53.03** vs `gvardiol_v11` 55.27 (**−2.24**, lower on every seed). Sim tracked
  v11 within 1–2 for most of the run (best −0.35 at 800) but ended 54.09 vs 56.71. Sim ≠ ViT ranking here: it beat
  `icutmix05` on sim at most checkpoints yet ends 0.84 below it on ViT.
- `ocutmix_area` logged throughout (≈0.15–0.17). Panel lane relaunched. Runner started `__tilt-hard` 21:29.
- 21:40 `ocutmix-sc05` panel: RN50 26.5 / ConvNeXt 53.8 / Swin 57.8 → 46.01 (−4.90 vs v11); unseen-aug 50.3 / 51.5 / 40.5 → 47.43 (−1.65). Worse everywhere, including the CutMix evaluator. Stacking rule: no win. F7 updated.
- 22:15 User: keep the pyramid idea in mind (parked, not dead). Added to the plan's "Later arms" with the untested parts (matched lr, real start, 2nd seed, level sets); first run on revisit = pyramid + matched lr on real20.
- 22:25 Added the token-pyramid (VAR / TiTok / FlexTok) notes to the parked pyramid entry, and a new planning section "Latent / feature-map-level distillation" (user idea): prior work GLaD, H-GLaD, LD3M, D4M, HaBa, IDC, FreD; cheapest version = SD-VAE latents 4×8×8; checkpoint provenance to verify. Not queued.
- 22:30 Latent-distillation idea moved to its own backlog file docs/NEXT_STEPS_latent_distillation.md (user: queue later if experiments run dry); plan keeps a pointer.

## 2026-11-08 22:45 — stopped for the night (user: shutdown)
- Stopped by PID: runner 3515167, `__tilt-hard` distiller (3363192/93/99) at step ~300 of 1000, its watcher
  (3363191/98). Panel lane was idle. GPU back to 1.6 GB (desktop only). No state file (run had no `--state-every`), so
  `__tilt-hard` restarts from step 0: re-inserted as line 1 of `pending.tsv` (19 lines; backup
  `pending_before_shutdown_2026-11-08.tsv`); partial dir kept as `outputs/runs/_aborted_hpool16k2__noise-gauss20__tilt-hard_step300`
  (sim at 250: 50.69 vs v11 52.24).
- Status cron deleted. Resume tomorrow: `nohup scripts/run_queue.sh >> outputs/queue/runner.log 2>&1 &`, then
  re-create the 10-min status loop.
- 07:22 2026-11-09: resumed (user). Runner restarted (PID 12649), `__tilt-hard` restarting from step 0; overview server restarted; 10-min status cron re-created.
- 07:25 The re-queued `__tilt-hard` line (rebuilt from history.tsv, which splits the command across two lines) had an unbalanced quote and failed instantly; the runner went on to `__tilt-easy8` (running, left alone). Correct line restored from `pending_before_smoke_2026-11-08.tsv` as line 1 of pending.tsv (syntax-checked with bash -n; backup `pending_before_tiltfix_2026-11-09.tsv`). Empty failed run dir removed. Lesson: never rebuild queue lines from history.tsv; take them from a pending backup.
- 10:44 Queue reordered (user): init runs moved up to right after `__tilt-hard`: `cov-gauss20`, `noise-gauss20-iseed2`, `hagn-gauss20`; rest unchanged in order (stage-1 → rotating pairs kept adjacent). Backup `pending_before_initfirst_2026-11-09.tsv`.
- 11:20 2026-11-09 — `hpool16k2__noise-gauss20__tilt-easy8` finished (11:14). ViT seeds 0–2: 51.38 / 55.83 / 59.36 → 55.52 vs control `gvardiol_v11` 52.00 / 55.46 / 58.35 → 55.27 (+0.25, within seed noise; 2 of 3 seeds up). Sim val acc (unseen heads) tracked v11 within ±1 the whole run (56.21 vs 56.71 at step 1000). Not a win on ViT; panel + unseen-aug pending (panel lane relaunched 11:18). `__tilt-hard` started 11:14, tilt printout identical to the aborted run (P(a<0.5) 0.212, P(a=1) 0.445), no traceback.
- 11:30 2026-11-09 — panel for `__tilt-easy8` done (11:25). Panel 35.3 / 61.1 / 61.1 → 52.52 vs v11 50.91 (+1.61); unseen-aug 53.5 / 52.7 / 42.3 → 49.49 vs 49.08 (+0.41); ViT +0.25. First noise-init arm ahead of `gvardiol_v11` on all three numbers, but below the +2 win bar. Panel gain comes entirely from RN50 (+5.9, 2 of 3 seeds clearly up; RN50 is the noisiest panel member), ConvNeXt −0.2, Swin −1.0. Reading: dropping disputed images from the outer batch helps the weakest (CNN) evaluator most. Next informative check would be a second seed of this arm (not queued; user's call). `__tilt-hard` training (step ~40), ViT ~15:00.
- 15:20 2026-11-09 — `hpool16k2__noise-gauss20__tilt-hard` finished (15:10). ViT seeds 0–2: 51.53 / 55.31 / 57.33 → 54.72 vs `gvardiol_v11` 55.27 (−0.55, all 3 seeds slightly down) and vs `tilt-easy8` 55.52. Sim lagged −4 at step 150, level from step 300, 55.51 vs 56.71 at step 1000. Panel relaunched 15:18. `cov-gauss20` started 15:10: coverage pre-train running (3000 iters, ~10 min), new code path starts cleanly (no traceback, loss logged).
- 15:30 2026-11-09 — panel for `__tilt-hard` done: 30.0 / 56.5 / 59.8 → 48.78 vs v11 50.91 (−2.13, beyond the −1.3 loss bar); aug 52.0 / 52.7 / 40.8 → 48.52 (−0.56). Clean contrast with `__tilt-easy8` (+1.61 panel, +0.41 aug): weighting the outer batch toward images the heads agree on helps transfer slightly; toward disputed images hurts ConvNeXt (−4.8) and Swin (−2.3). Single seed each. `cov-gauss20` distillation started 15:24; coverage pre-train ended cleanly (3000 iters, loss 5.11 → 1.20, mean_cos 0.98 → 0.03); sim at step 0 already 31.4 (noise init 11.3).
- 15:24–19:00 2026-11-09 — `hpool16k2__cov-gauss20` (coverage-pretrained Gaussian init, first init arm) training. Sim (unseen heads) vs `gvardiol_v11`: step 0 31.4 vs 11.3, step 50 46.3 vs 32.3 (+14), step 100 48.1 vs 44.5, step 150 50.3 vs 49.9; from step 150 on within ±1.6 of v11 (step 900 55.05 vs 56.44). Head start from the pre-train washes out by ~150 steps. Image check (user asked, 16:50; grid in the session scratchpad): coverage-init images are already scene-like (textures, field patches, roads, blocks; saturated), but by step 350 the run's images show nearly the same scenes and layouts as `gvardiol_v11` at step 350 (diagonal highway, industrial roofs, field grids, river), with slightly more leftover speckle — distillation overwrites most of the pre-train content. ViT/panel verdict pending (~19:20).
- 19:10 2026-11-09 — findings register: added F8 (outer-batch tilt: easy helps panel +1.61 mostly via RN50, hard hurts −2.13; tentative, one seed each). New `scripts/build_leaderboard.py` → `docs/LEADERBOARD.md` (all panel-scored sets on ViT / panel / unseen-aug with deltas vs `gvardiol_v11` and `gvardiol_v3`; regenerate after each panel). `.gitignore` now whitelists small run records (configs, evaluator histories, panel JSONs, queue files, init-set meta) so experiments are reproducible from git; images, checkpoints and training logs stay ignored. Committed and pushed to `main` at the user's request.
- 19:20 2026-11-09 — `hpool16k2__cov-gauss20` finished (19:15). ViT seeds 0–2: 51.90 / 55.70 / 56.47 → 54.69 vs `gvardiol_v11` 55.27 (−0.58; seed 2 −1.9, others level). Sim 55.14 vs 56.71 at step 1000. The coverage pre-train's early lead (+14 at step 50) left no trace in the final ViT score. Panel relaunched 19:17. `noise-gauss20-iseed2` (same recipe, noise drawn with seed 2 — replicate of v11's init) started 19:15 cleanly.
- 19:30 2026-11-09 — panel for `cov-gauss20` done (19:25): RN50 / ConvNeXt / Swin 27.2 / 58.2 / 58.4 → 47.92 vs v11 50.91 (−2.99); per seed RN50 23.3/30.0/28.3, ConvNeXt 51.1/61.8/61.6, Swin 66.0/59.9/49.3 — the loss is mostly two outlier cells (ConvNeXt s0, Swin s2). Unseen-aug 51.8 / 52.1 / 41.2 → 48.38 (−0.70). Coverage pre-training of the noise init: worse than plain noise on all three numbers in this single run; the spread suggests a less stable set rather than a uniform drop. Remaining coverage arms (`cov-covgauss20`, `cov-spectrum20`, `cov-lowres20`, `cov-deadleaves20`) stay queued per plan.
- 23:20 2026-11-09 — `hpool16k2__noise-gauss20-iseed2` finished (23:11). ViT 52.02 / 56.37 / 57.19 → 55.19 vs `gvardiol_v11` 55.27 (−0.08). First replicate of the noise control: two init draws agree to 0.1 on the ViT mean (per-seed differences up to 1.2); sim tracked v11 within ±1.6 throughout. Panel relaunched 23:17. `hagn-gauss20` started 23:11: head-agnostic pre-step (300 it) runs without errors but is NOT behaving as specified so far — over 40 it mean_pair_cos fell 0.342 → 0.125 (expected to rise) and loss rose 0.79 → 1.36 (expected to fall), with a spike at it 10 (loss 2.31, cos −0.08); ~8.7 s/it → pre-step ~45 min. Left running (no edits without user say-so); flagged to user.
- 23:30 2026-11-09 — panel for `noise-gauss20-iseed2` (replicate of the noise control): RN50 / ConvNeXt / Swin 32.2 / 53.5 / 58.4 → 48.03 vs `gvardiol_v11` 50.91 (**−2.88**); aug 52.2 / 54.2 / 41.5 → 49.29 (+0.21); ViT −0.08. Same recipe, different init draw → panel spread ≈ 2.9 (ConvNeXt −7.8). Every single-run panel delta so far (tilt-easy8 +1.61, tilt-hard −2.13, cov-gauss20 −2.99) is inside this spread; ViT and unseen-aug are stable (≤ 0.2). Findings: F9 added (panel needs ≥ 2 seeds per arm), F8 downgraded to open. Recommend to user: replicate seeds for the control and any promising arm before reading panel deltas. `hagn` pre-step at it 90/300: loss 1.26, mean_pair_cos 0.12 (start 0.79 / 0.34; spike at it 60: 3.22 / −0.14) — still not rising; left running.
- 04:00 2026-11-10 — `hpool16k2__hagn-gauss20` finished (03:50). ViT 51.19 / 55.38 / 56.96 → 54.51 vs `gvardiol_v11` 55.27 (−0.76) and replicate iseed2 55.19 (−0.68); just outside the 0.1 init-draw ViT spread, but within per-seed spread (≤ 1.2). Head-agnostic pre-step (300 it, ~8.7 s/it, 45 min) never optimised its objective: loss 0.79 → 0.87–2.31 (end 1.88), mean_pair_cos 0.34 → −0.14…0.30 (end 0.04) — oscillating, consistent with too large a step size or a noisy head sample per iteration (unverified). So this run tests a perturbed-noise init, not head-agnostic init; the idea is untested. Sim trailed v11 by 1–3 to step 350, ~1 after. Panel relaunched 03:58. Next: `noise-gauss20__acc4u100` (started 03:50).
- 04:10 2026-11-10 — panel for `hagn-gauss20`: RN50 / ConvNeXt / Swin 37.6 / 55.4 / 58.2 → 50.40 (v11 50.91, iseed2 48.03); aug 50.9 / 52.8 / 41.5 → 48.40 (v11 49.08). Every delta inside the init-draw spread (F9). RN50 37.6 (cells 38.3 / 37.5 / 37.0) is the highest RN50 of any noise-init set — note, one seed. `acc4u100` running: 51 s/step for the first 100 steps (4× accumulation), then ~12.9 s → ViT ≈ 08:40.
- 09:00 2026-11-10 — `hpool16k2__noise-gauss20__acc4u100` finished (08:49). ViT 52.62 / 54.86 / 59.53 → 55.67 vs `gvardiol_v11` 55.27 (+0.40) and replicate iseed2 55.19 — within noise. Sim: large early lead from 4× gradient samples per step (step 50: 44.6 vs 32.3; step 100: 51.7 vs 44.5, but vs v11 at equal wall-clock ≈ step 400 ≈ 54 it was behind), gone by step 450, level at 950. Cost: steps 0–100 at 51 s/step (+1.1 h). Panel relaunched 08:58. Next: `noise-gauss20__dct16-lr4x` (started 08:49; new parametrisation path).
- 09:15 2026-11-10 — panel for `acc4u100`: RN50 / ConvNeXt / Swin 33.7 / 62.3 / 62.7 → **52.94** (v11 50.91, +2.03; iseed2 48.03); aug 53.8 / 54.3 / 42.1 → 50.07 (+0.99); ViT +0.40. **Formally a win under the stacking rule** (≥ 2 on panel, nothing lost > 1.3) — the first one. But the rule's premise (noise ≈ 1.1) no longer holds for the panel: the control replicate spread is 2.88 (F9), so +2.03 is borderline (< 2× floor) and one seed. Against the two-control mean (49.47) it is +3.47, the largest panel gain of any noise arm (tilt-easy8 +3.05). **Stacking edit NOT applied; held for the user** because it changes all 12 pending arms (+1.1 h each ≈ +13 h before the 2026-11-15 deadline) on a borderline margin. Queue backup taken: outputs/queue/pending_before_acc4stack_2026-11-10.tsv. Options to user: (1) apply the rule as written, (2) replicate acc4u100 first (one more seed, ~5 h), (3) leave the queue as is. `dct16-lr4x` running (step 59, sim 28.3 vs v11 32.3 at step 50).
- 10:25 2026-11-10 — **User decision:** "acc should be done"; sweep accumulation with short runs first, then stack the winner on the rest of the queue. Queued 6 noise-start it500 runs at the front (backup outputs/queue/pending_before_accsweep_2026-11-10.tsv): control `hpool16k2__noise-gauss20__it500` and `__it500-acc4u100`, `-acc2u100`, `-acc4u200`, `-acc8u100`, `-acc2u500` (A draws averaged per step for steps < U). Lines built from the acc4u100 queue line in pending_before_initfirst_2026-11-09.tsv (iters 1000 → 500, accum flags swapped), each checked with bash -n. Est. ≈ 19 h training + evals. `dct16-lr4x` (running) left to finish (~12:45). Naming: CLAUDE.md now defines `acc<A>u<U>`. Plan section "Accumulation sweep" added. Held acc4u100 stacking edit superseded by this sweep.
- 10:40 2026-11-10 — Correction: `noise-gauss20-iseed1` (2026-11-07) is a third draw of the noise control that I missed when calling iseed2 "the first replicate". Three-draw stats: ViT 55.21 ± 0.06, panel 50.32 ± 2.06 (range 3.98), aug 49.23 ± 0.13. vs three-draw mean: acc4u100 +0.46 / +2.62 / +0.84; tilt-easy8 +0.31 / +2.20 / +0.26. F9 amended in RESEARCH_FINDINGS.md. The 'one more control draw' recommendation is therefore already covered (3 draws exist).
- 11:20 2026-11-10 — **User idea: update the images with both ViT and a ResNet, and rank the two updates.** Built `src/landcover/cnn_branch.py` + distiller flags `--bpool-arch resnet34|resnet18`, `--bpool-lr`, `--bpool-mix fixed|norm|pcgrad`, `--bpool-weight`. ResNet-34, not RN50 (panel stays held out; build_cnn refuses panel nets). BN modelled: whole-batch stats in inner training, running stats r_T for scoring with gradient through r_T (eval-mode BN rewritten as the explicit formula because cuDNN's eval kernel has no grad for running stats). Smoke: analytic vs autograd full unroll cos 1.000000, rel err 9e-4, 2.4 GB peak; running-stat path cos 0.996 on toy data. Inner lr 1e-3 is an assumption (RN50's panel lr). ViT code path unchanged (new module; distiller only branches when --bpool-arch is set). Queue (backup pending_before_bpool_2026-11-10.tsv): `smoke__bpool-cos` (writes a stub config.json so the eval watcher exits; distiller logs under outputs/smoke_runs/bpool_cos_{real-v3,acc4u100,noise}), it500 control, `__it500-bpool-r34-norm`, `__it500-bpool-r34-pcg`, then the acc sweep. Not run on GPU yet with the ViT: needs ~18 GB, 17.9 GB free beside dct16.
- 11:05 2026-11-10 — User: bpool may need gradient accumulation too; probe it. Current code already merges per draw inside the accum loop (no code needed); per-backbone-average-then-merge would be a small change. Noted in the plan, not queued.
- 11:08 2026-11-10 — **dct16-lr4x stopped by user at step ~590/1000** (kill by PID, exit 143; no evals, not in sets.tsv). Sim val (unseen heads) 44.2 at step 550 vs v11 55.7 / v3 58.8. Likely cause (hypothesis): `--param dct` renders init + low-frequency delta, so the Gaussian init's high-frequency noise can never be removed; the arm tests 'low-freq edits on fixed noise', not smooth images. A fair redo would low-pass the init first or weight all 64×64 coefficients (FreD-style). Not called dead. Queue moved on to smoke__bpool-cos.
- 11:18 2026-11-10 — **smoke__bpool-cos done** (8 steps each, ViT+ResNet-34, norm mix). bpool_cos ViT↔CNN image-gradient cosine: |cos| ≤ 0.012 on all 24 steps (means ≈ 0.000 for v3, acc4u100, noise starts) — at the random-vector level for 245,760 dims (1/√d ≈ 0.002). CNN/ViT gradient-norm ratio 7.5–29 (norm mix equalises it). CNN outer loss 1.3–3.0. Step time 14.6 s vs 12.9 s for the ViT-only recipe (×1.13). Caveat: no ViT↔ViT reference (two independent draws of the same recipe); if that is also ≈ 0, the cosine says per-draw noise, not that the two nets want different images. PCGrad will almost never project (cos < 0 only by noise), so the pcg arm ≈ norm arm at this noise level — candidate for the accumulate-then-merge variant (b).
- 13:05 2026-11-10 — User agreed: wait for the bpool-r34-norm panel (~16:30), then queue a --bpool-weight sweep (1.0 and 0.25; order depends on the result). Recorded in the plan.
- 13:20 2026-11-10 — **hpool16k2__noise-gauss20__it500 finished** (control for the it500 acc sweep and bpool arms). ViT seeds 0/1/2 = 49.46 / 52.37 / 55.26, mean 52.36 (v11 at 1000 it: 55.27 → halving the schedule costs ≈ 2.9 ViT). Seed-42 official 47.01. Sim val unseen heads 54.7 @500 (v11 55.4). Panel lane relaunched for it. Next: __it500-bpool-r34-norm started 13:15, healthy.
- 13:30 2026-11-10 — it500 control panel done: RN50 27.0 / ConvNeXt 55.6 / Swin 60.4 → panel 47.64; aug 46.24 (rot90 50.2, colour 50.4, CutMix 38.1). Everything ≈ 3 below v11 (1000 it). Results row filled.
- 14:10 2026-11-10 — User: lengthen bpool to 1000 it only if its panel looks better. Recorded as conditional in the plan (before the weight sweep); not queued.
- 15:38 2026-11-10 — **__it500-bpool-r34-norm finished.** ViT seeds 0/1/2 = 46.59 / 48.86 / 51.98, mean 49.14 vs it500 control 52.36 (**−3.22**; > 1.3, so it can only count as a win if the panel or aug gains ≥ 2 AND the rule is read as 'loses > 1.3' = disqualified → by the plan's rule this arm cannot be a win regardless of panel; still informative for RN50/ConvNeXt transfer). Seed 42 40.9 vs 47.0. Sim val (unseen heads) gap to control 2–4 throughout. bpool_cos ≈ 0 all steps; ResNet outer loss 2.29 → 1.7–1.9. Panel lane relaunched. pcg arm started 15:30.
- 15:50 2026-11-10 — bpool-r34-norm panel: RN50 23.1 / ConvNeXt 50.9 / Swin 57.7 → 43.93 (control 47.64, −3.71); aug 43.47 (rot90 46.9, colour 47.6, CutMix 35.9; −2.77). Uniformly ≈ 3–4 lower, RN50 too → the CNN signal did not transfer to RN50 at 50/50 / 500 it. Per the user-agreed rule (13:05: if nothing moves → w100 first) queued `__it500-bpool-r34-w100` (--bpool-weight 1.0, ResNet-only direction) at the front after pcg (backup pending_before_bpoolw100_2026-11-10.tsv). 1000-step norm NOT queued (its condition 'panel better' failed). Hypotheses (unverified): ResNet-34 inner sim (lr 1e-3 untuned, fresh head) differs from the real panel recipe; half-step convergence; the update direction from an orthogonal ResNet gradient is mostly noise. Not called dead.
- 16:55 2026-11-10 — **bpool simulator matched to the real ResNet-34** (user: 'match the resnet'). Added resnet34 as diagnostic arch to eval_cross_arch.py; real R34 lr sweep on none__real10 (outputs/cross_arch_lrsweep): best 3e-4 (43.2) vs 1e-3 used (34.1). New scripts/bpool_fidelity.py + CNNBranch.sim_accuracy: Spearman sim↔real-best over 8 sets 0.64 at 3e-4 vs 0.17 at 1e-3 (real runs in outputs/cross_arch_bpool). bpool-norm(1e-3) set beats it500 on real R34@1e-3 (39.1 vs 36.0) but loses at 3e-4 (38.7 vs 43.4) → it fit the simulated configuration. Queue: replaced w100@1e-3 by __it500-bpool-r34-lr3e4-norm and __it500-bpool-r34-lr3e4-w100 (backup pending_before_bpoolmatch_2026-11-10.tsv). Remaining mismatch: sim level offsets vs real (e.g. acc4u100 sim 38.7 vs real 47.9) — sim uses final θ and continuous crops; noise sd 3–8 per draw.
- 17:45 2026-11-10 — **DINOv2 realism prior built and queued** (user: try all 3; 'Yes go' to the schedule). Free check: among noise-init sets, DINO nearest-real distance correlates with panel (ρ −0.70, n 19), aug (−0.74), ViT (−0.84) — correlational only. New flags --dino-mode nn|anchor|dist, --dino-share (gradient rescaled to that share); smoke fine (DINO losses fall; prior ⟂ distill gradient). Smoke post-run baseline evals hit CUBLAS alloc failures because the GPU was shared with the pcg arm — distillation itself unaffected. Queued __it500-dino-{nn25,anc25,dist25} after the lr3e4 bpool pair (backup pending_before_dino_2026-11-10.tsv); acc sweep moved back ~7 h. Also: scripts/dino_realism.py (diagnostic).
- 18:00 2026-11-10 — **__it500-bpool-r34-pcg finished.** ViT seeds 0/1/2 = 47.31 / 49.31 / 53.41, mean 50.01 (control 52.36, −2.35; -norm 49.14). PCGrad projected on ~53 % of steps — the ViT↔ResNet cosine sign is noise, so pcg ≈ norm as expected. Panel relaunched. __it500-bpool-r34-lr3e4-norm started 17:55.
- 18:10 2026-11-10 — bpool-r34-pcg panel: RN50 25.5 / ConvNeXt 48.6 / Swin 57.3 → 43.77 (control 47.64, −3.87); aug 43.88 (−2.36). Same as -norm within noise: at ResNet lr 1e-3 neither merge rule transfers. Matched-lr arms (lr3e4) are the real test.
- 20:20 2026-11-10 — **__it500-bpool-r34-lr3e4-norm finished.** ViT 48.49 / 49.19 / 52.86 → 50.18 (control 52.36, −2.18; lr-1e-3 norm 49.14). Simulated ResNet fits far better (outer loss → 1.2 vs ~1.8) but the ViT cost is the same ≈ 2–3. Panel relaunched. __it500-bpool-r34-lr3e4-w100 started 20:10.
- 20:30 2026-11-10 — **lr3e4-norm panel: RN50 30.3 / ConvNeXt 52.1 / Swin 53.3 → 45.23** (control 47.64, −2.41); aug 44.27 (−1.97). First bpool arm where RN50 rises over the control (+3.3; the 1e-3 arms were −3.9 / −1.5) — matching the simulated ResNet's lr made the CNN signal carry to the held-out CNN, at a cost on transformers (Swin −7.1, ConvNeXt −3.5, ViT −2.2). Not a win; RN50 gain within ~1.5× the init-draw spread → needs the w100 arm and/or a replicate. Hypothesis: family-specific transfer (CNN ↔ transformer trade-off).
- 22:30 2026-11-10 — **__it500-bpool-r34-lr3e4-w100 finished** (ResNet-34 gradient only). ViT 16.35 / 15.04 / 16.12 → 15.84: a CNN-only objective does not transfer to the ViT evaluator at all. Panel relaunched (tests whether RN50 rises further / Swin falls). dino-nn25 started.
- 22:40 2026-11-10 — **lr3e4-w100 panel: RN50 21.1 / ConvNeXt 19.7 / Swin 15.7 → 18.84; aug 15.51.** Pure simulated-ResNet-34 objective transfers to nothing, not even RN50 (−5.9 vs control). So the family-specific hypothesis from lr3e4-norm is weakened: its RN50 +3.3 is not explained by 'more CNN signal → better CNN'. Open diagnostic (not run): real ResNet-34 (lr 3e-4) on this set — if it is high, the simulator is overfit to its own configuration; if low, the simulated branch does not even train its own architecture's real counterpart.
- 00:30 2026-11-11 — **__it500-dino-nn25 finished.** ViT 48.52 / 53.09 / 53.06 → 51.56 (control 52.36, −0.80, inside noise). DINO nn distance fell 0.56 → 0.05 (images now sit near real same-class neighbours in DINOv2 space) at no clear ViT cost — unlike the bpool arms (−2 to −3). Panel relaunched; dino-anc25 started.
- 00:40 2026-11-11 — **dino-nn25 panel: RN50 26.8 / ConvNeXt 52.7 / Swin 52.1 → 43.87** (control 47.64, −3.77); aug 45.96 (−0.28). Not a win. The DINO pull made images far closer to real neighbours (nn distance 0.56 → 0.05) without improving transfer — so, for this recipe, 'looks real to DINOv2' is not the missing ingredient for cross-architecture robustness. The earlier free check (ρ ≈ −0.7 between DINO distance and panel over noise-init sets) was correlational and this intervention does not confirm it causally. Swin again the biggest loser (cf. lr3e4-norm); Swin has the widest seed spread, so check whether Swin drops are systematic across arms before reading them. dino-anc25 running.
- 02:40 2026-11-11 — **__it500-dino-anc25 finished.** ViT 48.91 / 52.35 / 54.96 → 52.07 (control 52.36, −0.29: level). Anchor cosine distance 0.81 → 0.06. Panel relaunched; dino-dist25 started.
- 02:50 2026-11-11 — **dino-anc25 panel: RN50 23.6 / ConvNeXt 53.3 / Swin 59.4 → 45.43** (control 47.64, −2.21); aug 46.04 (−0.20). Not a win. Swin, which fell 8.3 under nn25, is level here — consistent with Swin's large seed spread rather than a systematic nn-mode effect. Two of three DINO modes in: realism pulls cost nothing on the ViT and aug, and lose 2–4 on the panel. dist25 running (37.4 vs control 33.2 at step 50).
- 04:40 2026-11-11 — **__it500-dino-dist25 finished.** ViT 50.15 / 53.16 / 54.40 → 52.57 (control 52.36, +0.21: level). All three DINO modes are ViT-neutral (−0.80 / −0.29 / +0.21). Panel relaunched; it500-acc4u100 started (accumulation sweep).
- 04:50 2026-11-11 — **dino-dist25 panel: RN50 27.7 / ConvNeXt 59.4 / Swin 59.6 → 48.91** (control 47.64, **+1.27**); aug 46.97 (+0.73); ViT +0.21. First arm this campaign at or above the control on all three yardsticks, but every margin is under the +2 win bar and this is one distillation seed, so it is inconclusive, not a win. Mode ordering on the panel: dist (+1.3) > anchor (−2.2) > nn (−3.8) — matching distributions beats pulling individual images toward specific real images. Replicate + higher-share arm would be the next formulations to try (not queued: user decision).
- 07:40 2026-11-11 — **__it500-acc4u100 finished. ViT 51.78 / 54.49 / 57.56 → 54.61** (control 52.36, **+2.25**; each seed +2.1 to +2.3, so the gain is consistent, not one-seed). Clears the ViT win bar pending panel/aug (must not lose > 1.3). Accumulating 4 draws per step for the first 100 steps gave a +12 sim lead at step 50 that narrowed to ~+1.5 but never closed. Panel relaunched; acc2u100 started.
- 07:50 2026-11-11 — **it500-acc4u100 panel: RN50 30.1 / ConvNeXt 57.9 / Swin 60.2 → 49.41** (control 47.64, +1.77); aug 47.89 (+1.65). **Formal win** on the ViT yardstick (+2.25) with panel and aug also up. Together with the 1000-it acc4u100 (panel +2.03 vs v11), accumulation early in training is now positive in two independent runs at two lengths. Per the sweep plan the stacking edit waits for the remaining acc arms (acc2u100 running; acc4u200, acc8u100, acc2u500 queued) so the best (A, U) is stacked, not the first one found.
- 10:10 2026-11-11 — **__it500-acc2u100 finished.** ViT 51.56 / 53.43 / 56.42 → 53.80 (control 52.36, +1.44; acc4u100 54.61). Half the draws gave roughly 2/3 of the ViT gain. Panel relaunched; acc4u200 started.
- 10:20 2026-11-11 — **acc2u100 panel: RN50 31.5 / ConvNeXt 58.3 / Swin 60.1 → 49.98** (control 47.64, **+2.34**); aug 47.79 (+1.55). Win on the panel yardstick. acc2u100 and acc4u100 are tied within noise on all three (Δ −0.8 / +0.6 / −0.1); both beat the control on every yardstick. Three accumulation runs now win (1000-it acc4u100, it500 acc4u100, it500 acc2u100). acc4u200 running.
- 13:15 2026-11-11 — **Diagnostic: why the arms look alike (F10).** Layout correlation (8×8 block means, per-channel centred): same-init arms vs it500 control 0.58–0.70 (DINO 0.58–0.60, acc 0.63–0.70; ResNet-only w100 0.31); different init seeds 0.04–0.06; final vs own init 0.43–0.51. DINO re-score: nearest-real distance 0.372 → 0.047–0.090, MMD² 0.781 → 0.158–0.593, at unchanged pixel motion — the prior works in DINO space through invisible changes. Scripts: scratchpad dino_effect.py, composition_sim.py (CPU only). Findings F10 added.
- 13:30 2026-11-11 — **User chose: blur the DINO gradient** (after F10). Added `--dino-grad-blur σ` to the distiller (Gaussian blur of g_dino before the share rescale; default 0 = unchanged behaviour; compile check only, GPU busy). Queued `hpool16k2__noise-gauss20__it500-dino-dist25-gb3` (dist, share 0.25, σ = 3 px) after acc2u500 (backup pending_before_dinoblur_2026-11-11.tsv). Control = `__it500-dino-dist25` (only the blur differs; config diff checked) — **exempt from the acc stacking edit** so the comparison stays one-knob. Success = visible change: layout correlation vs it500 control < 0.55 (dist25 was 0.58) and DINO MMD² still well below the control's 0.78; plus the usual three yardsticks. Caveat: Adam's per-pixel normalisation may re-sharpen part of a blurred gradient.
- 14:20 2026-11-11 — **__it500-acc4u200 finished: ViT 51.78 / 55.63 / 59.01 → 55.47** (control 52.36, **+3.11**; acc4u100 54.61, +0.86; acc2u100 53.80). Best it500 noise-start ViT so far and above v11's 1000-it 55.27. Accumulating for 200 steps instead of 100 adds ~+0.9 ViT. Formal win pending panel/aug (no loss > 1.3). Panel relaunched; acc8u100 started.
- 14:30 2026-11-11 — **acc4u200 panel: RN50 38.7 / ConvNeXt 61.0 / Swin 57.0 → 52.21** (control 47.64, +4.57); aug 49.32 (+3.08). **WIN on all three yardsticks** (+3.11 / +4.57 / +3.08) — the strongest it500 arm so far, and above 1000-it v11 on all three. Largest single gain: RN50 27.0 → 38.7. Caveat: panel init-draw spread ±2 (F9), one distillation seed. Stacking deferred to sweep end per plan (acc8u100, acc2u500 still to run); acc4u200 is the current best (A, U).
- 17:50 2026-11-11 — **Literature note: gradient consensus** (user asked, challenge-agnostic) → docs/RESEARCH_gradient_consensus.md. Families: average more (noise scale, batch schedules), vote instead of average (AND-mask, GAF, sign majority, Fishr), neighbourhood/transform averaging (VMI, TI, DI — TI ≈ our gblur2, which was −9.65 ViT), more diverse draws (model augmentation, fresh heads). Ranked next arms: agreement diagnostic (free), AND-mask / sign-majority combine, GAF, VMI neighbourhood draws, A schedule. Nothing queued.
- 18:10 2026-11-11 — **User: try all consensus variants asap.** Implemented in the distiller: `--accum-combine mean|and|vote|gaf` (+ `--accum-agree`, `--gaf-tau`), `--accum-schedule`, `--accum-neighbour`, `--inner-area-min` (dd2018.sample_aug/train_forward `area_min`, default 0.75 = unchanged), `--theta-noise` now allowed on the siamese path (per-branch perturbed start), and per-step logging of `draw_cos` / `draw_sign_agree75`. Defaults reproduce the old behaviour (unit test: mean combine == old average). Queued 9 arms at the FRONT (after the running acc8u100): and75, vote, accs8x50-4x100-2x200, vmi03, fresh, di50, tn01, gblur1, gaf; acc2u500 and dino-gb3 moved behind them. Control for all = __it500-acc4u200; exempt from stacking edits. Backup pending_before_consensus_2026-11-11.tsv; pre-edit distiller copy in scratchpad. ~4.2 h each → ~38 h, done ≈ 2026-11-13 09:00; the 12 later queue arms then start ≈ 2026-11-13 morning. Fishr not implemented (larger change).
- 18:25 2026-11-11 — **User: before the deadline, one best evaluation-aware solution** (exact-crop / seed-42 track, successor of foden_v9 83.23 / 0.7993, Kaggle public 0.7995), porting robust-track wins (accumulation). Time reserved: GPU from ~2026-11-13 09:00 (after the 9 consensus arms) → 2026-11-14 for 2–3 eval-aware candidates (~4.7 h each: 2000 it × 6.2 s + accumulation) and a pick; 2026-11-15 buffer. Catch: the exact track has no evaluator randomness (seed-42 head, fixed crops), so accumulation there can only average over real outer batches — foden_v9's own gain (outer batch 512 → 2048, +0.81) is that effect already; accumulation must be wired into the siamese-k = 1 path (code now, no GPU). ≥ 0.81 local stays held back.
- 18:50 2026-11-11 — **__it500-acc8u100 finished: ViT 50.37 / 55.63 / 57.56 → 54.52** (control +2.16; acc4u100 54.61; acc4u200 55.47). Doubling the draws (8 vs 4) to step 100 adds nothing; extending the window to step 200 adds ~+0.9 at similar compute → duration > draws. Sim val: 8 draws led at steps 50–100 (+1.4), gone by 150. Panel relaunched; consensus arm -and75 started.
- 19:00 2026-11-11 — **acc8u100 panel: RN50 32.8 / ConvNeXt 53.7 / Swin 55.7 → 47.38** (control 47.64, −0.26); aug 47.93 (+1.69). Formal win on ViT only. Far behind acc4u200 on the panel (−4.83). Accumulation sweep so far: duration (U) matters, draws (A) beyond 4 do not. Also from -and75's first 12 steps: mean pairwise cosine between the 4 draws 0.065 (0.025–0.153, falling), 3-of-4 sign agreement 0.65 vs 0.625 chance — the draws are nearly independent.
- 19:20 2026-11-11 — **Eval-aware prep: accumulation wired into the --siamese-k 1 path** (the foden_v9 recipe). There the inner run is deterministic (seed-42 head, exact crops), so A draws = A independent real outer batches averaged through ONE trajectory (exact, since the gradient is linear in the outer loss): cost grows only in the outer pass, not the unroll. `--accum-combine` / `--accum-neighbour` / `--outer-cutmix-sc` are rejected on that path. Defaults unchanged (A = 1 draws the same single batch). Compile check only; pre-edit copy in scratchpad. Candidates (to queue 2026-11-13 morning, after the consensus arms, once their results are in): foden_v9 + `--accum 4 --accum-until 200` (8192 real images per early step) and + `--accum 4 --accum-until 2000`.
- 23:00 2026-11-11 — **acc4u200-and75 finished: ViT 52.20 / 55.51 / 58.07 → 55.26** vs control acc4u200 55.47 (−0.21, tie); vs it500 +2.90. Sim val tracked acc4u200 within ±1 throughout. Mechanism: the 4 draws are nearly orthogonal (mean pairwise cosine 0.02–0.15), so 3-of-4 sign agreement is barely above chance (0.65 vs 0.625) and the AND-mask zeroes a near-random third of pixels — it thins the update without redirecting it. Images: same layout as acc4u200 (8×8 layout corr 0.93 at step 50, 0.85 at step 200). Panel relaunched; -vote started.
- 23:10 2026-11-11 — **and75 panel: RN50 28.5 / ConvNeXt 56.2 / Swin 60.6 → 48.42** vs acc4u200 52.21 (−3.79; RN50 −10.2, ConvNeXt −4.8, Swin +3.6); aug 48.39 (−0.93). Not a win on any yardstick; panel drop exceeds the ±2 init-draw noise (F9) but is one seed and RN50-driven. Reading: masking near-random pixels loses the small cross-draw signal the plain mean keeps; averaging remains the combine to beat. Still open: vote, gaf with a recalibrated τ.
- 23:25 2026-11-11 — **-gaf τ re-set 0.9 → 1.0 (pending line, not started).** Measured draw cosines 0.02–0.15 ⇒ a draw's cosine to the other three's sum ≈ 0.08, i.e. cosine distance ≈ 0.92; τ = 0.9 would reject nearly every draw and fall back to the plain mean (no test). τ = 1.0 drops exactly the draws pointing *against* the others (negative cosine) — the GAF intent.
- 03:10 2026-11-12 — **acc4u200-vote finished: ViT 51.73 / 54.40 / 57.43 → 54.52** vs acc4u200 55.47 (−0.95), vs and75 55.26, vs it500 +2.16. Sign-majority of 4 near-orthogonal draws ≈ coin flips per pixel; the |g| mean magnitude keeps the step size but the direction loses the plain mean's small cross-draw signal. Both vote-family arms sit just below the mean (−0.2 / −0.95 ViT). Panel relaunched; accs8x50-4x100-2x200 started.
- 03:20 2026-11-12 — **vote panel: RN50 37.9 / ConvNeXt 58.8 / Swin 60.4 → 52.37** (acc4u200 52.21, +0.16); aug 48.40 (−0.92). Tie with the mean on all three yardsticks (all |Δ| < 1). Unlike and75 (panel −3.79, RN50 28.5), vote keeps RN50 (37.9 vs 38.7) — and75's RN50 drop may be that run's draw rather than the mask (F9 noise); a replicate would tell. Vote family so far: no gain over the plain mean.
- 07:20 2026-11-12 — **accs8x50-4x100-2x200 finished: ViT 51.16 / 56.20 / 58.17 → 55.18** vs acc4u200 55.47 (−0.29, tie) at equal total draws (1100); vs acc8u100 +0.66. Front-loading draws buys a faster start (sim +1.7 at step 50) that is gone by step 150 and does not convert into a better end point. Sweep conclusion so far (single seed each): A=4 for 200 steps ≥ any front-loaded allocation tried; extra early draws beyond 4 are not worth their cost. Panel relaunched; -vmi03 started.
- 07:30 2026-11-12 — **accs8x50-4x100-2x200 panel: RN50 33.5 / ConvNeXt 58.1 / Swin 61.0 → 50.89** (acc4u200 52.21, −1.32); aug 48.40 (−0.92). All three yardsticks within noise of acc4u200, slightly below on each. Same pattern as the vote family: nothing beats plain A=4 to step 200 yet. Five accumulation variants now cluster at ViT 54.5–55.5, panel 47–52, aug 48–49.
- 11:30 2026-11-12 — **acc4u200-vmi03 finished: ViT 51.28 / 54.00 / 58.27 → 54.52** vs acc4u200 55.47 (−0.95), vs it500 +2.16. Neighbourhood draws (VMI-style, σ = 0.03 on half the draws) do not beat plain averaging on the ViT yardstick; the noisy draws cost a slower start (sim −2.0 at step 50). Four consensus/allocation arms now sit at 54.5–55.3 vs 55.47. Panel relaunched; -fresh started.
- 11:40 2026-11-12 — **vmi03 panel: RN50 28.1 / ConvNeXt 57.0 / Swin 56.7 → 47.25** (acc4u200 52.21, −4.96); aug 48.70 (−0.62). Not a win. **Caution on the control:** RN50 across the 500-step accumulation arms = 27.0 (it500), 30.1, 31.5, 38.7 (acc4u200), 32.8, 28.5, 37.9, 33.5, 28.1 — acc4u200's 38.7 is the high end of a wide spread, and RN50 drives most panel deltas vs acc4u200. A replicate of acc4u200 (distillation seed 2) would tell whether the control's panel 52.21 is typical or lucky; until then panel losses vs acc4u200 of ≤ 5 that are RN50-driven are weak evidence.
- 15:40 2026-11-12 — **acc4u200-fresh finished: ViT 51.93 / 57.75 / 58.40 → 56.03** vs acc4u200 55.47 (+0.56), vs it500 +3.67. Highest ViT mean among the it500 noise-init arms but within single-run noise; seed 1 (+2.12) carries the gain. Fresh heads per draw are at least not worse than the pool of 16; draw cosines unchanged (~0.03–0.09). Panel relaunched; -di50 started.
- 15:50 2026-11-12 — **fresh panel: RN50 27.4 / ConvNeXt 60.4 / Swin 56.2 → 47.99** (acc4u200 52.21, −4.22); aug 50.10 (+0.78, best of the it500 noise arms). Not a win by the rule, but the whole panel loss is RN50 (−11.3); ConvNeXt/Swin within 1. Strengthens the 11:40 caution: acc4u200's RN50 38.7 is an outlier among ten 500-step arms (27.0–38.7, median ~31); the acc4u200 replicate is the deciding run.
- 20:00 2026-11-12 — **acc4u200-di50 finished: ViT 52.12 / 54.42 / 57.80 → 54.78** vs acc4u200 55.47 (−0.69), vs it500 +2.42. Wider inner crops (area ≥ 0.5) give a slower, bumpier sim curve (−4.1 at step 50, −2.9 at 250) that ends level; no ViT gain. Seven acc4u200 variants now span 54.52–56.03 ViT vs control 55.47. Panel relaunched; -tn01 started.
- 20:10 2026-11-12 — **di50 panel: RN50 34.4 / ConvNeXt 58.6 / Swin 65.1 → 52.69** (acc4u200 52.21, +0.48). Swin 65.1 is the highest Swin of any noise-init set (others 55.6–61.0) — wider inner crops may favour the windowed-attention evaluator; single run, panel noise ±2, so worth a replicate before reading into it. Aug columns next.
- 20:20 2026-11-12 — di50 aug 48.88 (rot90 52.6 / colour 52.9 / CutMix 41.1) vs acc4u200 49.32 (−0.44). Final: −0.69 / +0.48 / −0.44 → tie; the Swin +8.1 is the one signal worth a replicate.
- 21:25 2026-11-12 — **User decision ("we're out of time"): queue reduced to three runs; `-tn01` stopped by the user at step ~50** (incomplete, no evals; dir kept). Old queue (16 lines) backed up to the session scratchpad (`pending_before_reduce_20261112.tsv`) — not deleted from history, just no longer pending. New queue, in order:
  1. `hpool16k2__real20__acc4u200` — the `gvardiol_v3` recipe (real20 init `bellingham_v4/selection`, 1000 it, head pool 16, K = 2) + `--accum 4 --accum-until 200`: first stack of the two robust wins (real init; accumulation). Started 21:24; ETA ~03:30 + ViT seeds ~03:45. Control = `gvardiol_v3` (59.16 / 54.48 / 52.19).
  2. `foden_v9__acc4u200` — evaluation-aware track: `foden_v9` config (ipc 1, K = 1, exact view + evaluator augs, 2000 it, outer batch 2048, init `haaland/selection`, seed 0) + `--accum 4 --accum-until 200` (K = 1 path = 4 independent outer real batches averaged, one trajectory). Scored by eval_set.py (seed 42 + local competition score); control `foden_v9` 83.23 / 0.7993. **First live run of the K = 1 accumulation code** (compile-checked only, 2026-11-11 19:20).
  3. `foden_v9__acc4u2000` — same with accumulation for all 2000 steps (~4× outer cost; ETA long, ~8–11 h).
  Never submit a set with local competition score ≥ 0.81.
- 23:10 2026-11-12 — **User: keep `real20__acc4u200` running; make sure the eval-aware candidates carry every transferable finding.** Review of robust-track findings vs the `foden_v9` (exact-view, K = 1, seed-42) recipe:
  - Transfers: **accumulation** (the only robust win besides real init). On K = 1 it is exactly a larger real outer batch (4 × 2048 = 8192), which is the lever that already won on this track (`foden_v9`: 512 → 2048 = +0.81, ahead at all 39 checkpoints). Two durations queued: u200 (early lock-in, F10) and u2000 (the robust track's "duration > draw count"). Combine = mean (every vote/filter variant tied or lost).
  - Already in `foden_v9`: real start (`haaland` selection), head-aware loss, ε curriculum, exact crops.
  - Not portable / against this track's aim: head pool, fresh heads, wider inner crops (`di50`), θ-noise, vote/GAF combines, neighbourhood draws — all randomise the evaluator that the exact track reproduces exactly.
  - Static re-check of the K = 1 accumulation code: draws concatenated, weights each sum to 1 then ÷ A → mean over 8192 images; nested subset unused (ipc 1). No GPU smoke (GPU busy); the first steps of `foden_v9__acc4u200` (~05:15) are the live check.
  - ETAs (foden_v9 6.1 s/step at 2048): acc4u200 ≈ 4.4 h (done ~09:45), acc4u2000 ≈ 13 h (done ~23:00 Nov 13). Pick on Nov 14; nothing ≥ 0.81 is submitted.
- 23:50 2026-11-12 — **User: drop `foden_v9__acc4u2000`; add idea 1 (real/noise mix) and idea 3 (flow-matching prior + latent distillation).** Queue now: `foden_v9__acc4u200` → `hpool16k2__mix50-gauss20__it500` → `hpool16k2__mix70-gauss20__it500` → `flow_prior_w64` → `smoke__flow8-it20` → `hpool16k2__real20__it500-flow8`.
  - Idea 1: `scripts/make_mix_init.py` (new) — x = α·real20 (`bellingham_v4/selection`) + (1−α)·`gaussian_n20_s0_p0`, paired in class-major order → `outputs/init_sets/mix50_n20_s0`, `mix70_n20_s0`. Recipe = plain hpool16k2 it500 (no accumulation) so the existing controls apply: real20 it500 55.58 / 52.34 / 49.08, noise it500 52.36 / 47.64 / 46.24.
  - Idea 3: `src/landcover/flow_prior.py` (new): rectified-flow / conditional flow matching, small 3-level UNet (11.0 M params, no attention), loss ‖v(x_t,t) − (x − z)‖² on x_t = (1−t)z + t·x; Euler `sample` (z → image) and `invert` (image → z), differentiable. `scripts/train_flow_prior.py` (new): train/ only, all images on the GPU as uint8 (CPU idle), flips + 90° rotations, bf16, EMA 0.999, 40k steps × batch 128, log.jsonl every 100 steps, resume, samples.png + round-trip MAE (real → z → image) at the end. Distiller: `--param flow --flow-ckpt --flow-steps 8 --flow-init invert|noise` — image = G(z), Adam on z, z0 = G⁻¹(start images) by default (so the run starts ≈ at real20 and stays on the prior's image manifold). Pre-change copy of the distiller in the session scratchpad (`distiller_before_flow.py`).
  - Checks (CPU, 2 threads, niced): compile; tiny UNet forward shape; FM loss falls 1.34 → 1.08 in 40 steps; gradient reaches z through `sample` (finite); checkpoint load is frozen; flag validation errors without --flow-ckpt. No GPU test yet — `smoke__flow8-it20` (20 iters, no evals, outputs/smoke_runs/) is the plumbing gate before the it500 arm. Caveat: lr 0.01 on z is untuned (z lives in N(0, I), pixels in [0, 1]); first run is a plumbing test, not a verdict.
  - Queue-runner detail: the official-eval watcher waits for outputs/runs/<name>/config.json; the two non-distillation lines write an empty one at the end so the watcher exits instead of blocking the runner.
- 04:50 2026-11-13 — **`hpool16k2__real20__acc4u200` done** (gvardiol_v3 recipe + `--accum 4 --accum-until 200`, real20 init, 1000 it; 21:25 → 04:45, slowed by CPU contention until 00:30). ViT seeds 0/1/2 = 54.05 / 57.48 / 61.19, mean **57.57** vs `gvardiol_v3` 59.16 (55.70 / 60.37 / 61.41) → **−1.59, not a win on ViT**; per-seed −1.65 / −2.89 / −0.22, so the loss is consistent in sign but within ~1 seed-spread. Panel + aug lanes relaunched (pending). Simulator (mean of 3 unseen heads): +3.0…+3.9 during the 4-draw phase (steps 50–200, 58.6 vs 55.1 at 200), dropped to 54.0 at 250 once single draws took over, then 0.5–2.8 below to 800 and level 850–950. Reading: early accumulation speeds the start but on a real init the run converges to the same place (or slightly lower); the +3.1 ViT gain on noise init (`__it500-acc4u200` vs it500) did not transfer to real init at 1000 it. Not a dead direction: open questions are whether accumulating for longer (`acc4u1000`, ~4× cost) or on the 500-it real schedule behaves differently; panel may still move the verdict. Next in queue: `foden_v9__acc4u200` (started 04:46, accum path K = 1 runs cleanly: 4 draws, ~22 s/step until 200, then ~6.6 s/step → ETA ≈ 09:30 + evals).
- 05:10 2026-11-13 — Panel + aug for `hpool16k2__real20__acc4u200`: RN50 / ConvNeXt-T / Swin-T = 28.4 / 67.1 / 62.0 (panel 52.51 vs v3 54.48, −1.97; the loss is Swin −7.2, RN50 +1.6, ConvNeXt −0.3); aug rot90 / colour / CutMix = 55.5 / 55.1 / 44.1 (51.61 vs 52.19, −0.58). Final: −1.59 / −1.97 / −0.58 vs `gvardiol_v3` → not a win on any yardstick, all three slightly below. `foden_v9__acc4u200` step 50 official 68.10 / 0.7236 vs `foden_v9` 66.72 / 0.7167 (+1.38).
- 09:35 2026-11-13 — **`foden_v9__acc4u200` done + 4 submissions (user: "submit this one and 2 robust best ones … maybe a blend … then take a break from compute").**
  - `foden_v9__acc4u200` (foden_v9 + `--accum 4 --accum-until 200` on K = 1 = 4 × 2048 outer real images per step until 200): final seed-42 83.09 / 0.7985 (n = 10); best checkpoint 83.19 / 0.7990 at 1850 vs `foden_v9` 83.23 / 0.7993. Led at 50–200 (+1.4 → +0.6), then within ±0.9 to the end → a tie with `foden_v9` on the local val (no gain from early accumulation on top of the 2048 outer batch).
  - Robust picks = the two best sets on all three yardsticks: `gvardiol_v3` (59.16 / 54.48 / 52.19) and `gvardiol_v4` (58.79 / 53.87 / 51.92); submitted their nested 10-image eval sets (`<run>/eval/submission.csv`, the set the yardsticks score).
  - Blend = union of the two methods' sets (no pixel mixing — composite ruling): `outputs/runs/blend__foden-v9-acc4u200+gvardiol-v3/` (10 foden_v9__acc4u200 + 10 gvardiol_v3 images, n = 20), one seed-42 eval (the only extra GPU use): 57.09 / 0.6333 — adding the robust images costs 26 points of val acc vs foden alone (the eval-aware images depend on being the exact 10-image batch), plus the n = 20 size penalty.
  - Checks per file: 4,050 test rows = test.csv filenames, labels ⊂ classes.json, sentinel `__num_train_images__,<n>`, 4,052 lines incl. header `filename,label`, local competition score < 0.81.
  - Kaggle (local → **public**, offset): `foden_v9__acc4u200` 0.7985 → **0.79962** (+0.0011; new team best, +0.00012 over `foden_v9` 0.79950), ref 58300527; `gvardiol_v3` 0.6479 → 0.65443 (+0.0065), ref 58300534; `gvardiol_v4` 0.7232 → 0.72555 (+0.0024), ref 58300537; blend 0.6333 → 0.63800 (+0.0047), ref 58300540. Files in outputs/submissions/.
  - Compute paused at the user's request: queue emptied (runner exited 09:21); the 5 pending lines (mix50, mix70, flow_prior_w64, smoke__flow8-it20, hpool16k2__real20__it500-flow8) saved in the session scratchpad as pending_paused_20261113.tsv. Status cron stopped.

- 23:55 2026-11-13 — **`hpool16k2__mix50-gauss20__it500` done** (`gvardiol_v3` recipe, 500 it, init 0.5·real20 + 0.5·gaussian20 via `scripts/make_mix_init.py`). Seed 42: 49.31 / 0.6296. ViT seeds 0–2: 51.19 / 56.15 / 59.16 → **55.50**, vs real it500 control 55.58 (−0.08) and noise it500 control 52.36 (+3.14): the half-real start recovers the whole real-vs-noise gap, no gain beyond real. Panel 26.6 / 60.7 / 64.7 → 50.67 (real it500 52.34, noise 47.64); aug 54.0 / 52.5 / 42.6 → 49.71 (49.08, 46.24). Submitted (ref 58321933, user-approved): public 0.63678. Below `gvardiol_v4` (58.79 ViT) → not a robust-pick replacement. Queue resumed 20:45 after the compute break; `flow_prior_w64` trained 40k steps (EMA val loss 0.076, round-trip MAE 0.071), `mix70` running.

- 01:50 2026-11-14 — **`hpool16k2__mix70-gauss20__it500` done** (init 0.7·real20 + 0.3·gauss20). Seed 42: 50.77 / 0.6369 (best of the three it500 inits on seed 42; real it500 49.98). ViT seeds 0–2: 51.78 / 55.80 / 58.59 → **55.39** (real it500 55.58, mix50 55.50, noise 52.36): the seed-42 lead does not carry over to other seeds. Panel 33.0 / 61.5 / 62.8 → 52.41 (real 52.34); aug 53.6 / 53.4 / 41.2 → 49.40 (real 49.08). Submitted (ref 58323897, user-approved): public 0.64196. Not a robust-pick replacement (gvardiol_v4 58.79).
- 01:50 2026-11-14 — **`smoke__flow8-it20` ran clean** (exit 0, 20 it) but shows a plumbing problem: the flow init z0 = G⁻¹(real20) with 8 Euler steps maps back to images with sim val acc **13.95 %** at step 0 vs **47.83 %** for real20 itself (mix70 init 17.1 %) — the 8-step round trip destroys most of the class signal (prior round-trip MAE 0.071 was measured at 16 steps). `hpool16k2__real20__it500-flow8` started 01:44 with this start; left running (no stop without the user's say).
- 04:10 2026-11-14 — **`hpool16k2__real20__it500-flow8` done** (latent z through the frozen flow prior, 8 Euler steps, 500 it). Seed 42 50.22 / 0.6342 (real it500 49.98). ViT seeds 0–2: 55.93 / 56.37 / 50.42 → 54.24 (−1.34 vs real it500; seed 2 is the outlier). **Panel 33.7 / 66.6 / 66.2 → 55.51 (+3.17 vs real it500, and above gvardiol_v3 54.48 / v4 53.87 at half the iterations)**; aug 53.4 / 49.4 / 42.4 → 48.42 (−0.66). Misses the win rule (≥ 2 on one yardstick, no loss > 1.3) by 0.04 on ViT → borderline, inconclusive — the first arm to move the architecture panel by > 3. Submitted (ref 58327858): public 0.63925. Not a robust-pick replacement (ViT 54.24 < v4 58.79; public 0.639 < 0.726). Auto-queued follow-up (one change: 1000 it): `hpool16k2__real20__flow8`, started 04:08, ETA ~07:50 + evals. (A first queue attempt cut the command at an embedded newline when copied from history.tsv → exit 2 at once; rebuilt from the saved pending line.)
- 08:15 2026-11-14 — **`hpool16k2__real20__flow8` done** (1000 it, otherwise = it500-flow8). Seed 42 39.19 / 0.5790; ViT seeds 0–2 40.49 / 40.72 / 35.65 → 38.95; panel 32.7 / 46.6 / 47.9 → 42.40; aug 36.1 / 37.0 / 27.4 → 33.52 — far below the 500-it flow arm (54.24 / 55.51 / 48.42). Official val stayed at 23–29 % from step 100 to 450 (lr ≥ 0.005), then climbed to ~38 % and plateaued. Read: the latent path does not tolerate lr ≈ 0.01 for long; the 1000-it result is a schedule failure, not a verdict on the prior. Next formulation: `__lr0.5x` (1000 it, --lr 0.005). Submitted (ref 58333900): public 0.57406. Queue empty; status loop stopped. Final picks unchanged: `foden_v9__acc4u200` (leaderboard), `gvardiol_v4` (robust).

## 2026-11-15 — Solution report for the Kaggle write-up (user request)
- `docs/report/solution_report.html` + `docs/report/figs/` (9 PNGs): timeline of all 10-image runs with submissions, seed-42 vs unseen-seed dumbbell, cross-architecture panel, official curves for four milestone runs, robustness-campaign deltas with the replicate noise floor, image strips (evaluation-aware start/final, robust start/final, noise/flow, step progression). Text: setup, timeline table, variant A (evaluation-aware: what exactly is replayed and its cost on other seeds), variant B (random-head robust), findings F1–F11 split into positive / negative, next steps, reproducibility.
- Figures generated by a one-off matplotlib script (run via `uv run --with matplotlib`, no dependency added); numbers come from `docs/LEADERBOARD.md`, `docs/RESEARCH_FINDINGS.md`, `outputs/runs/*/official.jsonl` and the Kaggle submissions list. To be converted to Markdown for the Kaggle post after review.
- 2026-11-15 update (user): final submissions starred in the timeline; new pure-noise study figures (`10_noise_progression.png`, `11_same_init_arms.png`, `12_lockin.png`); setup paragraph (RTX 5090 32 GB, torch 2.14+cu130, per-step costs); references section; `docs/report/solution_report.md` = the same report in Markdown for the Kaggle post (figures referenced as `figs/*.png`, to be uploaded).
- The report uses descriptive names instead of run names. Mapping: `wang2018__noise` = `olm`; `wang2018__typical-real` = `mbappe`; `typical-real__eps-curriculum` = `mbappe_v3`; evaluator-selected start = `haaland`; `headaware-s40` = `salah_v7`; `headaware-s80-b512` = `salah_v14`; `nested2to1` = `odegaard_v3`; `exactcrops` = `foden`; `exactcrops-view` = `foden_v7`; `exactcrops-view-b2048` = `foden_v9`; `exactcrops-view-b2048-acc4` (Final A) = `foden_v9__acc4u200`; `siamese-k2` = `modric`; `siamese-k4` = `modric_v7`; `hpool16-k2` = `gvardiol`; `hpool16-k2-λ0` = `gvardiol_v3`; `hpool16-anchor-k4` (Final B) = `gvardiol_v4`; `hpool16k2__noise-gauss20` = `gvardiol_v11`.

## 2026-11-15 — generative last shot, literature-grounded (user: "what is proved to work, extrapolate from there")
- Literature pass (GLaD CVPR'23, H-GLaD, LD3M, D4M CVPR'24, Minimax diffusion CVPR'24, IGD ICLR'25, MGD³ / D³HR ICML'25, ECCV'24 DD-challenge generative track). Only GLaD-family (optimise through a frozen generator) is evidenced at ipc 1 with hard labels and a ViT-B/16 in the cross-arch panel; its key ablation: optimise an *intermediate* generator layer, not the input latent. Sample-then-select methods (D4M, Minimax, IGD, MGD³, D³HR) are evidenced at ipc 10–100, mostly with soft-label evaluation; D4M reports degradation at ipc 1/10.
- New `--flow-t-start` (distiller + `flow_prior.integrate/sample/invert`): optimise the flow's state at time t*, decode with the remaining steps (GLaD intermediate-layer analogue). Round trip on real20 (MAE, 1/8 grid): t*=0 8 steps 0.085 · t*=0.25 6 st 0.029 · t*=0.5 4 st 0.023 · t*=0.75 2 st 0.015 (t*=0 at 32 steps 0.044). Inverted t=0 states have std 0.48–0.80, not 1.
- New `scripts/generative_baseline.py` (eval-only, train/ only). Modes: `mean` (decode class-mean latent) → flat colour patches / black (negative, not scored); `gauss` (draw from the class's diagonal latent Gaussian, keep max ViT margin) → smooth textureless images, margins mostly < 0 (negative, not scored); `pool` (4096 unconditional samples z~N(0,I), 16 steps; per class the max margin cos(own ImageNet-ViT class mean) − max cos(others), class means from cached train embeddings) → realistic class-typical images. Scored: `genpool__flow-n4096` (10 images). Init set `outputs/init_sets/genpool_n20_s0` (top-2 per class; nested image = top-1; margins re-computed under GPU contention differ by ≤ 0.002 from the n4096 run, PNG bytes differ slightly — cuDNN/bf16 nondeterminism).
- Queue (backup `outputs/queue/pending_flowmid_genpool_2026-11-15.tsv`): `hpool16k2__real20__it500-flow8-t05` (running, start sim 21.9 % vs 14.0 % for flow8 at t*=0) → `hpool16k2__genpool20__it500-flow8-t05` → `__real20__it500-flow8-t025` → `-t075`. Controls: `real20__it500` (ViT 55.58 / panel 52.34), `real20__it500-flow8` (54.24 / 55.51).
- Plumbing slip: the first queue lines were built with `echo` and mangled the embedded `printf '%s\t%s\n'` → three instant exit-2 runs and bogus dirs (removed); garbage lines remain in history.tsv 16:31. Lines rebuilt with Python and `bash -n`-checked.
- Global CLAUDE.md: new rule to actively surface open NEXT_STEPS_* ideas.
- 18:45 `hpool16k2__real20__it500-flow8-t05` done: seed 42 50.62 / 0.6362; ViT seeds 0–2 54.35 / 57.63 / 54.47 → **55.48** (real it500 55.58, −0.10; flow8 t*=0 54.24, +1.24). Panel queued in the panel lane.
- 18:50 **Per-class diagnostic + swap search (user: best per-class combination in both branches, submissions that beat the picks).** `scripts/per_class_recall.py` (inference on existing eval_seed best.pt; accuracies reproduce the leaderboard) → `outputs/per_class/recall.csv`; column-max ceiling ≈ +2.5 over gvardiol_v3 (upper bound, biased: recall is not attributable to one image, max over noisy cells). New `scripts/swap_search.py`: greedy per-class swaps with the real baseline.py retrained per trial; decisions on validation half A (sha1(filename) parity), half B reported only; checkpoint selection by baseline.py on full val as official. Runs: `outputs/swap_search/evalaware` (base foden_v9, seed 42, pool foden_v9__acc4u200 / v7 / v3 / foden / v8 / v2; base reproduces 83.23 exactly) and `outputs/swap_search/robust` (base gvardiol_v3, seeds 0–2, pool gvardiol_v4 / mix50 / pyr / real20__it500 / real20__it500-flow8). Generative queue held for GPU (lines in `outputs/queue/pending_held_submissions_2026-11-15.tsv`).
- 18:50 User: "submit everything after it finishes — we're out of time"; keep 2 slots for generative sets. Submitted `hpool16k2__real20__it500-flow8-t05` (local 50.62 / 0.6362) and `genpool__flow-n4096` (local 36.52 / 0.5657) from `outputs/submissions/`. Resumed only `hpool16k2__genpool20__it500-flow8-t05` from the held queue (t025 / t075 stay held: no time). Swap-search results get submitted when they finish.
- 19:10 `hpool16k2__genpool20__it500-flow8-t05` crashed at start (CUDA OOM: distiller ~18 GB + 6 concurrent swap-search baseline trainings ~3 GB each). Partial dir moved to `outputs/runs/_oom_…_1856`. Auto-restart armed: a watcher starts it via the queue runner as soon as the evaluation-aware search exits. Correction: the panel lane was NOT running since 2026-11-14 08:12 (my earlier `pgrep -f run_panel.sh` matched its own shell) — `genpool__flow-n4096` and `…-flow8-t05` have no panel numbers yet; deferred until the GPU frees.
- Robust search accepted class_00 ← real20__it500 on A +0.08 pt (B −0.22) — far below the ~2-pt noise of a 3-seed half-split difference; the greedy has min-gain 0, so accepted swaps are noise-level unless B confirms at the end.
- 19:38 **Evaluation-aware swap search done** (61 trials, seed 42, deterministic: base reproduced 83.23). Only accepted swap: class_06 ← foden_v8 (half A 83.54 → 83.59 = +1 image; half B 82.92 → 82.72; full 83.23 → 83.16). Two other swaps tied A exactly (class_01 ← foden_v8, class_03 ← foden_v9__acc4u200). Read: foden images are co-adapted to the seed-42 trajectory; no swap transfers a gain. Submitted per user instruction as `swap__evalaware` (test predictions from the search trial `t044_class_06_foden_v8/seed42`, identical set; a re-train OOMed next to the distiller): local 83.16 / 0.7989 — not expected to beat foden_v9__acc4u200 (public 0.79962).
- 19:35 Robust search crashed at trial t011 (race: three seed workers built the same eval_data symlinks → FileExistsError). Fixed (eval_data built once per trial; deterministic tags = class_pool_sha1(source); `--init-source` / `--skip-classes` to resume; inference batch 64) and resumed from class_00 ← real20__it500, skipping classes 00–01.
- 19:45 Public scores: `swap__evalaware` **0.79888** (local 0.7989; foden_v9__acc4u200 0.79962, foden_v9 0.79950 → no gain, as predicted by half B); `hpool16k2__real20__it500-flow8-t05` 0.63900 (local 0.6362; t*=0 flow8 0.63925); `genpool__flow-n4096` 0.56172 (local 0.5657). 3 submissions today.
- 20:25 Robust search died at class_06 (CUDA OOM in two seed trainings next to the genpool20 distiller). Added retry (4 attempts, 60 s apart) per seed trial; resumed from state (class_00 ← real20__it500, class_02 ← pyr, class_04 ← gvardiol_v4; classes 00–05 decided; current A 58.84 / B 59.99 vs base 58.25 / 60.09). genpool20 at step 50: official 40.05 (real20 t05 at 50: 36.52).
- 20:55 **Robust swap search done.** Final set = gvardiol_v3 with class_00 ← real20__it500, 02 & 06 ← noise-gauss20__pyr, 04 & 08 ← gvardiol_v4, 09 ← real20__it500-flow8. ViT seeds 0–2: 58.00 / 61.11 / 62.64 → **60.58** (gvardiol_v3 59.16 +1.42; gvardiol_v4 58.79 +1.79). Half A 58.25 → 60.21 (selection half); **half B 60.09 → 60.97 (+0.88, honest estimate; inside the ~2-pt 3-seed noise)**. Most of it came from the last swap (class_09: A +1.21, B +0.96). Seed 42: 56.79 / 0.6670 (v4 0.7232, v3 0.6479). Submitted `swap__robust` (ref 58397592): public **0.67295** (v4 0.72555, v3 0.65443). Panel not run (GPU busy) — appended to cross_arch/sets.tsv for after the deadline.
- 22:25 **`hpool16k2__genpool20__it500-flow8-t05` done** (init = `genpool_n20_s0`: flow-prior generate-then-select, top-2 per class; distilled through the flow at t*=0.5, 4 Euler steps, 500 it). Seed 42 57.06 / 0.6684 (official val climbed 16.1 → 40.1 @50 → 56.7 @300, plateau ~57). **ViT seeds 0–2: 57.46 / 60.35 / 61.41 → 59.74** — vs its real-start twin `real20__it500-flow8-t05` 55.48 (+4.26), real it500 control 55.58 (+4.16), and above the 1000-it robust picks gvardiol_v3 59.16 / v4 58.79 at half the iterations. One distillation seed, one init draw — the init-draw spread is ~3 on panel (F9); needs a second genpool seed and the panel. Submitted (ref 58400179): public **0.66950** (v4 0.72555, swap__robust 0.67295). 5 submissions today.
- 22:35 Panel (RN50 / ConvNeXt-T / Swin-T × seeds 0–2, baseline aug) for today's sets: `hpool16k2__genpool20__it500-flow8-t05` 42.25 / 73.37 / 69.28 → **61.63** (gvardiol_v3 54.48, v4 53.87, real20__it500-flow8 55.51, real20__it500 52.34 → +7.15 over v3); `hpool16k2__real20__it500-flow8-t05` 38.17 / 65.38 / 66.24 → 56.60; `swap__robust` 38.55 / 64.08 / 60.46 → 54.36 (= v3 54.48: the ViT-selected swaps do not transfer); `genpool__flow-n4096` (no distillation) 28.98 / 60.35 / 60.07 → 49.80 (undistilled real10 haaland 47.89). Unseen-augmentation evaluators still running.
- 22:55 **Evaluator training-budget sweep (user: evaluate with more than 5 steps — 10 / 100 / 200 / 500 / 1000; robust set across backbones, evaluation-aware set too).** `scripts/eval_cross_arch.py` gains `--epochs` (cosine over the whole run, as baseline.py `--epochs`; 1 epoch = 1 step at n = 10) and `--val-every` (default max(1, epochs // 20); best_val over those checks, last_val also recorded); defaults reproduce the old 5-epoch behaviour (pre-change copy in session scratchpad). Output `outputs/eval_budget/<set>/<arch>_s<seed>_e<E>.json`. Lanes (`outputs/eval_budget/run_lane.sh`): gvardiol_v4 and hpool16k2__genpool20__it500-flow8-t05 × {vit_b_16, resnet50, convnext_tiny, swin_t} × seed 0; foden_v9__acc4u200 × vit_b_16 × seeds 42, 0. Smoke: gvardiol_v4 ViT seed 0 at 10 epochs **72.22** vs 55.60 at the official 5.
- 23:10 User: show the evaluation-aware pick on the panel too ("how wrong it may be on other backbones"). Launched for `foden_v9__acc4u200`: ViT (baseline recipe) + RN50 / ConvNeXt-T / Swin-T × seeds 0–2 at 5 steps, the unseen-aug ViT evaluators, then the budget sweep 10–1000 on the panel archs (seed 0). Added to cross_arch/sets.tsv so the leaderboard lists it.
- 23:45 Report note (user): in the Nov-15 section, tie the ResNet-50 results to the earlier stem finding — ViT-distilled pixel sets carry ViT-patch-scale (16 px) grid texture that patchify-stem nets (ViT, ConvNeXt-T, Swin-T) use and small-kernel conv stems (ResNet-50, VGG-16) do not; Final A/B fail on RN50 and get worse with longer evaluator training (B: 30 → 17), while the flow-constrained generated-start set holds ~60 % on RN50 (cannot carry that texture) — consistent with, and a qualification of, the stem explanation. Carry over the other existing conclusions where the new results bear on them (real vs noise start, prior lifts panel, random heads vs seed-42 fit).
- 23:59 Evaluator-budget sweep complete (65 runs, `outputs/eval_budget/`) + Final A panel/aug (`outputs/cross_arch/foden_v9__acc4u200/`: ViT 0–2 45.18, panel 43.73, aug 40.66). Report updated locally (`docs/report/solution_report.{html,md}`, new section 6, figs 13–14, TL;DR/timeline/next steps/refs; ResNet-50 result tied to the patch-stem finding as the user asked) and artifact republished (v2). RESEARCH_FINDINGS: F11 update, new F12 (generated start + flow t* = 0.5), F13 (evaluator budget / stem gap), F14 (swap search). Leaderboard rebuilt. Status cron stopped. Backups of the pre-update report in the session scratchpad.
- 23:05 UTC 2026-11-15 — Last-hour submissions (user): `hpool16k2__real20__acc4u200`, `hpool16k2__noise-gauss20__acc4u100`, `foden_v7` (sentinel row added; files in outputs/submissions/). Public: real20__acc4u200 0.64641 (local 0.6425), noise-gauss20__acc4u100 0.64406 (local 0.6391), foden_v7 0.79851 (local 0.7952; below Final A 0.79962). Final selections on the Kaggle page are the user's (CLI cannot set them).
- 23:07–23:34 UTC 2026-11-15 — **Training-time "TTA" sweep** (user; `scripts/tta_search.py`, outputs/tta_search/): one deterministic single-image transform applied to all 10 images (no multi-image composites — host ruling), real baseline.py per trial. Aware = foden_v9__acc4u200 at seed 42 (base 83.01 in this harness): flips 49.6–52.2, zoom90 43.1, avg-hflip25 68.4, blur50 78.6, sharpen50 79.3 — the set is co-adapted to the exact crop grid; mild tonal changes within ±0.5 (contrast95 83.14 [B 83.07 vs 82.97], contrast90 83.14, sharpen10 83.14, bright98 83.06, contrast105 83.01, contrast97 82.96, sat90 82.69). Robust = gvardiol_v4, seeds 0–2 (base 58.82): sharpen50 54.16, zoom90 55.19, avg-hflip25 ~53, contrast115 57.26, sat120 57.72, hflip 58.10, sat90 58.72, contrast95+sat90 59.06, **contrast95 59.21** (seed 42 68.12 vs 68.02). All gains are inside run-to-run noise (single seed / 3 seeds). Submitted `tta__evalaware-contrast95` and `tta__robust-contrast95` (public: next line).
  Public: tta__evalaware-contrast95 **0.79999** (Final A 0.79962, +0.0004 ≈ +1 test image); tta__robust-contrast95 **0.72604** (Final B 0.72555, +0.0005). Both marginal, consistent with the local deltas; both are the new best public score of their track.
- 10:30 2026-11-16 (post-challenge) — Report v3: late submissions table + training-time TTA null (artifact + local html/md). **Confirmation queue for the generated-start result (F12)**, all 500 it, flow t*-grid as before, panel lane auto-starts after each: (1) `hpool16k2__genpool20__it500-flow8-t05-s2` (distillation seed 2, same init) — running; (2) `…__it500-flow8-t025`, (3) `…__it500-flow8-t075` (t* sweep with the generated start); (4) `hpool16k2__genpool20-iseed1__it500-flow8-t05` (second generate-then-select draw, `outputs/init_sets/genpool_n20_s1`; first attempt failed at start — generative_baseline writes `candidate/`, renamed to `images/` as for s0; failed dir kept as `_failed_…_1019`). ~2.5–3 h each.
- 12:35 2026-11-16 — `hpool16k2__genpool20__it500-flow8-t05-s2` done (distillation seed 2, same generated start). Seed 42 53.80 / 0.6521 (seed-1 run 57.06). **ViT seeds 0–2 60.40 / 60.77 / 59.04 → 60.07** (seed 1: 59.74). Panel RN50 41.7/31.6/34.5, ConvNeXt 63.3/70.2/70.1, Swin 71.6/68.2/69.2 → **57.81** (seed 1: 61.63; Final B 53.87; real-start twin 56.60). Aug rot90 59.3 / color 56.2 / cutmix 44.8 → 53.42 (53.75). ViT result replicates; panel −3.8 between distillation seeds (≈ F9 floor), two-seed mean 59.72 still +5.9 over Final B. F12 updated, leaderboard rebuilt. Next: `…-t025` running (started 12:18).
- 14:35 2026-11-16 — `hpool16k2__genpool20__it500-flow8-t025` done (generated start, flow state at t* = 0.25, 6 steps). Seed 42 48.52. **ViT seeds 0–2 54.52 / 56.62 / 53.90 → 55.01**; panel RN50 44.4/31.7/32.4, ConvNeXt 63.7/65.0/67.4, Swin 70.1/59.6/66.8 → **55.68**; aug rot90 54.8 / color 52.5 / cutmix 39.7 → 49.02. vs t* = 0.5 (two-seed mean 59.91 / 59.72 / 53.59): −4.9 / −4.0 / −4.6 — a clear loss, beyond the panel floor. Earlier optimised state (closer to the noise end) loses what the generated start bought. F12 updated, leaderboard rebuilt. `…-t075` started 14:33.
- 16:45 2026-11-16 — `hpool16k2__genpool20__it500-flow8-t075` done (generated start, flow state at t* = 0.75, 2 steps). Seed 42 55.78 / 0.6620. **ViT seeds 0–2 57.90 / 64.42 / 62.05 → 61.46** (best of any set); panel RN50 46.4/42.4/35.9, ConvNeXt 73.3/74.3/74.7, Swin 69.8/60.4/68.8 → **60.68**; aug rot90 61.6 / color 59.9 / cutmix 49.2 → **56.88** (best of any set). t* sweep monotone on ViT/aug (0.25 / 0.5 / 0.75); panel 55.7 / 59.7 / 60.7. Confound: later t* = more exact inversion of the start. F12 updated, leaderboard rebuilt. Run 4 (`genpool20-iseed1`) started 16:33.
- 18:55 2026-11-16 — `hpool16k2__genpool20-iseed1__it500-flow8-t05` done (second generate-then-select draw, pool seed 1). Seed 42 56.37 / 0.6649. **ViT seeds 0–2 61.75 / 62.05 / 60.59 → 61.46**; panel RN50 48.4/39.4/37.9, ConvNeXt 68.7/73.6/74.0, Swin 71.2/70.8/73.8 → **61.97**; aug rot90 60.2 / color 57.9 / cutmix 48.2 → **55.42**. **Confirmation queue complete.** Generated start + flow t* = 0.5 over 3 runs: ViT 60.42 ± 0.9, panel 60.47 ± 2.3, aug 54.20 ± 1.1 — +4.9 / +3.9 / +4.5 over the real-start twin, +1.6 / +6.6 / +2.3 over Final B. F12 → supported. t* sweep: 0.25 55.01 / 55.68 / 49.02; 0.75 61.46 / 60.68 / 56.88. Report section 6.1 + artifact updated; status loop stopped. Queue empty, GPU idle.

## 2026-11-16 — ViT evaluator-budget sweep at three seeds for both submitted sets
What/why: user wanted the budget table (10–1000 steps) with 3 seeds incl. the fixed one for both final sets; only seed 0 (both) + seed 42 (Final A) existed. Ran `outputs/eval_budget/run_lane.sh` for foden_v9__acc4u200 seed 1 and gvardiol_v4 seeds 1 and 42 (ViT-B/16, 3 lanes in parallel, ~25 min). Logs `outputs/eval_budget/lane_{foden_s1,v4_s42,v4_s1}.log`.
Result (best val acc %, steps 5/10/100/200/500/1000; 5 = official runs):
- Final A mean of seeds 0/1/42: 55.7 / 71.1 / 81.1 / 80.9 / 81.1 / 79.8 (seed 1: 39.7 / 62.0 / 78.9 / 78.8 / 79.0 / 77.3)
- Final B mean of seeds 0/1/42: 60.5 / 75.3 / 82.5 / 82.7 / 82.9 / 83.0 (seed 42: 68.0 / 81.3 / 82.2 / 82.6 / 82.8 / 83.0; seed 1: 57.9 / 72.5 / 83.5 / 83.7 / 83.8 / 83.8)
- From 100 steps Final B leads on the 3-seed mean with std < 1; Final A's seed-42 advantage is only large at ≤ 10 steps. Added to report §6.2 (artifact republished) and F13.

## 2026-11-17 — ORACLE CONTROL (post-competition, user-requested): test labels as early stopping for Final A
What/why: user asked, after the competition closed, for a control measuring how much a test-selected evaluation-aware set would gain over our validation-selected one. This is the only sanctioned use of test labels; everything lives in `outputs/oracle_test/` and is never a submission input.
- Test labels: public EuroSAT-RGB (Zenodo 7711810) matched to competition images by cosine similarity after per-image/channel standardisation (`scripts/oracle_test_labels.py`). The hosts shifted brightness/contrast and added mild noise (no exact pixel matches; geometry unchanged). Check on train+val: 22,940 / 22,950 labels recovered (99.96 %); recovered test class counts = EuroSAT proportions ±1. Expected label error ≈ ±0.05 pt.
- Sanity: Final A (`foden_v9__acc4u200`) full-test acc 83.28 % → score 0.7995 vs public 0.79962 (public subset).
- `scripts/oracle_test_select.py` scored all 3,492 saved seed-42 evals (finals + every 50-step snapshot, 189 runs) → `outputs/oracle_test/all_evals.csv`.
- Result: Final A val 83.09 / test 83.28 (val-selected, what we shipped). Oracle (best snapshot by test, over all evaluation-aware runs) = Final A at iter 1050: test 83.51 (val 82.44). Gap recovered: +0.23 pt accuracy (≈ 9 test images), +0.0012 score, and that is an upper bound inflated by max-of-42 selection noise. Val/test correlation over Final A's snapshots 0.998; test − val over all 3,337 n=10 evals: mean +0.18, sd 0.59 pt.
- Reading: validation was an almost perfect stand-in for test; early stopping on test buys nothing material.
- 2026-11-17 11:14: launched the stronger oracle `oracle__foden-v9-acc4u200__testpool` = Final A's exact command + `--real-pool test-oracle` (new distiller flag: the outer loss is scored on the 4,050 test images with recovered labels instead of train; init still the real-train `haaland` selection). Snapshots every 50 steps get the official seed-42 eval as usual; test accuracy read with `oracle_test_select.py`. ETA ~4.7 h.
- 2026-11-17 15:59: `oracle__foden-v9-acc4u200__testpool` finished (exit 0). Final (step 2000) val 82.47 / test 84.62 (score 0.8062); best by test step 1750: 84.69 (0.8065). vs Final A 83.28 test: +1.34 (last step), +1.41 (best); vs Final A test-selected 83.51: +1.11 / +1.18. From step 1000 on: +1.04 test / −0.67 val against Final A at the same step; oracle test−val gap +2.05 (fits the test images). Report §6.5, F15 updated.

## 2026-12-15 — Wrap-up: repo split into `main` (the two submitted solutions) and `experiments` (everything)
What/why: user asked to close the project. Final Kaggle standing (leaderboard pulled 2026-12-15): **5th of 34 teams, 0.79999**
(public = private; the scoring file is `tta__evalaware-contrast95`, i.e. Final A with contrast × 0.95; Final A itself 0.79962,
Final B `gvardiol_v4` 0.72555, its contrast-0.95 variant 0.72604). Top of the board: 0.82666 / 0.82480 / 0.81925 / 0.80184.
- Branch `experiments` = the full campaign as it stood (all scripts, run records, queue, journal, findings, report, explainers).
- Branch `main` = only what is needed to reproduce Final A (`foden_v9__acc4u200`) and Final B (`gvardiol_v4`): setup, embedding
  cache, evaluator-in-the-loop selection, the distiller, the official-evaluator scorer, the contrast post-process, the two
  10-image sets with their configs and submitted CSVs under `solutions/`, and a README about the solution only.
- `outputs/runs/` was already gone from disk at the start of this session (only the git-tracked configs / official.jsonl
  survive, restored from git); who removed it and why is not recorded here.
- Competition data removed from disk after the split (`/kaggle/input/competitions/data-centric-land-cover-classification-challenge-26`);
  `scripts/setup_data.sh` re-downloads it.
