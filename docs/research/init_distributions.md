# Starting distributions for learned image initialisations

Written 2026-11-05 for the class-free-init campaign (`docs/NEXT_STEPS_classfree_init.md`). Question: when an image
set is learned "from noise", which noise? White Gaussian pixels look like nothing the pretrained backbone has seen, so
the first optimisation steps are spent making the array image-like at all. Noise that already carries natural-image
statistics skips that phase and tends to stay lower-frequency.

Ordering of what matters, from Baradad et al. 2021, *Learning to See by Looking at Noise* (arXiv 2106.05963; networks
trained on purely procedural images): **power spectrum (1/f) > colour distribution > occlusion structure**. We take the
same ordering as the prior for which distributions to try.

| # | distribution | what it matches | cost | uses from EuroSAT | in sweep |
|---|---|---|---|---|---|
| 1 | white Gaussian N(μ, σ²) per pixel | nothing (flat spectrum) | none | per-channel mean/std | yes (control) |
| 2 | covariance-matched Gaussian | colour distribution only (3×3 channel covariance), spatially white | trivial | pixel mean + channel covariance | yes |
| 3 | 1/f^α "pink" noise | second-order spatial statistics; α fitted on the train set (natural images α ≈ 1, satellite tiles often steeper) | one FFT / image | average radial spectrum slope | yes (3 or 4) |
| 4 | phase-scrambled real spectrum | the exact per-channel 64×64 average amplitude spectrum of the train set, random phases | one FFT / image | average amplitude spectrum (aggregate statistic, not an image) | yes (3 or 4) |
| 5 | low-res Gaussian upsampled (8×8 or 16×16 → 64×64 bilinear) | band-limited, smooth blobs, no edges | trivial | mean/std | yes |
| 6 | GP / Perlin smooth fields | like 5 with controllable correlation length and 2–3 octaves | small | mean/std | no (refinement of 5) |
| 7 | dead leaves | occluding power-law discs filled with real colours: edges, occlusion, 1/f for free; Baradad's best procedural family; looks like parcels | ~50-line generator | colour distribution | yes |
| 8 | deep-image-prior output (noise → untrained small CNN) | arbitrary correlated structure set by random conv weights | small | none | no (arbitrary) |
| 9 | noisy real image (forward diffusion at some t) | realistic | none | a real image | no: it is a real image at heart; init no longer class-free or "learned from noise" |

**Excluded by the competition rules:** patch mosaics / quilting of several training images (composite of training
images, host ruling), and anything from an EuroSAT-trained generator or public EuroSAT copies (CLAUDE.md).

**Decision (user, 2026-11-05):** sweep 1, 2, 3-or-4, 5, 7 on arm 2 (the cheap basis arm), both downstream recipes;
carry the best 1–2 distributions into arms 3 and 1. Every distribution also gets a *raw* (un-optimised) 500-iter
downstream probe so the distribution's own effect is separated from the arm's optimisation.

Implementation: `scripts/make_init_set.py --dist {gaussian,covgauss,spectrum,lowres,deadleaves}`; statistics
(mean, channel covariance, average amplitude spectrum) are computed once from `train/` and cached under
`outputs/init_stats/`.
