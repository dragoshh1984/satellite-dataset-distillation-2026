# Next steps — latent / feature-map-level distillation (parked backlog)

Status: **parked, not queued** (user, 2026-11-08 22:30). Queue it if the current queue
(`outputs/queue/pending.tsv`) runs dry or stops producing value. Hard goal unchanged (CLAUDE.md "Research goal"):
judge on ViT mean seeds 0–2, panel mean, unseen-augmentation mean, vs the matching control.

## Idea (user)

Store each synthetic image as a latent (a feature map) and render it to pixels with a frozen pretrained decoder;
the distiller optimises the latents. The submission is still 64×64 PNGs (baseline.py needs images), so the latent is
a **parametrisation** — like the pyramid arm — not a different output. Expected benefit: every image stays on the
decoder's natural-image manifold, which the literature reports transfers better across architectures.

## Prior work

| method | what is optimised | decoder | relevance |
|---|---|---|---|
| GLaD (Cazenavette et al., CVPR 2023) | GAN latent per image | frozen StyleGAN-XL (ImageNet) | reported better cross-architecture transfer — our hard goal |
| H-GLaD (Zhong et al., 2024) | intermediate GAN **feature maps**, layer by layer | frozen GAN | closest to "feature-map level"; also coarse-to-fine |
| LD3M (Moser et al., 2024), D4M (Su et al., CVPR 2024) | diffusion-VAE latents | frozen SD / LDM decoder | latent DD with diffusion priors |
| HaBa (Liu et al., NeurIPS 2022), IDC (Kim et al., ICML 2022) | shared bases + small per-image codes | learned jointly | factorised sets; IDC packs several low-res images into one (≈ composite — host ruling, avoid) |
| FreD (Shin et al., NeurIPS 2023) | frequency coefficients | inverse DCT | = our queued `dct16-lr4x` arm |

Token-pyramid version (same family, from the parked pyramid idea):
- **VAR** (Tian et al., NeurIPS 2024): multi-scale residual tokenizer, token maps 1×1 … 16×16, each scale encodes
  the residual of the coarser ones — the learned analogue of our 4/8/16/32/64 pixel pyramid. Use continuous
  (pre-quantisation) latents; coarse-to-fine = unfreeze scales one at a time.
- **TiTok / FlexTok** (2024 / 2025): 1-D coarse-to-fine token sequences; c2f = optimise the first k tokens first.

## Cheapest first arm

- Decoder: SD-VAE (f = 8). A 64×64 image = 4×8×8 latent (256 numbers vs 12,288 pixels). Frozen, fp32 for the
  backward pass.
- New `--param latent-sdvae` in the distiller: `render()` = decode(latents) → clamp → the existing pipeline;
  everything else (head pool, siamese K, outer loss, sim scores) unchanged.
- Init: encode the existing inits (`real20` and `gaussian_n20_s0_p0`) so each arm has its pixel control.
- Arms: `hpool16k2__real20__lat-sdvae` (control `gvardiol_v3`) and `hpool16k2__noise-gauss20__lat-sdvae`
  (control `gvardiol_v11`). lr needs a short sweep — latent steps are not pixel steps (same confound as pyramid).
- Smoke first: encode→decode round-trip error on the 20 init images; 6-step GPU smoke with memory checked.

Second arm if the first is promising: StyleGAN-XL (ImageNet) GLaD-style, or a VAR token pyramid decoded at 256 px
and downsampled.

## Checks before building

1. **Checkpoint provenance.** SD-VAE was trained on LAION-scale web data; confirm it is not a EuroSAT fine-tune and
   record the contamination risk. StyleGAN-XL / VAR on ImageNet are cleaner. No EuroSAT-fine-tuned checkpoints.
2. **Host rules.** A decoded single image is not a composite of training images; confirm on the forum if unsure.
3. **Manifold fit.** Satellite textures may be off the decoder's natural-photo manifold — round-trip error on
   real train images tells us before any distillation.
4. **Compute.** ≈ ×1.5–2 per step at 64 px (estimate, unmeasured) — measure in the smoke.

## What would make it worth queuing

The current queue has no winner yet, or the init runs (`cov-*`, `hagn`) also tie. Latent distillation is the only
direction with direct published evidence for cross-architecture robustness.
