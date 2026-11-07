# Literature bar for a *robust* n = 10 set (random evaluator seed, possibly other backbones)

Research pass, 2026-11-05. No GPU used, no code changed. 40 PDFs downloaded to `docs/research/papers/`
(index in §7); every number below was read from those PDFs and carries a PDF page index (`p.N` =
N-th page of the PDF file, which is not always the printed page number). Nothing is a verdict: the
bars are estimates with the extrapolation steps marked **[EXTRAP]**.

## 0. The plain version first

**Plain.** Nobody in the literature evaluates what our host evaluates: an ImageNet-pretrained ViT-B/16,
fully fine-tuned for five AdamW steps, from a random 10x768 head, on hard labels. The three paper
families that come closest each miss one ingredient: (i) pretrained-backbone distillation (LGM,
CLP-DD, SFM) trains a linear probe to convergence on a frozen backbone; (ii) decoupled distillation
(SRe2L, RDED, EDC, D4M, RD3) trains from scratch for 300 epochs with soft labels; (iii) classic
bilevel distillation (DD 2018, DC, MTT, GLaD) trains small ConvNets from scratch with hard labels.
So the literature cannot give us a level. It gives us three things we can use: **ratios** (how much a
set fitted to one init loses when the init becomes a distribution; how much pixel-optimised sets lose
across architectures), **orderings** (with hard labels, only realism/selection-style sets beat random
real images), and **the recipe that robust methods share** (augmentation in the loop, a fresh random
head every step, a low-frequency / realistic image parametrisation, real-image anchoring).

Anchored on our own measured numbers (gvardiol_v4 58.8 % mean on unseen seeds, 5-step real-gradient
oracle 65.9 %, box oracle 80.1 %), the realistic bar for a general-evaluation set is:

| bar | accuracy | competition score (n = 10) | what it assumes |
|---|---|---|---|
| conservative | **60 %** | **0.683** | today's head-pool recipe + more heads / EOT draws, no new mechanism |
| central | **66 %** | **0.713** | the set reproduces what the full real gradient does in 5 steps (the classic DD target) |
| optimistic | **73 %** | **0.748** | head-randomness penalty shrinks to the DD-2018 "random pre-trained weights" regime (<= 5 pts) |

For comparison: seed-42-fitted `foden_v9` 83.2 % -> 0.799, but 44.6 % -> 0.606 on unseen seeds;
`gvardiol_v4` today 58.8 % -> 0.677; best real-image selection (typical) 36.6 % -> 0.566.

**Score formula check.** The brief states "score ~ 0.5*acc + 0.4727". With n = 10 and 18,900 train
images, 0.5*(1 - ln 10 / ln 18900) = 0.5*(1 - 2.3026/9.8469) = **0.3831**, which also reproduces the
repo's own `foden_v9` 83.2 % -> 0.7993. All scores in this file use 0.3831; the 0.4727 constant
appears to be a typo (it would correspond to n ~ 1.7).

**Biggest robustness lever at IPC = 1, per the literature:** augmentation / expectation-over-
transformation inside the distillation loop, combined with a fresh random classifier head every step
(LGM: removing augmentation drops same-model 87.2 -> 68.6 and cross-model 77.8 -> 33.3; DD 2018:
training over a distribution of inits recovers 68-82 % of the fixed-init accuracy). Second: a
low-frequency / generative-prior parametrisation (LGM pyramid: cross-model 77.8 -> 67.1 without it;
GLaD: unseen-architecture accuracy +6 points at IPC = 1). Third: real-image anchoring, because with
hard labels only realistic sets beat random real images (Hard Truths, RD3, Distilled-vs-Coresets).

---

## 1. Our setting and the local anchors the bars are built on

Evaluator (`third_party/challenge_2026_public/baseline.py`, fixed): torchvision ViT-B/16
IMAGENET1K_V1, full fine-tune, AdamW lr 3e-5, wd 0.05, cosine over 5 epochs, batch 32 -> with
n = 10 exactly 5 optimizer steps; RandomResizedCrop(224, scale 0.75-1) + flips; new random
`nn.Linear(768, 10)`; seed 42; hard labels. Per-weight movement budget sum(lr_t) = 9.0e-5, i.e. the
head moves ~0.5 % of its init scale and is effectively frozen (`docs/research/vit_distillation_ideas.md`).

| local reference (all official val acc, n = 10) | seed 42 | seeds 0/1/2 mean | source |
|---|---|---|---|
| random real, 5 sampling seeds (`kagu`) | 30.3 (25.4-36.4) | - | sre2l_hard_truths.md §2 |
| most typical per class (`mbappe` step 0) | 36.6 | - | same |
| RDED factor-1 / CAD-Prune / CA2D f1 / SRe2L (as published) | 38.9 / 40.7 / 35.5 / 8.8-11.2 | - | same §3b |
| evaluator-searched selection (`haaland`) | 47.1 | - (selected with seed 42) | same |
| 5 Adam steps on the full real gradient (`oracle_steps.py`) | 65.9 | - | vit_distillation_ideas.md §0 |
| general set, fixed seed-42 head, random crops (`odegaard_v3`, 3 distill seeds) | 72.2 (71.85 +- 0.35) | - | same |
| general best (`modric_v7`) | 74.7 | 47.6 (43.8/44.7/54.2) | NEXT_STEPS_robust_objective.md |
| box oracle (any theta with |dtheta| <= B, random-crop CE) | 80.1 | - | vit_distillation_ideas.md §0 |
| exact-crop fitted set (`foden` / `foden_v9`) | 81.5 / 83.2 | 44.6 (42.6/41.3/50.0) | NEXT_STEPS |
| head-pool robust set (`gvardiol_v4`, K = 4 heads, anchor) | 68.0 | 58.8 (55.6/57.9/62.9) | NEXT_STEPS |

Two ratios we will reuse: fitted-set retention under a random head = 44.6/83.2 = **0.54**
(`foden`), 47.6/74.7 = **0.64** (`modric_v7`); with K = 4 heads in the loop = 58.8/68.0 = **0.86**
(`gvardiol_v4`). The evaluator-seed spread of the robust set is still 7 points (55.6 -> 62.9).

---

## 2. Extracted numbers

Legend: HL = hard labels, SL = soft labels, "scratch" = network trained from random init on the
distilled set, "probe" = linear probe on a frozen pretrained backbone. IPC = images per class.

### 2a. IPC = 1 (and the nearest low-IPC rows) on 10-class datasets

**From-scratch ConvNet, hard labels (classic protocol)**

| dataset / method | IPC 1 acc | full data | source (PDF page) |
|---|---|---|---|
| CIFAR-10: Random / Herding | 14.4 +- 2.0 / 21.5 +- 1.2 | 84.8 | NCFM Tab. 1 p.6; DC Tab. 1 p.6 |
| CIFAR-10: DC / DSA / DM | 28.3 / 28.8 / 26.0 | 84.8 | NCFM Tab. 1 p.6; DC p.6; DSA Tab. 1 p.6; DM Tab. 1 p.6 |
| CIFAR-10: MTT / FTD / IDM / NCFM | 46.3 / 46.8 / 45.6 / 49.5 | 84.8 | NCFM Tab. 1 p.6; MTT Tab. 1 p.5 |
| CIFAR-10: KIP (KRR FC1 / NN FC1), 10 images total | 39.3-40.5 / 36.2 | - | KIP Tab. 2 p.8 |
| CIFAR-10: RaT-BPTT / FreD / NSD / AutoPalette / MTT-LSS (survey compilation, some learn labels) | 53.2 / 60.6 / 68.5 / 58.6 / 65.3 | 84.8 | Evolution survey Tab. 2 p.17, text p.16, p.18 |
| CIFAR-10: DD 2018 (AlexCifarNet, 100 images total, fixed init / random init) | 54.0 / 36.8 +- 1.2 | ~80 | DD2018 Tab. 1 p.8 |
| ImageNette 128px (ConvNet-5): Random / DM / RDED / MTT / FRePo / NCFM | 23.5 +- 4.8 / 32.8 / 33.8 / 47.7 / 48.1 / 53.4 | 87.4 | NCFM Tab. 2 p.7; FRePo Tab. 3 p.8; MTT Tab. 4 p.7 |
| ImageWoof 128px (ConvNet-5): Random / DM / RDED / MTT / FRePo / NCFM | 14.2 / 21.1 / 18.5 / 28.6 / 29.7 / 27.2 | 67.0 | same |
| GLaD, 1 IPC, 128px, ConvNet (same arch): ImageNette MTT / DC / DM pixel | 41.8 / 34.2 / 30.4 | - | GLaD Tab. 6 p.13 |
| GLaD, 1 IPC, averaged over UNSEEN AlexNet/VGG11/ResNet18/ViT: ImageNette MTT / DC / DM pixel -> GLaD | 24.1 -> 30.4 / 28.2 -> 31.0 / 20.6 -> 21.9 | - | GLaD Tab. 1 p.5 |

**From-scratch ResNet-18, 224px, soft labels unless stated (decoupled protocol, RD3 "fair" re-evaluation)**

| dataset / method | IPC 1 | source |
|---|---|---|
| CIFAR-10: SRe2L / CDA / G-VBSM / DWA / EDC / D4M / RDED | 16.2 / 16.4 / 17.5 / 18.3 / 26.6 / 13.4 / 22.5 | RD3 Tab. 1 p.7 |
| CIFAR-10: random real, HL / SL | **16.4** / **25.5** | RD3 Tab. 7 p.17 |
| ImageNette: SRe2L / CDA / G-VBSM / DWA / EDC / Minimax / D4M / RDED | 26.6 / 25.4 / 28.9 / 29.7 / 33.6 / 28.8 / 27.7 / 31.4 | RD3 Tab. 1 p.7 |
| ImageNette: random real, HL / SL | **18.2** / **23.2** | RD3 Tab. 7 p.17 |
| ImageWoof: EDC / Minimax / RDED; random HL / SL | 24.4 / 23.8 / 20.3; 10.2 / 16.3 | RD3 Tab. 1 p.7, Tab. 7 p.17 |
| ImageNet-1K: EDC / Minimax / RDED; random HL / SL | 7.0 / 6.8 / 7.6; 0.7 / 5.2 | same |
| CIFAR-10 (EDC paper): RDED / EDC on RN18 | 22.9 / 32.6 | EDC Tab. 1 p.7 |
| ImageNet-10 (EDC paper): RDED / EDC on RN18 | 24.9 / 45.2 | EDC Tab. 1 p.7 |
| CIFAR-10 (CIM paper) ConvNet: G-VBSM / SRe2L / RDED / CIM; RN18: same | 21.2 / 22.2 / 28.9 / 37.4; 17.0 / 19.9 / 27.8 / 32.3 | CIM Tab. 1 p.13 |
| ImageNet-1K HL, IPC 1: Random / SRe2L / Minimax / D4M / RDED / Consistent-DD | 1.1 / 0.2 / 1.3 / 0.7 / 1.1 / 1.7 | Consistent-DD Tab. 7 p.18 |
| ImageNet-1K, IPC 1, RDED soft-label protocol: VLCP / ManifoldGD / FADRM+ / Random / AUM coreset | 5.0 / 6.1 / 5.9 / 5.3 / 6.4 | Distilled-vs-Coresets Tab. 8 p.16 |
| ImageNet-1K (Label-Worth) IPC 1: random real HL / random real SL (RN18 expert) / SRe2L | 0.6 / 6.6-7.3 / 2.9 | Label-Worth Tab. 1 p.4 |
| downsized ImageNet-1K IPC 1: RaT-BPTT / FRePo / DM / random real + SL | 10.77 / 7.5 / 1.5 / 8.0 | Label-Worth Tab. 4 p.14 |

**Pretrained frozen backbone, linear probe to convergence (closest to our evaluator family)**

| dataset / method, IPC 1, avg over CLIP / DINOv2 / EVA-02 / MoCo-v3 (ViT-B) | acc | source |
|---|---|---|
| ImageNet-100: Random / Neighbors / Centroids / LGM distilled / full data | 64.3 +- 2.4 / 77.4 / **80.6** / **87.2** / 92.8 | LGM Tab. 1 p.5 |
| ImageNet-1K: Random / Centroids / LGM distilled / full | 39.6 / 59.7 / 67.9 / 80.0 (DINOv2 alone: 75.0 vs 83.0) | LGM Tab. 1 p.5, text p.6 |
| ImageNet-100: LGM without DSA / with DSA / CLP-DD | 68.6 / 87.0 / 85.0 | CLP-DD Tab. 1 p.6 |
| ImageNet-1K: LGM w/ DSA / CLP-DD | 67.8 / 68.3 | CLP-DD Tab. 1 p.6 |
| ImageNet-100 DINOv2, IPC 1 / 3 / 5: Centroid / LGM / CLP-DD | 86.9/89.3/90.2 ; 82.6/86.3/87.8 ; 89.2/- /- | CLP-DD Tab. 3 p.7 |
| ImageNet-100, distil DINOv2 -> eval EVA-02, IPC 1/2/5/10: Random / MGD3 / LGM / SFM | 64.5/72.9/80.9/85.0 ; 77.0/80.9/83.5/85.8 ; 82.4/84.9/85.5/85.5 ; 86.2/86.5/87.5/88.4 | SFM Tab. 5 p.9 |
| ImageNet-1K CLIP: LGM 1 aug / LGM 3 aug / SFM 1 aug | 55.5 / 63.0 / 67.1 | SFM Tab. 2 p.7, text p.7 |

**Fixed pretrained network, one gradient step, 1 image per class (the exact "fixed-init" regime of `foden`)**

| task (AlexNet pretrained on ImageNet, 1 GD step x 3 epochs) | DD (fixed weights) | random real | optimised real | average real | fine-tune on full data | source |
|---|---|---|---|---|---|---|
| PASCAL-VOC | 70.75 | 19.41 +- 3.73 | 23.82 | 9.94 | 75.57 | DD2018 Tab. 3 p.9 |
| CUB-200 | 38.76 | 7.11 | 7.23 | 2.88 | 41.21 | same |

**Remote sensing / EuroSAT (no IPC = 1 remote-sensing result exists; closest rows)**

| setting | numbers | source |
|---|---|---|
| UCM (21 classes, 256px, ResNet-18 evaluator, 200 ep AdamW; evaluator init not stated), IPC 5 / 10 / 20: random real / K-means coreset / DPD | 78.95 / 83.67 / 80.10 ; 90.36 / 92.37 / 87.41 ; 95.47 / 96.25 / 90.02 (full 97.90) | DPD Tab. IX p.12, Tab. I p.7 |
| AID IPC 5, ResNet-18: DPD / best other (ManifoldGD) / full | 75.99 / 66.53 / 95.27 | DPD Tab. II p.7 |
| EuroSAT, CLIP ViT-B/16 + LoRA: zero-shot / 500 synthetic per class only / 16 real shots / both | 38.1 / 80.3-85.4 / 93.5 / 93.4-93.8 | DataDream Tab. 1 p.9 |
| EuroSAT, CLIP RN50 on synthetic data: % params tuned 0.02 / 62.5 / 92.2 -> acc | 55.37 / 55.28 / 52.09 (tuning more of the encoder on synthetic data hurts) | Synthetic-Ready Tab. 3 p.5 |

**Hard-label vs soft-label regime at low IPC (large scale; the ordering, not the level, transfers)**

| setting (ResNet-18, ImageNet-1K, IPC 10) | HL | SL (fixed) | SL + KD | source |
|---|---|---|---|---|
| random real | 5.10 | 19.96 | 28.82 | Hard Truths Tab. 1 p.4 |
| SRe2L / D4M / Minimax | 2.82 / 5.68 / 6.32 | 14.14 / 18.79 / 17.97 | 30.94 / 34.16 / 33.88 | same |
| RDED / CAD-Prune / CA2D | 14.34 / 12.57 / 15.25 | 19.27 / - / - | 32.10 / - / - | same; Tab. 3 p.8 |
| full dataset at the same compute | 41.86 | 41.86 | 41.86 | same |
| TinyImageNet ConvNet-D4 IPC 10, HL: random / K-centers / DM / DC / TM / DATM | 6.88 / 11.38 / 13.51 / 12.83 / 20.11 / 19.26 | SL: 26.07 / 27.11 / 16.12 / 7.23 / 26.11 / 28.43 | | Hard Truths Tab. 2 p.6 |
| CIFAR-100 ConvNet-D3 IPC 10, HL: random / K-centers / DM / DC / TM; CA2D factor 1 / CAD-Prune | 18.64 / 25.04 / 29.23 / 28.42 / 38.18; 20.95 / 22.95 | | | Hard Truths Tab. 6 p.15, Tab. 11 p.18 |
| compute-matched scoring checkpoint vs early checkpoint of a long run (CAD-Prune, IPC 50 / 100) | 40.21 vs 30.95 (+9.3) ; 47.40 vs 39.94 (+7.5) | | | Hard Truths Tab. 14 p.20 |
| ImageNette HL IPC 10 (Distilled-vs-Coresets): RN18 Random / Clustering / AUM / best DD (ManifoldGD) | 44.9 / 57.8 / 57.0 / 60.0 ; ResNetAP-10: 52.7 / 60.7 / 58.8 / 63.2 | | | DvC Tab. 4 p.9 |

### 2b. Cross-architecture transfer at low IPC

| setting | same arch -> unseen archs | relative loss | source |
|---|---|---|---|
| GLaD, **IPC 1**, ImageNette, ConvNet-distilled, pixel space: MTT / DC / DM | 41.8 -> 24.1 / 34.2 -> 28.2 / 30.4 -> 20.6 (avg AlexNet, VGG11, RN18, ViT) | -42 % / -18 % / -32 % | GLaD Tab. 6 p.13 vs Tab. 1 p.5 |
| GLaD, IPC 1, ImageNette, with generative latent prior: MTT / DC / DM | 38.7 -> 30.4 / 35.4 -> 31.0 / 32.2 -> 21.9 | -21 % / -12 % / -32 % | same |
| GLaD, IPC 1, ImageNet-A..E averages, pixel vs GLaD (MTT) | 33.4/34.0/31.4/27.7/24.9 -> 39.9/39.4/34.9/30.4/29.0 | +2.5 to +6.5 abs | GLaD Tab. 1 p.5 |
| LGM, IPC 1, ImageNet-100 probe: DINOv2-distilled same / cross avg; CLIP-distilled same / cross avg | 91.5 / 83.5 ; 84.9 / 77.8 | -9 % / -8 % | LGM Tab. 2 p.5 |
| LGM ablation, IPC 1, ImageNet-100, same-eval / avg-cross: full / -decorrelate / -pyramid / **-augment** | 87.2/77.8 ; 86.5/76.4 ; 85.7/67.1 ; **68.6/33.3** | aug removal: -21 % same, -57 % cross | LGM Tab. 3 p.7 |
| LGM, ImageNet-1K relative cross-model: CLIP-distilled -> MoCo 46.6 % of same-model; DINOv2 -> others 77-96 % | | | LGM Tab. 6 p.10 |
| SFM, ImageNet-100 IPC 1: **Centroids (real) selected with CLIP: same 77.1, cross avg 79.9** (no loss); SFM CLIP-distilled 86.7 same / 81.5 cross | real images are model-agnostic | | SFM Tab. 3 p.8 |
| MTT, CIFAR-10 IPC 10, ConvNet -> ResNet / VGG / AlexNet: MTT / DSA / KIP | 64.3 -> 46.4/50.3/34.2 ; 52.1 -> 42.8/43.2/35.9 ; 47.6 -> 36.8/42.1/24.4 | -28 to -47 % (MTT) | MTT Tab. 3 p.6 |
| NCFM, CIFAR-10 IPC 10: NCFM / MTT / DSA -> AlexNet / VGG / ResNet | 71.8 -> 67.9/68.0/67.7 ; 64.3 -> 34.2/50.3/34.2 ; 52.1 -> 35.9/43.2/35.9 | -5 % (NCFM) vs -47 % (MTT) | NCFM Tab. 4 p.7 |
| FRePo, CIFAR-10 IPC 10, Conv -> Conv without normalisation: DSA / DM / MTT / KIP / FRePo | 53.2 -> 36.4 ; 49.2 -> 35.2 ; 64.4 -> 41.6 ; 62.7 -> 58.2 ; 65.5 -> 65.5 | | FRePo Tab. 2 p.7 |
| DC, MNIST IPC 1, ConvNet-distilled -> MLP / LeNet / AlexNet / VGG / ResNet | 91.7 -> 69.6 / 85.3 / 85.1 / 83.4 / 90.0 | | DC Tab. 2 p.7 |
| Hard Truths, CIFAR-100 IPC 10 HL, same (ConvNet-D3) -> avg transfer (MLP, RN18, ...): TM / DM / K-centers / random | 38.18 -> 15.62 ; 29.23 -> 12.44 ; 25.04 -> 14.41 ; 18.64 -> 10.39 | DD advantage over K-centers shrinks from 1.52x to 1.08x | Hard Truths Tab. 6 p.15, Tab. 7 p.15 |
| Hard Truths, TinyImageNet IPC 10 HL: TM / DATM / K-centers / random -> avg transfer | 20.11 -> 5.50 ; 19.26 -> 5.22 ; 11.38 -> 3.91 ; 6.88 -> 2.49 | | Tab. 2 p.6, Tab. 8 p.17 |
| RD3, ImageNet-1K IPC 50, SL from RN18 teacher: RN18 -> ViT-B/16 / Swin-V2-T / MobileNet-V2: RDED / D4M / SRe2L | 58.9 -> 61.4/61.3/53.5 ; 60.2 -> 63.7/62.2/55.8 ; 55.2 -> 53.4/55.3/48.1 | ~0 with soft labels + realistic images | RD3 Tab. 3 p.11 |
| EDC, ImageNet-1K IPC 10, SL: RN18 -> DeiT-Tiny / Swin-T / ConvNext-T: RDED / EDC | 42.0 -> 14.0/29.2/48.3 ; 48.6 -> 18.4/38.3/54.4 | from-scratch small ViT collapses | EDC Tab. 2 p.7 |
| HALD, ImageNet-1K IPC 10, SLC = 100: RN18 vs ViT-Tiny: RDED / HALD | 19.9 vs 3.2 ; 35.6 vs 8.9 | | HALD Tab. 14 p.9 |
| RDED, ImageNet-1K IPC 10: RN18-distilled -> RN18 / EffNet-B0 / MobileNet-V2 / VGG11 / Swin-V2-T | 42.3 / 31.0 / 40.4 / 36.6 / 17.2 | | RDED Tab. 5 p.15 |
| Distilled-vs-Coresets, ImageNet-1K IPC 10, RDED protocol, **ViT-B/16 student**: VLCP / ManifoldGD / FADRM+ / Random / AUM | 17.8 / 20.1 / 16.4 / 20.5 / 23.0 | coresets >= DD on ViT | DvC Tab. 7 p.16 |
| D4M, ImageNet-1K IPC 50 SL: RN18 teacher -> ViT-B student 45.5 (vs RN18 55.2); Swin-T teacher -> RN18 27.5 | | | D4M Tab. 5 p.8 |
| Can-Pretrained-Assist, CIFAR-10 IPC 50: CLoM with 10 init seeds x 4 architectures of the auxiliary pretrained model, avg cross-arch gain DC / DSA / DM | +2.7 / +3.3 / +4.6 (DSA up to +10.7 with best options) | | CPA Tab. 4 p.8 |
| What-is-DD-Learning, CIFAR-10 BPTT cross-arch, Xavier init vs real-image init of the synthetic pixels: AlexNet / VGG / VGG-19 / ResNet-34 | 18.1 / 25.3 / 22.6 / 18.8 vs 34.7 / 37.5 / 32.5 / 25.6 | real-image init nearly doubles transfer | WIDDL Tab. 2 p.22 |
| Utility Boundary: coverage law Delta ~ sqrt(H_cov(A)/k); slopes (sensitivity to configuration diversity) MNIST: MTT 0.91, DC 0.20, DM 0.14; CIFAR-10: MTT 0.09, DC 0.15, DSA 0.19, DM 0.23 | "GM methods achieve lower error within a configuration but degrade faster across configurations, DM is comparatively robust, TM suffers the largest instability"; required k grows linearly with configuration diversity | | Utility Boundary p.9, p.2 |

### 2c. Sensitivity to the evaluator's seed / init

| observation | numbers | source |
|---|---|---|
| DD 2018, sets trained for a random-init distribution, evaluated on 200 held-out inits | MNIST 79.5 +- 8.1 ; CIFAR-10 36.8 +- 1.2 | DD2018 Tab. 1 p.8, text p.7 |
| DD 2018, random pre-trained weights (digits adaptation), spread over held-out pretrained models | +- 1.4 to +- 4.7 | DD2018 Tab. 2 p.9 |
| random real IPC 1 across sampling seeds | LGM IN-100 +- 1.6-2.8 (10 seeds) ; NCFM CIFAR-10 +- 2.0 ; FRePo ImageNette +- 4.8 | LGM Tab. 1 p.5; NCFM Tab. 1 p.6; FRePo Tab. 3 p.8 |
| random real + soft labels (TinyImageNet IPC 1): 6 image seeds / 6 expert seeds | 7.0-7.7 / 7.5-8.0 (s.d. ~ 0.25) | Label-Worth Tab. 5-6 p.14 |
| SFM: linear gradient nearly independent of the random classifier W (avg across W modes) | Random-W 64.9 / 78.9 / 72.2 / 72.5 ~ other modes | SFM Tab. 1 p.5 |
| hard-label, low-IPC training variance (ImageNet-1K IPC 10, ResNet-50) | ManifoldGD 9.2 +- 4.0 ; FADRM+ 6.3 +- 4.0 ; VLCP 10.4 +- 2.6 | DvC Tab. 2 p.8 |
| Utility Boundary cites "sensitivity to random seeds (Wang et al., 2018)" as a known instability of DD | - | Utility Boundary p.2 |
| **ours**: `foden` 81.5 -> 42.6/41.3/50.0 ; `modric_v7` 74.7 -> 43.8/44.7/54.2 ; `gvardiol_v4` 68.0 -> 55.6/57.9/62.9 | spread 7-10 pts across 3 unseen seeds even for the robust set | NEXT_STEPS_robust_objective.md |

### 2d. Fixed init vs init distribution (the gap we must close)

| regime | fixed | distribution | drop / ratio | source |
|---|---|---|---|---|
| DD 2018, LeNet MNIST from scratch, 10 images, 1 step x 3 epochs | 96.6 | 79.5 +- 8.1 | -17.1 / **0.82** | DD2018 Tab. 1 p.8 |
| DD 2018, AlexCifarNet CIFAR-10 from scratch, 100 images, 10 steps x 3 epochs | 54.0 | 36.8 +- 1.2 | -17.2 / **0.68** | same |
| DD 2018, pre-trained digit nets, fixed vs random pre-trained weights: M->U / U->M / S->M | 97.9 / 93.2 / 96.2 | 95.4 / 92.7 / 85.2 | -2.5 / -0.5 / -11.0 ; mean ratio **0.95** | DD2018 Tab. 2 p.9 |
| DD 2018 recipe for the distribution case | 4-16 initial weights sampled per optimisation step | | | DD2018 App. p.14 |
| LGM / SFM / CLP-DD recipe | a **new random linear classifier W ~ N(0, 0.01^2) every distillation iteration**; evaluation trains a fresh random probe to convergence | head-agnostic by construction | | LGM App. p.15-16; SFM p.3 |
| Can-Pretrained-Assist: auxiliary loss from 10 differently-seeded pretrained models (Nm = 10) vs 1 | CIFAR-10 IPC 10: DC 52.0, DSA 54.4, DM 51.2 with Nm = 10 (Nm = 1 rows not captured in extraction) | | | CPA Tab. 1 p.4 |
| **ours**, fitted to seed 42 vs 3 unseen seeds: `foden_v9` / `modric_v7` / `gvardiol_v4` (K = 4 heads) | 83.2 / 74.7 / 68.0 | 44.6 / 47.6 / 58.8 | 0.54 / 0.64 / **0.86** | NEXT_STEPS |

Reading of 2d: our fitted sets sit *below* the DD-2018 from-scratch ratio (0.54-0.64 vs 0.68-0.82)
because the 83 % mechanism is head-specific (features rotated onto one random head's rows), while
DD-2018's fixed-init sets exploit a whole random network. Once K = 4 heads are inside the loop the
ratio (0.86) lands between DD-2018's from-scratch (0.68-0.82) and pretrained (0.95) regimes, which is
where a pretrained-backbone / random-head problem should sit.

---

## 3. The estimate for OUR setting under a "general" evaluation

Definition of "general": `baseline.py` unchanged, evaluator seed s != 42 (new random 10x768 head, new
crop / flip draws), same ViT-B/16 IMAGENET1K_V1 weights, hard labels, n = 10, judged as the mean over
several seeds. Secondary axis (§3.3): other ImageNet-pretrained backbones under the same recipe.

### 3.1 Reasoning chain

1. **Ceiling.** The box oracle (any theta with |dtheta_w| <= sum(lr_t) = 9e-5, random-crop CE) is
   80.1 % for the seed-42 head. Adam cannot move a weight further in 5 steps, so no set can beat the
   oracle for that head. **[EXTRAP]** I assume the per-head oracle is ~80 % for other heads too (the
   head is random and the 86M-parameter box can rotate CLS features onto any 10 random rows); a set
   evaluated in expectation over heads is bounded by the expected oracle, so <= ~80 %. Verify: run
   `oracle_steps.py`-style box search for seeds 0-2.
2. **Real-gradient reference.** Five Adam steps on the full real gradient reach 65.9 % (seed 42).
   This is what a set that faithfully reproduces the real data's training dynamics (the DC / MTT / DM
   objective) delivers, and it does not exploit the head. **[EXTRAP]** measured for one head; the real
   gradient is head-agnostic in origin so I take ~66 % as roughly seed-independent. Verify: rerun the
   oracle with seeds 0-2 (minutes).
3. **No-synthesis floor.** Real images are init- and architecture-agnostic (SFM Tab. 3: centroid
   cross-model 79.9 vs same 77.1; LGM random +- 2.5; DvC Tab. 7 coresets >= DD on ViT-B/16). Our
   real-image anchors on seed 42: random 30.3, typical 36.6, CAD-Prune 40.7, evaluator-searched 47.1.
   **[EXTRAP]** `haaland` was searched with the seed-42 evaluator, so on unseen seeds expect it nearer
   the typical / CAD-Prune level (37-41 %). Floor for a robust submission: **~37-41 %** (score
   0.568-0.588).
4. **What distillation adds over the best real image, pretrained regime.** LGM / CLP-DD: +6.6 points
   over centroids on ImageNet-100 and +8.7 on ImageNet-1K with a probe trained to convergence
   (Tab. 1 p.5; CLP-DD Tab. 1 p.6). Under our 5-step evaluator the measured gain is far larger
   (`gvardiol_v4` 58.8 vs typical 36.6 = +22 on unseen seeds) because the evaluator is nowhere near
   convergence and a synthetic image can encode an *update direction* that no real image carries.
   DD-2018 Tab. 3 is the extreme case of that regime: fixed pretrained AlexNet, 1 step, IPC 1 ->
   70.75 vs 19.41 random real on VOC (94 % of full fine-tuning). So the literature's +7-9 is a lower
   bound on the gain, not the estimate.
5. **Penalty for a random head.** Literature ratios for "trained for a distribution of inits, judged
   on held-out inits": 0.68-0.82 from scratch, 0.95 with pretrained networks (DD2018 Tab. 1-2). Ours
   with K = 4 heads: 0.86. Each additional head / draw in the loop should move us toward the 0.95
   regime; DD-2018 used 4-16 inits per step and LGM a fresh head every step with 10 augmentation sets
   per batch, and LGM's cross-model accuracy rises monotonically 1 -> 5 -> 10 augmentations (p.7).
   **[EXTRAP]** that the trend continues past K = 4 for us; the `gvardiol_v8/v9` lambda sweep and a
   K = 8/16 arm are the verification.
6. **Crop randomness** is the other half of the general evaluation; the fixed-head random-crop track
   already reached 72.2 (3 distill seeds, +- 0.35) and 74.7, so crops alone cost ~9 points relative to
   exact crops (83.2). HALD (Tab. 13 p.9) shows crop-level prediction consistency is exactly what hard
   labels buy; our set must stay class-consistent under RandomResizedCrop(0.75-1).

### 3.2 The three bars (same ViT-B/16, random seed)

| bar | acc | score (0.5*acc + 0.3831) | reasoning | leans on |
|---|---|---|---|---|
| **conservative** | **60 %** | **0.683** | `gvardiol_v4` already gives 58.8 % mean on 3 unseen seeds with K = 4 heads and 1000 iterations. More heads per step (DD-2018 used up to 16), more crop draws (LGM: 1 -> 10 augmentations is monotone), and the lambda hedge sweep are literature-standard increments with no new mechanism. Only ~+1 over today is assumed. | DD2018 App. p.14; LGM p.7 Fig. 3 / Tab. 3; our NEXT_STEPS §1 |
| **central** | **66 %** | **0.713** | A head-robust set should approach the 5-step real-gradient oracle (65.9 %): that is the classic distillation target (match what real data does to the weights), and gradient / trajectory matching reach 0.55-0.60 of full-data accuracy at IPC 1 even from scratch (MTT 46.3 / 84.8 CIFAR-10; 47.7 / 87.4 ImageNette). Cross-check: DD-2018's pretrained-regime ratio 0.95 applied to the K = 4 set's seed-42 number (68.0) gives 64.6; `gvardiol_v4`'s best unseen seed is already 62.9. | our oracle 65.9; MTT Tab. 1 p.5 / Tab. 4 p.7; DD2018 Tab. 2 p.9 |
| **optimistic** | **73 %** | **0.748** | Equal to what the fixed-head random-crop track reaches on seed 42 (72.2-74.7), i.e. the random-head penalty shrinks to <= 2-5 points, as in DD-2018's "random pre-trained weights" regime (-0.5 / -2.5 on two of three tasks) and in LGM, where a fresh-head-every-step set beats real images by +6.6 to +8.7 while losing only ~8 % cross-model. Requires EOT over heads *and* crops plus the pyramid parametrisation to work together; ceiling is the ~80 % box oracle. | DD2018 Tab. 2 p.9; LGM Tab. 1-3 p.5, p.7; our `odegaard_v3` / `modric_v7` |

Noise floor for judging any of these: 3 unseen seeds spread 7 points for `gvardiol_v4` (55.6-62.9),
so a bar is only "reached" when the **mean over >= 3 seeds** clears it and the worst seed is within
~3 points of the mean. [EXTRAP] everywhere above: no paper measures this evaluator; the levels are
ours, the literature supplies ratios and the recipe.

### 3.3 Secondary axis: other ImageNet-pretrained backbones (host's paper)

What the literature says about pixel-optimised sets on unseen architectures at low IPC: -18 to -42 %
relative at IPC 1 in pixel space, -12 to -32 % with a generative prior (GLaD Tab. 1 vs 6); -8 to -9 %
with pyramid + colour decorrelation + 10 augmentations on frozen ViT-B backbones, but -57 % without
augmentation and -14 % without the pyramid (LGM Tab. 2-3); DM-type objectives degrade more slowly
than GM / TM as configuration diversity grows (Utility Boundary p.9). Real images lose ~0 (SFM Tab. 3;
DvC Tab. 7). Soft-label decoupled sets transfer to ViT-B/16 for free (RD3 Tab. 3) but that regime is
closed to us (hard labels).

**[EXTRAP, heavy]** for ResNet-50 / ConvNeXt-T / ViT-B/32 / Swin-T under the same 5-step recipe:
conservative = the real-image coreset level on that backbone (unknown; order 35-45 %); central
~0.75 x the general bar (~50 %); optimistic ~0.9 x (~60 %) if the set is trained with pyramid +
augmentation EOT and a 2-backbone pool. None of this is measured; `scripts/eval_cross_arch.py`
(NEXT_STEPS §2, ~1.5 GPU-h) replaces the guess with numbers and decides whether a backbone pool is
needed at all.

### 3.4 What the literature says is the biggest lever for robustness at IPC = 1

Ranked by the size of the measured effect in the papers, with the number that justifies the rank:

1. **Augmentation / EOT inside the loop + a fresh random head every step.** LGM Tab. 3 p.7: removing
   augmentation drops same-model 87.2 -> 68.6 and cross-model 77.8 -> 33.3; 1 -> 5 -> 10 augmentation
   sets per batch raises both monotonically (p.7); CLP-DD Tab. 1: LGM without DSA 68.6 vs with 87.0.
   DD2018 Tab. 1-2: training over 4-16 sampled inits per step is what makes a set work on held-out
   inits at all (ratios 0.68-0.95). Our own K = 1 -> K = 4 move: 47.6 -> 58.8 on unseen seeds.
   This is direction 1 + direction 7 of `vit_distillation_ideas.md`.
2. **Low-frequency / realistic parametrisation (pyramid, generative prior, real-image init).** LGM:
   -pyramid costs 10.7 points cross-model vs 1.5 same-model; GLaD Tab. 1: +2.5 to +6.5 abs on unseen
   architectures at IPC 1; What-is-DD Tab. 2 p.22: real-image init of the pixels nearly doubles
   cross-arch accuracy (18-25 -> 26-38); UniDD: low IPC retains low-frequency (class-mean) content.
   Direction 6 of `vit_distillation_ideas.md`; our `musiala` low-res run was neutral on seed-42 val,
   which is consistent with LGM (pyramid matters for *transfer*, not same-model).
3. **Hard labels => realism / sample quality decides; anchor on real images.** Hard Truths Tab. 1:
   with HL only RDED (real crops) beats random real on IN-1K; SRe2L / D4M / Minimax fall below random;
   RD3 Tab. 7: random real + soft labels (25.5) ties the best decoupled method (EDC 26.6) on CIFAR-10
   IPC 1 and beats all of them on ImageNette; Consistent-DD Tab. 7: all DD methods ~ random at IPC 1
   under HL. Our local replication: SRe2L 8.8-11.2 vs random 30.3. Lesson: start from real images and
   keep them class-consistent under crops (HALD Tab. 13: crop-level cosine consistency is the quantity
   hard labels improve).
4. **Distribution-matching-type objectives are the most configuration-robust family** (Utility
   Boundary p.9 slopes; LGM/SFM "linear gradient = flow between class centres", SFM Tab. 1: nearly
   independent of W). Caveat: our `rodri` CLS-feature DM was neutral on seed 42; the literature says
   its value is robustness, which seed-42 val cannot see.
5. **Not a lever (literature + local):** better outer *targets* (soft teachers, feature teachers).
   Hard Truths DCS: TM loss ~0.999 for every set, SRe2L BN loss uncorrelated with generalisation
   (p.7, p.18); locally `yamal`, `yamal_v2`, DM, SupCon were neutral.
6. **Ensembles of auxiliary pretrained models (Can-Pretrained-Assist Tab. 4):** +2.7 to +4.6 avg
   cross-arch from 10 seeds x 4 architectures of the auxiliary loss model. Relevant only if §3.3
   shows a cross-arch collapse.

### 3.5 Known limits of this estimate

- No paper evaluates few-step full fine-tuning of a pretrained ViT with a random linear head on hard
  labels. Everything above the real-image floor is extrapolated from ratios.
- LGM / CLP-DD / SFM numbers come from probes trained to convergence; their "+7-9 over centroids" is
  not our regime's gain (ours is measured at +22).
- Decoupled-DD cross-arch results (RD3, EDC, D4M) are soft-label, 300-epoch, from scratch; they tell
  us soft labels make architecture irrelevant, which we cannot use.
- DPD's evaluator initialisation is not stated in the PDF; its 79-80 % at IPC 5 on 21-class UCM is
  only an ordering (K-means coreset > DPD > random at IPC >= 10; DPD > random only at IPC 5).
- EuroSAT itself appears only in few-shot CLIP papers (DataDream, Synthetic-Ready): 16 real shots
  per class beat 500 synthetic images per class (93.5 vs 80-85), and fine-tuning more of the encoder on
  synthetic data hurts (55.4 -> 52.1). Both point the same way as Hard Truths: real anchors, and be
  careful when the backbone moves.

---

## 4. Cheapest verifications, in order

1. Box oracle and 5-step real-gradient oracle for seeds 0-2 (minutes each): pins the ceiling and the
   central bar per head instead of assuming seed independence.
2. `haaland`, `mbappe`, CAD-Prune sets on seeds 0-2 (5 min each): the real no-synthesis floor.
3. `gvardiol` K = 8 / 16 heads and the lambda sweep (NEXT_STEPS §1): tests step 5 of the chain.
4. `scripts/eval_cross_arch.py` on `gvardiol_v4` + a real-image control (NEXT_STEPS §2): replaces
   §3.3 with data.

---

## 5. Papers consulted but not downloaded

Not on arXiv (skipped): IGD (OpenReview), SCG (PMLR), Herding (ACM), MVEO challenge pages, DC Atlas,
Awesome-DD index. Deprioritised for this question (not downloaded): DMGD, ManifoldGD, IMS3, DAP,
CoDA, Pool-Select-Refine, DsCo, label-noise benchmark, the three RS foundation-model surveys,
Better-Not-Just-More, EuroSAT source paper, Geospatial-FM position paper. All 40 attempted downloads
succeeded; no failures to report.

## 6. Load-bearing citations

1. Wang, Zhu, Torralba, Efros. *Dataset Distillation*. arXiv 1811.10959 (2018). Tab. 1 p.8 (fixed
   vs random init), Tab. 2-3 p.9 (fixed / random pre-trained weights; 1-step IPC-1 adaptation).
2. Cazenavette et al. *Dataset Distillation for Pre-Trained Self-Supervised Vision Models* (Linear
   Gradient Matching). NeurIPS 2025, arXiv 2511.16674. Tab. 1-3 p.5, p.7 (IPC-1 real-image
   baselines, cross-model, augmentation / pyramid ablation).
3. Dey, Sahdev et al. *Rethinking Dataset Distillation: Hard Truths about Soft Labels*. CVPR 2026,
   arXiv 2604.18811. Tab. 1 p.4, Tab. 2 p.6, Tab. 7-8 p.15/17, Tab. 14 p.20.
4. Cazenavette et al. *Generalizing Dataset Distillation via Deep Generative Prior* (GLaD). CVPR
   2023, arXiv 2305.01649. Tab. 1 p.5 vs Tab. 6 p.13 (IPC-1 cross-architecture drop).
5. Zhang et al. *RD3: Rectified Decoupled Dataset Distillation*. ICLR 2026, arXiv 2509.19743.
   Tab. 1 p.7, Tab. 3 p.11, Tab. 7 p.17 (random hard vs soft at IPC 1).
6. *Do Distilled Sets Outperform Coresets?* arXiv 2606.18209. Tab. 4 p.9, Tab. 7-8 p.16.
7. *Utility Boundary of Dataset Distillation*. ICML 2026, arXiv 2512.05817. p.9 (coverage law).

## 7. Downloaded PDFs (`docs/research/papers/`)

| file | paper |
|---|---|
| dd2018_wang_1811.10959.pdf | Dataset Distillation (Wang et al. 2018) |
| hard_truths_soft_labels_2604.18811.pdf | Hard Truths about Soft Labels (CVPR 2026) |
| hald_hard_labels_in_2512.15647.pdf | HALD (ICML 2026) |
| label_worth_thousand_images_2406.10485.pdf | A Label is Worth a Thousand Images (NeurIPS 2024) |
| rd3_rectified_decoupled_2509.19743.pdf | RD3 (ICLR 2026) |
| linear_gradient_matching_2511.16674.pdf | Linear Gradient Matching (NeurIPS 2025) |
| clp_dd_2605.07194.pdf | CLP-DD |
| sfm_statistical_flow_matching_2602.05391.pdf | SFM (NeurIPS 2026) |
| can_pretrained_assist_dd_2310.03295.pdf | Can Pre-Trained Models Assist in DD? |
| rded_2312.03526.pdf | RDED (CVPR 2024) |
| minimax_diffusion_2311.15529.pdf | Minimax Diffusion (CVPR 2024) |
| d4m_2407.15138.pdf | D4M (CVPR 2024) |
| dpd_remote_sensing_2601.15829.pdf | DPD remote-sensing DD (TGRS 2026) |
| typiclust_2202.02794.pdf | TypiClust (ICML 2022) -- figures only, no numeric tables |
| probcover_2205.11320.pdf | ProbCover (NeurIPS 2022) -- figures only |
| distilled_vs_coresets_2606.18209.pdf | Do Distilled Sets Outperform Coresets? |
| dc_gradient_matching_2006.05929.pdf | DC (ICLR 2021) |
| mtt_2203.11932.pdf | MTT (CVPR 2022) |
| dm_distribution_matching_2110.04181.pdf | DM (WACV 2023) |
| datm_2310.05773.pdf | DATM (ICLR 2024) |
| what_is_dd_learning_2406.04284.pdf | What is Dataset Distillation Learning? (ICML 2024) |
| utility_boundary_dd_2512.05817.pdf | Utility Boundary of DD (ICML 2026) |
| unidd_spectral_2503.01212.pdf | UniDD (ICLR 2026) |
| glad_generative_latent_2305.01649.pdf | GLaD (CVPR 2023) |
| datadream_2407.10910.pdf | DataDream (ECCV 2024) |
| synthetic_data_ready_2210.07574.pdf | Is Synthetic Data Ready for Image Recognition? (ICLR 2023) |
| zcore_2411.15349.pdf | ZCore (WACV 2026) |
| evolution_dd_survey_2502.05673.pdf | Evolution of DD survey (2025) |
| edc_design_space_2404.13733.pdf | EDC (NeurIPS 2024) |
| sre2l_2306.13092.pdf | SRe2L (NeurIPS 2023) |
| consistent_dd_diffusion_selection_2412.09959.pdf | Consistent DD via Diffusion-Driven Selection (ECCV 2026) |
| d3hr_2505.18399.pdf | D3HR (ICML 2025) |
| ncfm_2502.20653.pdf | NCFM (CVPR 2025) |
| lgd_learnability_guided_2604.00519.pdf | LGD (CVPR 2026) |
| cim_2607.00916.pdf | CIM (ECCV 2026) |
| kip_2011.00050.pdf | KIP (Nguyen et al. 2021) |
| frepo_2206.00719.pdf | FRePo (NeurIPS 2022) |
| host_coreset_landcover_2505.01225.pdf | Host's core-set selection paper (IEEE Access 2026) |
| dsa_2102.08259.pdf | DSA (ICML 2021) |
| survey_tpami_2301.05603.pdf | Comprehensive DD survey (TPAMI 2023) |
