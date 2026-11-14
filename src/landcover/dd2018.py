"""Dataset Distillation (Wang, Zhu, Torralba & Efros 2018, arXiv 1811.10959), fixed-init variant.

Algorithm 1 of the paper: learn synthetic images x̃ such that a network trained on x̃ with a known
training procedure, starting from a known init θ0, has low loss on real data. Gradients flow through
the whole unrolled inner training (backprop through training, second order).

Mapping onto the competition evaluator (`baseline.py`):
- θ0: the evaluator's exact init — torch.manual_seed(42) then build_model(10) (pretrained ViT-B/16 +
  seeded random head). This is the paper's "fixed initialization" setting.
- Inner training: exactly baseline.py's schedule for an n-image set: 5 epochs × ceil(n/32) AdamW steps
  (betas 0.9/0.999, eps 1e-8, wd 0.05) at the per-epoch cosine LRs, with the evaluator's own seed-42
  shuffle (batch composition replayed through baseline.loader). Unrolled differentiably.
- Inner input: the evaluator's train augmentation (RandomResizedCrop(224, 0.75–1) + h/v flips),
  re-implemented differentiably and resampled every outer step (expectation over augmentations).
- Outer loss: cross-entropy of θ_T on a real train minibatch with the eval transform (resize 256, crop 224).
Deviations from the paper (forced by the fixed evaluator): the paper also learns the inner learning
rate η; here the LR schedule and optimizer are fixed by the evaluator, so only pixels are learned.
Pixels are kept in [0, 1] (projection after each update) and quantised with a straight-through
estimator, because the result must be saved as 8-bit PNG.
"""
from __future__ import annotations

import functools
import importlib.util
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from landcover.evalset import BASELINE

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# baseline.py defaults
EPOCHS, BASE_LR, WEIGHT_DECAY, BETAS, EPS, SEED = 5, 3e-5, 0.05, (0.9, 0.999), 1e-8, 42


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("official_baseline", BASELINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluator_init(num_classes: int) -> nn.Module:
    """Same RNG sequence as baseline.train() before build_model (no global RNG use in between)."""
    baseline = load_baseline_module()
    torch.manual_seed(SEED)
    return baseline.build_model(num_classes)


def inner_lrs(epochs: int = EPOCHS, base_lr: float = BASE_LR) -> list[float]:
    """CosineAnnealingLR(T_max=epochs) stepped once per epoch; one optimizer step per epoch for n ≤ 32."""
    return [base_lr * (1 + math.cos(math.pi * e / epochs)) / 2 for e in range(epochs)]


def normalize(x01: torch.Tensor) -> torch.Tensor:
    return (x01 - MEAN.to(x01.device)) / STD.to(x01.device)


def eval_view(x01_64: torch.Tensor) -> torch.Tensor:
    """Eval transform on GPU: resize 64→256 bilinear, center crop 224, normalize."""
    x = F.interpolate(x01_64, size=256, mode="bilinear", align_corners=False, antialias=True)
    return normalize(x[:, :, 16:240, 16:240])


def sample_aug(b: int, generator: torch.Generator, area_min: float = 0.75) -> torch.Tensor:
    """Affine params (b, 2, 3) of RandomResizedCrop(224, scale=(area_min, 1), ratio=(3/4, 4/3)) + h/v flips
    (area_min 0.75 = the evaluator's transform).

    Crop boxes follow torchvision's sampling (area fraction, log-uniform aspect, uniform position),
    in continuous coordinates.
    """
    device = generator.device
    rand = lambda *s: torch.rand(*s, generator=generator, device=device)
    area = area_min + (1 - area_min) * rand(b)
    ratio = torch.exp(math.log(3 / 4) + (math.log(4 / 3) - math.log(3 / 4)) * rand(b))
    w = torch.sqrt(area * ratio).clamp(max=1.0)  # fractions of the side length
    h = torch.sqrt(area / ratio).clamp(max=1.0)
    cx = (1 - w) * rand(b) + w / 2  # crop centre in [0, 1]
    cy = (1 - h) * rand(b) + h / 2
    flip_x = torch.where(rand(b) < 0.5, -1.0, 1.0)
    flip_y = torch.where(rand(b) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0] = w * flip_x
    theta[:, 0, 2] = 2 * cx - 1
    theta[:, 1, 1] = h * flip_y
    theta[:, 1, 2] = 2 * cy - 1
    return theta


def aug_from_uniforms(u: torch.Tensor) -> torch.Tensor:
    """sample_aug's crop/flip params from five uniforms per image (area, ratio, cx, cy, flip combo), (b, 5) -> (b, 2, 3).

    The flip combo u ∈ [0, 1) picks one of the four (h, v) flip pairs, floor(4u) = h + 2v, so each pair has
    probability 1/4 as in sample_aug.
    """
    area = 0.75 + 0.25 * u[:, 0]
    ratio = torch.exp(math.log(3 / 4) + (math.log(4 / 3) - math.log(3 / 4)) * u[:, 1])
    w = torch.sqrt(area * ratio).clamp(max=1.0)
    h = torch.sqrt(area / ratio).clamp(max=1.0)
    cx = (1 - w) * u[:, 2] + w / 2
    cy = (1 - h) * u[:, 3] + h / 2
    combo = (4 * u[:, 4]).floor().clamp(max=3)
    flip_x = torch.where(combo % 2 == 1, -1.0, 1.0)
    flip_y = torch.where(combo >= 2, -1.0, 1.0)
    theta = torch.zeros(len(u), 2, 3, device=u.device)
    theta[:, 0, 0] = w * flip_x
    theta[:, 0, 2] = 2 * cx - 1
    theta[:, 1, 1] = h * flip_y
    theta[:, 1, 2] = 2 * cy - 1
    return theta


def stratified_aug_tables(k: int, n_images: int, generator: torch.Generator, epochs: int = EPOCHS) -> torch.Tensor:
    """k augmentation tables (k, epochs, n_images, 2, 3) for k parallel evaluator runs, Latin-hypercube stratified.

    Each table alone has sample_aug's distribution. For every (epoch, image) and each of the five uniforms, the k
    draws fall in k different strata of width 1/k (k = 2: antithetic pairs; k = 4: each flip pair exactly once), so
    the mean over the k runs estimates the expectation over augmentations with less variance than k independent draws.
    """
    m = epochs * n_images
    device = generator.device
    stratum = torch.rand(k, m, 5, generator=generator, device=device).argsort(0)
    u = (stratum + torch.rand(k, m, 5, generator=generator, device=device)) / k
    return aug_from_uniforms(u.reshape(k * m, 5)).reshape(k, epochs, n_images, 2, 3)


def head_init(num_classes: int, seed: int) -> dict[str, torch.Tensor]:
    """The classifier head baseline.py starts from under --seed `seed` (the backbone is the pretrained checkpoint).

    Replays evaluator_init's RNG sequence with another seed; pretrained=False builds the same modules in the same
    order (only the checkpoint load is skipped), so the head init is identical. The global RNG state is restored.
    """
    baseline = load_baseline_module()
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    model = baseline.build_model(num_classes, pretrained=False)
    torch.set_rng_state(state)
    return {k: v.detach() for k, v in model.named_parameters() if k.startswith("heads.head.")}


def random_head(weight_shape: torch.Size, generator: torch.Generator,
                device: torch.device) -> dict[str, torch.Tensor]:
    """A fresh classifier head from nn.Linear's default init (what baseline.py's build_model uses): kaiming_uniform
    with a = √5 gives weight ~ U(±1/√fan_in), bias ~ U(±1/√fan_in). Same distribution as head_init, any seed."""
    n_out, fan_in = weight_shape
    bound = 1 / math.sqrt(fan_in)
    w = (torch.rand(n_out, fan_in, generator=generator) * 2 - 1) * bound
    b = (torch.rand(n_out, generator=generator) * 2 - 1) * bound
    return {"heads.head.weight": w.to(device), "heads.head.bias": b.to(device)}


def train_view(x01_64: torch.Tensor, aug: torch.Tensor) -> torch.Tensor:
    """Differentiable train transform: quantise (STE), crop/flip by `aug`, bilinear resample to 224, normalize.

    `aug` is either affine params (b, 2, 3) (continuous crops, `sample_aug`) or integer crop params (b, 6)
    (`evaluator_aug_params`), which select the bit-exact `exact_train_view`.
    """
    if aug.dim() == 2:
        return exact_train_view(x01_64, aug)
    grid = F.affine_grid(aug, [x01_64.shape[0], 3, 224, 224], align_corners=False)
    x = F.grid_sample(quantize_ste(x01_64), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return normalize(x)


def quantize_ste(x01: torch.Tensor) -> torch.Tensor:
    return x01 + (torch.round(x01 * 255) / 255 - x01).detach()


PIL_PRECISION_BITS = 22  # Pillow's 8-bit resampling: 32 - 8 - 2


@functools.lru_cache(maxsize=None)
def _pil_bilinear_coeffs(in_size: int, out_size: int) -> torch.Tensor:
    """(out, in) integer bilinear weights (scaled by 2^22) exactly as Pillow's precompute_coeffs + normalize_coeffs_8bpc."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support, ss = filterscale, 1.0 / filterscale  # bilinear support 1.0
    weights = torch.zeros(out_size, in_size, dtype=torch.float64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xlen = min(int(center + support + 0.5), in_size) - xmin
        k = [max(0.0, 1.0 - abs((x + xmin - center + 0.5) * ss)) for x in range(xlen)]
        total = sum(k)
        for x in range(xlen):
            v = k[x] / total if total else k[x]
            weights[xx, xmin + x] = int(-0.5 + v * (1 << PIL_PRECISION_BITS)) if v < 0 else int(0.5 + v * (1 << PIL_PRECISION_BITS))
    return weights


def _round_ste(y: torch.Tensor) -> torch.Tensor:
    """Pillow's (Σ k·p + 2^21) >> 22 on y = Σ k·p / 2^22 (exact in float64), clipped to [0, 255]; identity gradient."""
    return y + (torch.floor(y + 0.5).clamp(0, 255) - y).detach()


def _to_u8_levels(x01: torch.Tensor) -> torch.Tensor:
    """Integer pixel levels 0–255 as float64 (exact), straight-through gradient (scaled by 255)."""
    x = x01 * 255
    return (x + (torch.round(x) - x).detach()).double()


def pil_resize(x255: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Pillow's BILINEAR resize of uint8-valued (…, H, W) float64 images: horizontal pass, round to uint8, vertical
    pass, round. Bit-identical to PIL.Image.resize and to torch's CPU uint8 antialiased bilinear interpolate when
    upsampling (checked: 0 mismatches on the 50 evaluator crops and on the 64 → 256 eval resize)."""
    one = 1 << PIL_PRECISION_BITS
    wx = _pil_bilinear_coeffs(x255.shape[-1], out_w).to(x255.device)
    wy = _pil_bilinear_coeffs(x255.shape[-2], out_h).to(x255.device)
    x = _round_ste(x255 @ wx.T / one)
    return _round_ste(wy @ x / one)


def exact_train_view(x01_64: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """baseline.py's train transform, bit-exact: integer crop (top, left, h, w), PIL bilinear resize to 224,
    h/v flips, ToTensor, normalize. params: (b, 6) [top, left, h, w, hflip, vflip] from `evaluator_aug_params`.
    Rounding steps use straight-through gradients."""
    x = _to_u8_levels(x01_64)
    views = []
    for img, (top, left, h, w, hflip, vflip) in zip(x, params.round().long().tolist()):
        v = pil_resize(img[:, top:top + h, left:left + w], 224, 224)
        if hflip:
            v = v.flip(-1)
        if vflip:
            v = v.flip(-2)
        views.append(v)
    return normalize((torch.stack(views) / 255).float())


def exact_eval_view(x01_64: torch.Tensor) -> torch.Tensor:
    """The evaluator's eval transform (WEIGHTS.transforms(): uint8 resize 256, center crop 224), bit-exact."""
    x = pil_resize(_to_u8_levels(x01_64), 256, 256)
    return normalize((x[..., 16:240, 16:240] / 255).float())


def evaluator_batches(n_images: int) -> list[list[torch.Tensor]]:
    """Exact per-epoch batch index lists baseline.py draws for an n-image train set (seed 42, bs 32).

    Uses baseline.loader itself on an index dataset, so the shuffle RNG consumption is identical.
    """
    baseline = load_baseline_module()
    args = type("Args", (), {"batch_size": 32, "workers": 0, "seed": SEED, "device": "cpu"})()
    dl = baseline.loader(list(range(n_images)), args, shuffle=True)
    return [[batch.clone() for batch in dl] for _ in range(EPOCHS)]


def _fit_axis(ramp: torch.Tensor) -> tuple[int, int, bool]:
    """(start, length, flipped) of a crop from one output line of a 4·coordinate ramp (interior, 224 px).

    Bilinear upsampling of a linear ramp is exact away from the borders: value(c) = 4·(start − 0.5 +
    (c + 0.5)·length/224) for an unflipped line, with c reversed when the axis was flipped.
    """
    c = torch.arange(16, 208, dtype=torch.float64)
    y = ramp[16:208].double()
    slope, icpt = torch.linalg.lstsq(torch.stack([c, torch.ones_like(c)], 1), y[:, None]).solution[:, 0]
    flipped = bool(slope < 0)
    if flipped:  # value(c) = 4·(start − 0.5 + (223 − c + 0.5)·length/224)
        icpt, slope = icpt + 223 * slope, -slope
    length = round(float(slope) * 224 / 4)
    start = round(float(icpt) / 4 + 0.5 - 0.5 * length / 224)
    return start, length, flipped


def evaluator_augs(n_images: int, size: int = 64, workers: int = 2) -> tuple[torch.Tensor, list]:
    """The exact crops/flips baseline.py's train loader applies to an n-image set, per epoch and image.

    Feeds coordinate-ramp probe images (R = 4·x, G = 4·y) through the unmodified baseline.Images +
    baseline.loader (seed 42, default 2 workers, bs 32), so all RNG consumption is the evaluator's own;
    the crop box and flips are read back from the transformed ramps. The draws depend only on n, the
    image size and the row order of train.csv, not on pixel content or filenames.
    Returns (EPOCHS, n, 2, 3) affine params in `sample_aug`'s convention and the integer params
    [(epoch, image, top, left, h, w, hflip, vflip)].
    """
    import multiprocessing
    import tempfile
    from PIL import Image

    if size * 4 > 256:
        raise ValueError("coordinate ramp needs 4·size ≤ 256")
    baseline = load_baseline_module()
    ramp = torch.arange(size, dtype=torch.uint8) * 4
    probe = torch.stack([ramp[None, :].expand(size, size), ramp[:, None].expand(size, size),
                         torch.zeros(size, size, dtype=torch.uint8)], -1).numpy()
    table = torch.zeros(EPOCHS, n_images, 2, 3)
    params = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "train").mkdir()
        names = [f"probe_{i:04d}.png" for i in range(n_images)]
        for name in names:
            Image.fromarray(probe).save(root / "train" / name)
        (root / "train.csv").write_text("filename,label\n" + "".join(f"{nm},c\n" for nm in names))
        dataset = baseline.Images(root, "train", ["c"], augment=True)
        args = type("Args", (), {"batch_size": 32, "workers": workers, "seed": SEED, "device": "cpu"})()
        dl = baseline.loader(dataset, args, shuffle=True)
        if workers > 0:  # baseline is loaded from a path, so spawned workers could not unpickle its classes;
            dl.multiprocessing_context = multiprocessing.get_context("fork")  # seeding does not depend on this
        index = {nm: i for i, nm in enumerate(names)}
        for epoch in range(EPOCHS):
            for images, _, filenames in dl:
                values = (images * STD + MEAN) * 255
                for x, nm in zip(values, filenames):
                    left, w, hflip = _fit_axis(x[0, 112])
                    top, h, vflip = _fit_axis(x[1, :, 112])
                    i = index[nm]
                    params.append((epoch, i, top, left, h, w, hflip, vflip))
                    table[epoch, i] = torch.tensor([[(-1 if hflip else 1) * w / size, 0, (2 * left + w) / size - 1],
                                                    [0, (-1 if vflip else 1) * h / size, (2 * top + h) / size - 1]])
    return table, params


def evaluator_aug_params(n_images: int, size: int = 64, workers: int = 2) -> torch.Tensor:
    """`evaluator_augs`' integer draws as an (EPOCHS, n, 6) table [top, left, h, w, hflip, vflip] for
    `exact_train_view` (pass it as `aug_table`; `train_view` dispatches on the table's shape)."""
    table = torch.zeros(EPOCHS, n_images, 6)
    for epoch, i, top, left, h, w, hflip, vflip in evaluator_augs(n_images, size, workers)[1]:
        table[epoch, i] = torch.tensor([top, left, h, w, float(hflip), float(vflip)])
    return table


State = tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]  # (θ, m, v), one tensor per param


def adamw_update(state: State, grads: list[torch.Tensor], t: int, lr: float, eps: float = EPS) -> State:
    """torch.optim.AdamW (amsgrad off) as a differentiable function of (θ, m, v, g); step count t ≥ 1.

    `eps` is the evaluator's 1e-8 except during a smoothing curriculum (larger ε = smoother surrogate).
    """
    bc1, bc2 = 1 - BETAS[0] ** t, 1 - BETAS[1] ** t
    new_theta, new_m, new_v = [], [], []
    for p, m_i, v_i, g in zip(*state, grads):
        m_i = BETAS[0] * m_i + (1 - BETAS[0]) * g
        v_i = BETAS[1] * v_i + (1 - BETAS[1]) * g * g
        # +1e-30 keeps d sqrt(v)/dv finite where a gradient is exactly zero (forward change < 1e-15)
        denom = torch.sqrt(v_i + 1e-30) / math.sqrt(bc2) + eps
        new_theta.append(p * (1 - lr * WEIGHT_DECAY) - (lr / bc1) * m_i / denom)
        new_m.append(m_i)
        new_v.append(v_i)
    return new_theta, new_m, new_v


def sample_cutmix(b: int, generator: torch.Generator, prob: float, size: int = 64) -> dict | None:
    """One CutMix draw for an inner batch of b images (Yun et al. 2019, α = 1 as torchvision's v2.CutMix default):
    λ ~ U(0, 1) = Beta(1, 1), one square box of side ≈ size·√(1 − λ) at a uniform centre, clipped to the image, λ
    recomputed from the clipped box; batch position j gets the box from position perm[j]. None (no mixing this step)
    with probability 1 − prob."""
    device = generator.device
    rand = lambda: torch.rand((), generator=generator, device=device).item()
    if rand() >= prob:
        return None
    side = int(round(size * math.sqrt(1.0 - rand())))
    cy, cx = int(rand() * size), int(rand() * size)
    y0, y1 = max(cy - side // 2, 0), min(cy + side // 2, size)
    x0, x1 = max(cx - side // 2, 0), min(cx + side // 2, size)
    perm = torch.randperm(b, generator=generator, device=device)
    return {"perm": perm, "box": (y0, y1, x0, x1), "lam": 1.0 - (y1 - y0) * (x1 - x0) / size ** 2}


def _cutmix_inputs(images01: torch.Tensor, idx: torch.Tensor, pos: torch.Tensor, mix: dict) -> torch.Tensor:
    y0, y1, x0, x1 = mix["box"]
    x = images01[idx[pos]]
    if y1 <= y0 or x1 <= x0:
        return x
    mask = torch.zeros(1, 1, *x.shape[-2:], device=x.device, dtype=x.dtype)
    mask[..., y0:y1, x0:x1] = 1
    return x * (1 - mask) + images01[idx[mix["perm"][pos]]] * mask  # differentiable in both source images


def batch_loss_terms(model, names, theta, images01, labels, idx, aug, chunk, mix=None):
    """Yield (chunk positions, summed CE / batch size) so that Σ terms = the evaluator's mean batch loss.

    `labels` is either class indices (n,) — what baseline.py uses — or class probabilities (n, C) for the
    soft-label diagnostic (cross-entropy against a distribution; not something baseline.py can consume).
    `mix` (from `sample_cutmix`): CutMix inside the simulated training only; loss λ·CE(y_j) + (1 − λ)·CE(y_perm[j]).
    """
    for pos in torch.arange(len(idx), device=idx.device).split(chunk):
        x = train_view(images01[idx[pos]] if mix is None else _cutmix_inputs(images01, idx, pos, mix), aug[pos])
        logits = functional_call(model, dict(zip(names, theta)), (x,))
        loss = F.cross_entropy(logits, labels[idx[pos]], reduction="sum")
        if mix is not None:
            loss = mix["lam"] * loss + (1 - mix["lam"]) * F.cross_entropy(logits, labels[idx[mix["perm"][pos]]],
                                                                         reduction="sum")
        yield pos, loss / len(idx)


def batch_grad(model, names, theta, images01, labels, idx, aug, chunk, mix=None) -> list[torch.Tensor]:
    leaf = [p.detach().requires_grad_(True) for p in theta]
    total = [torch.zeros_like(p) for p in theta]
    for _, loss in batch_loss_terms(model, names, leaf, images01.detach(), labels, idx, aug, chunk, mix):
        for acc, g in zip(total, torch.autograd.grad(loss, leaf)):
            acc += g
    return total


class Trajectory:
    """Stored inner-training trajectory: (θ, m, v) before every step (on `store`), batch indices, aug params."""

    def __init__(self, names, states, steps, eps):
        self.names, self.states, self.steps, self.eps = names, states, steps, eps


def train_forward(model: nn.Module, theta0: dict[str, torch.Tensor], images01: torch.Tensor, labels: torch.Tensor,
                  generator: torch.Generator, batches: list[list[torch.Tensor]], chunk: int = 16,
                  store: str | None = "cpu", eps: float = EPS, aug_table: torch.Tensor | None = None,
                  cutmix: tuple[float, torch.Generator] | None = None, area_min: float = 0.75
                  ) -> tuple[list[torch.Tensor], Trajectory | None]:
    """Run the evaluator's training (all epochs × batches) without a graph; returns θ_T (and the trajectory).

    `aug_table` (EPOCHS, n, 2, 3), e.g. from `evaluator_augs`, replaces the random augmentation draws with
    fixed per-epoch, per-image ones. `cutmix` (prob, generator): CutMix each inner step with that probability.
    """
    names = list(theta0)
    device = images01.device
    theta = [theta0[k].detach() for k in names]
    state: State = (theta, [torch.zeros_like(p) for p in theta], [torch.zeros_like(p) for p in theta])
    states, steps, t = [], [], 0
    lrs = inner_lrs()
    for epoch, epoch_batches in enumerate(batches):
        for idx in epoch_batches:
            t += 1
            idx = idx.to(device)
            aug = (sample_aug(len(idx), generator, area_min) if aug_table is None
                   else aug_table[epoch, idx.cpu()].to(device))
            mix = sample_cutmix(len(idx), cutmix[1], cutmix[0]) if cutmix is not None else None
            if store:
                states.append(tuple([x.to(store) for x in part] for part in state))
                steps.append((t, lrs[epoch], idx, aug, mix))
            with torch.enable_grad():
                grads = batch_grad(model, names, state[0], images01, labels, idx, aug, chunk, mix)
            with torch.no_grad():
                state = adamw_update(state, grads, t, lrs[epoch], eps)
    return state[0], (Trajectory(names, states, steps, eps) if store else None)


def train_backward(model: nn.Module, traj: Trajectory, images01: torch.Tensor, labels: torch.Tensor,
                   dtheta_T: list[torch.Tensor], chunk: int = 16) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reverse-mode through the stored trajectory one step at a time; returns (d images, d labels).

    Per step: pull the adjoints (dθ, dm, dv) back through the AdamW update to (θ, m, v, g); then push dg
    through the batch gradient as a Hessian-vector product, chunk by chunk, into θ, the images and —
    when `labels` are probabilities — the labels (d labels is None for class-index labels).
    """
    soft = labels.is_floating_point()
    dlabels = torch.zeros_like(labels) if soft else None
    device = images01.device
    names = traj.names
    adj = (dtheta_T, [torch.zeros_like(p) for p in dtheta_T], [torch.zeros_like(p) for p in dtheta_T])
    dimages = torch.zeros_like(images01)
    for state, (t, lr, idx, aug, mix) in zip(reversed(traj.states), reversed(traj.steps)):
        prev = tuple([x.to(device).requires_grad_(True) for x in part] for part in state)
        g = [x.requires_grad_(True) for x in batch_grad(model, names, prev[0], images01, labels, idx, aug, chunk, mix)]
        out = adamw_update(prev, g, t, lr, traj.eps)
        inputs = [p for part in prev for p in part] + g
        grads = torch.autograd.grad([o for part in out for o in part], inputs, [a for part in adj for a in part])
        n = len(names)
        d_theta, d_m, d_v, d_g = grads[:n], grads[n:2 * n], grads[2 * n:3 * n], grads[3 * n:]
        del out, g, grads
        d_theta = list(d_theta)
        theta_leaf = [p.detach().requires_grad_(True) for p in prev[0]]
        x = images01.detach().requires_grad_(True)
        y = labels.detach().requires_grad_(True) if soft else labels
        extra = [x, y] if soft else [x]
        for _, loss in batch_loss_terms(model, names, theta_leaf, x, y, idx, aug, chunk, mix):
            gc = torch.autograd.grad(loss, theta_leaf, create_graph=True)
            hvp = torch.autograd.grad(sum((a * b).sum() for a, b in zip(gc, d_g)), extra + theta_leaf)
            dimages += hvp[0]
            if soft:
                dlabels += hvp[1]
            for acc, h in zip(d_theta, hvp[len(extra):]):
                acc += h
            del gc, hvp
        adj = (d_theta, list(d_m), list(d_v))
        del prev, theta_leaf, x, y
    return dimages, dlabels


@torch.no_grad()
def accuracy(model: nn.Module, params: dict[str, torch.Tensor], images_u8: torch.Tensor,
             labels: torch.Tensor, batch_size: int = 512, exact: bool = False) -> float:
    """`exact`: the bit-exact eval transform (`exact_eval_view`) instead of the float approximation."""
    view = exact_eval_view if exact else eval_view
    correct = 0
    for i in range(0, len(labels), batch_size):
        x = view(images_u8[i:i + batch_size].float() / 255)
        correct += (functional_call(model, params, (x,)).argmax(1) == labels[i:i + batch_size]).sum().item()
    return correct / len(labels)
