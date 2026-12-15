"""Flow-matching image prior for latent distillation (`--param flow` in the distiller).

Rectified-flow / conditional flow matching (Lipman et al. 2023; Liu et al. 2023): a velocity network v(x_t, t) is
trained on the straight path x_t = (1 − t)·z + t·x, z ~ N(0, I), x a real train image mapped to [−1, 1], with loss
‖v(x_t, t) − (x − z)‖². Integrating dx/dt = v from t = 0 to 1 maps noise to an image (`sample`); integrating backwards
maps an image to its noise (`invert`). The distiller then optimises z instead of pixels, so every candidate image is a
point the prior can produce. Unconditional; trained on train/ only.

Images enter and leave in [0, 1] (the distiller's convention); the [−1, 1] scaling is internal.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of t ∈ [0, 1], shape (B,) → (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    ang = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, t_dim: int) -> None:
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.t = nn.Linear(t_dim, c_out)
        self.n2, self.c2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, te: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x))) + self.t(te)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class VelocityUNet(nn.Module):
    """Small 3-level UNet (64 → 32 → 16), two res-blocks per level, no attention. ~11 M params at width 64."""

    def __init__(self, width: int = 64, mults: tuple[int, ...] = (1, 2, 4)) -> None:
        super().__init__()
        self.t_dim = width * 4
        self.t_mlp = nn.Sequential(nn.Linear(width, self.t_dim), nn.SiLU(), nn.Linear(self.t_dim, self.t_dim))
        self.width = width
        self.inp = nn.Conv2d(3, width, 3, padding=1)
        chans = [width * m for m in mults]
        self.down = nn.ModuleList()
        c = width
        skips = [c]
        for i, co in enumerate(chans):
            self.down.append(nn.ModuleList([ResBlock(c, co, self.t_dim), ResBlock(co, co, self.t_dim)]))
            c = co
            skips += [co, co]
        self.mid = nn.ModuleList([ResBlock(c, c, self.t_dim), ResBlock(c, c, self.t_dim)])
        self.up = nn.ModuleList()
        for co in reversed(chans):
            self.up.append(nn.ModuleList([ResBlock(c + skips.pop(), co, self.t_dim),
                                          ResBlock(co + skips.pop(), co, self.t_dim)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c + skips.pop()), nn.SiLU(), nn.Conv2d(c + width, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.n_levels = len(chans)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.t_mlp(time_embedding(t, self.width))
        h = self.inp(x)
        hs = [h]
        for i, (b1, b2) in enumerate(self.down):
            h = b1(h, te)
            hs.append(h)
            h = b2(h, te)
            hs.append(h)
            if i < self.n_levels - 1:
                h = F.avg_pool2d(h, 2)
        for b in self.mid:
            h = b(h, te)
        for i, (b1, b2) in enumerate(self.up):
            h = b1(torch.cat([h, hs.pop()], 1), te)
            h = b2(torch.cat([h, hs.pop()], 1), te)
            if i < self.n_levels - 1:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
        return self.out(torch.cat([h, hs.pop()], 1))


def fm_loss(net: nn.Module, x01: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Conditional flow-matching loss on a batch of real images in [0, 1]."""
    x = x01 * 2 - 1
    z = torch.randn(x.shape, generator=gen, device=x.device)
    t = torch.rand(len(x), generator=gen, device=x.device)
    xt = (1 - t)[:, None, None, None] * z + t[:, None, None, None] * x
    return F.mse_loss(net(xt, t), x - z)


def integrate(net: nn.Module, x: torch.Tensor, steps: int, forward: bool, t_start: float = 0.0) -> torch.Tensor:
    """Euler integration of dx/dt = v(x, t) over [t_start, 1]: t_start → 1 if forward (towards the image) else
    1 → t_start (towards noise; t_start = 0 is pure noise). `steps` Euler steps cover the segment.
    Differentiable in x (and the network) — the distiller backpropagates through it."""
    if steps < 1:
        raise ValueError(f"steps must be ≥ 1, got {steps}")
    if not 0.0 <= t_start < 1.0:
        raise ValueError(f"t_start must be in [0, 1), got {t_start}")
    dt = (1.0 - t_start) / steps
    for k in range(steps):
        t = torch.full((len(x),), t_start + k * dt if forward else 1.0 - k * dt, device=x.device)
        v = net(x, t)
        x = x + v * dt if forward else x - v * dt
    return x


def sample(net: nn.Module, z: torch.Tensor, steps: int, t_start: float = 0.0) -> torch.Tensor:
    """State at time t_start (t_start = 0: noise z) → image in [0, 1] (clamped)."""
    return ((integrate(net, z, steps, forward=True, t_start=t_start) + 1) / 2).clamp(0, 1)


@torch.no_grad()
def invert(net: nn.Module, x01: torch.Tensor, steps: int, t_start: float = 0.0) -> torch.Tensor:
    """Image in [0, 1] → the state at time t_start that `sample` maps (approximately, Euler error) back to it."""
    return integrate(net, x01 * 2 - 1, steps, forward=False, t_start=t_start)


def load_prior(path: Path, device: torch.device) -> VelocityUNet:
    """Frozen EMA velocity net from a train_flow_prior.py checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = VelocityUNet(**ckpt["arch"])
    net.load_state_dict(ckpt["ema"])
    return net.to(device).eval().requires_grad_(False)
