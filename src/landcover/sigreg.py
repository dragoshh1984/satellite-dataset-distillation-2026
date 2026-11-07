"""Sliced characteristic-function statistics (SIGReg, LeJEPA — Balestriero & LeCun 2025, arXiv 2511.08544).

SIGReg tests whether embeddings are an isotropic Gaussian by projecting them onto M random unit directions and
applying the univariate Epps–Pulley test to each projection (Cramér–Wold: all 1-D projections Gaussian ⇔ the
distribution is Gaussian). The Epps–Pulley statistic is the weighted squared distance between empirical
characteristic functions, ∫ |φ̂_X(t) − φ_Y(t)|² w(t) dt with w(t) = exp(−t²/2), evaluated by trapezoid quadrature.

Two targets are provided:
- `sigreg`: Y = N(0, 1), φ_Y(t) = exp(−t²/2) (the LeJEPA regulariser);
- `sliced_cf_distance`: Y = another sample (two-sample version; distribution matching to a reference set).
Inputs should be whitened first (`Whitener`), so "isotropic" means "spread like the reference's second moments".
"""
from __future__ import annotations

import torch

T_MAX = 4.0
N_KNOTS = 17


def _t_grid(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Knots on [0, T_MAX] and trapezoid weights × exp(−t²/2) × 2 (the integrand is even in t)."""
    t = torch.linspace(0, T_MAX, N_KNOTS, device=device)
    dt = T_MAX / (N_KNOTS - 1)
    trap = torch.full_like(t, dt)
    trap[0] = trap[-1] = dt / 2
    return t, 2 * trap * torch.exp(-t ** 2 / 2)


def _ecf(z: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Real and imaginary parts of the empirical CF of each column of z (n, M) at knots t: two (M, T) tensors."""
    zt = z[:, :, None] * t  # (n, M, T)
    return zt.cos().mean(0), zt.sin().mean(0)


def random_directions(dim: int, m: int, generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """(dim, m) unit columns, uniform on the sphere."""
    a = torch.randn(dim, m, generator=generator, device=device)
    return a / a.norm(dim=0, keepdim=True)


def sigreg(x: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Mean over directions of the Epps–Pulley distance between the projected sample and N(0, 1). x: (n, d)."""
    t, w = _t_grid(x.device)
    c, s = _ecf(x @ directions, t)
    return (((c - torch.exp(-t ** 2 / 2)) ** 2 + s ** 2) * w).sum(1).mean()


def sliced_cf_distance(x: torch.Tensor, y: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Mean over directions of the Epps–Pulley two-sample distance between projections of x (n, d) and y (m, d)."""
    t, w = _t_grid(x.device)
    cx, sx = _ecf(x @ directions, t)
    cy, sy = _ecf(y @ directions, t)
    return (((cx - cy) ** 2 + (sx - sy) ** 2) * w).sum(1).mean()


class Whitener:
    """ZCA whitening fitted on a reference sample: (x − μ) Σ^{-1/2}, eigenvalues floored at eps · max eigenvalue."""

    def __init__(self, ref: torch.Tensor, eps: float = 1e-4):
        ref = ref.double()
        self.mean = ref.mean(0)
        evals, evecs = torch.linalg.eigh(torch.cov((ref - self.mean).T))
        evals = evals.clamp_min(eps * evals.max())
        self.matrix = evecs @ torch.diag(evals.rsqrt()) @ evecs.T
        self.mean, self.matrix = self.mean.float(), self.matrix.float()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) @ self.matrix.to(x.device)
