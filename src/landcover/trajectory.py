"""Expert targets for trajectory matching (MTT, Cazenavette et al. 2022, arXiv 2203.11932), fixed-init variant.

MTT trains synthetic data so that a student trained on it lands near an expert's weights from training
on real data. Here the student is the evaluator itself (exact init θ0, its 5 AdamW steps), so every
expert starts at θ0 and the only choice is how far along the real-data trajectory the target sits.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from landcover import dd2018


def train_real_expert(model: nn.Module, train_u8: torch.Tensor, train_y: torch.Tensor, steps: int,
                      seed: int = 0) -> dict[str, torch.Tensor]:
    """θ after `steps` AdamW steps on real train images from the model's current (evaluator-init) weights.

    Evaluator hyperparameters (lr 3e-5, wd 0.05, batch 32, train augmentation); steps ≤ 591 stay inside the
    evaluator's first epoch, where its LR is constant. The model is restored to its starting weights after.
    """
    device = next(model.parameters()).device
    start = {k: v.detach().clone() for k, v in model.named_parameters()}
    requires = {k: v.requires_grad for k, v in model.named_parameters()}
    model.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=dd2018.BASE_LR, betas=dd2018.BETAS, eps=dd2018.EPS,
                            weight_decay=dd2018.WEIGHT_DECAY)
    gen = torch.Generator(device=device).manual_seed(seed)
    order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(seed))
    if steps * 32 > len(order):
        raise ValueError(f"{steps} steps of 32 exceed one pass over {len(order)} images")
    for step in range(steps):
        idx = order[step * 32:(step + 1) * 32]
        x = dd2018.train_view(train_u8[idx].to(device).float() / 255, dd2018.sample_aug(len(idx), gen))
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), train_y[idx].to(device)).backward()
        opt.step()
    expert = {k: v.detach().clone() for k, v in model.named_parameters()}
    with torch.no_grad():
        for k, v in model.named_parameters():
            v.copy_(start[k])
            v.requires_grad_(requires[k])
    return expert


def load_checkpoint_expert(path: Path, names: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    """Parameters of a baseline.py `best.pt` (same architecture as the evaluator)."""
    state = torch.load(path, map_location="cpu", weights_only=True)["model_state"]
    return {k: state[k].float().to(device) for k in names}


def box_project(theta0: dict[str, torch.Tensor], expert: dict[str, torch.Tensor],
                radius: float) -> dict[str, torch.Tensor]:
    """θ0 + clip(θ* − θ0, −radius, radius): the closest point to θ* the evaluator's few steps can reach."""
    return {k: theta0[k] + (expert[k] - theta0[k]).clamp(-radius, radius) for k in theta0}
