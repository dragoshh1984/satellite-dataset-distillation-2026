"""Second distillation backbone: a BatchNorm CNN evaluator unrolled next to the ViT (`--bpool-arch`).

The simulated CNN evaluator follows the panel recipe (scripts/eval_cross_arch.py): baseline.py's training loop with the
ViT swapped for a torchvision ImageNet CNN whose classifier is a fresh nn.Linear(·, 10); AdamW (wd 0.05), cosine lr
over 5 epochs, one batch per epoch for n ≤ 32. Never use a panel net (resnet50, convnext_tiny, swin_t) here: those are
evaluation-only.

BatchNorm is modelled the way the real evaluator sees it:
- inner training (train mode) normalises with the statistics of the whole synthetic batch, so the batch must be one
  chunk (chunking would change the statistics);
- the trained evaluator is scored in eval mode with running statistics r_T = (1−m)^T·r_0 + Σ_t m(1−m)^(T−t)·s_t,
  where s_t are the batch statistics of inner step t (mean; unbiased variance, as PyTorch tracks it) and m = 0.1.
  The outer gradient flows into the images through θ_T (the stored trajectory, as for the ViT) and through r_T (the
  extra term E_t = Σ_layers ⟨dL/dr_T, c_t·s_t⟩ added to each reverse step).
The module's own BatchNorm buffers stay at the ImageNet values (momentum 0); r_T is passed to functional_call.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.func import functional_call
from torchvision import models

from landcover import dd2018

PANEL_ARCHS = ("resnet50", "convnext_tiny", "swin_t")
BN_MOMENTUM = 0.1  # torchvision default; what the real evaluator's running statistics use


class DiffBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d whose eval mode is the explicit formula, so gradients reach running_mean / running_var
    (cuDNN's eval kernel refuses them). Train mode is the stock kernel (batch statistics)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return super().forward(x)
        shape = (1, -1, 1, 1)
        x_hat = (x - self.running_mean.view(shape)) / torch.sqrt(self.running_var.view(shape) + self.eps)
        return x_hat * self.weight.view(shape) + self.bias.view(shape)


def build_cnn(arch: str, num_classes: int) -> nn.Module:
    if arch in PANEL_ARCHS:
        raise ValueError(f"{arch} is a held-out panel evaluator and may not be trained against")
    if arch == "resnet34":
        model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    elif arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"unsupported --bpool-arch {arch}")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.momentum != BN_MOMENTUM:
                raise ValueError(f"unexpected BatchNorm momentum {m.momentum}")
            m.momentum = 0.0  # buffers never move; the evaluator's running statistics are computed explicitly
            m.__class__ = DiffBatchNorm2d
    return model


class BNStats:
    """Forward hooks recording the batch statistics (mean, unbiased var over N·H·W) entering every BatchNorm2d."""

    def __init__(self, model: nn.Module):
        self.names = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
        self.last: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, m in model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                m.register_forward_hook(self._hook(name))
        self.active = False

    def _hook(self, name: str):
        def hook(module, inputs, output):
            if self.active:
                x = inputs[0]
                self.last[name] = (x.mean((0, 2, 3)), x.var((0, 2, 3), unbiased=True))
        return hook


class CNNBranch:
    """Image gradient of the outer loss for one simulated CNN evaluator run (fresh head per call)."""

    def __init__(self, arch: str, num_classes: int, base_lr: float, device: torch.device, seed: int):
        self.model = build_cnn(arch, num_classes).to(device)
        self.model.requires_grad_(False)
        self.theta0 = {k: v.detach() for k, v in self.model.named_parameters()}
        self.buffers0 = {k: v.detach() for k, v in self.model.named_buffers()}
        self.stats = BNStats(self.model)
        self.names = list(self.theta0)
        self.base_lr = base_lr
        self.device = device
        self.head_gen = torch.Generator().manual_seed(seed + 11)
        w = self.theta0["fc.weight"]
        self.fan_in = w.shape[1]

    def _fresh_start(self) -> dict[str, torch.Tensor]:
        bound = 1 / math.sqrt(self.fan_in)
        n_out = self.theta0["fc.weight"].shape[0]
        w = (torch.rand(n_out, self.fan_in, generator=self.head_gen) * 2 - 1) * bound
        b = (torch.rand(n_out, generator=self.head_gen) * 2 - 1) * bound
        return self.theta0 | {"fc.weight": w.to(self.device), "fc.bias": b.to(self.device)}

    def _lrs(self) -> list[float]:
        return dd2018.inner_lrs(base_lr=self.base_lr)

    def grads(self, imgs: torch.Tensor, labs: torch.Tensor, batches: list, aug_gen: torch.Generator,
              real01, idx: torch.Tensor, wts: torch.Tensor, targets: torch.Tensor, outer_chunk: int,
              eps: float) -> tuple[torch.Tensor, float]:
        """d(outer CE on the real batch idx)/d imgs through one simulated CNN evaluator run, and that loss."""
        model, names, n = self.model, self.names, len(imgs)
        model.train()
        theta = [v for v in self._fresh_start().values()]
        state = (theta, [torch.zeros_like(p) for p in theta], [torch.zeros_like(p) for p in theta])
        states, steps, s_list, t = [], [], [], 0
        lrs = self._lrs()
        for epoch, epoch_batches in enumerate(batches):
            for bidx in epoch_batches:
                t += 1
                bidx = bidx.to(self.device)
                aug = dd2018.sample_aug(len(bidx), aug_gen)
                states.append(tuple([x.detach().clone() for x in part] for part in state))
                steps.append((t, lrs[epoch], bidx, aug))
                self.stats.active = True
                with torch.enable_grad():
                    g = dd2018.batch_grad(model, names, state[0], imgs, labs, bidx, aug, chunk=len(bidx))
                self.stats.active = False
                s_list.append({k: (m.detach(), v.detach()) for k, (m, v) in self.stats.last.items()})
                with torch.no_grad():
                    state = dd2018.adamw_update(state, g, t, lrs[epoch], eps)
        T = t
        coef = [BN_MOMENTUM * (1 - BN_MOMENTUM) ** (T - s) for s in range(1, T + 1)]
        run = {}
        for name in self.stats.names:
            rm = (1 - BN_MOMENTUM) ** T * self.buffers0[f"{name}.running_mean"]
            rv = (1 - BN_MOMENTUM) ** T * self.buffers0[f"{name}.running_var"]
            for c, s in zip(coef, s_list):
                rm = rm + c * s[name][0]
                rv = rv + c * s[name][1]
            run[f"{name}.running_mean"] = rm.requires_grad_(True)
            run[f"{name}.running_var"] = rv.requires_grad_(True)
        leaf = {k: v.detach().requires_grad_(True) for k, v in zip(names, state[0])}
        model.eval()
        bufs = self.buffers0 | run
        total = 0.0
        for chunk, w in zip(idx.split(outer_chunk), wts.split(outer_chunk)):
            x = dd2018.eval_view(real01(chunk))
            logits = functional_call(model, (leaf, bufs), (x,))
            loss = (w * nn.functional.cross_entropy(logits, targets[chunk], reduction="none")).sum()
            loss.backward()
            total += loss.item()
        d_theta = [leaf[k].grad for k in names]
        a_run = {k: v.grad for k, v in run.items()}
        model.train()
        dimgs = self._backward(imgs, labs, states, steps, coef, d_theta, a_run, eps)
        return dimgs, total

    @torch.no_grad()
    def sim_accuracy(self, imgs: torch.Tensor, labs: torch.Tensor, batches: list, aug_gen: torch.Generator,
                     val_u8: torch.Tensor, val_y: torch.Tensor, eps: float = dd2018.EPS) -> float:
        """Validation accuracy of one simulated CNN evaluator run on `imgs` (fresh head, running statistics r_T);
        the fidelity check against the real evaluator (scripts/eval_cross_arch.py)."""
        model, names = self.model, self.names
        model.train()
        theta = list(self._fresh_start().values())
        state = (theta, [torch.zeros_like(p) for p in theta], [torch.zeros_like(p) for p in theta])
        s_list, t, lrs = [], 0, self._lrs()
        for epoch, epoch_batches in enumerate(batches):
            for bidx in epoch_batches:
                t += 1
                bidx = bidx.to(self.device)
                aug = dd2018.sample_aug(len(bidx), aug_gen)
                self.stats.active = True
                with torch.enable_grad():
                    g = dd2018.batch_grad(model, names, state[0], imgs, labs, bidx, aug, chunk=len(bidx))
                self.stats.active = False
                s_list.append({k: (m.detach(), v.detach()) for k, (m, v) in self.stats.last.items()})
                state = dd2018.adamw_update(state, g, t, lrs[epoch], eps)
        bufs = dict(self.buffers0)
        for name in self.stats.names:
            rm = (1 - BN_MOMENTUM) ** t * self.buffers0[f"{name}.running_mean"]
            rv = (1 - BN_MOMENTUM) ** t * self.buffers0[f"{name}.running_var"]
            for s, sd in enumerate(s_list, 1):
                c = BN_MOMENTUM * (1 - BN_MOMENTUM) ** (t - s)
                rm, rv = rm + c * sd[name][0], rv + c * sd[name][1]
            bufs[f"{name}.running_mean"], bufs[f"{name}.running_var"] = rm, rv
        model.eval()
        params = dict(zip(names, state[0]))
        correct = 0
        for i in range(0, len(val_y), 256):
            x = dd2018.eval_view(val_u8[i:i + 256].float() / 255)
            correct += (functional_call(model, (params, bufs), (x,)).argmax(1) == val_y[i:i + 256]).sum().item()
        model.train()
        return correct / len(val_y)

    def _backward(self, imgs, labs, states, steps, coef, dtheta_T, a_run, eps) -> torch.Tensor:
        """dd2018.train_backward plus the running-statistics term E_t of each step (see module docstring)."""
        model, names, n = self.model, self.names, len(self.names)
        adj = (list(dtheta_T), [torch.zeros_like(p) for p in dtheta_T], [torch.zeros_like(p) for p in dtheta_T])
        dimages = torch.zeros_like(imgs)
        for state, (t, lr, bidx, aug) in zip(reversed(states), reversed(steps)):
            prev = tuple([x.requires_grad_(True) for x in part] for part in state)
            g = [x.requires_grad_(True) for x in dd2018.batch_grad(model, names, prev[0], imgs, labs, bidx, aug,
                                                                     chunk=len(bidx))]
            out = dd2018.adamw_update(prev, g, t, lr, eps)
            inputs = [p for part in prev for p in part] + g
            grads = torch.autograd.grad([o for part in out for o in part], inputs, [a for part in adj for a in part])
            d_theta, d_m, d_v, d_g = list(grads[:n]), grads[n:2 * n], grads[2 * n:3 * n], grads[3 * n:]
            del out, g, grads
            theta_leaf = [p.detach().requires_grad_(True) for p in prev[0]]
            x = imgs.detach().requires_grad_(True)
            self.stats.active = True
            terms = list(dd2018.batch_loss_terms(model, names, theta_leaf, x, labs, bidx, aug, len(bidx)))
            self.stats.active = False
            if len(terms) != 1:
                raise RuntimeError("CNN inner batch must be a single chunk (BatchNorm statistics)")
            _, loss = terms[0]
            gc = torch.autograd.grad(loss, theta_leaf, create_graph=True)
            c = coef[t - 1]
            e_t = sum(c * ((a_run[f"{k}.running_mean"] * m).sum() + (a_run[f"{k}.running_var"] * v).sum())
                      for k, (m, v) in self.stats.last.items())
            obj = sum((a * b).sum() for a, b in zip(gc, d_g)) + e_t
            hv = torch.autograd.grad(obj, [x] + theta_leaf)
            dimages += hv[0]
            for acc, h in zip(d_theta, hv[1:]):
                acc += h
            adj = (d_theta, list(d_m), list(d_v))
            del prev, theta_leaf, x, gc, hv, terms
        return dimages


def combine(g_vit: torch.Tensor, g_cnn: torch.Tensor, rule: str, weight: float) -> tuple[torch.Tensor, dict]:
    """Merge the two image gradients. Returns the update direction (scaled to |g_vit|) and log fields.

    fixed:  (1 − w)·g_vit + w·g_cnn (raw scales).
    norm:   (1 − w)·ĝ_vit + w·ĝ_cnn on unit-normalised gradients, rescaled to |g_vit|.
    pcgrad: if cos < 0, each gradient loses its component along the other (Yu et al. 2020), then as `norm`.
    """
    nv, nc = g_vit.norm(), g_cnn.norm()
    cos = float((g_vit * g_cnn).sum() / (nv * nc + 1e-20))
    rec = {"bpool_cos": round(cos, 4), "bpool_norm_ratio": round(float(nc / (nv + 1e-20)), 4)}
    if rule == "fixed":
        return (1 - weight) * g_vit + weight * g_cnn, rec
    a, b = g_vit, g_cnn
    if rule == "pcgrad" and cos < 0:
        a = g_vit - (g_vit * g_cnn).sum() / (nc ** 2 + 1e-20) * g_cnn
        b = g_cnn - (g_cnn * g_vit).sum() / (nv ** 2 + 1e-20) * g_vit
        rec["bpool_projected"] = True
    elif rule not in ("norm", "pcgrad"):
        raise ValueError(f"unknown --bpool-mix {rule}")
    d = (1 - weight) * a / (a.norm() + 1e-20) + weight * b / (b.norm() + 1e-20)
    return d / (d.norm() + 1e-20) * nv, rec
