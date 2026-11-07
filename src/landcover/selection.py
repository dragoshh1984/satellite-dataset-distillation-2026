"""Train-set selection helpers on frozen ViT-B/16 CLS embeddings (train split only; test is never touched).

Embeddings come from the overview cache (`outputs/dataset_overview/cache/vit_emb.npy`, rows in
load_manifest order: train, validation, test), built by scripts/build_dataset_overview.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from landcover.evalset import REPO

EMB_CACHE = REPO / "outputs" / "dataset_overview" / "cache" / "vit_emb.npy"


def train_embeddings(root: Path) -> np.ndarray:
    """(N_train, 768) float32, L2-normalised, in train.csv row order."""
    if not EMB_CACHE.exists():
        raise FileNotFoundError(f"{EMB_CACHE} missing — run scripts/build_dataset_overview.py first")
    emb = np.load(EMB_CACHE)
    n_train = len(pd.read_csv(root / "train.csv"))
    n_all = sum(len(pd.read_csv(root / f"{s}.csv")) for s in ("train", "validation", "test"))
    if len(emb) != n_all:
        raise ValueError(f"embedding cache has {len(emb)} rows, expected {n_all}; rebuild the overview cache")
    return emb[:n_train].astype(np.float32)


@torch.no_grad()
def knn(emb: np.ndarray, k: int, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k cosine neighbours of every row among the same rows, self excluded: (idx, sim) on `device`."""
    x = torch.from_numpy(emb).to(device)
    idx, sim = [], []
    for start in range(0, len(x), 2048):
        s = x[start:start + 2048] @ x.T
        s[torch.arange(s.shape[0]), torch.arange(start, start + s.shape[0])] = -2.0
        top = s.topk(k, dim=1)
        idx.append(top.indices)
        sim.append(top.values)
    return torch.cat(idx), torch.cat(sim)


def knn_agreement(emb: np.ndarray, labels: np.ndarray, k: int = 10) -> np.ndarray:
    """Fraction of each train image's k nearest train neighbours that share its label."""
    idx, _ = knn(emb, k)
    lab = torch.from_numpy(labels).to(idx.device)
    return (lab[idx] == lab[:, None]).float().mean(1).cpu().numpy()


def typicality(emb: np.ndarray, labels: np.ndarray, k: int = 20) -> np.ndarray:
    """TypiClust typicality within each class: 1 / mean cosine distance to the k nearest same-class images."""
    out = np.zeros(len(emb), dtype=np.float32)
    for c in np.unique(labels):
        rows = np.flatnonzero(labels == c)
        _, sim = knn(emb[rows], k)
        out[rows] = (1.0 / (1.0 - sim).clamp_min(1e-6).mean(1)).cpu().numpy()
    return out


def most_typical(emb: np.ndarray, labels: np.ndarray, per_class: int) -> np.ndarray:
    """Train row indices of the `per_class` most typical images of each class, class-major order."""
    typ = typicality(emb, labels)
    picks = []
    for c in np.unique(labels):
        rows = np.flatnonzero(labels == c)
        picks.append(rows[np.argsort(-typ[rows])[:per_class]])
    return np.concatenate(picks)


def class_clusters(emb: np.ndarray, labels: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Stratum id per train image: k-means (k clusters) on the embeddings within each class, id = class·k + cluster."""
    from sklearn.cluster import KMeans

    out = np.zeros(len(emb), dtype=np.int64)
    for c in np.unique(labels):
        rows = np.flatnonzero(labels == c)
        out[rows] = int(c) * k + KMeans(k, n_init=4, random_state=seed).fit_predict(emb[rows])
    return out
