"""Per-image metadata for the dataset overview: pixel statistics, hashes, ViT embeddings, neighbours."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models
from tqdm import tqdm

SPLITS = ("train", "validation", "test")
IMAGE_SIZE = 64


@dataclass(frozen=True)
class DatasetPaths:
    root: Path

    def manifest(self, split: str) -> Path:
        return self.root / f"{split}.csv"

    def image(self, split: str, filename: str) -> Path:
        return self.root / split / filename

    @property
    def classes(self) -> list[str]:
        return json.loads((self.root / "classes.json").read_text())


def load_manifest(paths: DatasetPaths) -> pd.DataFrame:
    """All splits stacked; test rows get label '?'. Order is the global row index used everywhere."""
    frames = []
    for split in SPLITS:
        df = pd.read_csv(paths.manifest(split), dtype=str, keep_default_na=False)
        if "label" not in df.columns:
            df["label"] = ""
        df = df[["filename", "label"]].copy()
        df["label"] = df["label"].replace("", "?")
        df["split"] = split
        frames.append(df)
    manifest = pd.concat(frames, ignore_index=True)
    if manifest["filename"].duplicated().any():
        raise ValueError("Filenames collide across splits")
    return manifest


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _dhash(gray: np.ndarray) -> int:
    """64-bit difference hash on a 9x8 downsample; Hamming distance ~ perceptual distance."""
    small = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _block_ratio(gray: np.ndarray) -> float:
    """Mean |horizontal gradient| on 8-px block boundaries / elsewhere. ~1 = no JPEG blocking; >1.1 = visible blocks."""
    dx = np.abs(np.diff(gray, axis=1))
    inside = np.delete(dx, np.s_[7::8], axis=1).mean()
    return float(dx[:, 7::8].mean() / inside) if inside > 0 else 1.0


def pixel_stats(rgb_u8: np.ndarray) -> dict[str, float | int | str]:
    """Hand-crafted descriptors of one HxWx3 uint8 image. Values are in [0,1] pixel units unless noted."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = _luma(rgb)

    cmax, cmin = rgb.max(-1), rgb.min(-1)
    delta = cmax - cmin
    saturation = np.where(cmax > 0, delta / np.maximum(cmax, 1e-8), 0.0)
    # hue in radians, averaged circularly (weighted by chroma so grey pixels do not vote)
    hue = np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b)
    hue_x, hue_y = (delta * np.cos(hue)).sum(), (delta * np.sin(hue)).sum()
    hue_deg = float(np.degrees(np.arctan2(hue_y, hue_x)) % 360.0)

    rg, yb = r - g, 0.5 * (r + g) - b
    colorfulness = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))

    hist, _ = np.histogram(luma, bins=64, range=(0.0, 1.0))
    p = hist[hist > 0] / hist.sum()
    entropy = float(-(p * np.log2(p)).sum())

    gy, gx = np.gradient(luma)
    grad = np.hypot(gx, gy)
    lap = luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] - 4 * luma[1:-1, 1:-1]

    return {
        "mean_r": float(r.mean()), "mean_g": float(g.mean()), "mean_b": float(b.mean()),
        "std_r": float(r.std()), "std_g": float(g.std()), "std_b": float(b.std()),
        "brightness": float(luma.mean()),
        "contrast": float(luma.std()),
        "saturation": float(saturation.mean()),
        "hue_deg": hue_deg,
        "colorfulness": colorfulness,
        "entropy_bits": entropy,
        "edge_density": float((grad > 0.08).mean()),
        "gradient_mean": float(grad.mean()),
        "laplacian_var": float(lap.var()),
        "exg": float((2 * g - r - b).mean()),  # excess-green, a crude vegetation proxy
        "dark_frac": float((luma < 0.1).mean()),
        "bright_frac": float((luma > 0.9).mean()),
        # 8-bit encoding signature: haze floor (TOA offset), clipping at 255, JPEG 8x8 block edges
        "min_value": int(rgb_u8.min()),
        "max_value": int(rgb_u8.max()),
        "clip255_frac": float((rgb_u8 == 255).any(-1).mean()),
        "blue_minus_red": float((b - r).mean()),
        "jpeg_block_ratio": _block_ratio(luma),
        "dhash": f"{_dhash(luma * 255):016x}",
        "pixel_sha1": hashlib.sha1(rgb_u8.tobytes()).hexdigest()[:16],
    }


def compute_pixel_table(paths: DatasetPaths, manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Returns per-image stats and, per (split, class): mean/std image (float64 HxWx3), count, and
    a pooled 32-bin per-channel pixel histogram (3, 32)."""
    rows = []
    hists: dict[tuple[str, str], np.ndarray] = {}
    sums: dict[tuple[str, str], np.ndarray] = {}
    sqsums: dict[tuple[str, str], np.ndarray] = {}
    counts: dict[tuple[str, str], int] = {}
    for split, filename, label in tqdm(manifest[["split", "filename", "label"]].itertuples(index=False),
                                       total=len(manifest), desc="pixel stats"):
        path = paths.image(split, filename)
        with Image.open(path) as im:
            mode, size = im.mode, im.size
            arr = np.asarray(im.convert("RGB"))
        if size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Unexpected size {size} for {path}")
        stats = pixel_stats(arr)
        stats.update(mode=mode, file_kb=path.stat().st_size / 1024.0)
        rows.append(stats)
        key = (split, label)
        a = arr.astype(np.float64)
        sums[key] = sums.get(key, 0.0) + a
        sqsums[key] = sqsums.get(key, 0.0) + a * a
        counts[key] = counts.get(key, 0) + 1
        hists[key] = hists.get(key, 0) + np.stack([np.bincount(arr[..., c].ravel() >> 3, minlength=32) for c in range(3)])
    table = pd.DataFrame(rows)
    mean_images = {}
    for key, n in counts.items():
        mean = sums[key] / n
        std = np.sqrt(np.maximum(sqsums[key] / n - mean * mean, 0.0))
        mean_images[key] = (mean, std, n, hists[key])
    return table, mean_images


class _ImageList(torch.utils.data.Dataset):
    def __init__(self, files: list[Path]):
        self.files = files
        # identical preprocessing to the official evaluation (resize 256 -> center-crop 224 -> normalize)
        self.transform = models.ViT_B_16_Weights.IMAGENET1K_V1.transforms()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.files[i]) as im:
            return self.transform(im.convert("RGB"))


@torch.no_grad()
def vit_embeddings(files: list[Path], device: str, batch_size: int = 256) -> np.ndarray:
    """CLS token of the frozen ImageNet-pretrained vit_b_16 (the competition's model), L2-normalised, (N, 768)."""
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    model.heads = torch.nn.Identity()
    model.eval().to(device)
    loader = torch.utils.data.DataLoader(_ImageList(files), batch_size=batch_size, num_workers=8)
    out = []
    for batch in tqdm(loader, desc="vit embeddings"):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            feats = model(batch.to(device, non_blocking=True))
        out.append(torch.nn.functional.normalize(feats.float(), dim=1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def nearest_neighbours(emb: np.ndarray, k: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Top-k cosine neighbours of every row among all rows, self excluded. Returns (idx int32, sim float32)."""
    x = torch.from_numpy(emb).to(device)
    idx_out, sim_out = [], []
    for start in range(0, len(x), 2048):
        sims = x[start:start + 2048] @ x.T
        sims[torch.arange(sims.shape[0]), torch.arange(start, start + sims.shape[0])] = -2.0
        s, i = sims.topk(k, dim=1)
        idx_out.append(i.cpu())
        sim_out.append(s.cpu())
    return torch.cat(idx_out).numpy().astype(np.int32), torch.cat(sim_out).numpy().astype(np.float32)
