"""Build the interactive dataset overview: outputs/dataset_overview/index.html.

Heavy steps (pixel stats, ViT embeddings, t-SNE) are cached in <out>/cache and reused on re-runs;
pass --recompute to rebuild them. Images are not inlined: <out>/img is a symlink to the data root,
so the page works opened from disk or served with `python -m http.server -d <out>`.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from landcover.metadata import (  # noqa: E402
    DatasetPaths, compute_pixel_table, load_manifest, nearest_neighbours, vit_embeddings,
)

DEFAULT_DATA = Path(os.environ.get(
    "LANDCOVER_DATA", "/kaggle/input/competitions/data-centric-land-cover-classification-challenge-26"))
TEMPLATE = REPO / "src" / "landcover" / "overview_template.html"
RESEARCH_JS = REPO / "src" / "landcover" / "research_view.js"
RESEARCH_CATALOGUE = REPO / "src" / "landcover" / "research_catalogue.json"
IDEAS = REPO / "src" / "landcover" / "ideas.json"
N_NEIGHBOURS = 12
NEAR_DUP_COSINE = 0.97


def png_b64(arr: np.ndarray, scale: int = 2) -> str:
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def compute_or_load(paths: DatasetPaths, manifest: pd.DataFrame, cache: Path, device: str, recompute: bool):
    cache.mkdir(parents=True, exist_ok=True)
    stats_file, agg_file, emb_file, proj_file = (cache / n for n in
                                                 ("pixel_stats.parquet", "class_aggregates.npz", "vit_emb.npy", "proj.npz"))
    if recompute or not (stats_file.exists() and agg_file.exists()):
        table, aggregates = compute_pixel_table(paths, manifest)
        table.to_parquet(stats_file)
        np.savez_compressed(agg_file, **{f"{s}|{c}|{part}": v[i] for (s, c), v in aggregates.items()
                                         for i, part in enumerate(("mean", "std", "n", "hist"))})
    table = pd.read_parquet(stats_file)
    raw = np.load(agg_file)
    aggregates: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for key in raw.files:
        split, label, part = key.split("|")
        aggregates.setdefault((split, label), {})[part] = raw[key]

    if recompute or not emb_file.exists():
        files = [paths.image(s, f) for s, f in zip(manifest["split"], manifest["filename"])]
        np.save(emb_file, vit_embeddings(files, device).astype(np.float16))
    emb = np.load(emb_file).astype(np.float32)

    if recompute or not proj_file.exists():
        pca = PCA(n_components=50, random_state=0).fit(emb)
        z = pca.transform(emb)
        tsne = TSNE(n_components=2, perplexity=40, init="pca", random_state=0, n_jobs=-1).fit_transform(z)
        np.savez(proj_file, pca=z[:, :2], tsne=tsne, pca_var=pca.explained_variance_ratio_)
    proj = np.load(proj_file)
    return table, aggregates, emb, proj


def knn_label_agreement(emb: np.ndarray, labels: np.ndarray, labeled: np.ndarray, k: int, device: str) -> np.ndarray:
    """Fraction of the k nearest *labeled* neighbours sharing the row's label (NaN for unlabeled rows)."""
    idx_l = np.flatnonzero(labeled)
    nn_idx, _ = nearest_neighbours(emb[idx_l], k, device)
    agree = (labels[idx_l][nn_idx] == labels[idx_l][:, None]).mean(1)
    out = np.full(len(emb), np.nan, dtype=np.float32)
    out[idx_l] = agree
    return out


def build_payload(paths: DatasetPaths, manifest: pd.DataFrame, table: pd.DataFrame, aggregates, emb, proj, device: str) -> dict:
    classes = paths.classes
    labels = manifest["label"].to_numpy()
    labeled = manifest["split"].ne("test").to_numpy()

    nn_idx, nn_sim = nearest_neighbours(emb, N_NEIGHBOURS, device)
    agreement = knn_label_agreement(emb, labels, labeled, k=10, device=device)

    # embedding-space distance to own (train) class centroid -> typicality; NaN for test
    train_mask = manifest["split"].eq("train").to_numpy()
    centroids = np.stack([emb[train_mask & (labels == c)].mean(0) for c in classes])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    sims_to_centroids = emb @ centroids.T
    own = np.array([classes.index(l) if l in classes else -1 for l in labels])
    typicality = np.where(own >= 0, sims_to_centroids[np.arange(len(emb)), np.maximum(own, 0)], np.nan)
    nearest_centroid = np.array(classes)[sims_to_centroids.argmax(1)]

    # duplicates
    dup_groups = table.groupby("pixel_sha1").indices
    exact_dups = [sorted(map(int, v)) for v in dup_groups.values() if len(v) > 1]
    near_pairs = []
    for i in range(len(emb)):
        for j, s in zip(nn_idx[i], nn_sim[i]):
            if s >= NEAR_DUP_COSINE and i < j:
                ham = bin(int(table.at[i, "dhash"], 16) ^ int(table.at[int(j), "dhash"], 16)).count("1")
                near_pairs.append([i, int(j), round(float(s), 4), ham])

    numeric = [c for c in table.columns if c not in ("dhash", "pixel_sha1", "mode")]
    columns = {c: np.round(table[c].to_numpy(dtype=float), 5).tolist() for c in numeric}
    columns["knn_agreement"] = np.round(agreement, 3).tolist()
    columns["typicality"] = np.round(typicality, 4).tolist()
    columns["nn1_cosine"] = np.round(nn_sim[:, 0], 4).tolist()
    columns["tsne_x"], columns["tsne_y"] = np.round(proj["tsne"], 3).T.tolist()
    columns["pca_x"], columns["pca_y"] = np.round(proj["pca"], 4).T.tolist()

    def clean(values):  # JSON has no NaN
        return [None if isinstance(v, float) and np.isnan(v) else v for v in values]

    aggregate_out = []
    for (split, label), a in sorted(aggregates.items()):
        std = a["std"]
        aggregate_out.append({
            "split": split, "label": label, "n": int(a["n"]),
            "mean_img": png_b64(a["mean"]),
            "std_img": png_b64(std / max(std.max(), 1e-6) * 255),
            "hist": (a["hist"] / a["hist"].sum(1, keepdims=True)).round(5).tolist(),
        })

    centroid_sim = (centroids @ centroids.T).round(4).tolist()
    modes = table["mode"].value_counts().to_dict()
    return {
        "classes": classes,
        "n": len(manifest),
        "filename": manifest["filename"].tolist(),
        "split": manifest["split"].tolist(),
        "label": manifest["label"].tolist(),
        "nearest_centroid": nearest_centroid.tolist(),
        "columns": {k: clean(v) for k, v in columns.items()},
        "nn_idx": nn_idx.tolist(),
        "nn_sim": np.round(nn_sim, 3).tolist(),
        "aggregates": aggregate_out,
        "centroid_sim": centroid_sim,
        "pca_var": np.round(proj["pca_var"][:10], 4).tolist(),
        "exact_dups": exact_dups,
        "near_pairs": near_pairs,
        "near_dup_cosine": NEAR_DUP_COSINE,
        "modes": {str(k): int(v) for k, v in modes.items()},
        "data_root": str(paths.root),
    }


def script_json(obj) -> str:
    """JSON safe to inline inside <script> (no premature </script>)."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")


def ensure_symlink(link: Path, target: Path) -> None:
    if link.is_symlink() or link.exists():
        if link.resolve() != target.resolve():
            raise RuntimeError(f"{link} exists and points elsewhere; remove it first")
    else:
        link.symlink_to(target, target_is_directory=True)


def render_page(payload: dict | None, plotly_js: str, explainer_base: str) -> str:
    catalogue = json.loads(RESEARCH_CATALOGUE.read_text())
    catalogue["explainer_base"] = explainer_base  # relative path from the page to docs/
    catalogue["ideas"] = json.loads(IDEAS.read_text())  # snapshot; live edits go through scripts/serve_overview.py
    research_js = RESEARCH_JS.read_text().replace("/*__RESEARCH__*/null", script_json(catalogue))
    html = (TEMPLATE.read_text()
            .replace("/*__PLOTLY__*/", plotly_js)
            .replace("/*__RESEARCH_JS__*/", research_js))
    if payload is not None:
        html = html.replace("/*__DATA__*/null", script_json(payload))
    return html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "dataset_overview")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--research-only", type=Path, nargs="?", const=REPO / "docs" / "research.html", default=None,
                        help="Write only the Papers + Models & datasets views (no data needed) to this path, default docs/research.html")
    args = parser.parse_args()

    if args.research_only is not None:
        html = render_page(None, plotly_js="", explainer_base="")
        args.research_only.write_text(html)
        print(f"Wrote {args.research_only} ({len(html) / 1e6:.2f} MB)")
        return

    paths = DatasetPaths(args.data)
    manifest = load_manifest(paths)
    table, aggregates, emb, proj = compute_or_load(paths, manifest, args.out / "cache", args.device, args.recompute)
    if len(table) != len(manifest) or len(emb) != len(manifest):
        raise RuntimeError("Cache does not match manifest; rerun with --recompute")
    payload = build_payload(paths, manifest, table, aggregates, emb, proj, args.device)

    import plotly  # only used to inline its bundled JS so the page works offline
    plotly_js = (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text()
    html = render_page(payload, plotly_js, explainer_base="docs/")
    args.out.mkdir(parents=True, exist_ok=True)
    ensure_symlink(args.out / "img", args.data.resolve())
    ensure_symlink(args.out / "docs", REPO / "docs")  # explainer pages + thumbnails
    (args.out / "index.html").write_text(html)
    print(f"Wrote {args.out / 'index.html'} ({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
