"""POST-COMPETITION ORACLE ONLY: recover test labels by matching competition images to a public EuroSAT-RGB copy.

The competition data is EuroSAT-RGB (27,000 images = train 18,900 + validation 4,050 + test 4,050). Each competition
PNG is matched to the EuroSAT JPEG with the highest cosine similarity after per-image, per-channel standardisation
(the hosts shifted brightness/contrast and added mild noise, so exact pixel matching finds nothing; geometry is unchanged).
The class-name → class_XX mapping is learned from train/validation, whose labels are known, and must be one-to-one.

Writes outputs/oracle_test/test_labels.csv (filename,label) and match_report.json. Never feed this into a submission
or a non-oracle run; it exists to measure how much a test-selected set would gain (control experiment).

  oracle_test_labels.py --eurosat outputs/oracle_test/eurosat_raw/EuroSAT_RGB
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from landcover.evalset import data_root  # noqa: E402


def pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def standardise(x: "torch.Tensor") -> "torch.Tensor":
    """Per image and channel: zero mean, unit norm — removes the hosts' brightness/contrast change."""
    x = x.float()
    x = x - x.mean(dim=(1, 2), keepdim=True)
    x = x / x.flatten(1, 2).norm(dim=1)[:, None, None, :].clamp_min(1e-6)
    return x.flatten(1) / np.sqrt(3)


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eurosat", type=Path, required=True, help="EuroSAT_RGB dir with one sub-folder per class")
    p.add_argument("--out", type=Path, default=REPO / "outputs" / "oracle_test")
    args = p.parse_args()
    root = data_root()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    es_files = sorted(args.eurosat.glob("*/*.jpg"))
    if len(es_files) != 27000:
        raise ValueError(f"expected 27000 EuroSAT images, found {len(es_files)}")
    es_raw = torch.from_numpy(np.stack([pixels(f) for f in es_files])).to(dev)
    es = standardise(es_raw)
    es_cls = np.array([f.parent.name for f in es_files])

    def match(split: str) -> pd.DataFrame:
        df = pd.read_csv(root / f"{split}.csv", dtype=str)
        best_i, sims, seconds, rmses = [], [], [], []
        for k in range(0, len(df), 512):
            names = df["filename"].iloc[k:k + 512]
            raw = torch.from_numpy(np.stack([pixels(root / split / n) for n in names])).to(dev)
            s = standardise(raw) @ es.T  # cosine similarity of standardised images
            top = s.topk(2, dim=1)
            j = top.indices[:, 0]
            best_i += j.tolist(); sims += top.values[:, 0].tolist(); seconds += top.values[:, 1].tolist()
            rmses += ((raw.float() - es_raw[j].float()) ** 2).mean(dim=(1, 2, 3)).sqrt().tolist()
        out = df.copy()
        out["es_idx"], out["sim"], out["sim2"], out["rmse_raw"] = best_i, sims, seconds, rmses
        out["es_class"] = es_cls[out["es_idx"]]
        out["es_file"] = [es_files[i].name for i in out["es_idx"]]
        return out

    known = pd.concat([match("train"), match("validation")])
    pairs = Counter(zip(known["label"], known["es_class"]))
    mapping = {}
    for lab in sorted(known["label"].unique()):
        cands = {c: n for (l, c), n in pairs.items() if l == lab}
        mapping[max(cands, key=cands.get)] = lab
    if len(mapping) != 10:
        raise ValueError(f"class mapping is not one-to-one: {mapping}")
    known_ok = known["es_class"].map(mapping) == known["label"]

    test = match("test")
    test["label"] = test["es_class"].map(mapping)
    used = Counter(pd.concat([known["es_idx"], test["es_idx"]]))
    q = lambda s: {f"p{int(x * 100)}": round(float(s.quantile(x)), 4) for x in (0.0, 0.01, 0.5)}  # noqa: E731
    report = {
        "mapping": mapping,
        "train_val_label_agreement": float(known_ok.mean()),
        "train_val_disagreements": int((~known_ok).sum()),
        "sim_quantiles": {"train_val": q(known["sim"]), "test": q(test["sim"])},
        "margin_quantiles": {"train_val": q(known["sim"] - known["sim2"]), "test": q(test["sim"] - test["sim2"])},
        "eurosat_images_matched_more_than_once": sum(1 for v in used.values() if v > 1),
        "eurosat_images_never_matched": 27000 - len(used),
        "test_class_counts": test["label"].value_counts().sort_index().to_dict(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    test[["filename", "label"]].to_csv(args.out / "test_labels.csv", index=False)
    test.to_csv(args.out / "test_match_detail.csv", index=False)
    known[~known_ok].to_csv(args.out / "train_val_mismatches.csv", index=False)
    (args.out / "match_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
