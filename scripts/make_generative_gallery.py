"""Small self-contained gallery: the generative-arm image sets next to the two final submissions.

  uv run python scripts/make_generative_gallery.py   →   outputs/generative_gallery/index.html

Re-run it to refresh (live runs show their current images). Images are inlined as base64 PNGs.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "outputs" / "runs"
OUT = REPO / "outputs" / "generative_gallery" / "index.html"
# label order of classes.json; names = EuroSAT's alphabetical class order (matches the images; labels stay strings)
NAMES = ["AnnualCrop", "Forest", "HerbaceousVeg.", "Highway", "Industrial", "Pasture", "PermanentCrop",
         "Residential", "River", "SeaLake"]

FINALS = [
    ("foden_v9__acc4u200", RUNS / "foden_v9__acc4u200/eval/eval_data/train", "leaderboard pick (seed-42 track)"),
    ("gvardiol_v4", RUNS / "gvardiol_v4/eval/eval_data/train", "robust pick (random-head recipe)"),
]
SETS = [
    ("genpool__flow-n4096", RUNS / "genpool__flow-n4096/candidate",
     "NEW · generate-then-select, no distillation: 4096 flow-prior samples, most class-typical per class. "
     "ViT seeds 0–2: 43.90"),
    ("hpool16k2__real20__it500-flow8-t05", RUNS / "hpool16k2__real20__it500-flow8-t05/images",
     "NEW · distilled through the flow prior at intermediate time t* = 0.5 (GLaD-style), real start. "
     "Current images of the running job"),
    ("genpool20 init (2nd image per class)", REPO / "outputs/init_sets/genpool_n20_s0/images",
     "NEW · start set of the queued hpool16k2__genpool20__it500-flow8-t05 (shown: the 2nd-best sample per class)"),
    ("hpool16k2__real20__it500-flow8", RUNS / "hpool16k2__real20__it500-flow8/eval/eval_data/train",
     "reference · previous flow arm (t* = 0). ViT 54.24 / panel 55.51"),
    ("real20 start (bellingham_v4)", RUNS / "bellingham_v4/selection/images",
     "reference · the real images the distilled runs start from (1st per class)"),
    ("genproto__flow-t05", RUNS / "genproto__flow-t05/candidate",
     "failed variant · decoded class-mean latent (D4M-style prototype) → flat colour, not scored"),
    ("gengauss__flow-t0", RUNS / "gengauss__flow-t0/candidate",
     "failed variant · sampled from the class's diagonal latent Gaussian (D³HR-style) → no texture, not scored"),
]


def per_class(folder: Path, pick: int = 0) -> list[Path | None]:
    """One PNG per class (class_00 … class_09), the `pick`-th of that class in file order."""
    files = sorted(folder.glob("*.png"))
    out: list[Path | None] = []
    for c in range(10):
        own = [f for f in files if f.stem.endswith(f"class_{c:02d}")]
        if not own and (folder / "labels.csv").exists():
            df = pd.read_csv(folder / "labels.csv", dtype=str)
            own = [folder / f for f in df.loc[df["label"] == f"class_{c:02d}", "filename"]]
        out.append(own[pick] if len(own) > pick else None)
    return out


def img_tag(path: Path | None) -> str:
    if path is None or not path.exists():
        return '<div class="missing">–</div>'
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(path.name)}" title="{html.escape(path.name)}">'


def row(name: str, folder: Path, note: str, pick: int = 0) -> str:
    cells = "".join(f"<td>{img_tag(p)}</td>" for p in per_class(folder, pick))
    return (f'<tr><th class="setname"><code>{html.escape(name)}</code><div class="note">{html.escape(note)}</div></th>'
            f"{cells}</tr>")


def main() -> None:
    head = "".join(f"<th>class_{c:02d}<div class='note'>{n}</div></th>" for c, n in enumerate(NAMES))
    main_rows = "".join(row(n, f, note, pick=1 if n.startswith("genpool20") else 0) for n, f, note in SETS)
    side = ""
    for name, folder, note in FINALS:
        tiles = "".join(f'<figure>{img_tag(p)}<figcaption>{c:02d} {NAMES[c]}</figcaption></figure>'
                        for c, p in enumerate(per_class(folder)))
        side += f'<section class="final"><h3><code>{name}</code></h3><div class="note">{note}</div><div class="tiles">{tiles}</div></section>'
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Generative arms gallery</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--muted:#6b6b66;--line:#e2e1dc;--card:#fff}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe6;--muted:#9a9993;--line:#2f2e2b;--card:#1f1e1c}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}}
.wrap{{display:flex;gap:24px;padding:16px;align-items:flex-start}}
.main{{flex:1;min-width:0;overflow-x:auto}} .side{{width:360px;flex:none;position:sticky;top:16px}}
h1{{font-size:18px;margin:0 0 4px}} h3{{margin:0;font-size:14px}} .note{{color:var(--muted);font-size:12px;font-weight:normal}}
table{{border-collapse:collapse}} th,td{{padding:4px;border-bottom:1px solid var(--line);vertical-align:middle}}
thead th{{font-size:12px;text-align:center}} .setname{{text-align:left;width:220px;min-width:180px}}
img{{width:88px;height:88px;image-rendering:pixelated;display:block;border-radius:3px}}
.missing{{width:88px;height:88px;display:grid;place-items:center;color:var(--muted)}}
.final{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:16px}}
.tiles{{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;margin-top:8px}}
.tiles img{{width:100%;height:auto;aspect-ratio:1}} figure{{margin:0}} figcaption{{font-size:10px;color:var(--muted);text-align:center}}
@media (max-width:900px){{.wrap{{flex-direction:column}} .side{{width:100%;position:static}}}}
</style></head><body><div class="wrap"><div class="main">
<h1>Generative arms — images</h1><div class="note">Rows = sets, columns = classes (the image each 10-image set submits).
Hover an image for its file name. Rebuild: <code>uv run python scripts/make_generative_gallery.py</code></div>
<table><thead><tr><th></th>{head}</tr></thead><tbody>{main_rows}</tbody></table></div>
<aside class="side"><h1>Final submissions</h1>{side}</aside></div></body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc)
    print(OUT)


if __name__ == "__main__":
    main()
