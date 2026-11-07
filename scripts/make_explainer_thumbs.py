"""Render preview thumbnails for the explainer pages listed in research_catalogue.json.

Writes docs/thumbs/<page>.png (600×400, top of the page). Needs google-chrome on PATH.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
CATALOGUE = REPO / "src" / "landcover" / "research_catalogue.json"
WINDOW = (1200, 800)
THUMB = (600, 400)


def chrome_binary() -> str:
    for name in ("google-chrome", "google-chrome-stable", "chromium"):
        if path := shutil.which(name):
            return path
    raise SystemExit("google-chrome not found on PATH")


def main() -> None:
    explainers = json.loads(CATALOGUE.read_text())["explainers"]
    out_dir = DOCS / "thumbs"
    out_dir.mkdir(exist_ok=True)
    chrome = chrome_binary()
    with tempfile.TemporaryDirectory() as tmp:
        for entry in explainers:
            page = DOCS / entry["file"]
            if not page.exists():
                raise FileNotFoundError(page)
            shot = Path(tmp) / "shot.png"
            subprocess.run(
                [chrome, "--headless=new", f"--window-size={WINDOW[0]},{WINDOW[1]}", "--hide-scrollbars",
                 "--virtual-time-budget=4000", f"--user-data-dir={tmp}/profile", f"--screenshot={shot}", page.as_uri()],
                check=True, capture_output=True,
            )
            thumb = out_dir / f"{page.stem}.png"
            Image.open(shot).convert("RGB").resize(THUMB, Image.LANCZOS).save(thumb, optimize=True)
            print(f"{thumb.relative_to(REPO)}")


if __name__ == "__main__":
    main()
