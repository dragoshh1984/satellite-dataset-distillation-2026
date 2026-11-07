"""Build the "Live" view of the overview page: outputs/dataset_overview/live/index.html.

  build_live_page.py            # re-run whenever runs progress (the status tick does)

Shows, for the research-robustness campaign (docs/NEXT_STEPS_research_robustness.md): lane status (training queue,
panel lane), a results table (ViT mean over seeds 0–2 + cross-architecture panel), and per run a curve of simulated
val acc on unseen heads (mean of sim_val_acc_s0/s1/s2 from log.jsonl) against the real and noise controls, a table of
every checkpoint, and the scored images (the 10-image nested set) at every checkpoint next to the controls' images at
the same step. Images are referenced through the symlink outputs/dataset_overview/runs → outputs/runs (no copies).
Self-contained HTML (inline SVG + vanilla JS, no CDN).
"""
from __future__ import annotations

import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "outputs" / "runs"
SITE = REPO / "outputs" / "dataset_overview"
OUT = SITE / "live" / "index.html"
QUEUE = REPO / "outputs" / "queue"
PANEL = REPO / "outputs" / "cross_arch"
CAMPAIGN_START = "2026-11-06T19:41"  # gvardiol_v11 = first run of the research-robustness plan
REAL, NOISE = "gvardiol_v3", "gvardiol_v11"
ALIAS = {"gvardiol_v3": "hpool16k2__real20", "gvardiol_v11": "hpool16k2__noise-gauss20"}
# 500-iteration screening runs (`__it500`, user decision 2026-11-07) are compared with the 500-iteration controls
NOTES = REPO / "docs" / "live_run_notes.json"  # per-run "what / result / verdict" text, edited by hand on each finish
REAL500, NOISE500 = "hpool16k2__real20__it500", "hpool16k2__noise-gauss20__it500"


def controls(name: str, known: set[str]) -> tuple[str, str]:
    if "__it500" in name:
        return (REAL500 if REAL500 in known else REAL), (NOISE500 if NOISE500 in known else NOISE)
    return REAL, NOISE
EXTRA_SETS = ["none__real10"]  # results-table rows without a training curve
ARCHS = ("resnet50", "convnext_tiny", "swin_t")


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line being written right now
            pass
    return out


def history() -> tuple[list[str], dict[str, dict]]:
    order, info = [], {}
    for row in csv.reader((QUEUE / "history.tsv").read_text().splitlines(), delimiter="\t"):
        if len(row) < 3:
            continue
        name, kind, ts = row[:3]
        if kind == "start" and ts[:16] >= CAMPAIGN_START:
            if name not in info:
                order.append(name)
            info[name] = {"start": ts}
        elif kind == "end" and name in info:
            info[name]["end"] = ts
            info[name]["exit"] = row[3] if len(row) > 3 else ""
    return order, info


def vit_seeds(run: Path) -> list[float] | None:
    vals = []
    for s in range(3):
        h = run / f"eval_seed{s}" / "history.json"
        if not h.exists():
            return None
        vals.append(max(e["validation_accuracy"] for e in json.loads(h.read_text())) * 100)
    return vals


def panel(name: str) -> dict:
    per = {}
    for arch in ARCHS:
        vals = [json.loads(f.read_text())["best_val_acc"] * 100 for f in sorted((PANEL / name).glob(f"{arch}_s*.json"))]
        if vals:
            per[arch] = sum(vals) / len(vals)
    return per


def nested_images(img_dir: Path, rel_root: str) -> list[dict]:
    """First image per class in class-major labels.csv order = the nested set the evaluator scores."""
    lab = img_dir / "labels.csv"
    if not lab.exists():
        return []
    seen, out = set(), []
    for r in csv.DictReader(lab.read_text().splitlines()):
        if r["label"] not in seen:
            seen.add(r["label"])
            out.append({"src": f"{rel_root}/{r['filename']}", "label": r["label"].replace("class_", "c")})
    return out


def image_motion(run: Path) -> list[list[float]]:
    """[step, change per 50 steps, distance from step 0] over consecutive snapshots of the 10 scored images.

    Both are the mean absolute pixel difference in 0–255 grey levels; the change is rescaled to a 50-step gap so
    irregular snapshot spacing does not distort it. Cached in snapshots/motion.json, keyed by the snapshot list.
    """
    snaps = sorted((run / "snapshots").glob("iter_*"))
    if len(snaps) < 2:
        return []
    key = [p.name for p in snaps]
    cache = run / "snapshots" / "motion.json"
    if cache.exists():
        old = json.loads(cache.read_text())
        if old.get("key") == key:
            return old["motion"]

    def load(snap: Path) -> np.ndarray:
        files = sorted(f for f in (snap / "images").glob("*.png"))
        return np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) for f in files])

    first = prev = load(snaps[0])
    prev_step = int(snaps[0].name[5:])
    motion = [[prev_step, None, 0.0]]
    for snap in snaps[1:]:
        cur, step = load(snap), int(snap.name[5:])
        if cur.shape != prev.shape:
            raise ValueError(f"{snap}: image stack {cur.shape} differs from previous snapshot {prev.shape}")
        change = float(np.abs(cur - prev).mean()) * 50 / (step - prev_step)
        motion.append([step, round(change, 3), round(float(np.abs(cur - first).mean()), 3)])
        prev, prev_step = cur, step
    cache.write_text(json.dumps({"key": key, "motion": motion}))
    return motion


def run_record(name: str, status: str) -> dict:
    run = RUNS / name
    rec = {"name": name, "alias": ALIAS.get(name, ""), "status": status, "curve": [], "s42": {}, "steps": {}}
    for x in jsonl(run / "log.jsonl"):
        if "sim_val_acc_s0" in x:
            rec["curve"].append([x["iter"], round(sum(x[f"sim_val_acc_s{s}"] for s in range(3)) / 3 * 100, 2)])
    rec["s42"] = {x["iter"]: round(x["val_acc"] * 100, 2) for x in jsonl(run / "official.jsonl")}
    last = jsonl(run / "log.jsonl")
    rec["step"] = last[-1]["iter"] if last else None
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    rec["iters"] = int(cfg.get("iters", 1000))
    init = cfg.get("init_from")
    if init and init != "None":
        p = (REPO / init)
        rec["steps"]["start"] = nested_images(p, f"../{p.relative_to(REPO / 'outputs').as_posix()}") if p.exists() else []
    for snap in sorted((run / "snapshots").glob("iter_*")):
        rec["steps"][str(int(snap.name[5:]))] = nested_images(snap / "images", f"../runs/{name}/snapshots/{snap.name}/images")
    rec["motion"] = image_motion(run)
    rec["vit"] = vit_seeds(run)
    rec["panel"] = panel(name)
    return rec


def make_gif(rec: dict) -> str | None:
    """One animated GIF per run: the 10-image strip at every checkpoint (start → last), step written on each frame.
    Rebuilt only when the number of checkpoints changes. Returns the page-relative path."""
    from PIL import Image, ImageDraw
    steps = sorted(rec["steps"], key=lambda k: -1 if k == "start" else int(k))
    steps = [k for k in steps if len(rec["steps"][k]) == 10]
    if not steps:
        return None
    out = OUT.parent / "gifs" / f"{rec['name']}.gif"
    stamp = out.with_suffix(".frames")
    if out.exists() and stamp.exists() and stamp.read_text() == str(len(steps)):
        return f"gifs/{out.name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    size, pad, top = 96, 4, 22
    frames = []
    for k in steps:
        frame = Image.new("RGB", (10 * (size + pad) + pad, size + top + pad), (24, 24, 22))
        draw = ImageDraw.Draw(frame)
        title = rec["alias"] or rec["name"]
        draw.text((pad, 5), f"{title}  ·  {'start (init)' if k == 'start' else 'step ' + k}", fill=(236, 235, 230))
        for j, im in enumerate(rec["steps"][k]):
            src = (OUT.parent / im["src"]).resolve()
            frame.paste(Image.open(src).convert("RGB").resize((size, size), Image.NEAREST), (pad + j * (size + pad), top))
        frames.append(frame)
    durations = [400] * (len(frames) - 1) + [1500]  # hold the last frame
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    # WhatsApp & co. turn a pasted GIF into a still; an H.264 MP4 (even dims, yuv420p) shares as an animation
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-movflags", "+faststart", "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=neighbor", "-c:v", "libx264", "-crf", "18",
                    str(out.with_suffix(".mp4"))], check=True)
    stamp.write_text(str(len(steps)))
    return f"gifs/{out.name}"


def eta(rec: dict, info: dict) -> str:
    if rec["status"] != "running" or not rec["step"]:
        return ""
    t0 = datetime.fromisoformat(info["start"]).timestamp()
    rate = (time.time() - t0) / max(rec["step"], 1)
    return datetime.fromtimestamp(time.time() + rate * (rec["iters"] - rec["step"])).strftime("%a %H:%M")


def main() -> None:
    order, info = history()
    pending = [l.split("\t")[0] for l in (QUEUE / "pending.tsv").read_text().splitlines() if l.strip()]
    runs = []
    for name in [REAL] + order:
        if name == REAL:
            status = "control"
        elif "end" in info[name]:
            status = "done" if info[name].get("exit") == "exit=0" else f"stopped ({info[name].get('exit')})"
        else:
            status = "running"
        rec = run_record(name, status)
        rec["eta"] = eta(rec, info.get(name, {}))
        rec["gif"] = make_gif(rec)
        runs.append(rec)
    known = {r["name"] for r in runs}
    notes = json.loads(NOTES.read_text()) if NOTES.exists() else {}
    for rec in runs:
        rec["note"] = notes.get(rec["name"])
    for rec in runs:
        rec["ctl"] = controls(rec["name"], known)
    results = []
    for rec in runs + [run_record(n, "control") for n in EXTRA_SETS]:
        results.append({"name": rec["name"], "alias": rec["alias"], "vit": rec["vit"], "panel": rec["panel"],
                        "ctl": controls(rec["name"], known)})
    procs = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=True).stdout
    panel_alive = any(line.startswith("bash scripts/run_panel") for line in procs.splitlines())
    data = {"built": datetime.now().strftime("%Y-%m-%d %H:%M"), "runs": runs, "pending": pending, "results": results,
            "real": REAL, "noise": NOISE, "panel_alive": panel_alive,
            "panel_sets": [l.split("\t")[0] for l in (PANEL / "sets.tsv").read_text().splitlines() if l.strip()]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for sub in ("runs", "init_sets"):  # images are served through these links, never copied
        link = SITE / sub
        if not link.exists():
            link.symlink_to(REPO / "outputs" / sub, target_is_directory=True)
    OUT.write_text(PAGE.replace("/*__DATA__*/null", json.dumps(data).replace("</", "<\\/")))
    print(f"wrote {OUT} ({len(runs)} runs, {len(pending)} pending)")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live runs</title>
<style>
:root { --bg:#fbfbfa; --card:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e3e2dd; --run:#2a6fdb; --real:#1b9e5a; --noise:#c2410c; }
@media (prefers-color-scheme: dark) { :root { --bg:#141413; --card:#1e1e1c; --ink:#ecebe6; --muted:#9a9993; --line:#33322f; --run:#6ea3ff; --real:#4cc68a; --noise:#f08a4b; } }
body { background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,sans-serif; margin:0; padding:16px; }
h1 { font-size:20px; margin:0 0 4px } h2 { font-size:16px; margin:0 0 8px } .muted { color:var(--muted) }
.note { margin:4px 0 8px; max-width:900px } .v-lost { border-color:var(--noise); color:var(--noise) } .v-control { border-color:var(--real); color:var(--real) } .v-nogain, .v-pending { color:var(--muted) }
.strip td { padding:1px 2px; border:0 } .strip img { width:56px; height:56px; image-rendering:pixelated; display:block }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 14px; margin:12px 0; overflow-x:auto }
table { border-collapse:collapse; font-variant-numeric:tabular-nums } th,td { padding:3px 10px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap }
th:first-child,td:first-child { text-align:left } .pill { display:inline-block; padding:0 7px; border-radius:9px; border:1px solid var(--line); font-size:12px }
.imgs { display:flex; gap:3px; align-items:flex-end } .imgs figure { margin:0; text-align:center; font-size:11px; color:var(--muted) }
.imgs img { width:64px; height:64px; image-rendering:pixelated; display:block; border-radius:3px }
.rowlab { width:190px; font-size:12px; padding-right:8px } .cmp td { border:none; padding:2px 0; text-align:left }
.legend span { margin-right:14px; font-size:12px } .sw { display:inline-block; width:14px; height:3px; vertical-align:middle; margin-right:5px }
input[type=range] { width:min(520px,100%) } svg text { fill:var(--muted); font-size:11px }
</style></head><body>
<h1>Live runs — research-robustness campaign</h1>
<div class="muted" id="built"></div>
<div class="card" id="lanes"></div>
<div class="card"><h2>Results (verdict numbers)</h2><div class="muted">ViT = baseline.py ViT-B/16, best val acc, seeds 0–2. Panel = same recipe with ResNet-50 (lr 1e-3) / ConvNeXt-T / Swin-T (lr 3e-4), mean over seeds 0–2. Seed 42 not used.</div><div id="results"></div></div>
<div class="card"><h2>All experiments</h2><div class="muted">One line per run: what it changes, the result, and a link to its card (curve, image slider, every checkpoint, GIF).</div><div id="index"></div></div>
<div id="runs"></div>
<script>
const D = /*__DATA__*/null;
const $ = s => document.querySelector(s), f = (x, d = 2) => x == null ? "–" : x.toFixed(d);
const byName = Object.fromEntries(D.runs.map(r => [r.name, r]));
const label = r => r.alias ? `${r.alias} <span class="muted">(${r.name})</span>` : r.name;
$("#built").textContent = `Built ${D.built} · regenerated by the 10-min status tick · reload the tab to refresh`;
const running = D.runs.filter(r => r.status === "running");
$("#lanes").innerHTML = `<h2>Lanes</h2>` +
  (running.length ? running.map(r => `<div><b>Training:</b> ${label(r)} — step ${r.step} / ${r.iters}, ETA ${r.eta || "?"}</div>`).join("") : `<div><b>Training:</b> idle</div>`) +
  `<div><b>Panel lane:</b> ${D.panel_alive ? "running" : "idle"} · ${D.panel_sets.length} sets listed</div>` +
  `<div style="margin-top:6px"><b>Queue (${D.pending.length}):</b> ${D.pending.map((n, i) => `<span class="pill">${i + 1}. ${n}</span>`).join(" ")}</div>`;
const pm = p => { const v = Object.values(p); return v.length === 3 ? v.reduce((a, b) => a + b) / 3 : null; };
const resBy = Object.fromEntries(D.results.map(r => [r.name, r]));
const vm = r => r && r.vit ? r.vit.reduce((a, b) => a + b) / 3 : null;
$("#results").innerHTML = `<table><tr><th>set</th><th>ViT s0 / s1 / s2</th><th>ViT mean</th><th>RN50</th><th>ConvNeXt-T</th><th>Swin-T</th><th>panel mean</th><th>Δ ViT vs real</th><th>Δ panel vs real</th><th>Δ ViT vs noise</th><th>Δ panel vs noise</th></tr>` +
  D.results.map(r => { const realR = resBy[r.ctl[0]], noiseR = resBy[r.ctl[1]], v = vm(r), p = pm(r.panel), d = (a, b) => a == null || b == null ? "–" : (a - b >= 0 ? "+" : "") + (a - b).toFixed(2);
    return `<tr><td>${label(r)}</td><td>${r.vit ? r.vit.map(x => f(x, 1)).join(" / ") : "–"}</td><td><b>${f(v)}</b></td><td>${f(r.panel.resnet50, 1)}</td><td>${f(r.panel.convnext_tiny, 1)}</td><td>${f(r.panel.swin_t, 1)}</td><td><b>${f(p)}</b></td><td>${d(v, vm(realR))}</td><td>${d(p, pm(realR?.panel || {}))}</td><td>${d(v, vm(noiseR))}</td><td>${d(p, pm(noiseR?.panel || {}))}</td></tr>`; }).join("") + `</table>`;

function chart(series, w = 640, h = 220) {
  const pts = series.flatMap(s => s.pts); if (!pts.length) return "";
  const xmax = Math.max(...pts.map(p => p[0]), 50), ys = pts.map(p => p[1]);
  const lo = Math.max(0, Math.floor(Math.min(...ys.filter(y => y > 20), 100) / 5) * 5 - 5), hi = Math.ceil(Math.max(...ys) / 5) * 5 + 2;
  const X = x => 40 + (w - 50) * x / xmax, Y = y => h - 24 - (h - 34) * (Math.max(y, lo) - lo) / (hi - lo);
  let g = "";
  for (let y = lo; y <= hi; y += 5) g += `<line x1="40" x2="${w - 10}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--line)"/><text x="34" y="${Y(y) + 4}" text-anchor="end">${y}</text>`;
  for (let x = 0; x <= xmax; x += 100) g += `<text x="${X(x)}" y="${h - 6}" text-anchor="middle">${x}</text>`;
  const lines = series.map(s => s.pts.length ? `<polyline fill="none" stroke="${s.c}" stroke-width="2" points="${s.pts.map(p => `${X(p[0])},${Y(p[1])}`).join(" ")}"><title>${s.n}</title></polyline>` +
    s.pts.map(p => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3" fill="${s.c}"><title>${s.n} · step ${p[0]} · ${p[1].toFixed(2)}</title></circle>`).join("") : "").join("");
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w}px">${g}${lines}</svg>`;
}
function motionChart(series, key, w = 640, h = 180) {
  const pts = series.flatMap(s => s.pts.filter(p => p[key] != null)); if (!pts.length) return "";
  const xmax = Math.max(...pts.map(p => p[0]), 50), ymax = Math.max(...pts.map(p => p[key])) * 1.08 || 1;
  const X = x => 40 + (w - 50) * x / xmax, Y = y => h - 24 - (h - 34) * y / ymax, step = ymax > 20 ? 5 : ymax > 8 ? 2 : ymax > 3 ? 1 : 0.5;
  let g = "";
  for (let y = 0; y <= ymax; y += step) g += `<line x1="40" x2="${w - 10}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--line)"/><text x="34" y="${Y(y) + 4}" text-anchor="end">${+y.toFixed(1)}</text>`;
  for (let x = 0; x <= xmax; x += 100) g += `<text x="${X(x)}" y="${h - 6}" text-anchor="middle">${x}</text>`;
  const lines = series.map(s => { const q = s.pts.filter(p => p[key] != null); return q.length ? `<polyline fill="none" stroke="${s.c}" stroke-width="2" points="${q.map(p => `${X(p[0])},${Y(p[key])}`).join(" ")}"><title>${s.n}</title></polyline>` +
    q.map(p => `<circle cx="${X(p[0])}" cy="${Y(p[key])}" r="3" fill="${s.c}"><title>${s.n} · step ${p[0]} · ${p[key].toFixed(2)}</title></circle>`).join("") : ""; }).join("");
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w}px">${g}${lines}</svg>`;
}
// first snapshot step at which the per-50-step change has fallen below 25 % of its peak and stays there
const settleStep = m => { const c = (m || []).filter(p => p[1] != null); if (c.length < 2) return null; const peak = Math.max(...c.map(p => p[1]));
  for (let i = 0; i < c.length; i++) if (c.slice(i).every(p => p[1] < 0.25 * peak)) return c[i][0]; return null; };
const motionHtml = (r, real, noise) => { if (!r.motion || r.motion.length < 2) return "";
  const ser = [{ n: "real", c: "var(--real)", pts: real.motion || [] }, ...(noise && r.name !== r.ctl[1] ? [{ n: "noise", c: "var(--noise)", pts: noise.motion || [] }] : []), { n: r.name, c: "var(--run)", pts: r.motion }];
  const st = [["this run", r], ["real", real], ...(noise && r.name !== r.ctl[1] ? [["noise", noise]] : [])].map(([n, x]) => `${n}: <b>${settleStep(x.motion) ?? "–"}</b>`).join(" · ");
  return `<h2 style="margin-top:12px">How much the images still move</h2>
    <div class="muted">Mean absolute pixel difference of the 10 scored images, in grey levels (0–255). Left: change over the last 50 steps. Right: distance from step 0. Settles at (change stays below 25 % of its peak): ${st}</div>
    <div style="display:flex;flex-wrap:wrap;gap:12px"><div style="flex:1;min-width:300px">${motionChart(ser, 1, 480)}</div><div style="flex:1;min-width:300px">${motionChart(ser, 2, 480)}</div></div>`; };
const imgs = arr => arr && arr.length ? `<div class="imgs">${arr.map(i => `<figure><img src="${i.src}" loading="lazy"><figcaption>${i.label}</figcaption></figure>`).join("")}</div>` : `<span class="muted">no snapshot</span>`;
const vcls = v => "v-" + (v || "pending").replace(/\s/g, "");
const noteHtml = r => r.note ? `<div class="note"><span class="pill ${vcls(r.note.verdict)}">${r.note.verdict}</span> <b>What:</b> ${r.note.what}<br><b>Result:</b> ${r.note.result}</div>` : "";
$("#index").innerHTML = `<table><tr><th>run</th><th>verdict</th><th>what it changes</th><th></th></tr>` + D.runs.slice().reverse().map(r =>
  `<tr><td style="text-align:left">${label(r)}</td><td><span class="pill ${vcls(r.note?.verdict)}">${r.note?.verdict || r.status}</span></td><td style="text-align:left;white-space:normal;max-width:620px">${r.note ? r.note.what : ""}</td><td><a href="#card-${r.name}">open ↓</a></td></tr>`).join("") + `</table>`;
const stripRows = r => Object.keys(r.steps).sort((a, b) => (a === "start" ? -1 : +a) - (b === "start" ? -1 : +b))
  .map(s => `<tr><td class="muted" style="text-align:right;padding-right:6px">${s}</td>${(r.steps[s] || []).map(i => `<td><img src="${i.src}" loading="lazy" title="${i.label} · step ${s}"></td>`).join("")}</tr>`).join("");
$("#runs").innerHTML = D.runs.slice().reverse().map((r, k) => {
  const real = byName[r.ctl[0]], noise = byName[r.ctl[1]];
  const steps = Object.keys(r.steps).sort((a, b) => (a === "start" ? -1 : +a) - (b === "start" ? -1 : +b));
  const curveM = Object.fromEntries(r.curve), realM = Object.fromEntries(real.curve), noiseM = noise ? Object.fromEntries(noise.curve) : {};
  const rows = r.curve.slice().reverse().map(([i, v]) => `<tr><td>${i}</td><td><b>${f(v)}</b></td><td>${f(realM[i])}</td><td>${r.name === r.ctl[1] ? "–" : f(noiseM[i])}</td><td class="muted">${f(r.s42[i])}</td></tr>`).join("");
  return `<div class="card" id="card-${r.name}"><h2>${label(r)} <span class="pill">${r.status}</span> <span class="muted" style="font-weight:normal">${r.step != null ? `step ${r.step} / ${r.iters}` : ""} ${r.eta ? "· ETA " + r.eta : ""}</span></h2>
    ${noteHtml(r)}
    <div class="legend"><span><i class="sw" style="background:var(--run)"></i>this run</span><span><i class="sw" style="background:var(--real)"></i>real start (${real.alias || real.name})</span>${r.name === r.ctl[1] ? "" : `<span><i class="sw" style="background:var(--noise)"></i>noise start (${noise ? noise.alias : "–"})</span>`}<span class="muted">y = simulated val acc on unseen heads, mean of seeds 0–2 (%)</span></div>
    ${chart([{ n: "real", c: "var(--real)", pts: real.curve }, ...(noise && r.name !== r.ctl[1] ? [{ n: "noise", c: "var(--noise)", pts: noise.curve }] : []), { n: r.name, c: "var(--run)", pts: r.curve }])}
    ${motionHtml(r, real, noise)}
    <details><summary>All checkpoints (${r.curve.length})</summary><table><tr><th>step</th><th>sim val acc, unseen heads (mean s0–2)</th><th>${real.alias || real.name} (real), same step</th><th>${noise ? noise.alias : "noise"} (noise), same step</th><th>official seed 42 (context)</th></tr>${rows}</table></details>
    <h2 style="margin-top:12px">Images</h2>
    ${steps.length ? `<div><input type="range" min="0" max="${steps.length - 1}" value="${steps.length - 1}" data-run="${k}"> <b class="steplab"></b></div><table class="cmp"></table>` : `<span class="muted">no snapshots yet</span>`}
    <details ${r.note && r.note.verdict !== "control" ? "open" : ""}><summary><b>Every checkpoint</b> (rows = step, columns = the 10 scored images, one per class)</summary><table class="strip">${stripRows(r)}</table></details>
    <h2 style="margin-top:12px">Evolution (GIF; for WhatsApp use the MP4 — pasted GIFs become stills)</h2>
    ${[["this run", r], ["real start (control)", real], ...(noise && r.name !== r.ctl[1] ? [["noise start (control)", noise]] : [])].map(([n, x]) =>
      x.gif ? `<div style="margin:6px 0"><div class="muted" style="font-size:12px">${n} · ${x.alias || x.name}</div><img src="${x.gif}?v=${D.built}" alt="${x.name} evolution" style="max-width:100%;image-rendering:pixelated"><div style="font-size:12px"><a href="${x.gif}" download>download GIF</a> · <a href="${x.gif.replace(/\.gif$/, ".mp4")}" download>download MP4 (for WhatsApp)</a></div></div>` : "").join("")}
  </div>`;
}).join("");
document.querySelectorAll("input[type=range]").forEach(sl => {
  const r = D.runs.slice().reverse()[+sl.dataset.run];
  const steps = Object.keys(r.steps).sort((a, b) => (a === "start" ? -1 : +a) - (b === "start" ? -1 : +b));
  const card = sl.closest(".card"), real = byName[r.ctl[0]], noise = byName[r.ctl[1]];
  const draw = () => {
    const s = steps[+sl.value];
    card.querySelector(".steplab").textContent = s === "start" ? "start (init images)" : `step ${s}`;
    const rows = [[`this run`, r.steps[s]], [`real start · ${real.alias || real.name}`, real.steps[s]]];
    if (noise && r.name !== r.ctl[1]) rows.push([`noise start · ${noise.alias}`, noise.steps[s]]);
    card.querySelector(".cmp").innerHTML = rows.map(([n, a]) => `<tr><td class="rowlab">${n}</td><td>${imgs(a)}</td></tr>`).join("");
  };
  sl.oninput = draw; draw();
});
</script></body></html>
"""

if __name__ == "__main__":
    main()
