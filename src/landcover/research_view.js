"use strict";
/* Papers + Models & datasets views, view switching and shared diagrams.
   Runs before the data script; renders lazily after DOMContentLoaded. */
const R = /*__RESEARCH__*/null;
try { const th = localStorage.getItem("lc_theme"); if (th) document.documentElement.dataset.theme = th; } catch (e) {}

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ARROW = `<defs><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" class="ah"/></marker></defs>`;
const box = (x, y, w, h, title, sub = [], cls = "") => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" class="${cls}"/>` +
  `<text x="${x + w / 2}" y="${y + (sub.length ? 20 : h / 2 + 4)}" text-anchor="middle" class="h">${title}</text>` +
  sub.map((t, i) => `<text x="${x + w / 2}" y="${y + 36 + 14 * i}" text-anchor="middle" class="s">${t}</text>`).join("");
const arrow = d => `<path d="${d}" class="ln" marker-end="url(#ar2)"/>`;

window.SVG_EVAL = `<svg class="dg" viewBox="0 0 640 124" role="img" aria-label="Evaluator pipeline">${ARROW}
  ${box(4, 26, 104, 62, "n × 64×64", ["our images", "+ hard labels"])}
  ${box(132, 26, 130, 62, "RandomResizedCrop", ["224 px, scale .75–1", "+ H/V flips"])}
  ${box(286, 26, 140, 62, "ViT-B/16 ImageNet", ["full fine-tune, 5 epochs", "AdamW 3e-5 · bs 32"], "hl")}
  ${box(450, 26, 86, 62, "best epoch", ["on real", "validation"])}
  ${box(560, 26, 76, 62, "test acc", ["× 0.5"])}
  ${arrow("M108,57H128")}${arrow("M262,57H282")}${arrow("M426,57H446")}${arrow("M536,57H556")}
  <text x="320" y="114" text-anchor="middle" class="s">score = 0.5·acc + 0.5·(1 − ln n / ln 18900) · seed 42 · 64×64 PNG preferred · no multi-image composites</text></svg>`;

const SVG_FAMILIES = `<svg class="dg" viewBox="0 0 700 210" role="img" aria-label="Dataset distillation families">${ARROW}
  ${box(4, 74, 120, 62, "18,900 real", ["labeled train", "images"])}
  ${box(190, 4, 240, 62, "SELECT (coreset)", ["pick typical / covering real images", "TypiClust · k-medoids · herding"], "hl")}
  ${box(190, 74, 240, 62, "MATCH (optimise pixels)", ["gradient · distribution · trajectory", "DC · DM · MTT · LGM"])}
  ${box(190, 144, 240, 62, "GENERATE (diffusion)", ["prototype-guided sampling + selection", "D4M · Minimax · DPD · LGD"])}
  ${box(500, 74, 90, 62, "n images", ["n ≪ 100"])}
  ${box(612, 74, 84, 62, "fixed ViT", ["evaluator"])}
  ${arrow("M124,105C160,105 160,35 186,35")}${arrow("M124,105H186")}${arrow("M124,105C160,105 160,175 186,175")}
  ${arrow("M430,35C470,35 470,105 496,105")}${arrow("M430,105H496")}${arrow("M430,175C470,175 470,105 496,105")}${arrow("M590,105H608")}
</svg>`;

const SVG_GEN = `<svg class="dg" viewBox="0 0 720 112" role="img" aria-label="Generate-then-select pipeline">${ARROW}
  ${box(4, 20, 128, 70, "RS generator", ["Text2Earth · SD2", "+ LoRA on train"])}
  ${box(152, 20, 124, 70, "prototypes", ["k-means in latent", "or ViT space"])}
  ${box(296, 20, 120, 70, "many candidates", ["guided sampling", "per class"])}
  ${box(436, 20, 140, 70, "score with our ViT", ["margin · influence", "learnability"], "hl")}
  ${box(596, 20, 120, 70, "complementary set", ["greedy, budget n", "check on val"])}
  ${arrow("M132,55H148")}${arrow("M276,55H292")}${arrow("M416,55H432")}${arrow("M576,55H592")}
  <text x="360" y="106" text-anchor="middle" class="s">DPD · D4M · CaO2 · LGD all follow this shape — evidence says the selection step does most of the work</text></svg>`;

const SVG_ALIGN = `<svg class="dg" viewBox="0 0 760 126" role="img" aria-label="Alignment recipe">${ARROW}
  ${box(4, 20, 112, 70, "S2 tile", ["uint16 DN", "L1C preferred"])}
  ${box(132, 20, 112, 70, "− 1000 offset", ["if baseline ≥ 04.00", "(acquired 2022+)"])}
  ${box(260, 20, 112, 70, "B4 · B3 · B2", ["R · G · B", "all 10 m"])}
  ${box(388, 20, 120, 70, "1 + DN·254/2750", ["clip 1…255", "fixed, not per-image"], "hl")}
  ${box(524, 20, 112, 70, "64×64 crops", ["cloud-free", "≥80% one class"])}
  ${box(652, 20, 104, 70, "JPEG q100", ["→ PNG, then", "KS / adv. AUC"])}
  ${arrow("M116,55H128")}${arrow("M244,55H256")}${arrow("M372,55H384")}${arrow("M508,55H520")}${arrow("M636,55H648")}
  <text x="380" y="106" text-anchor="middle" class="s">L2A sources: add a per-band affine / histogram match to our train stats (no exact L2A→L1C inverse).</text>
  <text x="380" y="120" text-anchor="middle" class="s">Aerial ≤ 2 m: area-average by 10/GSD — usually destroys the content.</text></svg>`;

/* ---------- chapter text (short on purpose) ---------- */
const FORUM = "https://www.kaggle.com/competitions/data-centric-land-cover-classification-challenge-26/discussion";
const PAPER_CHAPTERS = [
  { id: "task", title: "1 · The task, the rules, the hosts", lead: "What is fixed, what the host allowed on the forum, and who is judging.", body: () => `${window.SVG_EVAL}
    <ul class="keys">
      <li><b>Score trade-off:</b> halving n adds +0.035 — the same as +7 accuracy points. Leaderboard top on 2026-10-24: <b>0.819</b> (≈ n=10 at 87% or n=20 at 94%).</li>
      <li><b>Step-starved training:</b> 5 epochs × ⌈n/32⌉ steps → any n ≤ 32 gets exactly <b>5 optimizer steps</b>. <a href="https://github.com/mveo/challenge_2026_public/blob/main/baseline.py" target="_blank">baseline.py</a> is vendored in <code>third_party/</code>.</li>
      <li><b>Host rulings</b> (<a href="${FORUM}/749047" target="_blank">#749047</a>, <a href="${FORUM}/751469" target="_blank">#751469</a>, <a href="${FORUM}/743801" target="_blank">#743801</a>): real training images, unchanged or optimised, are allowed · grids/composites of several images are <b>not</b> · 64×64 PNG preferred · re-check uses seed 42, tolerance a few tenths · header <code>filename,label</code>.</li>
      <li><b>Pretrained, not scratch:</b> the <a href="https://mveo.github.io/challenge.html" target="_blank">challenge page</a> says "from scratch", the official code fine-tunes ImageNet ViT-B/16. Code wins.</li>
      <li><b>The data is EuroSAT-RGB</b> (see <a href="#" data-goto="data">Our data → specifics</a>). Never touch public EuroSAT copies.</li>
      <li><b>Hosts:</b> Nogueira (Liverpool), Hänsch (DLR), Ma (Cambridge), Akbari (Stirling). Past MVEO challenges were all about <i>selecting</i> data; top teams co-author a JSTARS summary.</li>
    </ul>` },
  { id: "dd101", title: "2 · Dataset distillation in one picture", lead: "Shrink a training set to a few images that teach a model almost as much. Not knowledge distillation (teacher→student). Three routes:", body: () => `${SVG_FAMILIES}
    <ul class="keys">
      <li><b>Select</b> — cheapest, real images, strongest at tiny n with hard labels.</li>
      <li><b>Match</b> — optimise pixels so the model's gradients / features / weight trajectory match real data. Needs a differentiable copy of the evaluator.</li>
      <li><b>Generate</b> — sample from a diffusion model, guided toward prototypes, then select. Realistic, but satellite generators have a domain gap.</li>
    </ul>
    <h3>Bare minimum — one recent paper per family</h3>
    <table class="t cmp" style="max-width:900px;margin-bottom:12px">
      <tr><th>family</th><th>read</th><th>instead of (older, its idea is re-explained)</th></tr>
      <tr><td>The original</td><td><a href="https://arxiv.org/abs/1811.10959" target="_blank">Dataset Distillation</a> (2018) — method section only</td><td>—</td></tr>
      <tr><td>Select</td><td><a href="https://arxiv.org/abs/2202.02794" target="_blank">TypiClust</a> (2022)</td><td>k-Center, Herding</td></tr>
      <tr><td>Match · gradients</td><td><a href="https://arxiv.org/abs/2511.16674" target="_blank">Linear Gradient Matching</a> (2025)</td><td>DC (2021)</td></tr>
      <tr><td>Match · distributions</td><td><a href="https://arxiv.org/abs/2502.20653" target="_blank">NCFM</a> (2025)</td><td>DM (2023)</td></tr>
      <tr><td>Match · trajectories</td><td><a href="https://arxiv.org/abs/2310.05773" target="_blank">DATM</a> (2024)</td><td>MTT (2022) — look at its Fig. 1 only</td></tr>
      <tr><td>Generate</td><td><a href="https://arxiv.org/abs/2601.15829" target="_blank">DPD</a> (2026, remote sensing)</td><td>D4M, Minimax</td></tr>
      <tr><td>Soft-label / decoupled</td><td><a href="https://arxiv.org/abs/2604.18811" target="_blank">Hard Truths about Soft Labels</a> (2026)</td><td>SRe2L, RDED — why their gains don't apply to us</td></tr>
    </table>` },
  { id: "tiny", title: "3 · What actually wins at tiny n with hard labels", lead: "Our regime: hard labels, a pretrained ViT, n ≈ 10–100. The evidence points one way:", body: () => `
    <ul class="keys">
      <li><b>Coresets are the bar to beat.</b> With hard labels only RDED beats random on ImageNet-1K, and strong coresets beat RDED (<i>Hard Truths</i>, CVPR'26 oral).</li>
      <li><b>Same in remote sensing.</b> DPD's own table: k-means real coreset 83.7 / 92.4 vs DPD 80.1 / 87.4 at 5 / 10 images per class (UC Merced).</li>
      <li><b>Synthetic EuroSAT underperforms real.</b> DataDream: 500 synthetic/class 85.4 vs 16 real/class 93.5. Fine-tuning the whole encoder on synthetic data hurts (He et al.).</li>
      <li><b>Our exact setting is unpublished:</b> no paper distils for <i>full</i> fine-tuning of a pretrained ViT with hard labels. Closest: linear-probe DD (LGM, CLP-DD, SFM).</li>
      <li><b>Crops matter:</b> RandomResizedCrop can cut away the class signal (HALD) — each image must stay class-consistent under any 75–100% crop.</li>
      <li><b>Opportunity (hypothesis):</b> with n ≤ 32 the whole evaluation run is 5 steps, so true bilevel optimisation through the exact fine-tuning may be affordable.</li>
    </ul>` },
  { id: "gen", title: "4 · Generative & diffusion distillation (2024–26)", lead: "Most 2025–26 papers generate with diffusion, then select. They report soft-label ImageNet numbers — discount accordingly.", body: () => `${SVG_GEN}
    <ul class="keys">
      <li>Most RS generators are trained on 0.3–2 m imagery; ours is 10 m. Best fits: Text2Earth (GSD input), TerraMind / COP-GEN (Sentinel-native). See <a href="#" data-goto="resources:generators">Generators</a>.</li>
      <li>Class names are inferred, so text prompts are possible but unofficial.</li>
    </ul>` },
  { id: "plan", title: "5 · Plan & reading order", lead: "Updated experiment ladder (from the PDF, revised with the forum rulings and new evidence).", body: () => `
    <ol class="keys">
      <li>Reproduce the evaluator locally (seed 42 + 4 more seeds). Score random real subsets at n = 10, 20, 50, 100 → the frontier to beat.</li>
      <li>Coresets on ViT-B/16 features (and one RS encoder): TypiClust, k-medoids, herding, k-center; 1–10 per class.</li>
      <li>Allocate the budget per class: class_03 (Highway) and class_08 (River) are least separable (kNN agreement 0.65).</li>
      <li>Refine the selected real images: distribution matching in ViT space → linear-gradient matching / CLP-DD → bilevel through the 5-step run.</li>
      <li>Generative arm (DPD-lite with Text2Earth / SD2 LoRA) only if it beats step 4 on validation.</li>
      <li>Log every run: n, val acc (mean ± sd over seeds), score, per-class acc.</li>
    </ol>
    <h3>Read first</h3>
    <ol class="keys">
      <li><a href="https://arxiv.org/abs/2604.18811" target="_blank">Hard Truths about Soft Labels</a> — why coresets win with hard labels.</li>
      <li><a href="https://arxiv.org/abs/2202.02794" target="_blank">TypiClust</a> — the tiny-budget selector.</li>
      <li><a href="https://arxiv.org/abs/2511.16674" target="_blank">Linear Gradient Matching</a> (+ <a href="https://arxiv.org/abs/2605.07194" target="_blank">CLP-DD</a>, <a href="https://arxiv.org/abs/2602.05391" target="_blank">SFM</a>) — closest to our setting.</li>
      <li><a href="https://arxiv.org/abs/2601.15829" target="_blank">DPD</a> — the only RS distillation paper.</li>
      <li><a href="https://arxiv.org/abs/2512.15647" target="_blank">HALD</a> — crops vs hard labels.</li>
      <li><a href="https://arxiv.org/abs/2604.00519" target="_blank">LGD</a> — non-redundant incremental selection.</li>
      <li><a href="https://arxiv.org/abs/2110.04181" target="_blank">DM</a> + <a href="https://arxiv.org/abs/2203.11932" target="_blank">MTT</a> — the two classic paradigms.</li>
    </ol>` },
];

const RES_CHAPTERS = [
  { id: "top", title: "Top picks for us" },
  { id: "encoders", title: "Encoders (RS foundation models)" },
  { id: "generators", title: "Generators" },
  { id: "datasets", title: "Datasets & how they differ from ours" },
  { id: "leak", title: "Leakage watch-list" },
];

/* ---------- filters ---------- */
const F = { q: "", chips: new Set() };
const PAPER_CHIPS = ["minimum", "must-read", "coreset", "pretrained", "diffusion", "critique", "remote-sensing", "organizers", "survey"];
const RES_CHIPS = ["top pick", "RGB native", "EuroSAT-clean", "low effort", "Sentinel-2"];
function matches(text, tags) {
  if (F.q && !text.toLowerCase().includes(F.q)) return false;
  for (const c of F.chips) if (!tags.includes(c)) return false;
  return true;
}
function renderFilterChips(list) {
  const box_ = document.getElementById("resChips"); box_.innerHTML = "";
  for (const c of list) {
    const el = document.createElement("span"); el.className = "chip" + (F.chips.has(c) ? "" : " off");
    el.innerHTML = `<span class="sw" style="background:var(--accent)"></span>${c}`;
    el.onclick = () => { F.chips.has(c) ? F.chips.delete(c) : F.chips.add(c); rerender(); };
    box_.append(el);
  }
}

/* ---------- cards ---------- */
const figHtml = url => url ? `<img class="fig" loading="lazy" referrerpolicy="no-referrer" src="${esc(url)}" alt="" onerror="this.remove()">` : "";
const link = (u, t) => u ? `<a href="${esc(u)}" target="_blank" rel="noopener">${t}</a>` : "";
const badge = (t, cls = "") => t ? `<span class="bd ${cls}">${esc(t)}</span>` : "";
const euroBadge = e => e === "avoid" ? badge("EuroSAT: AVOID", "bad") : e === "caution" ? badge("EuroSAT: caution", "warn") : e === "clean" ? badge("EuroSAT-clean", "ok") : "";
const rgbBadge = r => r === "native" ? badge("RGB native", "ok") : r === "subset" ? badge("RGB subset", "warn") : r === "no" ? badge("not RGB", "bad") : "";
const effBadge = e => e ? badge(`effort: ${e}`, e === "low" ? "ok" : e === "high" ? "bad" : "") : "";

function paperCard(p) {
  const conflict = p.tags.includes("rule-conflict");
  return `<div class="rc ${p.tags.includes("must-read") || p.tags.includes("minimum") ? "top" : ""}">${figHtml(p.fig)}
    <h4>${link(p.paper, esc(p.title))}</h4>
    <div>${badge(p.venue)}${p.tags.filter(t => t !== "rule-conflict").map(t => badge(t, t === "must-read" || t === "minimum" ? "rank" : "")).join("")}${conflict ? badge("rule conflict", "bad") : ""}</div>
    <div class="sum">${esc(p.sum)}</div><div class="why">${esc(p.why)}</div>
    <div class="links">${link(p.paper, "paper")}${link(p.code, "code")}</div></div>`;
}
function modelTags(m) {
  const t = [];
  if (m.top) t.push("top pick");
  if (m.rgb === "native") t.push("RGB native");
  if (m.eurosat === "clean") t.push("EuroSAT-clean");
  if (m.effort === "low") t.push("low effort");
  if (/S2|Sentinel|10 m/.test(`${m.input} ${m.data} ${m.res}`)) t.push("Sentinel-2");
  return t;
}
function modelCard(m, kind) {
  const spec = kind === "gen" ? `${badge(m.res && `res ${m.res}`)}${badge(m.cond)}` : `${badge(m.arch)}${badge(m.input)}`;
  return `<div class="rc ${m.top ? "top" : ""}">${figHtml(m.fig)}
    <h4>${m.top ? `<span class="bd rank">#${m.top}</span>` : ""}${link(m.paper, esc(m.name))}</h4>
    <div>${badge(m.venue)}${badge(m.license)}${kind === "gen" ? "" : rgbBadge(m.rgb)}${euroBadge(m.eurosat)}${effBadge(m.effort)}</div>
    <div>${spec}${kind === "gen" ? badge(m.data && `data: ${m.data}`) : ""}</div>
    ${m.fit ? `<div class="sum">${esc(m.fit)}</div>` : ""}
    <div class="why">${esc(m.use)}</div>
    ${m.eurosat_note ? `<div class="sum" style="color:var(--bad)">⚠ ${esc(m.eurosat_note)}</div>` : ""}
    <div class="links">${link(m.paper, "paper")}${link(m.code, "code")}${link(m.weights, "weights")}</div></div>`;
}
const OVERLAP = { ours: ["ours — never use", "bad"], contains: ["contains EuroSAT", "bad"], caution: ["partial EuroSAT", "warn"], geo: ["same places, other dates", "warn"], source: ["EuroSAT label source", "warn"], low: ["no overlap", "ok"], none: ["no overlap", "ok"] };
function datasetTags(d) {
  const t = [];
  if (d.top) t.push("top pick");
  if (/S2|Sentinel/.test(d.sensor)) t.push("Sentinel-2");
  if (["low", "none"].includes(d.overlap)) t.push("EuroSAT-clean");
  if (/RGB/.test(d.size + d.sensor)) t.push("RGB native");
  return t;
}
function datasetCard(d) {
  const [ol, oc] = OVERLAP[d.overlap] || [d.overlap, ""];
  return `<div class="rc ${d.top ? "top" : ""}">${figHtml(d.fig)}
    <h4>${d.top ? `<span class="bd rank">#${d.top}</span>` : ""}${link(d.link, esc(d.name))}</h4>
    <div>${badge(String(d.year))}${badge(d.license)}${badge(ol, oc)}</div>
    <div>${badge(d.sensor)}${badge(d.size)}${badge(`${d.n} · ${d.labels}`)}</div>
    <div class="sum"><b>Align:</b> ${esc(d.align)}</div>
    <div class="why">${esc(d.use)}</div></div>`;
}

/* ---------- views ---------- */
const cardsOr = (html, n) => n ? `<div class="cards">${html}</div>` : `<div class="muted">Nothing matches the current filter.</div>`;
function renderPapers() {
  renderFilterChips(PAPER_CHIPS);
  const toc = document.getElementById("papersToc"), body = document.getElementById("papersBody");
  toc.innerHTML = PAPER_CHAPTERS.map(c => `<a href="#" data-sec="p-${c.id}">${c.title}</a>`).join("") +
    `<div class="muted" style="padding:8px">${R.papers.length} papers · updated ${R.updated}<br>Source PDFs in <code>docs/</code>, links checked by agents on ${R.updated}.</div>`;
  body.innerHTML = PAPER_CHAPTERS.map(c => {
    const ps = R.papers.filter(p => p.ch === c.id && matches(`${p.title} ${p.sum} ${p.why} ${p.venue}`, p.tags));
    return `<section class="chapter" id="p-${c.id}"><h2>${c.title}</h2><p class="lead">${c.lead}</p>${c.body()}
      ${R.papers.some(p => p.ch === c.id) ? cardsOr(ps.map(paperCard).join(""), ps.length) : ""}</section>`;
  }).join("");
  wireToc(toc);
}
function renderResources() {
  renderFilterChips(RES_CHIPS);
  const toc = document.getElementById("resToc"), body = document.getElementById("resBody");
  toc.innerHTML = RES_CHAPTERS.map(c => `<a href="#" data-sec="r-${c.id}">${c.title}</a>`).join("");
  const pick = (arr, tagsFn, txt, card) => { const xs = arr.filter(x => matches(txt(x), tagsFn(x))); return cardsOr(xs.map(card).join(""), xs.length); };
  const grouped = (arr, key, tagsFn, txt, card) => [...new Set(arr.map(x => x[key]))].map(g =>
    `<h3>${esc(g)}</h3>` + pick(arr.filter(x => x[key] === g), tagsFn, txt, card)).join("");
  const mtxt = m => `${m.name} ${m.use} ${m.fit || ""} ${m.license} ${m.input || ""} ${m.data || ""} ${m.group}`;
  const dtxt = d => `${d.name} ${d.use} ${d.align} ${d.sensor} ${d.license} ${d.family}`;
  const tops = (arr, n) => arr.filter(x => x.top).sort((a, b) => a.top - b.top).slice(0, n);
  body.innerHTML = `
  <section class="chapter" id="r-top"><h2>Top picks for us</h2>
    <p class="lead">Ranked for 64×64 Sentinel-2 RGB at 10 m, permissive weights, no EuroSAT contamination. Competition rules forbid other weights only <i>in the evaluation</i> — using them to select or synthesise images appears allowed (not confirmed by the host).</p>
    <div class="grid3">
      <div><h3>Encoders</h3><ol class="keys">${tops(R.encoders, 6).map(m => `<li>${link(m.paper, esc(m.name))} — <span class="muted">${esc(m.use)}</span></li>`).join("")}</ol></div>
      <div><h3>Generators</h3><ol class="keys">${tops(R.generators, 4).map(m => `<li>${link(m.paper, esc(m.name))} — <span class="muted">${esc(m.fit)}</span></li>`).join("")}</ol></div>
      <div><h3>Datasets</h3><ol class="keys">${tops(R.datasets, 5).map(d => `<li>${link(d.link, esc(d.name))} — <span class="muted">${esc(d.use)}</span></li>`).join("")}</ol></div>
    </div></section>
  <section class="chapter" id="r-encoders"><h2>Encoders — RS foundation models with weights</h2>
    <p class="lead">Feature spaces for coreset selection, feature/distribution matching, or teachers. Scale matters: ours is 10 m, most RGB models were trained on 0.3–2 m. ${link("https://arxiv.org/abs/2605.12678", "Published rankings disagree")} — measure on our data.</p>
    ${grouped(R.encoders, "group", modelTags, mtxt, m => modelCard(m, "enc"))}</section>
  <section class="chapter" id="r-generators"><h2>Generators</h2>
    <p class="lead">For the diffusion route. Only TerraMind and COP-GEN are Sentinel-2-native; Text2Earth can be asked for ~10 m GSD.</p>
    ${grouped(R.generators, "group", modelTags, mtxt, m => modelCard(m, "gen"))}</section>
  <section class="chapter" id="r-datasets"><h2>Datasets &amp; how they differ from ours</h2>
    <p class="lead">Our fingerprint: <b>Sentinel-2A L1C · B4/B3/B2 · 10 m · 64 px (640 m) · fixed 0–2750 → 1–255 stretch · JPEG q100 · Europe 2015–17 · 10 classes</b>. Everything else must be pulled toward this.</p>
    ${SVG_ALIGN}
    <table class="t cmp" style="margin:8px 0 14px">
      <tr><th>family</th><th>sensor / level</th><th>GSD gap</th><th>pixels</th><th>labels → our classes</th><th>verdict</th></tr>
      <tr><td>Sentinel-2 patches</td><td>S2, L1C ✓ or L2A (affine)</td><td>none</td><td>uint16 → 2750 map; crop to 64</td><td>CLC / IGBP / LCZ map to 8–10 classes</td><td><span class="bd ok">best proxies</span></td></tr>
      <tr><td>Large S2 corpora</td><td>S2 L1C ✓</td><td>none</td><td>uint16; −1000 offset 2022+</td><td>none → pair with maps</td><td><span class="bd ok">pretraining / pools</span></td></tr>
      <tr><td>Land-cover maps</td><td>labels only</td><td>10–100 m</td><td>—</td><td>CORINE covers all 10; WorldCover 6</td><td><span class="bd ok">pseudo-labels</span></td></tr>
      <tr><td>High-res aerial scenes</td><td>Google Earth / aerial RGB</td><td><b>5–100×</b></td><td>8-bit, unknown tone curve</td><td>names map well (farmland, river…)</td><td><span class="bd warn">taxonomy only</span></td></tr>
      <tr><td>Vision-language</td><td>mixed</td><td>mixed</td><td>8-bit</td><td>captions</td><td><span class="bd warn">behind CLIPs / generators</span></td></tr>
      <tr><td>Benchmark suites</td><td>mixed</td><td>mixed</td><td>—</td><td>—</td><td><span class="bd bad">contain EuroSAT</span></td></tr>
    </table>
    <div class="muted" style="margin-bottom:8px">External real images: the host allowed real <i>training</i> images; external images were not discussed — ask on the forum before submitting any.</div>
    ${grouped(R.datasets, "family", datasetTags, dtxt, datasetCard)}</section>
  <section class="chapter" id="r-leak"><h2>Leakage watch-list</h2>
    <p class="lead">Our test set is 15% of public EuroSAT. Anything that has seen EuroSAT labels is a test-label oracle — and using test labels breaks the rules.</p>
    <ul class="keys">
      <li><span class="bd bad">never</span> EuroSAT-RGB / MS / SAR, torchgeo / timm / HF repacks, EuroSAT-L (Landsat-Bench)</li>
      <li><span class="bd bad">never</span> GEO-Bench <code>m-eurosat</code>, Copernicus-Bench <code>l2_eurosat_s1s2</code>, SkyScript zero-shot eval set</li>
      <li><span class="bd bad">never</span> EuroSAT-fine-tuned checkpoints: SMARTIES <code>*-eurosat-*</code>, any HF "vit-…-eurosat", <code>raimundomarciano/eurosat-latent-diffusion</code></li>
      <li><span class="bd warn">caution</span> GeoRSCLIP (BigEarthNet-RGB: same sensor/region, different patches) · Major-TOM / SSL4EO (same places, other dates, no labels)</li>
      <li><span class="bd ok">fine</span> pretrained backbones above marked EuroSAT-clean; EuroSAT appears only as their downstream benchmark</li>
    </ul></section>`;
  wireToc(toc);
}
function wireToc(toc) {
  toc.querySelectorAll("a[data-sec]").forEach(a => a.onclick = e => { e.preventDefault(); document.getElementById(a.dataset.sec)?.scrollIntoView({ behavior: "smooth" }); });
  document.querySelectorAll(".view.on [data-goto]").forEach(a => a.onclick = e => { e.preventDefault(); window.__goto(a.dataset.goto); });
  document.querySelectorAll(".view.on img.fig").forEach(img => img.onclick = () => {
    const lb = document.getElementById("lightbox"); lb.querySelector("img").src = img.src; lb.classList.add("on"); });
}

let VIEW = "data";
/* ---------- ideas: editable, auto-saved ----------
   Served by scripts/serve_overview.py → saved to src/landcover/ideas.json via /api/ideas.
   Opened as a plain file → saved in this browser (localStorage) only. */
const IDEA_STATUS = { later: "warn", now: "ok", note: "", done: "ok", dropped: "bad" };
const IDEAS = { list: null, mode: "loading", msg: "" };
async function loadIdeas() {
  if (location.protocol.startsWith("http")) {
    try { const r = await fetch("api/ideas", { cache: "no-store" }); if (r.ok) { IDEAS.list = await r.json(); IDEAS.mode = "repo"; return; } } catch (e) {}
  }
  try { const ls = localStorage.getItem("lc_ideas"); if (ls) { IDEAS.list = JSON.parse(ls); IDEAS.mode = "browser"; return; } } catch (e) {}
  IDEAS.list = structuredClone(R.ideas || []); IDEAS.mode = "browser";
}
async function saveIdeas() {
  if (IDEAS.mode === "repo") {
    try {
      const r = await fetch("api/ideas", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(IDEAS.list) });
      if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
      IDEAS.msg = `saved ${new Date().toLocaleTimeString()}`;
    } catch (e) { IDEAS.msg = `NOT saved: ${e.message}`; }
  } else {
    try { localStorage.setItem("lc_ideas", JSON.stringify(IDEAS.list)); IDEAS.msg = `saved in this browser ${new Date().toLocaleTimeString()}`; }
    catch (e) { IDEAS.msg = `NOT saved: ${e.message}`; }
  }
  const el = document.getElementById("ideasMsg"); if (el) el.textContent = IDEAS.msg;
}
function nextIdeaId() {
  const n = Math.max(0, ...IDEAS.list.map(i => parseInt(String(i.id).replace(/\D/g, "")) || 0)) + 1;
  return `I-${String(n).padStart(2, "0")}`;
}
async function renderIdeas() {
  renderFilterChips([]);
  if (IDEAS.list === null) await loadIdeas();
  const body = document.getElementById("ideasBody");
  const where = IDEAS.mode === "repo" ? "Auto-saved to <code>src/landcover/ideas.json</code>."
    : "Auto-saved <b>in this browser only</b>. To save into the repo: <code>uv run python scripts/serve_overview.py</code>.";
  const xs = IDEAS.list.filter(i => matches(`${i.id} ${i.title} ${i.status}`, []));
  body.innerHTML = `<h2>Ideas &amp; open issues</h2>
    <p class="lead">One line each. ${where} <span class="muted" id="ideasMsg">${esc(IDEAS.msg)}</span></p>
    <div class="row" style="margin:6px 0 10px">
      <input id="ideaNew" placeholder="New idea / issue — Enter to add" style="flex:1;min-width:260px">
      <select id="ideaNewSt">${Object.keys(IDEA_STATUS).map(k => `<option>${k}</option>`).join("")}</select>
      <button class="btn" id="ideaAdd">add</button>
    </div>
    <table class="t cmp idea"><tr><th>id</th><th>idea <span class="muted">(click to edit)</span></th><th>status</th><th>added</th><th></th></tr>
    ${xs.map(i => `<tr data-id="${esc(i.id)}"><td>${esc(i.id)}</td>
      <td contenteditable="plaintext-only" class="ideaTxt">${esc(i.title)}</td>
      <td><select class="ideaSt bd ${IDEA_STATUS[i.status] ?? ""}">${Object.keys(IDEA_STATUS).map(k => `<option ${k === i.status ? "selected" : ""}>${k}</option>`).join("")}</select></td>
      <td>${esc(i.added)}</td><td><button class="btn ideaDel" title="delete">✕</button></td></tr>`).join("")}</table>`;
  const find = el => IDEAS.list.find(i => i.id === el.closest("tr").dataset.id);
  const add = () => {
    const inp = document.getElementById("ideaNew"), t = inp.value.trim(); if (!t) return;
    IDEAS.list.push({ id: nextIdeaId(), title: t, status: document.getElementById("ideaNewSt").value, added: new Date().toISOString().slice(0, 10) });
    saveIdeas().then(renderIdeas).then(() => document.getElementById("ideaNew").focus());
  };
  document.getElementById("ideaAdd").onclick = add;
  document.getElementById("ideaNew").onkeydown = e => { if (e.key === "Enter") add(); };
  body.querySelectorAll(".ideaTxt").forEach(td => {
    td.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); td.blur(); } };
    td.onblur = () => { const it = find(td), t = td.textContent.trim(); if (t && t !== it.title) { it.title = t; saveIdeas(); } else td.textContent = it.title; };
  });
  body.querySelectorAll(".ideaSt").forEach(sel => sel.onchange = () => { find(sel).status = sel.value; saveIdeas().then(renderIdeas); });
  body.querySelectorAll(".ideaDel").forEach(b => b.onclick = () => {
    const it = find(b); if (!confirm(`Delete ${it.id}: "${it.title}"?`)) return;
    IDEAS.list = IDEAS.list.filter(x => x !== it); saveIdeas().then(renderIdeas);
  });
}

/* ---------- explainers: thumbnails link to docs/*.html ---------- */
function renderExplainers() {
  renderFilterChips([]);
  const base = R.explainer_base ?? "";
  const xs = (R.explainers || []).filter(x => matches(`${x.title} ${x.desc}`, []));
  document.getElementById("explainersBody").innerHTML = `<h2>Explainers</h2>
    <p class="lead">Short concept pages. Click a preview to open it in a new tab.</p>
    <div class="xcards">${xs.map(x => `<a class="xcard" href="${esc(base + x.file)}" target="_blank" rel="noopener">
      <img loading="lazy" src="${esc(base + "thumbs/" + x.file.replace(/\.html$/, ".png"))}" alt="" onerror="this.style.visibility='hidden'">
      <div><b>${esc(x.title)}</b><span>${esc(x.desc)}</span></div></a>`).join("")}</div>`;
}

/* ---------- EuroSAT notes (short on purpose) ---------- */
const PAPER = "https://arxiv.org/abs/1709.00029", THESIS = "https://theses.liacs.nl/pdf/2025-2026-ChenHHao.pdf";
const EUROSAT_NOTES = [
  ["Facts", [
    [`Sentinel-2A, 34 European countries, cities from Urban Atlas`, PAPER],
    [`Geographic spread follows Urban Atlas city counts — uneven`, PAPER],
    [`No atmospheric correction → colour cast; kept on purpose`, PAPER],
    [`Low-cloud scenes; all 27k checked by hand; snow/ice removed`, PAPER],
    [`RGB = B4/B3/B2, stretch 0–2750 → 1–255, JPEG`, "https://github.com/phelber/EuroSAT"],
    [`PermanentCrop = orchards, vineyards, olive groves`, PAPER],
    [`Residential = Urban Atlas "urban fabric"`, PAPER],
    [`ResNet-50 reaches 98.6% (80/20 split) — near-saturated benchmark`, PAPER],
    [`Original has geo-reference; ours has none (anonymised)`, "https://source.coop/nlebovits/eurosat-ms"],
  ]],
  ["Issues / challenges", [
    [`Haze denoising / debiasing — should maybe be addressed`],
    [`Colour cast differs image to image`, PAPER],
    [`Bright surfaces clipped (27% of images touch 255)`],
    [`Confused in paper: agricultural classes; Highway ↔ River`, PAPER],
    [`River ↔ Highway, SeaLake ↔ Pasture: mixed patches`, THESIS],
    [`~1.6% flagged suspicious: 56 clear errors, 149 ambiguous`, THESIS],
    [`640 m patch often holds several land uses`, THESIS],
    [`Single date; seasons vary within each class`],
    [`Highway / River: thin objects, small share of the patch`],
    [`SeaLake: many near-duplicates (flat water)`],
    [`Class sizes 2000–3000 → imbalance`, PAPER],
    [`64 px upsampled ×3.5 for the ViT`],
    [`Random split: nearby patches may sit in train and test (unverified)`, "https://rsc4earth.de/publication/kattenborn-spatially-2022/"],
    [`Public copies carry our test labels`],
  ]],
  ["Open questions", [
    [`Ambiguous samples: keep or avoid?`],
    [`Which classes need more of the budget?`],
    [`Does season coverage matter at tiny n?`],
    [`Do hazy / clipped images help or hurt?`],
  ]],
];
function renderEurosat() {
  renderFilterChips([]);
  document.getElementById("eurosatBody").innerHTML = `<h2>EuroSAT — notes</h2>
    <p class="lead">Short notes from the <a href="${PAPER}" target="_blank">paper</a>, a <a href="${THESIS}" target="_blank">2026 label-error study</a> and our measurements. ↗ = source.</p>
    <div class="grid3">${EUROSAT_NOTES.map(([h, xs]) => `<div class="card"><h3 style="margin-top:0">${h}</h3><ul class="keys">${
      xs.filter(([t]) => matches(t, [])).map(([t, u]) => `<li>${esc(t)}${u ? ` <a href="${u}" target="_blank" rel="noopener" title="source">↗</a>` : ""}</li>`).join("")}</ul></div>`).join("")}</div>`;
}
function rerender() { if (VIEW === "papers") renderPapers(); else if (VIEW === "resources") renderResources(); else if (VIEW === "ideas") renderIdeas(); else if (VIEW === "eurosat") renderEurosat(); else if (VIEW === "explainers") renderExplainers(); }
function setView(v, anchor) {
  VIEW = v;
  document.body.classList.remove("v-data", "v-papers", "v-resources"); document.body.classList.add(`v-${v}`);
  document.querySelectorAll(".view").forEach(m => m.classList.toggle("on", m.id === `view-${v}`));
  document.querySelectorAll("#views button").forEach(b => b.classList.toggle("on", b.dataset.view === v));
  try { localStorage.setItem("lc_view", v); } catch (e) {}
  if (history.replaceState) history.replaceState(null, "", `#${v}`);
  F.chips.clear();
  if (v === "live") {  // separate page rebuilt by scripts/build_live_page.py; reload on every visit
    document.getElementById("liveFrame").src = `live/index.html?t=${Date.now()}`;
  } else if (v === "data") {
    const has = typeof D !== "undefined" && D;
    document.getElementById("noData").style.display = has ? "none" : "block";
    if (!has) {
      document.getElementById("noData").innerHTML = `<h2>Data view not built here</h2><p>This copy only has the papers and resources. Build the full page locally:</p><pre>uv run python scripts/build_dataset_overview.py\ngoogle-chrome outputs/dataset_overview/index.html</pre>`;
      document.querySelectorAll("#view-data section.tab").forEach(s => s.style.display = "none");
      document.getElementById("drawer").style.display = "none";
      document.getElementById("dataBar").style.display = "none";
    }
  } else rerender();
  window.dispatchEvent(new Event("resize"));
  if (anchor) setTimeout(() => document.getElementById(anchor)?.scrollIntoView({ behavior: "smooth" }), 60);
  else window.scrollTo({ top: 0 });
}
window.__goto = target => {
  const [v, sec] = target.split(":");
  setView(v, sec ? (v === "resources" ? `r-${sec}` : `p-${sec}`) : null);
  if (v === "data" && window.__dataShowTab) window.__dataShowTab("Overview");
};

window.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("#views button").forEach(b => b.onclick = () => setView(b.dataset.view));
  document.getElementById("themeBtn").onclick = () => {
    const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.dataset.theme = cur === "dark" ? "light" : "dark";
    try { localStorage.setItem("lc_theme", document.documentElement.dataset.theme); } catch (e) {}
    window.__dataChanged?.();
  };
  let t = null;
  document.getElementById("resSearch").oninput = e => { clearTimeout(t); t = setTimeout(() => { F.q = e.target.value.trim().toLowerCase(); rerender(); }, 150); };
  document.getElementById("lightbox").onclick = () => document.getElementById("lightbox").classList.remove("on");
  const hasData = typeof D !== "undefined" && D;
  let start = location.hash.slice(1);
  if (!["data", "eurosat", "papers", "resources", "ideas", "explainers"].includes(start)) { try { start = localStorage.getItem("lc_view"); } catch (e) {} }
  if (!["data", "eurosat", "papers", "resources", "ideas", "explainers"].includes(start)) start = hasData ? "data" : "papers";
  setView(start);
});
