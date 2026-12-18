// Phase 0 slides from results.json (written by baseline/deliver/build.py). Rerun after new results land.
//   node baseline/deliver/slides.js <node_modules dir> <deliverables dir> <pptx skill dir>
const path = require("path");
const fs = require("fs");
const [NODE, DIR, SKILL] = process.argv.slice(2).map((p) => path.resolve(p));
const pptxgen = require(path.join(NODE, "node_modules", "pptxgenjs"));
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
const D = JSON.parse(fs.readFileSync(path.join(DIR, "results.json"), "utf8"));
const F = D.findings;

const THEME = {
  name: "Project 16",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F24", lt1: "FFFFFF", dk2: "14324A", lt2: "EEF2F6",
    accent1: "0F766E", accent2: "C2410C", accent3: "8A94A3", accent4: "D99A1E",
    accent5: "3E6A8A", accent6: "6D4C8F", hlink: "0F766E", folHlink: "8A94A3",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";                 // 10 x 5.625 in
pres.title = "Cross-Encoders vs Bi-Encoders: Project 16";
pres.author = "Mitran Ramesh Kumar and Sanchusri Kavitha Babu";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 8.8, h: 1.5, fontSize: 36, bold: true,
      color: C.background1, valign: "bottom", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.15, w: 8.8, h: 1.3, fontSize: 16,
      color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "DARK_LIST", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 30, bold: true,
      color: C.background1, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.5, y: 1.25, w: 9.0, h: 3.9, fontSize: 15,
      color: C.background1, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 30, bold: true,
      color: C.text2, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
    { text: { text: "Project 16 · Phase 0 baseline study", options: { x: 0.5, y: 5.2, w: 5, h: 0.3, fontSize: 10,
      color: C.accent3 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3 },
});

const sys = D.systems;
const pub = sys.filter((r) => r.trained_on !== "ours" && r.trained_on !== "fine-tuned by us");
const short = (k) => k === "bm25" ? "BM25" : k;
const N = D.counts;
const FIG = (k) => D.figures && D.figures[k] ? path.join(DIR, "figures", D.figures[k]) : null;
const pending = (k) => !F[k] || F[k].startsWith("Pending");

function kindBar(slide, rows, field, title, opts = {}) {
  const have = rows.filter((r) => r[field] !== null && r[field] !== undefined);
  const labels = have.map((r) => short(r.key));
  const series = [["bi-encoder", "bi"], ["cross-encoder", "cross"], ["BM25", "lexical"]].map(([name, kind]) => ({
    name, labels, values: have.map((r) => (r.kind === kind ? r[field] : 0)),
  }));
  slide.addChart(pres.charts.BAR, series, {
    x: opts.x ?? 0.5, y: opts.y ?? 1.2, w: opts.w ?? 5.6, h: opts.h ?? 3.85, barDir: "bar", barGrouping: "stacked",
    chartColors: [HEX.accent1, HEX.accent2, HEX.accent3], showTitle: true, title, titleFontSize: 12,
    titleColor: HEX.dk2, titleFontFace: "+mn-lt", showValue: true, dataLabelPosition: "inEnd",
    dataLabelFormatCode: opts.fmt ?? "0.000;;;", dataLabelColor: HEX.lt1, dataLabelFontSize: 9, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent3, catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
    valGridLine: { color: HEX.lt2, size: 0.75 }, catGridLine: { style: "none" },
    ...(opts.min === null ? {} : { valAxisMinVal: opts.min ?? 0 }), ...(opts.valFmt ? { valAxisLabelFormatCode: opts.valFmt } : {}),
    showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
    objectName: `chart ${field}`,
  });
}

function note(slide, text, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: opts.x ?? 6.35, y: opts.y ?? 1.2, w: opts.w ?? 3.15,
    h: opts.h ?? 3.85, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.08,
    objectName: "takeaway card" });
  slide.addText([
    { text: opts.head ?? "Takeaway", options: { bold: true, fontSize: 14, color: C.text2, breakLine: true } },
    { text: text, options: { fontSize: opts.size ?? 13, color: C.text1 } },
  ], { x: (opts.x ?? 6.35) + 0.2, y: (opts.y ?? 1.2) + 0.15, w: (opts.w ?? 3.15) - 0.4, h: (opts.h ?? 3.85) - 0.3,
    valign: "top", isTextBox: true, paraSpaceAfter: 6, objectName: "takeaway text" });
}

function pendingCard(slide, what) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 1.35, w: 9.0, h: 3.5, fill: { color: C.background2 },
    line: { color: C.background2 }, rectRadius: 0.1, objectName: "pending card" });
  slide.addText([
    { text: "Running on Kaggle", options: { bold: true, fontSize: 28, color: C.accent2, breakLine: true } },
    { text: what, options: { fontSize: 15, color: C.text1 } },
  ], { x: 0.9, y: 1.6, w: 8.2, h: 3.0, valign: "middle", isTextBox: true, paraSpaceAfter: 10,
    objectName: "pending text" });
}

// 1 · title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
s.addText("Cross-Encoders vs Bi-Encoders", { placeholder: "title" });
s.addText("Retrieval quality and robustness across collections\nNYU CS 6913 · Project 16 · Mitran Ramesh Kumar and Sanchusri Kavitha Babu",
  { placeholder: "body" });

// 2 · the question
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Three questions from the project brief", { placeholder: "title" });
[["1", "Quality", "Do cross-encoders rank better than bi-encoders on the same candidates?"],
 ["2", "Transfer", "How well do models trained on MS MARCO do on BEIR and other collections?"],
 ["3", "Robustness", "Which kind of model keeps its gain when the collection changes?"]].forEach(([n, h, t], i) => {
  const x = 0.5 + i * 3.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.35, w: 2.85, h: 3.5, fill: { color: C.background2 },
    line: { color: C.background2 }, rectRadius: 0.1, objectName: `question card ${n}` });
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.6, w: 0.6, h: 0.6, fill: { color: i === 1 ? C.accent2 : C.accent1 },
    line: { color: C.background2 }, objectName: `question number ${n}` });
  s.addText(n, { x: x + 0.25, y: 1.6, w: 0.6, h: 0.6, align: "center", valign: "middle", fontSize: 20, bold: true,
    color: C.background1, margin: 0, isTextBox: true });
  s.addText([{ text: h, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
    { text: t, options: { fontSize: 14, color: C.text1 } }],
    { x: x + 0.25, y: 2.4, w: 2.4, h: 2.3, valign: "top", isTextBox: true, paraSpaceAfter: 6, margin: 0 });
});

// 3 · setup
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Every model reranks the same 100 candidates", { placeholder: "title" });
const steps = [["Query", C.accent3], ["BM25 top 100", C.accent3], [`${N.published} encoders rerank`, C.accent1], ["Metrics + bootstrap", C.accent2]];
steps.forEach(([t, col], i) => {
  const x = 0.5 + i * 2.3;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.35, w: 1.95, h: 0.8, fill: { color: col }, line: { color: col },
    rectRadius: 0.08, objectName: `step ${i + 1}` });
  s.addText(t, { x, y: 1.35, w: 1.95, h: 0.8, align: "center", valign: "middle", fontSize: 14, bold: true,
    color: C.background1, isTextBox: true, margin: 0 });
  if (i < steps.length - 1) s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + 2.02, y: 1.6, w: 0.22, h: 0.3, rotate: 90,
    fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: `arrow ${i + 1}` });
});
[[String(N.published), `published encoders\n${N.published_bi} bi · ${N.published_cross} cross`],
 ["1,000", "MS MARCO dev queries\n+ TREC DL 2019/2020"],
 [String(N.beir + N.bright + N.freshstack + 1), "transfer sets\nBEIR · BRIGHT · FreshStack · NevIR"], ["T4 ×2", "Kaggle GPUs\nscoring on CPU"]].forEach(([v, l], i) => {
  const x = 0.5 + i * 2.3;
  s.addText([{ text: v, options: { fontSize: 36, bold: true, color: C.text2, breakLine: true, fontFace: THEME.headFontFace } },
    { text: l, options: { fontSize: 13, color: C.text1 } }], { x, y: 2.65, w: 2.1, h: 2.2, valign: "top",
    isTextBox: true, margin: 0, objectName: `stat ${i + 1}` });
});
s.addNotes("Same BM25 pools for every model, so differences come from the encoder alone. The standard TREC DL "
  + "benchmarks (full collection, official top-1000; documents) are run as well, to compare with published numbers.");

// 4 · encoders
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Encoders from the literature", { placeholder: "title" });
const head = ["Model", "Type", "Params (M)", "Trained on"].map((t) => ({ text: t, options: { bold: true,
  color: C.background1, fill: { color: C.text2 } } }));
const body = pub.filter((r) => r.key !== "bm25").map((r) => [r.key, r.kind, String(r.params_m), r.trained_on]
  .map((t, j) => ({ text: t, options: { color: j === 1 ? (r.kind === "bi" ? C.accent1 : C.accent2) : C.text1,
    bold: j === 1 } })));
s.addTable([head, ...body], { x: 0.5, y: 1.2, w: 9.0, colW: [3.4, 1.4, 1.6, 2.6], fontSize: 11, rowH: 0.3,
  border: { type: "solid", pt: 0.5, color: HEX.lt2 }, fontFace: THEME.bodyFontFace, objectName: "encoder table" });

// 5 · in domain
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("In domain, cross-encoders rank best", { placeholder: "title" });
kindBar(s, pub, "dev_mrr10", "MS MARCO dev, MRR@10 (1,000 queries)");
note(s, F.in_domain);

// 6 · TREC DL
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("TREC DL confirms it with dense judgments", { placeholder: "title" });
const dl = pub.filter((r) => r.dl19_ndcg10 !== null);
s.addChart(pres.charts.BAR, [
  { name: "DL 2019", labels: dl.map((r) => short(r.key)), values: dl.map((r) => r.dl19_ndcg10) },
  { name: "DL 2020", labels: dl.map((r) => short(r.key)), values: dl.map((r) => r.dl20_ndcg10) },
], { x: 0.5, y: 1.2, w: 9.0, h: 3.85, barDir: "col", barGrouping: "clustered", chartColors: [HEX.dk2, HEX.accent4],
  showTitle: true, title: "nDCG@10 on the same BM25 pools", titleFontSize: 12, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 8,
  dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent3,
  catAxisLabelFontSize: 9, valAxisLabelFontSize: 9, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: HEX.lt2, size: 0.75 }, catGridLine: { style: "none" }, valAxisMinVal: 0, valAxisMaxVal: 0.9,
  showLegend: true, legendPos: "t", legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
  objectName: "chart trec dl" });

// 6b · standard benchmarks
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("The standard benchmarks agree", { placeholder: "title" });
if (pending("cards") || pending("standard")) pendingCard(s, F.cards + "\n" + F.standard);
else {
  kindBar(s, pub, "full_ndcg10", "TREC DL 2019+2020, full collection (top 1,000), nDCG@10");
  note(s, F.cards + " " + F.standard, { size: 10.5, head: "Reproduction" });
}

// 7 · BEIR
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Transfer: MS MARCO models on BEIR", { placeholder: "title" });
if (pending("beir13")) { kindBar(s, pub, "beir_avg", "BEIR average nDCG@10 (5 collections)"); note(s, F.beir); }
else { kindBar(s, pub, "beir13_avg", `BEIR average nDCG@10 (${N.beir} collections)`); note(s, F.beir13, { size: 12 }); }

// 7b · in-domain rank vs transfer
if (FIG("transfer")) {
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("In-domain winners are not the transfer winners", { placeholder: "title" });
  s.addImage({ path: FIG("transfer"), x: 0.5, y: 1.2, w: 5.82, h: 3.82, altText: "Scatter of in-domain against BEIR nDCG@10 per model" });
  note(s, F.kendall, { size: 11, head: "Rank agreement" });
}

// 8 · robustness + other collections
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Which methods are more robust", { placeholder: "title" });
if (pending("robustness")) pendingCard(s, [F.robustness, F.bright, F.freshstack, F.nevir].join("\n"));
else { kindBar(s, pub, "bright_avg", "BRIGHT average nDCG@10 (12 tasks)"); note(s, F.robustness); }

// 9 · first stage
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("As retrievers, bi-encoders lift recall", { placeholder: "title" });
const fs_ = D.first_stage;
s.addChart(pres.charts.BAR, [
  { name: "BM25", labels: fs_.map((r) => r.collection), values: fs_.map((r) => r.bm25) },
  { name: "Best bi-encoder (dense)", labels: fs_.map((r) => r.collection), values: fs_.map((r) => Math.max(...Object.values(r.dense))) },
], { x: 0.5, y: 1.2, w: 5.6, h: 3.85, barDir: "bar", barGrouping: "clustered", chartColors: [HEX.accent3, HEX.accent1],
  showTitle: true, title: "Recall@100 over the whole corpus", titleFontSize: 12, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 8, dataLabelColor: HEX.dk1,
  dataLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent3, catAxisLabelFontSize: 9,
  valAxisLabelFontSize: 9, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
  valGridLine: { color: HEX.lt2, size: 0.75 }, catGridLine: { style: "none" }, valAxisMinVal: 0, valAxisMaxVal: 1,
  showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
  objectName: "chart first stage" });
note(s, F.first_stage_short || F.first_stage || "");

// 10 · our models
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Our own encoders: architecture vs data", { placeholder: "title" });
if (pending("ours") && pending("finetuned")) pendingCard(s, F.ours + "\n" + F.finetuned);
else {
  const mine = sys.filter((r) => (r.trained_on === "ours" || r.trained_on === "fine-tuned by us") && r.dev_mrr10 !== null);
  kindBar(s, mine, "dev_mrr10", "MS MARCO dev MRR@10, trained on our split");
  note(s, [F.ours, F.qwen_pair, F.finetuned_short || F.finetuned].filter((t) => t && !t.startsWith("Pending")).join(" "),
    { size: 10.5 });
}

// 10b · seeds and why fine-tuning did not help
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("The gap is real; more of our data is not", { placeholder: "title" });
[["Three training seeds", F.seeds], ["Fine-tuning published models", F.finetuned_why_short || F.finetuned_why]].forEach(([h, t], i) => {
  note(s, t || "Pending.", { x: 0.5 + i * 4.6, w: 4.4, head: h, size: 13 });
});

// 10c · typos
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("One typo per query", { placeholder: "title" });
if (pending("typos")) pendingCard(s, F.typos);
else {
  const ty = sys.filter((r) => r.typo_rel !== null && r.typo_rel !== undefined);
  kindBar(s, ty, "typo_rel", "Change in nDCG@10, TREC DL 2019+2020 with one typo", { fmt: "+0%;-0%;;", min: null, valFmt: "0%" });
  note(s, F.typos);
}

// 11 · cost
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("What each approach costs", { placeholder: "title" });
if (pending("efficiency")) pendingCard(s, F.efficiency);
else {
  const lat = pub.filter((r) => r.latency).map((r) => ({ ...r, ms: r.latency.ms_mean }));
  kindBar(s, lat, "ms", "ms per query, 100 candidates (T4)");
  note(s, F.efficiency);
}

// 11b · late interaction (ColBERTv2), only once its runs are in
if (!pending("colbert")) {
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Late interaction sits in between", { placeholder: "title" });
  const L = D.late.filter((r) => r.colbert !== null && r.bi !== null && r.cross !== null);
  const lab = L.map((r) => r.group.replace(" (mean)", "").replace(", alpha-nDCG@10", ""));
  s.addChart(pres.charts.BAR, [
    { name: "Best bi-encoder", labels: lab, values: L.map((r) => r.bi) },
    { name: "ColBERTv2 (late interaction)", labels: lab, values: L.map((r) => r.colbert) },
    { name: "Best cross-encoder", labels: lab, values: L.map((r) => r.cross) },
  ], { x: 0.5, y: 1.2, w: 5.6, h: 3.85, barDir: "bar", barGrouping: "clustered",
    chartColors: [HEX.accent1, HEX.accent4, HEX.accent2], showTitle: true, title: "Main metric per collection group",
    titleFontSize: 12, titleColor: HEX.dk2, titleFontFace: "+mn-lt", showValue: false,
    catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent3, catAxisLabelFontSize: 8, valAxisLabelFontSize: 9,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
    valGridLine: { color: HEX.lt2, size: 0.75 }, catGridLine: { style: "none" }, valAxisMinVal: 0,
    showLegend: true, legendPos: "b", legendFontSize: 9, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
    objectName: "chart late interaction" });
  note(s, F.colbert, { size: 11, head: "ColBERTv2" });
}

// 12 · takeaways
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "DARK_LIST", sectionTitle: "Conclusion" });
s.addText("Takeaways", { placeholder: "title" });
const tk = F.takeaways || [];
s.addText(tk.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < tk.length - 1 } })),
  { placeholder: "body", paraSpaceAfter: 10 });

(async () => {
  const out = path.join(DIR, "slides.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
