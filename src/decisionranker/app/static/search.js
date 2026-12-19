"use strict";
// DecisionRanker Search: one page over several collections; C (the server's config) is set by search.html.
const $ = s => document.querySelector(s);
const params = new URLSearchParams(location.search);
const D = Object.fromEntries(C.domains.map(d => [d.key, d]));
const ORDER = ["help", "web", "science", "health", "finance"];
const NAMES = {help: "Help centre", web: "Web passages", science: "Science", health: "Health", finance: "Finance"};
const PLACEHOLDER = {
  help: "Ask about your e-bike, e.g. how long does a full charge take",
  web: "Ask anything, e.g. how much does a dental implant cost",
  science: "State a scientific claim, e.g. vitamin D deficiency raises the risk of multiple sclerosis",
  health: "Ask a health question, e.g. do statins cause breast cancer",
  finance: "Ask a money question, e.g. how do I pay less tax on my savings"};
let dom = D[params.get("domain")] ? params.get("domain") : C.domains[0].key;
let which = params.get("offset") === "released" ? "released" : "domain";
let div = params.get("diversify") === "1";
let cur = null, seq = 0;

function remember(q) {
  const u = new URLSearchParams();
  u.set("domain", dom);
  if (q) u.set("q", q);
  if (which === "released" && D[dom].own_offset) u.set("offset", "released");
  if (div) u.set("diversify", "1");
  history.replaceState(null, "", "?" + u.toString());
}
function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false)
    n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}
const pct = p => p < 0.005 ? "<1%" : p > 0.995 ? ">99%" : Math.round(100 * p) + "%";
const fix = (x, d) => Number(x).toFixed(d);
const signed = x => (x >= 0 ? "+" : "−") + fix(Math.abs(x), 2);
const one = unit => unit.replace(/s$/, "");
const offName = n => n === "domain" ? `${D[dom].key === "help" ? "help-centre" : D[dom].name} offset` : "TREC DL offset";
const offValue = n => n === "domain" ? D[dom].offset : C.released;

function banner(kind, icon, title, text, ...extra) {
  return el("div", {class: "banner " + kind}, el("div", {class: "icon", "aria-hidden": "true"}, icon),
            el("div", {}, el("b", {}, title), el("small", {}, text), ...extra));
}
function item(r, muted, ...badges) {
  return el("div", {class: "item" + (muted ? " muted" : "")},
    el("div", {class: "rank"}, r.rank),
    el("div", {}, r.title ? el("div", {class: "title"}, r.title) : null,
       el("div", {class: "text clamp", title: "Click to show or hide the full text",
                  onclick: e => e.currentTarget.classList.toggle("clamp")}, r.text),
       el("div", {class: "meta"}, el("span", {class: "kid"}, r.id), ...badges)),
    el("div", {class: "prob"}, el("b", {}, pct(r.p)), "relevant",
       el("div", {class: "track"}, el("div", {class: "fill", style: `width:${fix(100 * r.p, 1)}%`}))));
}
function stat(label, hint, value) {
  return el("div", {class: "stat"}, el("div", {class: "l"}, label, el("i", {}, hint)), el("div", {class: "v"}, value));
}
function f1chart(curve, k) {
  const NS = "http://www.w3.org/2000/svg", w = 280, h = 100, top = 16, base = 82, bw = w / curve.length;
  const s = document.createElementNS(NS, "svg");
  s.setAttribute("viewBox", `0 0 ${w} ${h}`);
  s.setAttribute("role", "img");
  s.setAttribute("aria-label", `Expected F1 for list lengths 0 to ${curve.length - 1}; the highest is at k = ${k}`);
  const add = (tag, at, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [a, v] of Object.entries(at)) n.setAttribute(a, v);
    if (text !== undefined) n.textContent = text;
    s.append(n);
    return n;
  };
  add("line", {x1: 0, x2: w, y1: top, y2: top, stroke: "#e1e5e9", "stroke-dasharray": "3 3"});
  add("text", {x: w, y: top - 4, "font-size": 9.5, "text-anchor": "end", fill: "#98a2ad"}, "1.0");
  curve.forEach((v, i) => {
    const x = i * bw + 3, bh = Math.max(v, 0) * (base - top), cx = fix(x + (bw - 6) / 2, 1);
    const r = add("rect", {x: fix(x, 1), y: fix(base - bh, 1), width: fix(bw - 6, 1), height: fix(bh, 1), rx: 2,
                           fill: i === k ? "#0f766e" : "#b9cfcc"});
    const t = document.createElementNS(NS, "title");
    t.textContent = `k = ${i}: expected F1 ${fix(v, 3)}`;
    r.append(t);
    add("text", {x: cx, y: base + 13, "font-size": 10, "text-anchor": "middle", fill: "#66727f"}, String(i));
    if (i === k) add("text", {x: cx, y: fix(base - bh - 4, 1), "font-size": 10.5, "font-weight": 700,
                              "text-anchor": "middle", fill: "#12363a"}, fix(v, 2));
  });
  add("line", {x1: 0, x2: w, y1: base, y2: base, stroke: "#9aa5b0"});
  return s;
}

function welcome() {
  const info = D[dom], unit = info.unit;
  $("#answer").replaceChildren(
    el("div", {class: "label"}, "How the page decides"),
    el("ul", {class: "how"},
      el("li", {}, el("b", {}, "Search: "), dom === "help" ? `the frozen Ettin-400m reranker scores all ${info.size} articles.`
        : `BM25 retrieves the top ${info.depth} of ${info.size.toLocaleString()} ${unit} and the frozen Ettin-400m reranker orders them.`),
      el("li", {}, el("b", {}, "Decide: "), `DecisionRanker turns the scores into calibrated probabilities and returns the top k, `
        + "the list length with the highest expected F1. k = 0 abstains instead of guessing."),
      el("li", {}, el("b", {}, "Calibrate: "), info.own_offset
        ? `this collection refits the one offset on ${info.calibration.length} labelled queries of its own (c = ${fix(info.offset, 2)}); `
          + `the switch on the right shows the released TREC DL offset (c = ${fix(C.released, 2)}) instead.`
        : `web passages are the model's own domain, so they use the released TREC DL offset (c = ${fix(C.released, 2)}).`),
      el("li", {}, el("b", {}, "Diversify: "), "off by default; switched on, each returned repeat is swapped for the next distinct "
        + "candidate within 0.1 in probability.")),
    el("p", {class: "note"}, "Pick a collection above and try one of its questions, or ask your own."));
  $("#signals").replaceChildren(el("h3", {}, "Decision signals"),
    el("p", {class: "sub"}, "The numbers behind each decision appear here."));
}
function waiting(q) {
  const info = D[dom];
  const how = dom === "help" ? `Scoring all ${info.size} articles with the frozen reranker on this computer's CPU (a few seconds).`
    : `Retrieving BM25's top ${info.depth} and scoring them with the frozen reranker on this computer's CPU `
      + `(about ${dom === "web" ? 10 : 16} seconds for a new question).`;
  $("#answer").replaceChildren(el("div", {class: "wait"}, el("div", {class: "spin", "aria-hidden": "true"}),
    el("div", {}, el("b", {}, q), el("div", {class: "note"}, how))));
}
function failed(msg) {
  $("#answer").replaceChildren(el("p", {class: "err"}, msg));
}

function render() {
  const d = cur.decision, k = d.k, info = D[cur.domain], unit = info.unit;
  const by = Object.fromEntries(cur.results.map(r => [r.id, r]));
  const rel = cur.gold ? new Set(cur.gold.relevant) : null;
  const reps = Object.fromEntries(d.near_duplicates.map(x => [x.id, x.repeats]));
  const sw = d.diversified, added = new Set(sw ? sw.added : []), removed = sw ? sw.removed : [];
  const gone = new Set(removed.map(x => x.id)), ret = new Set(d.returned);
  const badges = r => [rel && rel.has(r.id) ? el("span", {class: "gold"}, "labelled relevant") : null,
                       added.has(r.id) ? el("span", {class: "swin"}, `swapped in from rank ${r.rank}`) : null,
                       reps[r.id] ? el("span", {class: "rep"}, `repeats ${reps[r.id]}`) : null];
  const main = [];
  if (k === 0) {
    const extra = [];
    if (cur.domain === "help") {
      const hint = el("div", {class: "hint", hidden: true},
        "In a deployment this opens a ticket with the question attached; the demo stops here.");
      extra.push(el("div", {}, el("button", {type: "button", class: "btn2", onclick: () => { hint.hidden = false; }},
                                  "Chat with support")), hint);
    }
    main.push(banner("hand", "!", `No ${one(unit)} answers this`, cur.domain === "help"
      ? "Returning nothing has the highest expected F1, so the question goes to the support team instead of a guessed answer."
      : "Returning nothing has the highest expected F1, so the engine abstains instead of guessing.", ...extra));
  } else if (k === 1) {
    const r = by[d.returned[0]];
    main.push(banner("ok", "✓", `One ${one(unit)} answers this`, "k = 1, so it is shown as the answer."),
      el("article", {class: "answer"},
        el("div", {class: "t"}, el("h2", {}, r.title || `${one(unit)} ${r.id}`), el("span", {class: "pchip"}, pct(r.p) + " relevant")),
        el("p", {}, r.text), el("div", {class: "meta"}, el("span", {class: "kid"}, `rank ${r.rank} · ${r.id}`), ...badges(r))));
  } else {
    let why = "The list stops where expected F1 is highest; the order is the reranker's.";
    if (sw) why = removed.length
      ? `Diversified: ${removed.length === 1 ? `a repeated ${one(unit)} was` : `${removed.length} repeated ${unit} were`} `
        + "swapped for the next distinct one, and the list keeps its length k."
      : d.near_duplicates.length ? "Diversified, but no distinct candidate was within 0.1 in probability, so the repeat stays."
                                 : "Diversified: nothing in this list repeats, so it is unchanged.";
    main.push(banner("ok", "✓", `${k} ${unit} answer this`, why), ...d.returned.map(id => item(by[id], false, ...badges(by[id]))));
  }
  if (removed.length) main.push(el("div", {class: "cut"}, "Swapped out by diversify"),
    ...removed.map(x => item(by[x.id], true, el("span", {class: "rep"}, `repeated ${x.repeats}`))));
  const below = cur.results.filter(r => !ret.has(r.id) && !gone.has(r.id)), rest = below.map(r => item(r, true, ...badges(r)));
  main.push(el("div", {class: "cut"}, k === 0 ? `The closest ${unit}, not returned` : `k = ${k}: ${unit} below the line are not returned`),
            ...rest.slice(0, 3));
  if (rest.length > 3) main.push(el("details", {class: "rest"},
    el("summary", {}, `Show ${rest.length - 3} more (down to rank ${below[below.length - 1].rank} of ${cur.candidates})`),
    ...rest.slice(3)));
  $("#answer").replaceChildren(...main);

  const side = [el("h3", {}, "Decision signals"), el("p", {class: "sub"}, `${info.name}: ${cur.candidates} candidates`)];
  if (info.own_offset) side.push(el("div", {class: "seg", role: "group", "aria-label": "Offset"},
    ["domain", "released"].map(n => el("button", {type: "button", "aria-pressed": String(n === cur.offset.name),
      onclick: () => { if (which !== n) { which = n; ask(cur.q, true); } }},
      n === "domain" ? `${info.key === "help" ? "Help-centre" : info.name} offset` : "TREC DL offset",
      el("small", {}, `c = ${fix(offValue(n), 2)}`)))));
  side.push(el("div", {class: "seg", role: "group", "aria-label": "Diversify"},
    [false, true].map(v => el("button", {type: "button", "aria-pressed": String(v === div),
      onclick: () => { if (div !== v) { div = v; ask(cur.q, true); } }}, v ? "Diversify on" : "Diversify off",
      el("small", {}, v ? "swap repeats" : "flag repeats (default)")))));
  let goldbox;
  if (cur.gold) {
    const g = cur.gold, n = g.relevant.length;
    const labs = n ? (n > 8 ? `${n} ${unit}, e.g. ${g.relevant.slice(0, 8).join(", ")}` : g.relevant.join(", ")) : `none (no ${one(unit)} answers it)`;
    goldbox = el("div", {class: "goldbox"},
      el("b", {}, g.split === "example" ? "Held-out labelled question. " : "Calibration question. "),
      g.split === "example" ? "" : `It is one of the ${info.calibration.length} that fitted this collection's offset, so this is not a held-out result. `,
      `Labels${info.key === "help" ? " (ours)" : " (BEIR's; unlisted documents count as not relevant)"}: ${labs}. F1 of this answer: `,
      el("b", {}, fix(g.f1, 2)), ".");
  } else {
    goldbox = el("div", {class: "goldbox"}, el("b", {}, "A new question. "),
      "It has no labels, so there is no score; the decision comes from the probabilities alone.");
  }
  const timing = cur.reranker_ms ? `${info.key === "help" ? "Reranker" : "BM25 and reranker"} ${fix(cur.reranker_ms / 1000, 1)} s for `
    + `${cur.candidates} ${unit} on CPU` : "Reranker scores cached";
  side.push(
    stat("Answerability", `P(at least one ${one(unit)} is relevant)`, fix(d.answerability, 3)),
    stat(`Expected relevant ${unit}`, `sum of the ${cur.candidates} probabilities`, fix(d.expected_count, 2)),
    stat("Return count", "argmax of expected F1; 0 = abstain", `k = ${k}`),
    stat("Answer margin", "expected F1 of answering minus abstaining", d.answer_margin === null ? "n/a" : signed(d.answer_margin)),
    stat(`Repeated ${unit}`, sw ? "returned repeats left after diversify" : "returned near-duplicates of one above",
         d.near_duplicates.length ? String(d.near_duplicates.length) : (k > 1 ? "none" : "n/a")),
    stat("Expected F1 of this list", sw ? `original list ${fix(d.expected_f1_original, 3)}` : "of the top k", fix(d.expected_f1, 3)),
    el("div", {class: "chart"}, el("div", {class: "label"}, "Expected F1 by list length (reranker order)"), f1chart(d.f1_curve, k)));
  if (cur.other) side.push(el("p", {class: "note"}, `With the ${offName(cur.other.name)} (c = ${fix(cur.other.value, 2)}) this `
    + "question gets ", el("b", {}, `k = ${cur.other.k}`), ` (answerability ${fix(cur.other.answerability, 2)}).`));
  side.push(goldbox, el("div", {class: "foot"}, `${timing}; head and decision ${fix(d.head_ms, 0)} ms.`));
  $("#signals").replaceChildren(...side);
}

async function ask(q, quiet) {
  q = q.trim().replace(/\s+/g, " ");
  if (!q) return;
  $("#q").value = q;
  remember(q);
  const mine = ++seq;
  if (!quiet) waiting(q);
  try {
    const u = new URLSearchParams({domain: dom, q, offset: which, diversify: div ? "1" : "0"});
    const r = await fetch("/api/search?" + u.toString());
    const data = await r.json();
    if (mine !== seq) return;
    if (!r.ok) return failed(data.error || r.statusText);
    cur = data;
    render();
  } catch (e) {
    if (mine === seq) failed("The server did not answer: is it still running? (" + e.message + ")");
  }
}

function setDomain(key) {
  dom = key;
  seq++;
  cur = null;
  const info = D[key];
  $("#tabs").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.key === key)));
  $("#q").placeholder = PLACEHOLDER[key] || "Ask a question";
  $("#demo").textContent = `${info.blurb}. Answered on this computer's CPU by ${C.model}: the frozen Ettin-400m reranker `
    + "and a 51.4M-parameter head. CS-GY 6913 Project 16.";
  const labelled = info.key !== "web";
  $("#examples").replaceChildren(el("span", {class: "label"}, labelled ? "Held-out questions" : "Try"),
    ...info.examples.map(q => el("button", {type: "button", class: "chip", onclick: () => ask(q)}, q)));
  $("#calibbox").hidden = !info.calibration.length;
  $("#calibbox").open = false;
  $("#calibsum").textContent = `The ${info.calibration.length} calibration questions (these fitted the ${offName("domain")}, c = ${fix(info.offset, 2)})`;
  $("#calib").replaceChildren(...info.calibration.map(q => el("button", {type: "button", class: "chip", onclick: () => ask(q)}, q)));
  $("#foot").textContent = info.own_offset
    ? `Offsets: ${offName("domain")} c = ${fix(info.offset, 2)} (refitted at start-up on ${info.calibration.length} labelled `
      + `queries), TREC DL c = ${fix(C.released, 2)} (the released model). The head and the ranking are the released model's; `
      + "only the offset differs."
    : `Offset: TREC DL c = ${fix(C.released, 2)} (the released model). Web results repeat often: on TREC DL 2021–23, 44.5% of `
      + "the returned lists contain a near-duplicate, which is where diversify matters.";
}

const local = ["127.0.0.1", "localhost", "[::1]", "::1"].includes(location.hostname);
$("#host").textContent = `${local ? "localhost" : location.hostname}:${location.port || 80}`;
$("#f").addEventListener("submit", e => { e.preventDefault(); ask($("#q").value); });
$("#tabs").append(...ORDER.filter(k => D[k] || C.unavailable[k]).map(k => D[k]
  ? el("button", {type: "button", "data-key": k, "aria-pressed": String(k === dom),
      onclick: () => { if (dom !== k) { setDomain(k); $("#q").value = ""; remember(""); welcome(); } }},
      D[k].name, el("small", {}, `${D[k].size.toLocaleString()} ${D[k].unit}`))
  : el("button", {type: "button", disabled: true, title: "Missing: " + C.unavailable[k].missing.join(", ")},
      NAMES[k], el("small", {}, "not on this computer"))));
setDomain(dom);
const q0 = params.get("q");
if (q0) ask(q0); else welcome();
