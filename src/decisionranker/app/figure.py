"""The answer-engine figure (paper Appendix D): outputs.json -> one HTML board -> Chrome headless -> PDF and PNG.

Three held-out questions, one per decision state, all with the help-centre calibration:
  top           several articles answer: a list cut at k, the rest kept for the support team
  bottom left   one article answers: shown as the answer
  bottom right  no article answers: the question goes to a person
Every number is read from outputs.json. Nothing in the page is typed in by hand except the interface text.
"""
from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

PANELS = {"list": "my battery drains overnight even when the bike is switched off",
          "single": "what does error E05 mean",
          "handoff": "does the bike come with a helmet"}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W, H, TOP, GAP = 960, 992, 556, 16
WORK = Path("work/answer_engine")
FIG = Path("paper/figs")

CSS = f"""
@page {{ size: {W}px {H}px; margin: 0 }}
* {{ box-sizing: border-box; margin: 0; padding: 0 }}
html, body {{ width: {W}px; height: {H}px; background: #fff; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
body {{ font-family: Inter, "Helvetica Neue", Arial, sans-serif; color: #1f2933; font-size: 14px; line-height: 1.35 }}
.win {{ border: 1px solid #cfd5dc; border-radius: 10px; overflow: hidden; background: #fff; display: flex; flex-direction: column }}
.bar {{ height: 30px; flex: none; background: #eef1f4; border-bottom: 1px solid #d5dae1; display: flex; align-items: center;
       padding: 0 12px; gap: 6px }}
.dot {{ width: 10px; height: 10px; border-radius: 50%; background: #c9cfd6 }}
.url {{ margin-left: 10px; flex: 1; min-width: 0; height: 20px; border-radius: 10px; background: #fff; border: 1px solid #d5dae1;
       font-size: 11.5px; color: #66727f; padding: 0 10px; line-height: 18px; white-space: nowrap; overflow: hidden;
       text-overflow: ellipsis }}
.head {{ display: flex; align-items: center; gap: 14px; padding: 11px 18px; border-bottom: 1px solid #e6e9ed; flex: none }}
.logo {{ display: flex; align-items: center; gap: 7px; font-weight: 700; color: #0f5e57; font-size: 16px; white-space: nowrap }}
.logo span {{ color: #66727f; font-weight: 500 }}
.search {{ flex: 1; min-width: 0; display: flex; border: 1.5px solid #0f766e; border-radius: 8px; overflow: hidden }}
.search .q {{ flex: 1; min-width: 0; padding: 7px 12px; font-size: 14.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis }}
.search .btn {{ background: #0f766e; color: #fff; padding: 7px 16px; font-weight: 600 }}
.body {{ padding: 14px 18px; flex: 1; min-height: 0 }}
.grid {{ display: grid; grid-template-columns: 1fr 292px; gap: 18px }}
.banner {{ display: flex; gap: 10px; align-items: flex-start; border-radius: 8px; padding: 9px 12px; margin-bottom: 6px }}
.banner.ok {{ background: #eefaf8; border: 1px solid #9fd8d0 }}
.banner.hand {{ background: #fff6e8; border: 1px solid #f0b257 }}
.banner b {{ font-size: 15px; display: block; color: #12363a }}
.banner.hand b {{ color: #7a3a06 }}
.banner small {{ color: #4b5763; font-size: 12.5px; display: block }}
.icon {{ width: 22px; height: 22px; border-radius: 50%; flex: none; display: flex; align-items: center; justify-content: center;
        color: #fff; font-weight: 700; font-size: 13px; margin-top: 1px }}
.ok .icon {{ background: #0f766e }}
.hand .icon {{ background: #b45309 }}
.item {{ display: grid; grid-template-columns: 22px 1fr 84px; gap: 10px; padding: 8px 2px; border-bottom: 1px solid #eef0f3;
        align-items: start }}
.rank {{ font-size: 12px; color: #66727f; font-weight: 600; padding-top: 2px }}
.title {{ font-weight: 600; font-size: 14px; color: #12363a }}
.snip {{ font-size: 12.5px; color: #4b5763; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden }}
.prob {{ text-align: right; font-size: 11.5px; color: #4b5763 }}
.prob b {{ font-size: 14px; color: #12363a; font-variant-numeric: tabular-nums; display: block }}
.track {{ height: 5px; background: #e3e7eb; border-radius: 3px; margin-top: 3px; overflow: hidden }}
.fill {{ height: 100%; background: #0f766e; border-radius: 3px }}
.muted .title, .muted .snip, .muted .prob b, .muted .rank {{ color: #98a2ad }}
.muted .fill {{ background: #a9b4be }}
.cut {{ display: flex; align-items: center; gap: 8px; margin: 7px 0 1px; color: #8a4b08; font-size: 12px; font-weight: 600;
       white-space: nowrap }}
.cut:before, .cut:after {{ content: ""; flex: 1; border-top: 1.5px dashed #c98a2b }}
.side {{ background: #f6f8f9; border: 1px solid #e1e5e9; border-radius: 8px; padding: 11px 14px }}
.side h4, .label {{ font-size: 11px; letter-spacing: .06em; text-transform: uppercase; color: #66727f; font-weight: 600 }}
.side h4 {{ margin-bottom: 4px }}
.stat {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; padding: 6px 0;
        border-bottom: 1px solid #e3e7eb }}
.stat .v {{ font-size: 19px; font-weight: 700; color: #12363a; font-variant-numeric: tabular-nums; white-space: nowrap }}
.stat .l {{ font-size: 12.5px; color: #4b5763 }}
.stat .l i {{ font-style: normal; color: #7b8691; font-size: 11.5px; display: block }}
.chart {{ margin-top: 8px }}
.chart .label {{ margin-bottom: 2px }}
.note {{ font-size: 11.5px; color: #4b5763; margin-top: 7px; line-height: 1.4 }}
.note b {{ color: #12363a }}
.row2 {{ display: flex; gap: {GAP}px; margin-top: {GAP}px }}
.row2 .win {{ flex: 1; height: {H - TOP - GAP}px }}
.answer {{ border-left: 3px solid #0f766e; background: #fbfdfd; padding: 8px 12px; border-radius: 0 8px 8px 0; margin: 2px 0 6px }}
.answer .t {{ display: flex; justify-content: space-between; gap: 10px; align-items: baseline }}
.answer p {{ font-size: 12.5px; color: #33404c; margin-top: 3px }}
.chip {{ font-size: 12px; font-weight: 700; color: #0f5e57; background: #e2f4f1; border-radius: 10px; padding: 1px 8px;
        white-space: nowrap }}
.mini {{ display: grid; grid-template-columns: 1fr 34px; gap: 8px; padding: 4px 2px; font-size: 12.5px; color: #98a2ad;
        border-bottom: 1px solid #f0f2f4 }}
.mini span:last-child {{ text-align: right; font-variant-numeric: tabular-nums }}
.strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-top: 8px }}
.strip div {{ background: #f6f8f9; border: 1px solid #e1e5e9; border-radius: 6px; padding: 5px 7px }}
.strip b {{ display: block; font-size: 15px; color: #12363a; font-variant-numeric: tabular-nums }}
.strip span {{ font-size: 10.5px; color: #66727f; line-height: 1.2; display: block }}
.btn2 {{ display: inline-block; margin-top: 6px; background: #b45309; color: #fff; font-weight: 600; font-size: 12.5px;
        padding: 4px 12px; border-radius: 6px }}
.foot {{ font-size: 11px; color: #7b8691; margin-top: 8px }}
"""


def e(s) -> str:
    return html.escape(str(s))


def pct(p: float) -> str:
    return "<1%" if p < 0.005 else (">99%" if p > 0.995 else f"{100 * p:.0f}%")


def window(query: str, body: str, compact: bool = False) -> str:
    url = "help.quillfoot.example/ask?q=" + "+".join(query.split())
    logo = ('<svg width="20" height="20" viewBox="0 0 20 20"><circle cx="10" cy="10" r="9" fill="#0f766e"/>'
            '<path d="M6 13 L10 5 L14 13" stroke="#fff" stroke-width="2" fill="none" stroke-linecap="round"/></svg>')
    name = "Quillfoot" if compact else "Quillfoot <span>Help</span>"
    btn = "" if compact else '<div class="btn">Ask</div>'
    return (f'<div class="win"><div class="bar"><div class="dot"></div><div class="dot"></div><div class="dot"></div>'
            f'<div class="url">{e(url)}</div></div><div class="head"><div class="logo">{logo}{name}</div>'
            f'<div class="search"><div class="q">{e(query)}</div>{btn}</div></div><div class="body">{body}</div></div>')


def item(r: dict, out: dict, muted: bool = False) -> str:
    p = r["p_relevant"]
    return (f'<div class="item{" muted" if muted else ""}"><div class="rank">{r["rank"]}</div><div>'
            f'<div class="title">{e(out["titles"][r["id"]])}</div><div class="snip">{e(out["texts"][r["id"]])}</div></div>'
            f'<div class="prob"><b>{pct(p)}</b>relevant<div class="track"><div class="fill" style="width:{100 * p:.1f}%">'
            f'</div></div></div></div>')


def f1_chart(curve: list, k: int) -> str:
    """Expected F1 of each list length 0..10; the chosen k is the dark bar."""
    w, h, top, base = 262, 96, 14, 80
    bw = w / len(curve)
    bars = []
    for i, v in enumerate(curve):
        x, bh = i * bw + 3, max(v, 0) * (base - top)
        fill = "#0f766e" if i == k else "#b9cfcc"
        bars.append(f'<rect x="{x:.1f}" y="{base - bh:.1f}" width="{bw - 6:.1f}" height="{bh:.1f}" rx="2" fill="{fill}"/>'
                    f'<text x="{x + (bw - 6) / 2:.1f}" y="{base + 12}" font-size="10" text-anchor="middle" '
                    f'fill="#66727f">{i}</text>')
        if i == k:
            bars.append(f'<text x="{x + (bw - 6) / 2:.1f}" y="{base - bh - 3:.1f}" font-size="10.5" font-weight="700" '
                        f'text-anchor="middle" fill="#12363a">{v:.2f}</text>')
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<line x1="0" x2="{w}" y1="{top}" y2="{top}" stroke="#e1e5e9" stroke-dasharray="3 3"/>'
            f'<text x="{w}" y="{top - 3}" font-size="9.5" text-anchor="end" fill="#98a2ad">1.0</text>'
            f'{"".join(bars)}<line x1="0" x2="{w}" y1="{base}" y2="{base}" stroke="#9aa5b0"/></svg>')


def strip(r: dict) -> str:
    k = r["return_count"]
    return ('<div class="strip">'
            f'<div><b>{r["answerability"]:.3f}</b><span>answerability</span></div>'
            f'<div><b>{r["expected_count"]:.2f}</b><span>expected relevant articles</span></div>'
            f'<div><b>k = {k}</b><span>{"abstain" if k == 0 else "articles returned"}</span></div>'
            f'<div><b>{r["expected_f1"]:.2f}</b><span>expected F1 at k</span></div></div>')


def panel_list(r: dict, trec: dict, out: dict) -> str:
    k, s = r["return_count"], out["summary"]
    shown = "".join(item(x, out) for x in r["ranking"][:k])
    rest = "".join(item(x, out, muted=True) for x in r["ranking"][k:k + 2])
    main = (f'<div class="banner ok"><div class="icon">✓</div><div><b>{k} help articles answer this</b>'
            f'<small>The list stops where expected F1 is highest; the order is the reranker\'s.</small></div></div>'
            f'{shown}<div class="cut">k = {k}: articles below the line go to the support team, not the customer</div>{rest}')
    side = (f'<div class="side"><h4>Decision signals</h4>'
            f'<div class="stat"><div class="l">Answerability<i>P(at least one article answers)</i></div>'
            f'<div class="v">{r["answerability"]:.3f}</div></div>'
            f'<div class="stat"><div class="l">Expected relevant articles<i>sum of the probabilities</i></div>'
            f'<div class="v">{r["expected_count"]:.2f}</div></div>'
            f'<div class="stat"><div class="l">Return count<i>argmax of expected F1, 0 = hand off</i></div>'
            f'<div class="v">k = {k}</div></div>'
            f'<div class="chart"><div class="label">Expected F1 by list length</div>{f1_chart(r["f1_curve"], k)}</div>'
            f'<div class="note">Offset refitted on {out["calibration_queries"]} labelled help-centre questions: '
            f'<b>c = {s["help_centre"]["offset"]:.2f}</b> (TREC DL: {s["trec_dl"]["offset"]:.2f}). With the TREC DL '
            f'offset this question gets k = {trec["return_count"]} (answerability {trec["answerability"]:.2f}).</div>'
            f'<div class="foot">DecisionRanker v1: frozen Ettin-400m + 51M-parameter head, CPU</div></div>')
    return window(r["q"], f'<div class="grid"><div>{main}</div>{side}</div>')


def panel_single(r: dict, out: dict) -> str:
    top = r["ranking"][0]
    rest = "".join(f'<div class="mini"><span>{x["rank"]}. {e(out["titles"][x["id"]])}</span><span>{pct(x["p_relevant"])}</span></div>'
                   for x in r["ranking"][1:3])
    body = (f'<div class="banner ok"><div class="icon">✓</div><div><b>One article answers this</b>'
            f'<small>k = 1, so it is shown as the answer.</small></div></div>'
            f'<div class="answer"><div class="t"><span class="title">{e(out["titles"][top["id"]])}</span>'
            f'<span class="chip">{pct(top["p_relevant"])} relevant</span></div><p>{e(out["texts"][top["id"]])}</p></div>'
            f'<div class="label">Next candidates, not shown</div>{rest}{strip(r)}')
    return window(r["q"], body, compact=True)


def panel_handoff(r: dict, out: dict) -> str:
    rest = "".join(f'<div class="mini"><span>{x["rank"]}. {e(out["titles"][x["id"]])}</span><span>{pct(x["p_relevant"])}</span></div>'
                   for x in r["ranking"][:3])
    body = (f'<div class="banner hand"><div class="icon">!</div><div><b>No help article answers this</b>'
            f'<small>k = 0: the question goes to the support team instead of a guessed answer. '
            f'A person replies within one working day.</small><span class="btn2">Chat with support</span></div></div>'
            f'<div class="label" style="margin-top:8px">Closest articles (support-team view)</div>{rest}{strip(r)}')
    return window(r["q"], body, compact=True)


def render(out: dict) -> dict:
    by_q = {r["q"]: r for r in out["heldout"]["help_centre"]}
    trec = {r["q"]: r for r in out["heldout"]["trec_dl"]}
    a, b, c = (by_q[PANELS[x]] for x in ("list", "single", "handoff"))
    assert a["return_count"] >= 2 and b["return_count"] == 1 and c["return_count"] == 0, "panel states changed"
    top = panel_list(a, trec[a["q"]], out).replace('class="win"', 'class="win" style="flex:1"', 1)
    page = (f'<!doctype html><html><head><meta charset="utf-8"><title>Answer engine</title>'
            f'<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">'
            f'<style>{CSS}</style></head><body><div style="height:{TOP}px;display:flex">{top}</div>'
            f'<div class="row2">{panel_single(b, out)}{panel_handoff(c, out)}</div></body></html>')
    WORK.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    src = WORK / "answer-engine.html"
    src.write_text(page)
    url = src.resolve().as_uri()
    common = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=10000"]
    pdf, png = FIG / "answer-engine.pdf", FIG / "answer-engine.png"
    subprocess.run(common + ["--no-pdf-header-footer", f"--print-to-pdf={pdf.resolve()}", url], check=True,
                   capture_output=True)
    subprocess.run(common + [f"--window-size={W},{H}", "--force-device-scale-factor=2", f"--screenshot={png.resolve()}",
                             url], check=True, capture_output=True)
    return {"html": str(src), "pdf": str(pdf), "png": str(png)}


if __name__ == "__main__":
    print(render(json.loads(Path("paper/results/answer_engine/outputs.json").read_text())))
