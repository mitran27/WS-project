"""Build results/results.pdf: every result in this folder in one PDF, main results first, design studies in the appendix.

    uvx --with markdown python results/build_pdf.py        # needs Google Chrome (headless) for the PDF

Markdown files are rendered as they are; results kept only as JSON (transfer to unseen collections, candidate depth,
the help-centre decisions) are turned into tables here. Links become plain text, so the PDF holds no local paths.
"""
import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = HERE / "results.pdf"


def md(path: str, sections: list[str] | None = None) -> str:
    """One Markdown file as HTML, headings demoted one level, links as text, images next to the file."""
    p = HERE / path
    text = p.read_text()
    if path == "README.md":                                         # the summary: no title, no pointers to this PDF
        text = re.sub(r"\A# .*\n", "", text)
        text = text.replace(" A PDF of this page together with every result file is [results.pdf](results.pdf).", "")
        text = text.replace("Per-collection results are in [results.pdf](results.pdf).",
                            "Per-collection results follow later in this document.")
        text = text.replace("collected in Appendix A of results.pdf", "collected in Appendix A of this document")
        text = text.replace(" `build_pdf.py` rebuilds [results.pdf](results.pdf).", " `build_pdf.py` rebuilds this PDF.")
    if sections:                                                    # keep only the named ## sections
        parts = re.split(r"(?m)^(?=## )", text)
        text = parts[0] + "".join(s for s in parts[1:] if any(s.startswith("## " + n) for n in sections))
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    for n in range(5, 0, -1):
        body = re.sub(rf"<(/?)h{n}([ >])", rf"<\1h{n + 1}\2", body)
    body = re.sub(r'<a href="[^"]*">(.*?)</a>', r"\1", body, flags=re.S)
    body = re.sub(r'<img alt="([^"]*)" src="([^"]+)"',
                  lambda m: f'<img alt="{m.group(1)}" src="{(p.parent / m.group(2)).resolve().as_uri()}"', body)
    return f'<div class="file">{html.escape(path)}</div>{body}'


def table(head: list[str], rows: list[list], right_from: int = 1) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f'<td class="{"r" if i >= right_from else ""}">{c}</td>' for i, c in enumerate(r))
                 + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def unseen() -> str:
    a = json.loads((HERE / "unseen/adapt.json").read_text())
    m = json.loads((HERE / "unseen/metrics.json").read_text())
    rows, n_all, orc = [], 0, 0.0
    for cid, c in sorted(a["collections"].items(), key=lambda kv: kv[1]["name"]):
        h = m["collections"][cid]["heldout"]
        n = c["heldout"]
        n_all += n
        orc += c["best_prefix_in_hindsight_heldout"] * n
        f1 = [h["trec"]["f1"], h["refit_v1"]["f1"], h["refit_teacher"]["f1"], c["f1"]["heldout"]["fixed"]]
        cell = [f"<b>{v:.3f}</b>" if v == max(f1) else f"{v:.3f}" for v in f1]
        rows.append([f'{c["name"]} <span class="id">({cid})</span>', n, f'{c["mean_relevant_in_pool_heldout"]:.2f}',
                     cell[0], cell[1], cell[2], f'{cell[3]} ({c["fixed_k"]})', f'{c["best_prefix_in_hindsight_heldout"]:.3f}'])
    p = m["pooled"]["heldout"]
    rows.append(["<b>All collections</b>", n_all, "", f'{p["trec"]["f1"]:.3f}', f'{p["refit_v1"]["f1"]:.3f}',
                 f'<b>{p["refit_teacher"]["f1"]:.3f}</b>', f'{a["heldout_pooled"]["f1"]["fixed"]:.3f}', f"{orc / n_all:.3f}"])
    d = a["heldout_pooled"]["offset - fixed"]
    return ("<p>Held-out F1 of the returned set per collection; bold marks the best policy in each row. The offset is "
            "refitted on 14 labelled questions per collection; the teacher-pretrained head was chosen on 50 validation "
            "questions per collection. "
            f"Refitted offset vs. best fixed length, all collections: +{d['mean']:.3f} F1 "
            f"[{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}].</p>"
            + table(["Collection", "Held-out questions", "Relevant per pool", "No adaptation (TREC)", "Refitted offset",
                     "Teacher head", "Best fixed length (k)", "Upper bound"], rows)
            + '<div class="file">from unseen/adapt.json and unseen/metrics.json</div>')


def depth() -> str:
    d = json.loads((HERE / "depth/depth_replay.json").read_text())["dl19_20"]
    rows = [[f"{k} candidates", f'{v["bm25_recall_at_depth"]:.3f}', f'{v["ettin_ndcg_at_10"]:.3f}',
             f'{v["ettin_mrr_at_10"]:.3f}', f'{100 * v["pool_hit_rate"]:.1f}%', v["pools_without_judged_relevant"]]
            for k, v in d["depths"].items()]
    return ("<p>Reranking more BM25 candidates with the frozen Ettin-400m reranker on TREC DL 2019+2020 "
            f"({d['queries']} queries, cached scores).</p>"
            + table(["BM25 depth", "BM25 recall at depth", "nDCG@10", "MRR@10", "Queries with a relevant candidate",
                     "Pools without a judged relevant"], rows)
            + '<div class="file">from depth/depth_replay.json</div>')


def application() -> str:
    o = json.loads((HERE / "answer_engine/outputs.json").read_text())
    s = o["summary"]
    titles = o.get("titles", {})
    rows = []
    for x in o["heldout"]["help_centre"]:
        got = ", ".join(titles.get(i, i) for i in x["returned"]) or "<i>none: handed to a person</i>"
        rows.append([html.escape(x["q"]), len(x["relevant"]), x["return_count"], got, f'{x["f1"]:.2f}'])
    t, h = s["trec_dl"], s["help_centre"]
    return (f"<p>{html.escape(o['corpus'])}, {o['articles']} articles. Only the offset is refitted, on 14 labelled "
            f"questions. On the 10 held-out questions, mean F1 rises from {t['mean_f1']:.2f} with the TREC DL offset to "
            f"<b>{h['mean_f1']:.2f}</b> with the help-centre offset, which answers {h['answered_correctly']} of "
            f"{h['answerable']} answerable questions correctly.</p>"
            + table(["Held-out question", "Relevant articles", "Returned k", "Returned articles", "F1"], rows, right_from=4)
            + '<div class="file">from answer_engine/outputs.json (help-centre offset)</div>')


def file_index() -> str:
    files = subprocess.run(["git", "ls-files", str(HERE)], capture_output=True, text=True, cwd=HERE).stdout.split()
    files = [str(Path(f).relative_to(HERE.relative_to(HERE.parent))) if f.startswith("results/") else f for f in files]
    rows = [[f"<code>{html.escape(f)}</code>", {".md": "readable table or report", ".json": "numbers for scripts",
             ".py": "script that recomputes its JSON", ".png": "figure", ".pdf": "PDF"}.get(Path(f).suffix, "data")]
            for f in sorted(files)]
    return table(["File", "Kind"], rows, right_from=9)


SECTIONS = [
    ("Overview of results", [lambda: md("README.md")], False),
    ("Part I: bi-encoders vs. cross-encoders (full report)", [lambda: md("part1/REPORT.md")], False),
    ("Part I: architecture vs. supervision", [lambda: md("tables/matched_supervision.md"),
                                               lambda: md("tables/distillation.md"),
                                               lambda: md("tables/distillation_beir.md")], True),
    ("Part II: the locked test on TREC DL 2019–20", [lambda: md("locked_test/locked_results.md"),
                                                    lambda: md("tables/vs_platt.md"),
                                                    lambda: md("tables/fixed_length.md"),
                                                    lambda: md("tables/risk_coverage.md")], True),
    ("Part II: LLM-teacher pretraining across three held-out years", [lambda: md("tables/teacher58.md")], True),
    ("Part II: transfer to 13 unseen BEIR collections", [unseen], True),
    ("Part II: candidate depth", [depth], False),
    ("Part II: the released model", [lambda: md("model/README.md")], False),
    ("Part II: the help-centre answer engine", [application], False),
    ("Appendix A. Design studies", [
        lambda: ("<p>These studies shaped the final design. The paper's Appendix C lists every variant and the evidence "
                 "that decided it. Phase 1 is shown by its pre-registered tests and training diagnostics; its full "
                 "1,200-line log is <code>tables/phase1.md</code>.</p>"),
        lambda: md("tables/phase1.md", sections=["Tests", "Training diagnostics"]),
        lambda: md("tables/phase2_dense.md"), lambda: md("tables/students.md"), lambda: md("tables/crossyear.md"),
        lambda: md("tables/learned_ranking.md"), lambda: md("diversity/plan.md"), lambda: md("diversity/results.md")],
     True),
    ("Appendix B. Every file in this folder", [file_index], False),
]

CSS = """
@page { size: A4; margin: 15mm 14mm 16mm; @bottom-center { content: counter(page); font: 8pt sans-serif; color: #777; } }
@page wide { size: A4 landscape; margin: 12mm 12mm 14mm; }
body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; font-size: 9.6pt; line-height: 1.42; color: #1d1d1f; }
section { break-before: page; } section.wide { page: wide; font-size: 8.6pt; }
h1 { font-size: 17pt; margin: 0 0 6pt; color: #0f4c45; } h2 { font-size: 13pt; margin: 14pt 0 5pt; }
h3 { font-size: 11pt; margin: 11pt 0 4pt; } h4, h5, h6 { font-size: 9.8pt; margin: 9pt 0 3pt; }
p, li { margin: 3pt 0; } code { font-family: Menlo, monospace; font-size: 0.88em; }
pre { background: #f4f5f7; padding: 5pt; white-space: pre-wrap; font-size: 8pt; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 8pt; font-size: 0.86em; break-inside: auto; }
thead { display: table-header-group; } tr { break-inside: avoid; }
th, td { border: 1px solid #d0d2d8; padding: 2.5pt 4pt; vertical-align: top; overflow-wrap: break-word; hyphens: none; }
th { background: #eef1f3; text-align: left; } tr:nth-child(even) td { background: #fafbfc; } td.r { text-align: right; white-space: nowrap; }
img { display: block; max-width: 92%; max-height: 95mm; margin: 6pt auto 2pt; break-inside: avoid; }
.file { font-family: Menlo, monospace; font-size: 7.6pt; color: #6b6f76; margin: 10pt 0 2pt; } .id { color: #777; }
.cover h1 { font-size: 24pt; margin-top: 30mm; } .cover p { font-size: 11pt; } .toc li { margin: 4pt 0; font-size: 10.5pt; }
"""


def main() -> None:
    toc = "".join(f"<li>{html.escape(t)}</li>" for t, _, _ in SECTIONS)
    cover = ('<div class="cover"><h1>DecisionRanker: results</h1><p>Project 16, CS-GY 6913 Web Search Engines, NYU '
             "Tandon, Fall 2026. Mitran Ramesh Kumar and Sanchusri Kavitha Babu.</p><p>Every result of the project in "
             "one document: the summary first, then each experiment's full tables, then the design studies.</p>"
             f'<h2>Contents</h2><ol class="toc">{toc}</ol></div>')
    body = cover + "".join(f'<section class="{"wide" if wide else ""}"><h1>{html.escape(t)}</h1>'
                           + "".join(part() for part in parts) + "</section>" for t, parts, wide in SECTIONS)
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>DecisionRanker results</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "results.html"
        src.write_text(page)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--user-data-dir={tmp}/chrome", "--no-first-run",
                        f"--print-to-pdf={OUT}", src.as_uri()], check=True, capture_output=True)
    print("wrote", OUT, file=sys.stderr)


if __name__ == "__main__":
    main()
