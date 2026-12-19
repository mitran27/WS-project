# Transfer notes: Project 16 (DecisionRanker), 19 Dec 2026

These notes hand the work to the next agent. Read them in full before changing anything. Branch `temptransfer` holds:
- the tested state of `main` and `final`, commit `5aa1b3c`;
- the unfinished Flask search page;
- `reply.md`, a proposal written by another agent.

## 1. Project and deadline

- **Course:** NYU Tandon CS-GY 6913 Web Search Engines, Prof. Torsten Suel. Project 16, by Mitran Ramesh Kumar and Sanchusri Kavitha Babu. Use they/them for both.
- **Deliverables:**
  - the code;
  - a paper of about 15 pages in 11pt (it is now 29 pages, including appendices).
  - The handout asks the paper to cover what we did, how we did it, other solutions we chose not to use, and the results. Nothing else is expected (no demo, no slides).
  - The project is 30% of the grade. The goal is good marks, not state of the art.
- **Submission:** Mitran uploads to Brightspace on **Monday 21 Dec 2026, at night**. The final exam is the same day.
- **AI disclosure:** the course forbids AI-generated code, results or text unless clearly disclosed. The paper and the README already disclose the use of Claude Code. Keep that true for anything you add.
- **Paper story:**
  - Part I is the course's bi-encoder vs cross-encoder study (the baseline).
  - Part II is **DecisionRanker v1**: a frozen Ettin-400m cross-encoder reranker (`cross-encoder/ettin-reranker-400m-v1`, revision `5dca362`) plus a trained candidate-attention head of 51.4M parameters.
  - The head turns reranker scores into calibrated probabilities and a decision: return the top k, where k (0 to 10) maximises the exact expected F1, and k = 0 abstains.

## 2. Branches and where things are

| Branch | State |
|---|---|
| `main` = `final` = `5aa1b3c` | The full working branch that graders see. Every check passed (Section 5). Mitran: "they have to see main fullworking branch". |
| `temptransfer` (this branch) | `5aa1b3c`, plus the unfinished Flask page, `reply.md` and this file. Not checked yet; do not merge into `main` until Section 4 passes. |
| `feature/experiments`, `feature/baseline`, `release/1.0.0` | Research history and the Part I release; leave them alone. |

The remote is `https://github.com/mitran27/WS-project.git`, and the repo is **private**. Graders will need an invite or a public repo, which is Mitran's call. Before going public, scan all five branches for secrets.

Hugging Face: `Mitrannyu/decisionranker` is **public**. It holds v1 at the root and the v2 development head in `v2-dev/`, and its card was last updated for the diversify switch.

Repo layout:
- `README.md`, `main.py` (use: ask / evaluate / check / serve / baseline), `train.py`, `pyproject.toml`;
- `paper/`:
  - `main.tex` and `main.pdf`;
  - `SOURCES.md`, which maps every number in the paper to its file and command;
  - `results/`, the evidence;
  - `figs/`;
- `src/decisionranker/`: the model in `model.py`; `heads/`, `core/`, `pipeline/`, `teachers/`, `students/`, `data/`, `app/`;
- `src/baseline/` (Part I).

Git-ignored locally:
- `work/`: caches and features;
- `data/`: course data and external collections;
- `checkpoints/decisionranker/`: the weights, also on HF;
- `archive/`.

## 3. Standing rules (Mitran's; all still apply)

**Compute**
- **Never use the Mac GPU (MPS).** Local work is CPU only. GPU work goes to Kaggle, Shadeform or Modal; the NYU cluster is no longer used. Paid GPU runs need Mitran's OK first.
- **No test files.** Check changes with quick one-off runs (`python - <<EOF ...`) and do not commit test scripts.
- **"Nothing is optional":** any accuracy or speed improvement must be tested, and kept only if validation improves.
- Make zips with `zip -0`.

**Data and secrets**
- **MS MARCO text is never published** (no passage text in git, the paper or HF). Showing it on the local page is fine.
- **Never print keys or tokens.** Keys are in `~/.openrouter_key`, `~/.shadeform_key`, the repo-root `keys` file and `kaggletoken` (both git-ignored). Read the HF token only inside a command:
  `HF_TOKEN="$(grep -o 'hf_[A-Za-z0-9]\{20,\}' keys | head -1)" ...`.
- Mitran's email address is private; never send it to an external service. Do not bypass GitHub secret scanning.

**Git**
- Commit as `git -c user.name="Mitran R" -c user.email="62206653+mitran27@users.noreply.github.com" commit ...`, with **no** Co-Authored-By trailer.
- Push only when Mitran asks. When `main` is updated, push `final` and `final:main` together.
- Ask before creating a GitHub release.
- `reply.md` was untracked on `final` on purpose; it is committed only on this branch, at Mitran's request.

**Design**
- Rerankers are frozen backbones, and the ranking is always the raw reranker score. The head changes probabilities and decisions only.
- LLM teachers (Laya, Jev, Gemini, rerankers) teach decision behaviour only, never relevance.
- **Nothing trains on or selects with DL19/20.** The locked test has been used. Post-hoc analyses that select nothing are allowed.
- DecisionRanker v1 stays the headline model.
- **Never claim the head beats the offset baseline:** they tie on the test. The stance is decision gains over Platt scaling (Section 5.6 of the paper).

**Working**
- Look at a file before deleting or overwriting it.
- When asking Mitran to approve something, end the message with the question in its own paragraph.

**Commands**
- Python: `PYTHONPATH=src .venv/bin/python` (never `-I`).
- Lint: `uvx pyflakes <files>`. Two warnings are known and were already there: `sys` unused in `model.py`, `np` unused in `cli.py`.
- Paper: `cd paper && tectonic main.tex`, then check it for overfull boxes, the page count, and that Who Did What still starts on p19.
- Install Flask: `uv pip install --python .venv/bin/python "flask>=3.0"` (it is the `app` extra in `pyproject.toml`).

## 4. Work in progress on this branch: the Flask search page

Mitran asked for "a webpage in flask, use that as example and search few domains", served on localhost on this Mac. The page should show that it runs on localhost.

### What is written (not run yet)

- `src/decisionranker/app/domains.py`: the five collections.

  | Key | Collection | Candidates | Offset | Labelled queries |
  |---|---|---|---|---|
  | help | Quillfoot help centre (fictional, 56 articles we wrote) | all 56 | refitted on its 14 calibration questions (4.8098) | 14 calibration + 10 held-out (ours) |
  | web | course corpus (MS MARCO passages, `work/index`, `data/collection_subset.tsv`) | BM25 top 100 | released TREC DL offset 2.5140 only | 4 unlabelled examples |
  | science | SciFact (5,183 abstracts) | BM25 top 30 | refitted on 14 *train* queries | 6 test examples |
  | health | NFCorpus (3,633 articles) | BM25 top 30 | refitted on 14 *dev* queries | 6 test examples |
  | finance | FiQA (57,638 posts) | BM25 top 30 | refitted on 14 test queries | 6 *other* test examples |

  - The BEIR collections use the baseline study's BM25 indexes and corpus files (`work/baseline/<name>/bm25_index`, `collection.tsv`), with BEIR's queries and judgments in `data/external/beir/<name>/`.
  - Queries are sampled with `random.Random(13)`, and calibration and examples never overlap.
  - Relevant means grade ≥ 1; a document BEIR does not list counts as not relevant.
  - **Depth 30 was chosen for speed:** a new question with 30 BEIR documents (about 250 words each) takes 16–17 s on the M5 CPU; 50 documents take 20–29 s.
  - Calibration pools are cached in `work/search_app/<key>/calibration.npz`. `record()` writes the fitted offsets to `paper/results/search_app/offsets.json`, merging with the existing entries.
  - A collection whose files are missing is listed as unavailable.
- `src/decisionranker/app/web.py`: the Flask app.
  - It provides `Engine`, `create_app` and `main`.
  - Its API is `GET /api/search?domain=&q=&offset=domain|released&diversify=0|1`. It returns 400 for an empty query or one over 300 characters, 404 for an unknown collection, 503 for an unavailable one, and 500 with the message on errors.
  - One lock serialises the model, and each collection keeps an LRU cache of 64 new questions.
  - Its startup line prints `http://localhost:<port>`.
- `src/decisionranker/app/templates/search.html`, `static/search.css`, `static/search.js`.
  - The page is ported from the old single-file page in `app/server.py`.
  - It has collection tabs (unavailable ones are disabled), example chips, a calibration-question list, the offset and diversify switches, the decision signals, the expected-F1 chart, a box with the labels and F1, and a badge showing `localhost:<port>`.
  - `node --check` passes on the JavaScript.
- `main.py serve` now starts the Flask app (`decisionranker.app.web.main`), with options `--host`, `--port` (default 8000) and `--domains help,web,...`.
- `pyproject.toml` gains the `app` extra (`flask`, `pyarrow`) and package data for the templates and static files.

### Calibration caches (computed on this Mac, 19 Dec)

Pools were scored with `PYTHONPATH=src .venv/bin/python <prep script>`, which calls `d.load()` and `d.calibration_pools(model)` for each BEIR collection.
- **science:** done. 13 of 14 queries have their relevant abstract in the top 30.
- **health:** done. Relevant articles in the top 30 per query: [3, 0, 8, 7, 10, 0, 0, 1, 2, 0, 5, 26, 1, 2].
- **finance:** done. Relevant posts in the top 30 per query: [2, 3, 3, 0, 2, 2, 0, 1, 2, 0, 0, 1, 2, 1].
- On another machine, or if a cache is missing, the first `main.py serve` scores it (about 4 minutes per collection).

The offsets themselves have **not** been fitted yet; that happens at the first start.

### Next steps (in order), each with its check

1. **Stop the old server first.** Port 8000 may still be held by the old stdlib server (`app/server.py`, started by the previous session; find it with `lsof -nP -iTCP:8000 -sTCP:LISTEN`). Ask Mitran before killing it, or use `--port 8001`.
2. Start the new server: `.venv/bin/python main.py serve` (or `--port 8001`). The first start fits the offsets and writes `paper/results/search_app/offsets.json`. Record the four fitted offsets.
3. **Exactness check.** The help centre must reproduce `paper/results/answer_engine/outputs.json` on all 20 held-out decisions: 10 questions × 2 offsets, with `help_centre` ↔ `offset=domain` and `trec_dl` ↔ `offset=released`. Compare `k`, answerability, expected F1, F1, the F1 curve, the order of the first 10 results and `returned`. One-off check, run from the repo root:
   ```python
   import json, urllib.request, urllib.parse
   o = json.load(open("paper/results/answer_engine/outputs.json")); ok = n = 0
   for name, rows in o["heldout"].items():
       which = "domain" if name == "help_centre" else "released"
       for x in rows:
           a = json.load(urllib.request.urlopen("http://127.0.0.1:8000/api/search?" + urllib.parse.urlencode(
               dict(domain="help", q=x["q"], offset=which)), timeout=600)); d = a["decision"]
           ok += (d["k"] == x["return_count"] and abs(d["answerability"] - x["answerability"]) < 1e-12
                  and abs(d["expected_f1"] - x["expected_f1"]) < 1e-12 and abs(a["gold"]["f1"] - x["f1"]) < 1e-12
                  and d["returned"] == x["returned"]); n += 1
   print(ok, "/", n)      # must be 20 / 20
   ```
   The old stdlib page passed this test (20/20) on 19 Dec.
4. **Test every collection through the API.**
   - Run one held-out example per BEIR collection, an unknown collection (404), an empty query (400) and a query over 300 characters (400).
   - Toggle diversify on `web` with "how much does a dental implant cost": the old page swapped 7528970 out for 6219539, and expected F1 went 0.558 → 0.552.
   - Run `--domains help` to check that the other collections show as unavailable and that `offsets.json` keeps their entries.
5. **Screenshots** with headless Chrome:
   ```bash
   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --hide-scrollbars \
     --window-size=1280,1600 --virtual-time-budget=10000 --screenshot=/tmp/x.png "http://127.0.0.1:8000/?domain=science&q=..."
   ```
   - Check every tab.
   - Check phone width with 400 px iframes inside a local HTML file; Chrome has a minimum window width, so a narrow window won't work.
   - Keep screenshots out of git: they contain corpus text.
6. **After the checks pass:**
   - delete `src/decisionranker/app/server.py` (the old stdlib page; nothing imports it any more);
   - update `README.md` (Setup: `uv sync --extra baseline --extra app`; replace the "To try it in a browser" paragraph with the five collections, their offsets and timings, and the data each one needs);
   - fix `paper/SOURCES.md` row 40, which still says "`server.py` docstring", and add a row for `offsets.json`.
7. **Ask Mitran** whether the paper should mention the extra collections, for example one sentence in Appendix D giving the per-collection offsets. That would support the paper's claim that every application needs its own offset. Keep any addition factual: it is a demo with 14 queries per collection, not an evaluation. Then rebuild the PDF and check the layout.
8. **With Mitran's OK:**
   - commit on `final`, then push `final` and `final:main`;
   - rebuild the submission package (Section 6);
   - upload the HF card only if it changed.

## 5. What is finished and verified on `main` (5aa1b3c)

**Model outputs** (`DecisionRanker.decide` / `predict`):
- ranking, `p_relevant`, answerability, expected_count, return_count, abstain, returned, expected_f1;
- `expected_f1_by_k`;
- `answer_margin`: the best non-empty expected F1 minus that of abstaining. This is Figure 4's signal: AURC 0.356, against 0.545 for answerability;
- `near_duplicates` (given texts): TF-IDF cosine > 0.8, flagged and never removed. Against NIST's classes: recall 0.96–1.00, precision 0.82–0.90;
- `diversify=True` (off by default): rule D, τ = 0.1, k unchanged. `returned` and `expected_f1` then describe the new list, and `diversified` lists what was removed and added. CLI: `main.py ask --diversify "..."`.

**Diversity study** (`core/diversity_study.py`, plan committed before the run in c0f57f1; DL21–23, 211 queries, held-out-year J58 predictions; results in `paper/results/diversity/results.{json,md}`):
- The learned pairwise head (E − A) gained +0.114 [0.057, 0.180] distinct relevant classes, but F1 fell 0.0058 and nDCG@10 fell 0.0059 against a guard of 0.005. **The plan's rule FAILED.**
- The simple replace rule D − A gained +0.113 for −0.0042 F1.
- Arm P (rule D with NIST's own classes, i.e. a perfect detector): +0.112 [0.055, 0.180] for −0.0045 F1. So **no duplicate detector can pass the guards**, whatever its quality, and a GPU cannot change that.
- Why: in returned lists, repeats are relevant 56% of the time and their replacements only 32%.
- The paper reports this in Sections 5.8 and 5.9, Appendix E and Table 11 (row P).

**Other checks that passed:**
- Web page (old stdlib): 20/20 held-out decisions; new questions take about 3 s (help centre) and about 9 s (web, 100 passages).
- A fresh clone of `main` plus the model zip starts the page in about 5 minutes.
- The paper builds at 29 pages with no overfull boxes.
- The secret scan of the submission files found nothing.

**Key numbers for the paper** (every one sourced in `paper/SOURCES.md`):
- Decision gains of v1 over Platt on DL19/20: count MAE −5.33 [−6.91, −3.70], F1 +0.183 [0.135, 0.237], passage Brier −0.059, answerability Brier −0.079.
- Help-centre offset refit 2.51 → 4.81; held-out F1 0.71 → 0.82, with one wrong answer (Garmin).
- Cross-year: only the teacher-mixture-pretrained body passes (−1.48 MAE vs the year-fitted offset).

## 6. Submission package (Mitran uploads on Monday)

`work/submission/` (git-ignored) holds three files, all rebuilt from `5aa1b3c`:
- `Project16_Report.pdf`: a copy of `paper/main.pdf`;
- `Project16_Code.zip`: `git archive --format=zip -0 -o work/submission/Project16_Code.zip final`;
- `Project16_DecisionRanker_model.zip`: `checkpoints/decisionranker/{head.pt, model.json, README.md}`. Refresh only the README with `zip -0 -q work/submission/Project16_DecisionRanker_model.zip checkpoints/decisionranker/README.md`.

After any rebuild:
- scan the unzipped files and `pdftotext` of the report for `hf_`, `sk-or-v1-`, `ghp_`, private keys and Mitran's NetID or email;
- check that `reply.md`, `TRANSFER.md` and any MS MARCO text are not in the code zip. `git archive final` excludes both notes as long as they stay off `final`.

Keep the three model-card copies in sync: `work/hf/decisionranker/README.md` (the HF card), `paper/results/model/README.md` and `checkpoints/decisionranker/README.md`. Upload the HF card with:
```bash
HF_TOKEN="$(grep -o 'hf_[A-Za-z0-9]\{20,\}' keys | head -1)" .venv/bin/python -c "
import os; from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj='work/hf/decisionranker/README.md',
  path_in_repo='README.md', repo_id='Mitrannyu/decisionranker', commit_message='Card update')"
```

## 7. Open items waiting for Mitran

1. **Who Did What:** the paper's draft says Sanchusri led Part I and Mitran led Part II and our own encoders. Mitran must confirm it; Sanchusri was ill, and Mitran asked Claude to split the work.
2. **GitHub access for graders:** make the repo public (scan all five branches first) or invite the graders.
3. **The Flask page:** finish Section 4, then decide about the paper sentence.
4. **The "Quillfoot Help" name:** Mitran asked "why quillfoot?". It is a made-up e-bike company so that the articles and labels are ours, no real brand is copied, and no MS MARCO text is needed for Figure 5. Renaming it everywhere would take about 30 minutes of CPU (regenerate `outputs.json` and Figure 5). No decision yet.
5. **Brightspace upload:** Monday night, done by Mitran.

## 8. `reply.md` (another agent's "DecisionRanker v3" proposal): status of each idea

| Proposal | Status |
|---|---|
| Diversity / novelty head | Done as a pre-registered study. The head failed its rule, and a perfect detector would fail too. Shipped as the off-by-default `diversify` switch plus repeat flags. |
| Decision visible to callers (margin, E[F1] by k) | Done: `answer_margin`, `expected_f1_by_k`. |
| Stop earlier when results repeat (E_stop) | Tested in the same study: +0.139 distinct, −0.0118 F1. Not kept. |
| Adaptive retrieval / "search deeper" (score 20, expand to 100 when unsure) | Not run. It needs the per-year heads retrained on GPU (about 15–20 min; about $1–2 on Modal H100, or a free Kaggle T4). Mitran offered $30 of Modal; no run approved yet. |
| Evidence sufficiency / subtopic diversity (α-nDCG) | Not possible: there are no sufficiency or subtopic labels. Listed as future work in the paper. LLM-made labels would mean a new plan and a weaker result. |
| Jev / Gemini distillation | Done earlier: the teacher studies in Sections 5.7–5.8 and the cross-year study. Their answers are cached under `work/teachers/`. The OpenRouter key's limit is spent. |
| Graded ranking, cost-aware policy | Not done. The six core outputs were chosen on 10 Dec ("six core outputs ALONE"), and the decision menu was removed. |

## 9. Compute and accounts (no secrets here)

- **Shadeform:** about $4.54 left; all instances deleted. The key is line 2 of `keys`, also in `~/.shadeform_key`; the SSH key is `~/.ssh/shadeform`.
- **Modal:** $30 offered by Mitran; no key set up in this repo.
- **Kaggle:** accounts `mitranramesh2te` (default CLI login, `.venv-kaggle/bin/kaggle`) and `sanchukb` (token in `kaggletoken`), each 30 GPU h a week with 2 sessions. Other Kaggle logins on the Mac belong to other people: don't use them.
- **OpenRouter:** the $20 key limit is fully spent.
- **NYU cluster:** no longer used.

## 10. Local state at handoff (this Mac)

- **Old stdlib server** on 127.0.0.1:8000, started by the previous session from `app/server.py`. Its page has the help-centre and web-passages modes.
- **Caches:**
  - `work/answer_engine/scores.npz` (help-centre labelled questions);
  - `work/search_app/{science,health,finance}/calibration.npz`;
  - `work/t58/` (J58 predictions and `dev3.pt`);
  - `work/trecdl/neardupes.txt` (NIST classes; contains MS MARCO text, so never print or commit it);
  - `work/features/ettin-reranker-400m-v1-L512/` (DL19–23 and other pools).
- **Weights:** `checkpoints/decisionranker/` (v1) and `checkpoints/decisionranker-v2/`. Get them on another machine with `hf download Mitrannyu/decisionranker --local-dir checkpoints/decisionranker --exclude "v2-dev/*"`.
