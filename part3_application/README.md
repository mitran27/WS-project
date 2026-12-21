# Part III: the application

A support answer engine for a fictional e-bike help centre that we wrote (56 articles). It loads the released weights from Hugging Face and runs on a CPU. For each question the return count decides the page:
- k = 0 hands the question to a person;
- k = 1 shows one article as the answer;
- k ≥ 2 shows the top k articles in the reranker's order.

Only the calibration offset is refitted for the new domain, on 14 labelled questions.

```bash
python part3_application/run.py              # download the weights, score the help centre, compare with the paper
python part3_application/run.py --serve      # the web page with the live model: http://127.0.0.1:8000
python part3_application/run.py --replay     # the same page from recorded answers (no weights or reranker needed)
python part3_application/screenshots.py      # with the page running: the paper's screenshots (headless Chrome)
```

`run.py` prints the mean F1 on the 10 held-out questions: 0.707 with the released TREC DL offset and 0.819 with the help-centre offset. It also checks that all 20 decisions match `paper/results/answer_engine/outputs.json`.

Replay mode serves `src/decisionranker/app/replay.json`, the live model's exact responses to the 24 labelled questions. The page marks itself as a replay and answers only those questions. The screenshots in the paper (`paper/figs/app-*.png`) were taken from the live model.

The code is in [`src/decisionranker/app`](../src/decisionranker/app): `answer_engine.py` (scoring and the decision), `server.py` (the page, standard library only) and `helpcentre.json` (the articles and labelled questions).
