# Part II application: the DecisionRanker answer engine

A support answer engine for a fictional e-bike help centre that we wrote (56 articles). It loads the released weights from Hugging Face and runs on a CPU. For each question the return count decides the page:
- k = 0 hands the question to a person;
- k = 1 shows one article as the answer;
- k ≥ 2 shows the top k articles in the reranker's order.

Only the calibration offset is refitted for the new domain, on 14 labelled questions.

```bash
python inference/run.py              # download the weights, score the help centre, compare with the paper
python inference/run.py --serve      # the web page with the live model: http://127.0.0.1:8000
python inference/run.py --replay     # the same page from recorded answers (no weights or reranker needed)
python inference/screenshots.py      # with the page running: the five screenshots below (headless Chrome)
```

`run.py` prints the mean F1 on the 10 held-out questions: 0.707 with the released TREC DL offset and 0.819 with the help-centre offset. It also checks that all 20 decisions match `results/answer_engine/outputs.json`.

Replay mode serves `inference/decisionranker/app/replay.json`, the live model's exact responses to the 24 labelled questions. The page marks itself as a replay and answers only those questions. The screenshots below (also `paper/figs/app-*.png` in the paper) were taken from the live model.

The code is in [`inference/decisionranker/app`](../inference/decisionranker/app): `answer_engine.py` (scoring and the decision), `server.py` (the page, standard library only) and `helpcentre.json` (the articles and labelled questions).

## Screenshots

Five held-out questions from four different collections, each answered exactly right (F1 1.0). The page shows how many results DecisionRanker returns, why it stopped there, and how fixed top-1 and top-5 lists would have scored. The search box covers the help centre, SciFact (science), NFCorpus (health) and FiQA (finance); `python main.py serve` starts it with all four collections.

### Help centre: an error code (one article returned)
"what does error E05 mean": the one article labelled relevant is returned.

![Help-centre question answered with one article](screenshots/app-bike.png)

### Science, SciFact (one result returned)
"There is an inverse relationship between hip fractures and statin use."

![SciFact claim answered with one study](screenshots/app-science.png)

### Health, NFCorpus (three results returned)
"Are Dental X-Rays Safe?"

![NFCorpus question answered with three articles](screenshots/app-health.png)

### Finance, FiQA (one result returned)
"How do I notify the IRS of a new member to an LLC?"

![FiQA question answered with one answer](screenshots/app-finance.png)

### No answer in the collection (handed to a person)
"does the bike come with a helmet": no article answers it, so none is shown and the page suggests asking a person.

![Help-centre question with no answer, handed off](screenshots/app-noanswer.png)

With the page running, `python inference/screenshots.py` takes the same five pages with headless Chrome (without the browser frame shown above).
