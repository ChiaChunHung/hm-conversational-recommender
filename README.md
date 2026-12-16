# DSO585 — H&M Conversational Recommender System

A shopping assistant you can talk to. A large language model (Claude Haiku 5.5) understands
what the customer asks for, and a two-stage recommendation engine (candidate recall + LightGBM
ranking) built on H&M's real transactions decides which products to show. Every product, price
and number in a reply comes from the engine and is checked before it reaches the customer.

Data: Kaggle "H&M Personalized Fashion Recommendations" (105,542 products, 31.8 million
transactions, 2018-09-20 to 2020-09-22). The assistant always replies in English.

## Quick start

After installing the packages and placing the data (the next two sections):

```bash
python main.py setup                  # build everything from the raw CSVs; finished steps are skipped
python main.py check                  # all automated checks that need no API key, with a summary
cp .env.example .env                  # then put your ANTHROPIC_API_KEY in .env (never committed)
python main.py chat --customer demo   # talk to the assistant as a returning customer
python main.py chat                   # ... or as a first-time visitor
streamlit run app.py -- --member      # the same assistant in a web chat (drop --member for a visitor)
```

Try, for example: *"Find me a dress under 30 euros for an outdoor wedding"*, then *"white ones
instead"*, *"something similar to the second one"*, *"tell me more about the first one"*.
Add `-q` to hide the step-by-step log under each reply.

## How a conversation turn works

```
customer message
  │
  ▼  ① understand   (LLM, strict JSON schema)   what this sentence changes: intent, category, colour, budget …
  ▼  ② update state (program)                    "white instead" changes only the colour; earlier criteria stay
  ▼  ③ decide       (program rules)              ask a follow-up question, or which engine to call
  ▼  ④ engine       (program)
  │     ├─ recommend.py    personalised top 12: recall from 4 sources → filters → LightGBM ranking
  │     ├─ semantic.py     descriptions ("for an outdoor wedding") → products closest in meaning
  │     └─ query_tools.py  product names, item details and other colours
  ▼  ⑤ reply        (LLM) → fact_checker.py → product cards rendered by the program
```

The split follows one rule: **the LLM does language, the program does numbers.** Whether to ask a
follow-up question and which engine to call are fixed rules, so they can be tested without an
LLM. Product names, prices and ranks on the cards are filled in by the program. The LLM refers
to products only as `[[item:ID]]`, and every number it writes (rank, days, units sold,
percentages) must match the evidence the engine returned for that product; otherwise the reply
is fixed automatically, rewritten once, or has the offending sentence removed.

## Requirements

- Python 3.12 or later. `numpy` 2.5 and `scipy` 1.18 in `requirements.txt` need 3.12 (`pandas` and
  `streamlit` need 3.11), so `pip install` fails on older versions. Tested on Python 3.12.0, macOS.
- Packages in `requirements.txt`. What they are for:
  - `duckdb`, `pandas`, `numpy`, `scipy`: data layer
  - `implicit`: ALS in candidate recall
  - `lightgbm` (ranking model), `xgboost` and `catboost` (ranking comparison only); on macOS,
    LightGBM needs `brew install libomp`
  - `sentence-transformers`: product text vectors for semantic search (it also installs
    `transformers`, which loads the CLIP model for the optional photo search)
  - `anthropic`: the conversation layer calls Claude
  - `matplotlib`, `ipykernel`: the exploration notebook
  - `streamlit`: the web chat (`app.py`)
  - `pillow`: product photos on the web chat cards; `transformers`: used by
    `sentence-transformers` and by the optional photo search. Both are pinned to the tested versions.

Install into a virtual environment, not the global Python:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Every new terminal needs `source .venv/bin/activate` first (VS Code terminals do it for you).

## Data

**The data lives outside this repo.** The raw files are 3.7 GB, over GitHub's 100 MB file limit,
and the Kaggle competition data may not be redistributed.

Download `articles.csv`, `customers.csv` and `transactions_train.csv` from
<https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data>. You need
a Kaggle account, and you must accept the competition rules on that page ("Join Competition")
before the files can be downloaded. Lay them out like this:

```
DSO585/                 ← any name
├── data/               ← the three CSVs, next to the repo
└── <cloned repo>/      ← main.py is here
```

```bash
mkdir DSO585 && cd DSO585
git clone https://github.com/ChiaChunHung/hm-conversational-recommender.git
mkdir data          # put the three CSVs here
cd hm-conversational-recommender
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py setup
```

Keeping the data outside means git cannot see it, so it can never be pushed by mistake, and
`git clean -xdf` cannot delete it. The programs check on start-up and stop with instructions if
a file is missing or in the wrong place.

**Product photos (optional: web chat cards and photo search).** The web chat shows each product's photo on its
card. The photos are not part of the three CSVs: download the `images` folder separately from the
same Kaggle page (a large archive, about 29 GB) and put it in `data/` as it comes, one folder per
first three digits of the article id:

```
data/images/010/0108775015.jpg      ← data/images/<first 3 digits>/<article_id>.jpg
```

Apart from the cards, the photos are used by the photo search below. Recommendations and the
other evaluations are the same without them. If the folder is missing, or a product has no photo
(442 of the 105,542 products), the card shows a "No photo" box of the same size. Like the
rest of the data, the photos are never committed.

**H&M logo (optional: web chat header).** The logo is H&M's trademark, so it is not in the repo.
To show it, save the SVG from Wikimedia Commons
(<https://commons.wikimedia.org/wiki/File:H%26M-Logo.svg>) as `data/brand/H&M-Logo.svg`. Without
it the header shows the letters "H&M" in red; nothing else changes. The web chat's colours and
fonts are in `.streamlit/config.toml`.

**Photo search (optional).** Product descriptions mostly cover fabric and cut, so styles such as
"minimalist", "vintage" or "floral" are often missing from the text but visible in the photo.
`semantic.py` therefore also turns each product photo into a vector with
[FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip) (`patrickjohncyh/fashion-clip`,
a CLIP model fine-tuned on fashion products; about 600 MB, downloaded to `~/.cache/huggingface`
the first time). Build the vectors with `python semantic.py build-images` (about 5 minutes on an
M4 Pro), or let `python main.py setup` do it as its optional step 7. They are stored outside the
repo in `data/semantic/patrickjohncyh__fashion-clip__images.parquet` (105,100 products, about
200 MB). `semantic_search` has three modes:

- `text`: compares the query with the product text (the original method)
- `image`: compares the query with the product photos; products without a photo cannot appear
- `hybrid`: ranks the products both ways and merges the two rankings with Reciprocal Rank Fusion
  (each product scores 1/(60 + text rank) + 1/(60 + photo rank), so products ranked high by both
  come first)

The assistant uses `hybrid` (see the results below). If `data/images/`, the photo vectors or the
FashionCLIP model are missing, it switches to `text` and prints one line saying why; nothing else
changes. Try a mode by hand with `python semantic.py search "..." --mode image`.

## What `setup` builds

`python main.py setup` runs seven steps in order. Each runs in its own process and prints the
command, so any step can be rerun by hand. If a step fails, setup stops; run it again after the
fix and it continues from that step.

| Step | Output (in `../data/`) |
|---|---|
| 1. CSV → Parquet | `parquet/` |
| 2. Candidate pool for the training week (2020-09-09) | `candidates/` |
| 3. Ranking model | `serving/model.txt` |
| 4. Serving tables, "today" = 2020-09-23 (used in conversation) | `serving/serve_2020-09-23.duckdb` |
| 5. Tables for the consistency check (2020-09-09) | `serving/serve_2020-09-09.duckdb` |
| 6. Product text vectors (downloads the embedding model the first time) | `semantic/` |
| 7. Optional: product photo vectors (downloads FashionCLIP, about 600 MB, the first time). Skipped when `data/images/` is missing | `semantic/` |

Setup only checks whether the files exist, not whether they are up to date. After changing the
price rules in `recommend.py` or `filters.py`, rebuild with `python recommend.py build`;
`recommend()` stops with a message if its tables do not match the code.

## Project structure

| File | What it does |
|---|---|
| `main.py` | Entry point. Only dispatches commands: `setup`, `check`, `chat`, `build` |
| `dataset.py` | Shared data layer: paths, column types, date boundaries, DuckDB connection |
| `prepare.py` | CSV → Parquet |
| `evaluate.py` | Offline evaluation: MAP@12, answer sheet, recall hit rate, baselines B0 / B1. `python evaluate.py` prints B0 and B1 on the hold-out week |
| `recall.py` | Stage 1, candidate recall from four sources (repurchase, segment best-sellers, co-purchase, ALS) |
| `recall_cv.py` | Four-fold cross-validation of recall settings, recall–budget curves |
| `recall_checks.py` | Recall checks: data leakage test, ALS reproducibility |
| `ranking_compare.py` | Stage 2 comparison: LightGBM / XGBoost / CatBoost and rank fusion, four-week rolling validation |
| `ranking.py` | Notes only: why recall is designed for ranking, and what ranking should not do |
| `recommend.py` | `recommend(customer, criteria)`: top 12 for one customer with reasons. `demo` to try, `check` for consistency with offline evaluation and latency |
| `filters.py` | The shared criteria form (department, category, colour, excluded colours, `price_max` in EUR, price band) and the price rule, used by all tools |
| `query_tools.py` | `search_catalog` (criteria + product-name keywords) and `get_item_details` (details and other colours) |
| `semantic.py` | `semantic_search`: products closest in meaning to a description, by product text, photo, or both |
| `eval_semantic.py` | Semantic search acceptance test: relevance on occasion queries |
| `app.py` | Web chat (Streamlit): `streamlit run app.py`, add `-- --member` to chat as a returning customer |
| `agent.py` | Conversation layer: dialogue state, follow-up policy, engine calls, replies. Spec and acceptance criteria in `docs/agent_spec.md` |
| `fact_checker.py` | Checks every reply: product IDs, numbers, "best-selling", trends, price bands and style claims must have evidence. Also computes the hallucination rate |
| `fact_checker_checks.py` | Automated checks for the fact checker (no data or API key needed) |
| `eval/` | Conversation test sets: `routing_cases.jsonl` (60 sentences used during development), `routing_holdout.jsonl` (40 held-out sentences never used to tune the prompts), `bdd_cases.json` (behaviour criteria), `scenarios.json` (14 multi-turn scripts); all in English. Also `semantic_labels.csv`, our relevance labels for the semantic search evaluation |
| `eval_simulated.py` | Simulated-customer evaluation: does the conversation make recommendations more accurate (B3 vs B2 vs B2+); results in `docs/simulated_dialogue_eval.md` |
| `eda.ipynb` | Data exploration behind the modelling decisions |

Code comments and module docstrings are in Traditional Chinese; the README, the assistant and
its test sets are in English. The longest explanation in the code is the
docstring of `recall.py` (glossary of metrics, open problems).

## Running the parts on their own

```bash
python recommend.py demo CUSTOMER_ID --where '{"product_type": "Dress", "price_max": 30}'
python semantic.py search "elegant midi dress in chiffon" --where '{"price_band": "low"}'
python semantic.py search "floral summer dress" --mode text     # text only; the default is hybrid
python query_tools.py search --where '{"product_type": "Sweater", "colour": "Red"}'
python query_tools.py details 0706016001

python agent.py once "Find me a dress under 30 euros" --customer demo
python agent.py selftest                                  # no API key needed
python agent.py eval-routing --cases routing_holdout.jsonl
python agent.py bdd                                       # behaviour criteria, 3 runs each
python agent.py scenarios                                 # multi-turn transcripts for manual review
```

Evaluation outputs are written to `../data/agent_eval/`.

## Results

Offline recommendation quality (hold-out week 2020-09-16 to 09-22, 68,984 customers, MAP@12):

| Model | MAP@12 |
|---|---|
| B0: store-wide best-sellers, last 14 days | 0.00710 |
| B1: best-sellers by segment (age band × index group, e.g. Ladieswear, Divided) | 0.00927 |
| Two-stage engine, LightGBM (served) | 0.03248 |
| Two-stage engine, rank fusion of three models | 0.03246 |

Target was ≥ 0.025. `recommend()` reproduces the offline pipeline exactly (300 customers, zero
differences) and answers in under 0.05 s at p95.

Conversation (Claude Haiku 5.5, rerun on 2026-12-15 with the current code and `hybrid` search):

| Measure | 60 development sentences | 40 held-out sentences | Target |
|---|---|---|---|
| Routing accuracy: the right action (recommend, search, follow-up question …) | 98.3% | 95% | ≥ 90% |
| Criteria F1: category, colour, budget … extracted correctly | 0.937 | 0.913 | ≥ 0.85 (KPI: ≥ 0.90) |
| Response time, p95 (two LLM calls + engine) | 3.5 s | 3.7 s | ≤ 5 s |
| Replies sent with a fact-check violation | 0 | 0 | 0 |
| First drafts with a wrong number or claim, before checking | 17% | 13% | — |

The held-out sentences were never used to tune the prompts. Criteria F1 has two targets in the
proposal, 0.85 to accept the dialogue layer and 0.90 as the project KPI; both sets meet both,
the held-out set by a small margin.

The two held-out misses: "Baby clothes in organic cotton" now gets a follow-up question ("what kind
of item?") instead of a description search, because a description without a product type is
asked about first (added on 12-14 so that results do not mix unrelated items); and "What colours
does the Mariette blazer come in?" was read as a question about a product already on screen, and
none was. Before that change (12-12) the held-out routing was 100%, criteria F1 0.903, p95 4.2 s.

Behaviour criteria (`bdd`, 17 multi-turn cases such as "no black", "long sleeves instead",
"similar to the second one", "cheaper"; each run 3 times and all 3 must pass): 17 of 17 pass.

The first-draft row is why the fact checker exists: 13–17% of LLM drafts in this run (5–15% on
12-12) state a rank, sales figure or trend that the evidence does not support, and earlier runs
found another 10–13% that mention fabric or fit without a product description to back it. All of
these are fixed, rewritten or removed before the reply is shown. An evaluation run of 40 sentences costs about US$0.02.

Semantic search: share of the top 12 results judged relevant on 20 occasion queries ("for a
wedding", "for camping"), each asked as the raw sentence and as the LLM's rewrite into English
product language (`python eval_semantic.py score --mode all`). As before, each (occasion, product)
pair was labelled by an independent agent that saw only the occasion and the product text, not
the mode or the query; photo and hybrid results were labelled on 2026-12-14.

| Mode | Raw sentence | Rewritten (what the assistant sends) |
|---|---|---|
| `text` | 60.8% | 90.0% |
| `image` | 62.5% | 82.9% |
| `hybrid` (default) | 65.4% | 90.0% |

Hybrid ties text on rewritten queries and is higher on raw sentences, so it is the default; photo
only is lower on rewritten queries. The labeller sees product text but not the photo, so a style
visible only in the photo (for example a floral print described as "All over pattern") may be
under-counted for `image` and `hybrid`.

## Reproducing the results

Every number above can be recomputed from the three CSVs. Run `python main.py setup` first; the
table says what else each result needs. Outputs are written to `../data/`, never to the repo.

| Result | Command | Also needs | Time / cost |
|---|---|---|---|
| B0, B1 baselines (MAP@12) | `python evaluate.py` | nothing | about 5 s |
| LightGBM and rank fusion on the hold-out week (MAP@12) | `python -c "import dataset, recall; recall.build(dataset.connect(), dataset.HOLDOUT_START, dataset.HOLD_END, save=True)"` (candidates for the hold-out week), then `python ranking_compare.py holdout` | nothing | about 3 minutes (30 s + 2.5 min) |
| Four-week rolling comparison of the three ranking models | `python ranking_compare.py` | candidate pools for 2020-08-12 to 2020-09-09 (`recall.build(...)` as above, one week each) | not measured |
| `recommend()` matches the offline pipeline; latency | `python main.py check` | nothing | — |
| Conversation: routing, criteria F1, response time, fact-check rows | `python agent.py eval-routing` (60 development sentences) and `python agent.py eval-routing --cases routing_holdout.jsonl` (40 held-out) | API key | about US$0.02 per set |
| Behaviour criteria (17 cases × 3 runs) | `python agent.py bdd` | API key | — |
| Semantic search relevance | `python eval_semantic.py run --mode text`, `--mode image`, `--mode hybrid`, then `python eval_semantic.py score --mode all` | photo vectors for `image` / `hybrid` | not measured |
| Simulated customers (B3 vs B2) | `python recommend.py build --as-of 2020-09-16`, then `python eval_simulated.py --n 100 --seed 585` | API key | about US$0.22 and 30 minutes (from the script's notes) |

Notes:

- **Semantic search labels are in the repo.** The relevance judgements we made
  (`eval/semantic_labels.csv`, 1,024 (occasion, product) pairs) are not part of the Kaggle data,
  so we ship them. `eval_semantic.py score` uses them when `../data/semantic/eval/labels.csv`
  does not exist. If your search returns a product our labels do not cover, `score` prints how
  many results are unlabelled and leaves them out of the rate.
- **The ranking scores were rerun.** The LightGBM and rank fusion rows in the results table come
  from `python ranking_compare.py holdout` on 2026-12-15 (identical on two runs; XGBoost 0.03262,
  CatBoost 0.03168, segment order 0.01067). On 2026-11-22 the same command gave LightGBM 0.0324,
  XGBoost 0.0324, CatBoost 0.0321 and rank fusion 0.0327. We have not found why rank fusion,
  XGBoost and CatBoost moved by 0.0001–0.0004 (the ranking code and the library versions pinned
  in `requirements.txt` have not changed since); LightGBM, the served model, did not.
- **LLM results vary a little between runs.** The conversation measures call Claude, whose
  output is not exactly the same every time, so expect small differences in routing accuracy,
  criteria F1, response time and the first-draft row. When we reran them on 2026-12-15, the
  B0 / B1 baselines and the semantic search scores came out exactly the same, and
  `python main.py check` passed.
- **Hardware and run time.** We ran everything on an Apple M4 Pro laptop. We have not measured
  how long a full `python main.py setup` takes or how much memory it needs; the times in the
  table above are the ones we measured.

## Known limitations

- **Response time.** p95 meets the 5 s target (3.5–3.7 s on 12-15, with `hybrid` search). The
  median is about 2.2 s, mostly the two LLM calls; the engine usually answers in under 0.3 s. The
  slowest replies (9–12 s) are the first description search after start-up, which loads the text
  and photo models (about 8 s); after that a search takes about 0.2 s. The web chat now loads the models at start-up; `main.py chat`
  and `agent.py once` still load them on the first description search.
- **Not yet done:** the human evaluation (10 people × 5 scenarios) and the A/B test design. The
  simulated evaluation ran 100 of the 300 conversations planned in the proposal (B3 56% vs B2 7%,
  see `docs/simulated_dialogue_eval.md`).
- **Descriptions do not change personalised ranking.** `recommend()` uses hard criteria only.
  When the customer describes an occasion or style, the assistant routes the request to
  semantic search instead, so a description is used, but not together with purchase history.
- **Recall coverage.** The candidate pool contains 19.2% of the items customers actually bought
  in the validation week, below the 30% target; ranking already exceeds its MAP@12 target, and
  enlarging the pool has not been re-evaluated since.
- **Prices are estimates** (most common transaction price × 590, currency assumed to be euros).

## Notes

- `article_id` looks like `0108775015`: it has a leading zero and must be read as text. Read as
  a number, the zero disappears and every join silently fails. The `TABLES` constant in
  `dataset.py` handles this; `customer_id` likewise.
- API keys go in `.env` only (ignored by git). Never put them in code.
- Prices are the most common transaction price × 590. The dataset hides real prices; the × 590
  factor was found by the Kaggle community and gives shelf prices like 9.99 or 19.99. The currency
  is assumed to be euros. Price bands (affordable / mid-range / premium) are tertiles within
  index group × product type, so women's dresses and children's dresses each have their own cut-offs.

### Why DuckDB rather than SQLite

Almost every query scans tens of millions of rows to compute statistics, which is what a
columnar engine is built for; SQLite stores rows and is built for fetching or updating single
records. DuckDB also queries CSV and Parquet files directly, reading only what each query needs,
so the 3.7 GB of data never has to be loaded into memory or imported into tables first.

## For team members

The rest of this README is for the four of us working on the code. You do not need it to
reproduce the results.

Already have a `.venv` from before 12-14? Run `pip install -r requirements.txt` again to get
`streamlit` and the new pins.

### After cloning

Enable the repo's git hook once per clone:

```bash
git config core.hooksPath .githooks
```

git does not apply hooks automatically, by design. The only hook, `pre-commit`, blocks a commit
when the two copies of the project proposal differ: the original lives in the team's notes
outside the repo, and the repo holds a copy. Without the notes folder the hook does nothing.
To skip it once: `git commit --no-verify`.

### Working together

1. Branch before changing anything: `git switch -c feature/what-you-are-doing`
2. Check what will be committed: `git status`
3. Push and open a pull request; merge after review
4. Get the latest: `git switch main && git pull`
5. GitHub deletes merged branches; `git fetch --prune` clears them locally
