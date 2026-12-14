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

- Python 3.10 or later
- Packages in `requirements.txt`. What they are for:
  - `duckdb`, `pandas`, `numpy`, `scipy`: data layer
  - `implicit`: ALS in candidate recall
  - `lightgbm` (ranking model), `xgboost` and `catboost` (ranking comparison only); on macOS,
    LightGBM needs `brew install libomp`
  - `sentence-transformers`: product text vectors for semantic search (it also installs
    `transformers`, which loads the CLIP model for the optional photo search)
  - `anthropic`: the conversation layer calls Claude
  - `matplotlib`, `ipykernel`: the exploration notebook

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
<https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data> and lay
them out like this:

```
DSO585/                 ← any name
├── data/               ← the three CSVs, next to the repo
└── <cloned repo>/      ← main.py is here
```

```bash
mkdir DSO585 && cd DSO585
git clone git@github.com:ChiaChunHung/hm-conversational-recommender.git
mkdir data          # put the three CSVs here
cd hm-conversational-recommender
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py setup
```

Keeping the data outside means git cannot see it, so it can never be pushed by mistake, and
`git clean -xdf` cannot delete it. The programs check on start-up and stop with instructions if
a file is missing or in the wrong place.

**Product photos (optional, web chat only).** The web chat shows each product's photo on its
card. The photos are not part of the three CSVs: download the `images` folder separately from the
same Kaggle page (a large archive, about 29 GB) and put it in `data/` as it comes, one folder per
first three digits of the article id:

```
data/images/010/0108775015.jpg      ← data/images/<first 3 digits>/<article_id>.jpg
```

Apart from the cards, only the optional photo search reads them (`semantic.py build-images`,
then `--mode image` or `--mode hybrid`); the default search, recommendations and evaluation are
the same without them. If the folder is missing, or a product has no photo (442 of the 105,542
products), the card shows a grey "No photo" box of the same size. Like the rest of the data, the
photos are never committed.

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
| `evaluate.py` | Offline evaluation: MAP@12, answer sheet, recall hit rate, baselines B0 / B1 |
| `recall.py` | Stage 1, candidate recall from four sources (repurchase, segment best-sellers, co-purchase, ALS) |
| `recall_cv.py` | Four-fold cross-validation of recall settings, recall–budget curves |
| `recall_checks.py` | Recall checks: data leakage test, ALS reproducibility |
| `ranking_compare.py` | Stage 2 comparison: LightGBM / XGBoost / CatBoost and rank fusion, four-week rolling validation |
| `ranking.py` | Notes only: why recall is designed for ranking, and what ranking should not do |
| `recommend.py` | `recommend(customer, criteria)`: top 12 for one customer with reasons. `demo` to try, `check` for consistency with offline evaluation and latency |
| `filters.py` | The shared criteria form (department, category, colour, excluded colours, `price_max` in EUR, price band) and the price rule, used by all tools |
| `query_tools.py` | `search_catalog` (criteria + product-name keywords) and `get_item_details` (details and other colours) |
| `semantic.py` | `semantic_search`: products closest in meaning to a description |
| `eval_semantic.py` | Semantic search acceptance test: relevance on occasion queries |
| `agent.py` | Conversation layer: dialogue state, follow-up policy, engine calls, replies. Spec and acceptance criteria in `docs/agent_spec.md` |
| `fact_checker.py` | Checks every reply: product IDs, numbers, "best-selling", trends, price bands and style claims must have evidence. Also computes the hallucination rate |
| `fact_checker_checks.py` | Automated checks for the fact checker (no data or API key needed) |
| `eval/` | Conversation test sets: `routing_cases.jsonl` (60 sentences used during development), `routing_holdout.jsonl` (40 held-out sentences never used to tune the prompts), `bdd_cases.json` (behaviour criteria), `scenarios.json` (14 multi-turn scripts); all in English |
| `eda.ipynb` | Data exploration behind the modelling decisions |

Code comments and module docstrings are in Traditional Chinese; the README, the assistant and
its test sets are in English. The longest explanation in the code is the
docstring of `recall.py` (glossary of metrics, open problems).

## Running the parts on their own

```bash
python recommend.py demo CUSTOMER_ID --where '{"product_type": "Dress", "price_max": 30}'
python semantic.py search "elegant midi dress in chiffon" --where '{"price_band": "low"}'
python semantic.py search "floral summer dress" --mode hybrid   # text + photos; needs build-images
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
| Two-stage engine, LightGBM (served) | 0.0324 |
| Two-stage engine, rank fusion of three models | 0.0327 |

Target was ≥ 0.025. `recommend()` reproduces the offline pipeline exactly (300 customers, zero
differences) and answers in under 0.05 s at p95.

Conversation (Claude Haiku 5.5):

| Measure | 60 development sentences | 40 held-out sentences | Target |
|---|---|---|---|
| Routing accuracy: the right action (recommend, search, follow-up question …) | 98.3% | 100% | ≥ 90% |
| Criteria F1: category, colour, budget … extracted correctly | 0.929 | 0.903 | ≥ 0.85 (KPI: ≥ 0.90) |
| Response time, p95 (two LLM calls + engine) | 4.8 s | 4.2 s | ≤ 5 s |
| Replies sent with a fact-check violation | 0 | 0 | 0 |
| First drafts with a wrong number or claim, before checking | 15% | 5% | — |

The held-out sentences were never used to tune the prompts. Criteria F1 has two targets in the
proposal, 0.85 to accept the dialogue layer and 0.90 as the project KPI; both sets meet both,
the held-out set by a small margin.

Behaviour criteria (`bdd`, 17 multi-turn cases such as "no black", "long sleeves instead",
"similar to the second one", "cheaper"; each run 3 times and all 3 must pass): 17 of 17 pass.

The first-draft row is why the fact checker exists: 5–15% of LLM drafts state a rank, sales
figure or trend that the evidence does not support, and another 10–13% mention fabric or fit
without a product description to back it. All of these are fixed, rewritten or removed before
the reply is shown. An evaluation run of 40 sentences costs about US$0.02.

Semantic search: 90.0% of results judged relevant on occasion queries ("for a wedding",
"for camping") when the LLM first rewrites the request into English product language, versus
60.8% with the raw sentence.

## Known limitations

- **Response time.** p95 meets the 5 s target (4.2–4.8 s), but with little margin. The median
  is about 2.6 s, mostly the two LLM calls; the engine usually answers in under 0.3 s. The slowest
  replies (about 8.6 s) are the first description search after start-up, which loads the
  embedding model; warming it up when the chat starts would remove that wait.
- **Not yet done:** the human evaluation (10 people × 5 scenarios) and the 300 simulated
  conversations planned in the proposal; the "two-stage engine + conversation" (B3) offline
  comparison.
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

## After cloning

Enable the repo's git hook once per clone:

```bash
git config core.hooksPath .githooks
```

git does not apply hooks automatically, by design. The only hook, `pre-commit`, blocks a commit
when the two copies of the project proposal differ: the original lives in the team's notes
outside the repo, and the repo holds a copy. Without the notes folder the hook does nothing.
To skip it once: `git commit --no-verify`.

## Working together

1. Branch before changing anything: `git switch -c feature/what-you-are-doing`
2. Check what will be committed: `git status`
3. Push and open a pull request; merge after review
4. Get the latest: `git switch main && git pull`
5. GitHub deletes merged branches; `git fetch --prune` clears them locally
