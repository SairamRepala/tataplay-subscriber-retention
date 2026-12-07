# Tata Play Subscriber Retention & Support Copilot

## Overview

One repository, four connected Parts. All data is **synthetic and fictional**; all money is in INR.

| Part | What it does | Main files |
|------|--------------|-----------|
| A | Audit and clean the raw exports, store them in SQLite, answer four SQL questions | `part_a_clean.py`, `sql/queries.sql` |
| B | Predict which subscribers will cancel in April 2026 (no leakage, cross-validated, cost-based threshold) | `features.py`, `part_b_churn.py` |
| C | Segment subscribers (K-means), model next-cycle spend (Ridge / Lasso), rank revenue at risk | `part_c_segments.py` |
| D | Language-model side: reliable client, ticket classifier, validated extraction, policy RAG assistant, retention briefs | `llm_client.py`, `part_d_*.py`, `rag.py`, `copilot.py` |

Every Part consumes the previous Parts' outputs: A -> `data/clean`, `data/tataplay.db`; B -> `outputs/churn_model.joblib`, `outputs/test_scores.csv`; C -> `outputs/segments.csv`, `outputs/retention_priority.csv`; D reads all of them.
`generate_data.py` and `mock_llm.py` are the supplied files, **unmodified**. Console output of every script is saved in `logs/`.

Versions used (Python 3.12.6): pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0 (exactly the reference versions; full list in `requirements.txt`). Embedding model: Chroma's built-in **`ONNXMiniLM_L6_V2`** (all-MiniLM-L6-v2 without PyTorch; one-time ~80 MB download).

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate     # 1. virtual environment
pip install -r requirements.txt                           # 2. libraries (exact versions)
python generate_data.py                                   # 3. raw data; last line must be: generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
python part_a_clean.py                                    # 4. Part A: audit, clean, SQLite, SQL queries
python part_b_churn.py                                    # 5. Part B: churn model, saves outputs/churn_model.joblib + test_scores.csv
python part_c_segments.py                                 # 6. Part C: segments, spend model, retention_priority.csv
python part_d_client_demo.py                              # 7. Part D task 1: API client demonstrations
python part_d_tickets.py                                  # 8. Part D tasks 2-3: classification + extraction
python part_d_rag_eval.py                                 # 9. Part D task 4: RAG evaluation (needs internet once for the embedding model)
python copilot.py                                         # 10. Part D task 5: 15 retention briefs
```

Order matters: B needs A, C needs B, `copilot.py` needs A, B and C. All seeds are fixed (42).

---

## Part A — Data Foundation: Audit, Clean, Store, Query

**What we did:** (1) loaded the raw CSVs, (2) audited them, (3) cleaned subscribers and recharges with documented rules, (4) saved `data/clean/*.csv` and `data/tataplay.db`, (5) ran four SQL queries from `sql/queries.sql`.

**Audit (all figures match the brief exactly).**

| Table | Figure | Value |
|---|---|---|
| subscribers | shape / exact duplicates / distinct IDs | 2,415 x 17 / 15 / 2,400 |
| subscribers | blank age / age outside 10–100 / blank payment_mode | 99 / 6 / 116 |
| subscribers | raw city spellings / auto_renew spellings / blank next_cycle_recharge_inr | 22 / 6 / 516 (21.37%) |
| recharges | shape / exact duplicates / distinct recharge_id | 13,055 x 6 / 60 / 12,995 |
| recharges | non-numeric amount_inr / status spellings / unknown subscriber | 366 / 6 / 10 |

**Complete raw-column audit** (pandas `read_csv` dtypes; missing counts and percentages are calculated before cleaning).

Subscribers (`2,415 × 17`):

| Column | pandas dtype | Missing | Missing % |
|---|---:|---:|---:|
| subscriber_id | object | 0 | 0.00% |
| city | object | 0 | 0.00% |
| plan_id | object | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | object | 116 | 4.80% |
| auto_renew | object | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | object | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

Recharges (`13,055 × 6`):

| Column | pandas dtype | Missing | Missing % |
|---|---:|---:|---:|
| recharge_id | object | 0 | 0.00% |
| subscriber_id | object | 0 | 0.00% |
| recharge_date | object | 0 | 0.00% |
| amount_inr | object | 0 | 0.00% |
| status | object | 0 | 0.00% |
| channel | object | 0 | 0.00% |

These tables include every raw column, as required. The missing values are deliberately retained during Part A; later model preprocessing handles them within the training pipeline.

**Cleaning rules and how many values/rows each changed.**

| Table | Rule | Effect |
|---|---|---|
| subscribers | drop exact duplicate rows | 15 rows removed -> 2,400 |
| subscribers | city: trim, ignore case, Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 892 values changed -> 7 cities |
| subscribers | auto_renew -> Yes/No | 695 values changed |
| subscribers | age outside 10–100 -> missing | 6 values |
| recharges | drop exact duplicates | 60 rows |
| recharges | drop rows whose subscriber does not exist | 10 rows -> 12,985 |
| recharges | status lower-cased | success 11,442 / failed 1,422 / pending 121 |
| recharges | amount_inr to number; text like `INR 498` rebuilt from the subscriber's monthly_recharge_inr | 364 rebuilt |
| recharges | recharge_date parsed as a date | all rows |

Result: cities Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 104 missing age and 114 missing payment_mode remain; 514 churned (21.42%); total successful recharge amount INR 6,457,573.

**No missing value was filled in Part A.** Imputation belongs inside the Part B pipeline, after the split, so a median or mode can only be learned from training rows; filling here would let test rows influence the fill value (leakage).

**SQL results** (`sql/queries.sql`, successful recharges only).

*Q1 revenue by plan* (a pandas `groupby` reproduces the Premium row: 1,471,199 / 860.35 / 339):

| plan | revenue | avg recharge | subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

*Q2 never successfully recharged (LEFT JOIN ... IS NULL):* **76** subscribers, **68** of them with tenure_months = 0. An INNER JOIN keeps only subscribers that have at least one matching successful recharge, so these 76 would simply vanish from the result without any warning. The people we most need to see (never paid) would be missing, and revenue-per-subscriber figures would look better than reality.

*Q3 ranking within a city* — subscribers with `RANK() = 1`: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 (`ROW_NUMBER() = 1` is exactly 1 per city). Kolkata, first four rows:

| subscriber | total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use `ROW_NUMBER()` (with a tie-break) because it returns exactly one row per city; `RANK()`/`DENSE_RANK()` return several rows when spenders tie (e.g. 10 for Bengaluru).

*Q4 running total for TP00010:* 5 rows (498, 996, 1,494, 1,992, **2,490**).

---

## Part B — Churn Prediction You Can Trust

**What we did:** framed the problem, built a modelling table, split three ways, proved leakage, built a leak-free pipeline, compared baselines, tuned with cross-validation, picked an alert threshold by cost, evaluated once on test, explained and saved the model.

### 1. Framing

| Question | Answer |
|---|---|
| Decision the prediction drives | Which subscribers get a retention offer before April 2026 |
| Who acts / what differently | The retention desk calls High-risk subscribers and makes the policy offer instead of waiting for a closure request |
| Target column | `churned` (1 = cancelled in April 2026) |
| Number, category or absent? | Category (binary: stays / churns) -> classification |
| Cost of a wrong prediction | Missing a leaver INR 1,200; a needless offer INR 300 |

Class balance: **514 of 2,400 churned (21.42%)**.

### 2. Modelling table, split and leakage

`features.py` adds `n_success_6m`, `n_failed_6m`, `recency_days` (as of 2026-03-31; missing for **76** subscribers with no successful recharge; subscribers with no recharges get 0 counts). Twelve numeric + four categorical features.

Split (`train_test_split`, seed 42, stratified): **1,440 train / 480 validation / 480 test**, churners 308 / 103 / 103.
*Train* fits everything (imputer, scaler, encoder, models, CV grids). *Validation* compares models and chooses the threshold. *Test* is touched only once, at the very end, to report the final result.

**Leakage:** `closure_request_logged` and `next_cycle_recharge_inr` are only known while/after a subscriber leaves, so they cannot exist at prediction time and are excluded from every model.

| Random forest (validation) | accuracy | churn F1 |
|---|---|---|
| WITH the two leaky columns | 0.983 | 0.961 |
| WITHOUT (honest) | 0.823 | 0.509 |

The leaky score looks wonderful only because the model reads the answer (a closure request *is* the churn); at prediction time those columns are empty, so the real model would perform like the honest row, not like the 0.961.

### 3. Preprocessing (fitted on train only)

One `ColumnTransformer` (numeric: median impute -> scale; categorical: most-frequent impute -> one-hot), always inside a `Pipeline`. **31 output columns**; learned median age **38.0**; scaler mean tenure **22.65** vs full-data mean **22.46** (they differ because the scaler saw only the 1,440 training rows, not the other 960). Code asserts no NaN remains after the transform.

### 4. Baseline, simple models, overfitting (validation)

| Model | accuracy | precision | recall | F1 | train accuracy |
|---|---|---|---|---|---|
| Majority class ("stays") | 0.785 | – | 0 | 0.000 | – |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 | – |
| Unrestricted decision tree | – | – | – | 0.459 | 1.000 |
| Default random forest | – | – | – | 0.509 | 1.000 |

Decision-tree depth sweep:

| depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.502 | 0.489 | 0.461 | 0.440 |

The widening gap (train keeps rising, validation falls after depth 6) shows the tree is memorising noise rather than learning patterns. A greedy tree always takes the split that fits the training rows best right now and never prunes itself, so given enough depth it isolates individual rows (train accuracy 1.000).

### 5. Cross-validated tuning (StratifiedKFold 5, shuffle, seed 42; train rows only; scoring F1)

| Model | combinations | fits | best params | CV F1 (mean ± std) |
|---|---|---|---|---|
| Logistic regression | 5 | 25 | C = 100 | 0.507 ± 0.035 |
| Random forest | **45** | **225** | max_depth 8, max_features 5, n_estimators 100 | 0.434 ± 0.060 |

For logistic regression every C ≥ 0.1 is within 0.01 of the best. Logistic regression is more consistent across folds (std 0.035 vs 0.060): a model whose score barely moves from fold to fold is one whose result on new data we can trust more.

### 6. Threshold by cost, then one test evaluation

Cost = 1,200 × missed churners + 300 × needless offers; thresholds 0.10–0.90 step 0.05 tried **on validation**.

| Model | best threshold | validation cost |
|---|---|---|
| Random forest | 0.30 | INR 51,900 |
| Logistic regression | 0.20 | INR 56,400 |

Test set (first use), reference policies: no action INR 123,600; offer everybody INR 113,100.

| Model @ threshold | TN | FP | FN | TP | precision | recall | F1 | cost |
|---|---|---|---|---|---|---|---|---|
| Random forest @ 0.30 | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | INR 54,600 |
| Logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |

**Selected: the random forest**, chosen on the *validation* cost (51,900 vs 56,400), not on the test result. Logistic regression is easier to explain to the retention desk (one signed coefficient per feature) and is slightly cheaper on test, but the validation evidence favours the forest, and the forest's feature importances still give the desk a readable "why" (support calls, recency, tenure). Both models are far below the no-action cost, so the choice is not fragile. Test bars for the selected model: cost 54,600 ≤ 74,160 ✔ (44% of no action), recall 0.718 ≥ 0.55 ✔, F1 0.609 ≥ 0.50 ✔.

### 7. Explain, persist and score

Top-5 random-forest importances: `support_calls_90d` 0.198, `recency_days` 0.090, `tenure_months` 0.082, `n_success_6m` 0.079, `hd_hours_per_week` 0.067.
Logistic-regression coefficients (standardised): `support_calls_90d` **+1.075** (more complaints -> more churn), `tenure_months` **−0.511** (long-standing customers stay), `n_failed_6m` **+0.211** (payment trouble -> churn), `recency_days` +0.273 (long since last successful payment -> churn).

`outputs/churn_model.joblib` was saved with `joblib.dump`, reloaded with `joblib.load` and reproduces the original test predictions exactly (max probability difference 0.0). `outputs/test_scores.csv` has 480 rows: `subscriber_id, churn_probability, churned`.

**No imputer, scaler, encoder or threshold search saw test rows.** Order of use: (1) TRAIN – fit preprocessing, models and CV grids; (2) VALIDATION – compare models, overfitting curves, choose thresholds; (3) TEST – one evaluation with the already-chosen threshold.

---

## Part C — Segments, Spend Model and Revenue at Risk

**What we did:** clustered subscribers, named the clusters, assigned a new subscriber by hand, studied collinearity, built a spend model, and combined it with Part B into a revenue-at-risk list.

### K-means (3 features, standardised, `n_init=10`, seed 42)

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

Inertia always falls as K grows because extra centroids can only shorten distances (K=8 ≤ K=2 by construction). K=2 has the best silhouette because the data has one big obvious split (short vs long tenure), but two groups are too coarse to act on. Neither number alone picks K: inertia never stops improving, silhouette favours the coarsest split. **Chosen K = 4**: the elbow flattens after 4, silhouette is almost unchanged for K=3–6, and four segments are easy for the business to use.

### Segment profile (label `churned` is used only to describe, never to build)

| id | size | mean tenure | mean hours/wk | mean recharge (INR) | churn rate | name | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | 593 | 23.6 | 7.1 | 301 | 22% | Budget Value | Maintain: keep low-cost plans simple, upsell one add-on |
| 1 | 543 | 34.2 | 22.2 | 560 | 13% | Loyal Mainstream | Nurture: gentle HD upsell, reward tenure |
| 2 | 480 | 34.2 | 33.6 | 942 | 11% | **Premium** | Protect: priority support, early access to HD / sports packs |
| 3 | 784 | 6.3 | 14.9 | 514 | 33% | **At-Risk** | Intervene: auto-renew setup, grace period, retention offer |

Cluster numbers are only labels with no order. `outputs/segments.csv` has 2,400 rows.

**New subscriber by hand** (tenure 4, 15 h/week, INR 520): standardise with the fitted scaler, Euclidean distance to each centroid -> At-Risk **0.153**, Budget Value 1.708, Loyal Mainstream 2.094, Premium 3.117. Nearest = At-Risk (cluster 3), and `kmeans.predict` agrees.

### Collinearity

Pairs with |correlation| > 0.9: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921 (sports–channels 0.891 is below the line).

### Spend model (only subscribers who stayed; 1,508 train / 378 test)

| Model | best alpha | CV R² | test R² | MAE | RMSE |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

**Lasso zeroes** `tenure_months`, `hours_watched_per_week`, `channels_watched`. When several features carry almost the same information, the L1 penalty gains nothing by splitting weight among them, so it keeps the one or two that explain the target best (here `hd_hours` and `sports_hours`) and shrinks the redundant ones to exactly zero.

**Stability** of the `hours_watched_per_week` coefficient across five 80% subsamples (population std, ddof=0): LinearRegression **1.945** (coefficients −5.73, −1.71, −4.84, −7.74, −4.73) vs Ridge(alpha=30) **0.896**. With correlated features, ordinary least squares can swing weight between them from sample to sample, so individual coefficients (even their sign) should not be read as "the effect of one feature"; Ridge stabilises them. Predictions stay accurate either way.

### Revenue at risk

For the 480 test subscribers, `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr` (Ridge prediction for everybody, including leavers). Top 15 in `outputs/retention_priority.csv`: **sum INR 8,689.90; 12 of the 15 actually churned** (base rate 21%; bar ≥ 9). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

---

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### 1. Reliable API client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds the Bearer / JSON headers and the payload (model `openai/gpt-4o-mini`), calls `mock_llm.post`, returns text only on 200, retries **only 429** (max 3 retries, wait `BASE_DELAY × 2**n`, `BASE_DELAY = 0.05`), raises `LLMError` immediately for 400/401/404, and counts replies truncated by `finish_reason == "length"`. Every function has a docstring.

**Live mode:** set `LLM_MODE=live`, `LLM_API_KEY=<key>` (and optionally `LLM_URL`) and the same function uses `requests.post` against the real URL. The key is only ever read from the environment (keep it in a `.env` that is in `.gitignore`); no key is in the code and no live call is made during grading.

| Demonstration (`part_d_client_demo.py`) | Result |
|---|---|
| (a) no Authorization header / wrong URL | **401** / **404** |
| (b) `max_tokens=3` | finish_reason **"length"** |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) with earlier turn "My name is Asha." + assistant reply | "Your name is Asha." (the model has no memory; we must resend history) |
| (d) 30 calls after reset | **3** rate limits recovered, **33** calls to `post` |

### 2. Prompt design and few-shot classification (146 readable tickets)

Built with `ChatPromptTemplate.from_messages(...) | llm_from_prompt | StrOutputParser()`; `mock_llm.reset()` before each run.

| Prompt | valid labels | correct | rate limits recovered |
|---|---|---|---|
| weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 / 146 | 0 | 18 |
| strong zero-shot | 146 / 146 | 123 (84.25%) | 18 |
| few-shot (13 examples) | 146 / 146 | **142 (97.26%)** | 18 |

Output: `outputs/ticket_classification.csv`. The four tickets few-shot still gets wrong all mention **two intents**: T0041 ("last recharge went through fine, now I want to move to the Premium plan", predicted billing), T0094 ("cancel ... because the picture keeps freezing", predicted signal), T0110 and T0136 ("I do not want to cancel, but there is no signal", predicted cancellation). Fix: ask the model to name the *primary request* and add few-shot examples of mixed tickets (including negations such as "do not want to cancel"); alternatively extract all intents and let a rule choose the main one.
Chain-of-thought is worth its extra tokens when the answer needs multi-step reasoning (arithmetic, policy eligibility rules combining several facts). Here the task is a single-step label choice and the few-shot examples already give 97%, so the extra tokens would cost money without adding accuracy.

### 3. Validated structured extraction (150 tickets)

`TicketRecord`: `subscriber_id` (optional string), `category` (Literal incl. `other`), `urgency` (int, `Field(ge=1, le=5)`), `wants_refund` (bool). Pydantic by hand: `"3"` -> converted to int 3; `urgency=9` -> `ValidationError` (field `urgency`, type `less_than_equal`); `category="refund"` -> `ValidationError` (field `category`, type `literal_error`).

Chain: `ChatPromptTemplate` (system starts with `TICKET EXTRACTOR`, format instructions inserted with `.partial()`, human message = exactly the ticket text) `| llm_from_prompt | PydanticOutputParser`. On `OutputParserException` we retry up to 2 times, appending the bad reply as an assistant message and a user message starting `VALIDATION ERROR:`; a ticket that still fails is recorded as `manual_review` and the run continues. Output: `outputs/ticket_extractions.jsonl`.

| Outcome | Count |
|---|---|
| valid on first attempt | **118** |
| valid after one retry | **28** |
| manual_review (the four `...` tickets T0018, T0059, T0104, T0141) | **4** |
| first-attempt failures | 32 = 16 not valid JSON (12 chatty prose + 4 unreadable) + 16 schema violations (6 urgency 7, 10 category outside the list) |
| rate limits recovered | **23** |
| among 146 valid records: wants_refund true / null subscriber_id | 31 / 75 |

In production a `manual_review` ticket would be put in a human work queue (with the raw text and the error trail), never auto-answered or silently dropped, and the failure rate would be monitored.

### 4. Retrieval-augmented policy assistant (`rag.py`, `part_d_rag_eval.py`)

**(a) Chunking** (`chunk_text(size=400, overlap=60)`): **13 chunks** — cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.
**(b) Store:** in-memory `chromadb.Client()`, collection with **cosine** distance (set explicitly), `ONNXMiniLM_L6_V2` embeddings, ids `file::n`, metadata `{source, chunk}`; `retrieve(query, k=3)` returns source, similarity (= 1 − distance) and text.
**(c) Retrieval quality on 16 questions:** correct file in top-3 **12 / 12**, top-1 **12 / 12**; answerable top-1 similarity **0.334 – 0.637** (mean 0.514); unanswerable **0.069, −0.047, 0.295, 0.304**; keyword baseline top-1 **9 / 12**.
Meaning-based search wins because the questions are phrased differently from the policy text ("top-up", "get it back", "shop"), so word overlap misses what embeddings capture. The unanswerable question closest to being mistaken is "Is international roaming available on the mobile app?" (0.304) — it shares topic words (mobile app, availability) with the technical/plan policies, even though no policy answers it ("student discount", 0.295, is next, close to the retention-offer vocabulary).
**(d) Threshold and grounding:** midpoint of lowest answerable (0.334) and highest unanswerable (0.304) = **0.319**. **Margin warning:** the window between the ranges is only ~0.03 wide, so another embedding build could flip a borderline question; in this run nothing flipped. `answer(question)` returns exactly `I don't have enough information to answer that.` (no model call) below the threshold, otherwise sends `POLICY ASSISTANT ... only the context` plus `CONTEXT: ... QUESTION: ...` to the model. Results (`outputs/rag_eval.csv`): **12 / 12** grounded answers contain the expected fact; **4 / 4** unanswerable questions get the fallback; with the ungrounded prompt **all 16** questions receive the same confident invented answer ("...usually processed within 3 working days and the fee is typically INR 500").
**(e) Chunk size matters (200 / 30):**

| | chunks | fact in top-3 chunks | grounded answers containing fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 / 12 | 12 / 12 |
| 200 / 30 | **25** | **11 / 12** | **8 / 12** |

Small chunks cut sentences (and the condition and the number that complete a policy rule) into separate pieces, so the fact and the words that match the question can land in different chunks, and three chunks of 200 characters hold less total context than three of 400.

### 5. The Retention Copilot (`copilot.py`)

For each of the 15 subscribers in `outputs/retention_priority.csv`: read the row and recharges from SQLite, rebuild the feature row with the **same** `features.py` code used for training (SQLite `None` -> `NaN`), take the probability from the file and **assert it equals a fresh re-score** with `outputs/churn_model.joblib` to 4 decimals, derive `risk_band` (High ≥ 0.40, Medium ≥ 0.20, else Low), read the segment, retrieve the top-3 policy chunks with the specified query, ask the model (system `RETENTION BRIEF ...`, user `FACTS: ... POLICY CONTEXT: ...`), validate with Pydantic `RetentionBrief` (parse-and-retry as in task 3) plus our own checks (id and band echoed correctly, `policy_source` is a real policy file). Output: `outputs/retention_briefs.jsonl`.

Results: **15 / 15 briefs valid and consistent**; **13 High, 2 Medium** (TP01015 sits at 0.398, right under the 0.40 cut-off); actions — setup call + grace extension **4**, 15% loyalty discount **4**, free add-on pack for 2 months **5**, "No retention offer applies" **2**; every brief cites `retention_offers_policy.txt`.

Verified rule (all 15 follow it):

| Condition | Offer |
|---|---|
| High and ≥ 3 failed recharges | auto-renew setup call + 7-day grace extension |
| else High and tenure ≥ 12 months | loyalty discount of 15% on next three recharges |
| else High | free add-on pack for 2 months |
| Medium / Low | no offer |

---

## Limitations and Next Steps

1. **Synthetic data.** All patterns (e.g. support calls driving churn) were written by the generator, so real-world accuracy and importances will differ.
2. **Single time window.** One six-month window and one April 2026 label; no check that the model holds up in other months or under drift.
3. **Deterministic mock instead of a real model.** The classifier, extractor, assistant and brief writer are rule-based stand-ins; the real hosted model would make different (and more varied) errors. `LLM_MODE=live` exists but was not exercised.
4. **Test-set-based priority list.** The revenue-at-risk list uses subscribers whose outcome is already known; it demonstrates the method but is not a forward-looking evaluation.
5. **Thin retrieval-threshold margin.** The 0.319 threshold sits in a ~0.03 window between answerable and unanswerable questions; a different embedding build could flip a borderline question, and only 16 questions were used for calibration.
6. **Cost-curve flatness.** The validation cost curve is nearly flat around the optimum, so the chosen threshold (0.30) is somewhat arbitrary; a probability on a borderline subscriber (TP01015 at 0.398) decides between a High and Medium brief.

Next steps: score all 2,400 subscribers each month instead of only the test set; calibrate the probabilities; evaluate on a later time window; add few-shot examples for mixed-intent tickets; connect a real model through `LLM_MODE=live` and re-run the evaluations; enlarge the retrieval evaluation set and monitor `manual_review` volume.
