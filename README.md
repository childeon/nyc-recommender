# NYC Local Discovery Ranker

Most place recommendation tools over-optimize for popularity, ratings, and tourist landmarks. This project builds a multi-stage recommender for discovering NYC culture, public spaces, bookstores, performance venues, food-adjacent stops, and neighborhood experiences.

The project is intentionally structured like an industry recommendation system: candidate generation, ranking, deterministic LLM-style reranking, serving, feedback logging, and offline evaluation.

## Product Goal

Help someone new to NYC find places that match their current context:

- quiet literary afternoons
- parks and waterfront walks
- performance nights
- iconic cultural stops
- food plus nearby culture
- neighborhood exploration
- hidden gems

Food is included as a supporting category, not the whole product.

## Data

The product catalog is the curated Google Places catalog:

```text
data/processed/places_features.csv
```

It contains normalized place types, vibe tags, exploration modes, ratings, review counts, location features, review text, and derived scores for popularity, novelty, quality, and touristiness.

Foursquare check-in data was explored for collaborative filtering, but it was excluded from product recommendations because the venue catalog was noisy for this use case. It remains in the repo as data-quality and entity-resolution evidence, not as the product catalog.

The first modeling version uses realistic synthetic interactions and sessions:

```text
data/interactions/synthetic_interactions.csv
data/interactions/synthetic_sessions.csv
```

The system is designed so future real feedback can replace synthetic interactions without changing the model interfaces.

### Real Behavioral Data Audit

UCSD Google Local New York data was explored as a real historical review source. The raw `.gz` files are intentionally local-only because they are too large for GitHub. The audit scripts expect them in the project root when rerunning the UCSD integration.

The raw UCSD data is not used as the product catalog because it contains the full New York business universe, including many non-experience businesses and closed/noisy records. Instead, it was matched back to the curated catalog using name similarity and distance.

Current audit results:

- 272,189 UCSD New York businesses streamed from metadata
- 451 curated catalog places matched at high/medium confidence
- 604,890 retained real review interactions
- 388,249 unique UCSD users
- 99,621 users reviewed 2+ matched places
- 444 matched places have 5+ real interactions

This is strong enough to use UCSD as a real collaborative-filtering supplement. The hybrid modeling pass now uses UCSD-derived behavior priors while keeping the curated Google Places catalog as the product catalog.

### Real-Data Evaluation

The table in [Model Results](#model-results) below is measured on synthetic sessions. Separately, `scripts/evaluate_ucsd_hybrid.py` runs an evaluation with no synthetic data at all: a chronological (80/20 per-user) train/test split of the real UCSD reviews above, scoring whether each model recovers a user's real held-out positive reviews (rating >= 4) from their real review history.

| Model | Recall@10 | NDCG@10 | MRR@10 | Coverage |
|---|---:|---:|---:|---:|
| **Ranker + CF blend** | **0.326** | **0.191** | **0.155** | 0.386 |
| Item-item CF (real co-visitation) | 0.311 | 0.183 | 0.149 | 0.457 |
| LightGBM ranker (trained on real data) | 0.205 | 0.118 | 0.096 | 0.086 |
| ALS item affinity | 0.197 | 0.102 | 0.076 | 0.440 |
| Popularity | 0.185 | 0.087 | 0.059 | 0.019 |

10,000 evaluated users, 200,678 train / 110,627 test real interactions. Full output: `data/evaluation/ucsd_retrieval_metrics.csv`.

The LightGBM ranker is trained purely on real UCSD signal (place features, real per-user item-item/ALS affinity, real review-based item stats) and evaluated against real held-out reviews — not the synthetic-session ranker used elsewhere in this project. On its own it beats popularity and ALS but not plain item-item CF, and settles on a narrower slice of the catalog (coverage ~0.09 vs. CF's 0.46) — raw co-visitation captures more of the real signal here than the extra features do on their own.

Two things worth naming about how that ranker got tuned, because they're the more interesting result than the final table:

- **Hard-negative mining backfired.** The instinct was to make training negatives harder (sampling unclicked items that already score well on CF/ALS/popularity) so the model would be forced to lean on personalization instead of just learning "recommend generically good places." Tested on a validation split carved out of the training data (the real test set was never touched during tuning): NDCG@10 dropped from 0.11 to 0.02 as the negative sampling got harder. Those "hard negatives" are exactly the implicit-feedback false negatives — places a user probably would like but simply hasn't reviewed yet — so the model was being punished for correctly scoring them highly. Plain random negative sampling won.
- **Blending beat replacing.** Rather than trying to get the ranker to out-predict CF outright, reranking CF's output with a 20%-ranker / 80%-CF blend (`ucsd_ranker_cf_blend` in `scripts/evaluate_ucsd_hybrid.py`) beats pure CF on every ranking metric on the held-out test set. This is the same retrieve-then-rerank pattern the rest of this project already uses (`scripts/recommendation_service.py` blends ranker scores with candidate scores the same way) — it's a case for combining a weak learned signal with a strong heuristic instead of discarding either.

## Architecture

```text
Google Places catalog
    |
Place feature builder
    |
Synthetic interactions and sessions
    |
Candidate generation
    |-- popularity
    |-- content retrieval
    |-- item-item collaborative filtering
    |-- ALS-style matrix factorization
    |-- sequential co-occurrence embeddings
    `-- two-tower retrieval
    |
UCSD behavior priors
    |-- real review popularity
    |-- positive-rate signals
    `-- real item-item co-occurrence
    |
Learning-to-rank
    |-- XGBoost ranker
    `-- LightGBM LambdaRank
    |
Deterministic LLM-contract reranker
    |
FastAPI + custom HTML frontend
    |
Feedback log + offline evaluation
```

## Model Results

Offline metrics are computed on held-out synthetic sessions. These are modeling-depth and product-rehearsal metrics, not claims about real users.

| Model | Recall@10 | NDCG@10 | MRR@10 | Coverage | Novelty | Food Share | Culture Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM LambdaRank | 0.402 | 0.362 | 0.350 | 0.844 | 0.453 | 0.224 | 0.547 |
| Deterministic reranker | 0.402 | 0.361 | 0.348 | 0.844 | 0.453 | 0.224 | 0.547 |
| XGBoost ranker | 0.354 | 0.297 | 0.280 | 0.814 | 0.456 | 0.231 | 0.543 |
| Sequential embeddings | 0.149 | 0.067 | 0.042 | 0.376 | 0.441 | 0.230 | 0.579 |
| Content retrieval | 0.084 | 0.038 | 0.025 | 0.120 | 0.526 | 0.255 | 0.502 |
| Popularity baseline | 0.028 | 0.011 | 0.006 | 0.025 | 0.089 | 0.054 | 0.536 |

Committed evaluation summaries:

```text
data/evaluation/full_model_comparison.csv
data/evaluation/cold_start_metrics.csv
data/evaluation/experiment_memo.md
```

Hybrid UCSD experiment outputs:

```text
data/evaluation/hybrid_model_comparison.csv
data/evaluation/ucsd_retrieval_metrics.csv
data/evaluation/hybrid_integration_memo.md
```

## Run The Demo

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the FastAPI service:

```bash
uvicorn scripts.api:app --reload --port 8000
```

Then open `http://127.0.0.1:8000`.

API endpoints:

```text
GET /
GET /health
GET /metadata
GET /metrics
POST /rank
POST /feedback
```

Supported `model_version` values:

```text
popularity_v1
content_v1
xgboost_ranker_v1
lightgbm_ranker_v1
ranker_reranker_v1
```

## Main Scripts

```text
scripts/build_place_features.py
scripts/simulate_interactions.py
scripts/build_ranking_sessions.py
scripts/build_session_candidates.py
scripts/train_baseline_recommenders.py
scripts/train_ranker.py
scripts/rerank_recommendations.py
scripts/evaluate_ranking.py
scripts/simulate_ab_test.py
scripts/recommendation_service.py
scripts/api.py
scripts/audit_ucsd_google_local.py
scripts/compare_ucsd_interactions.py
scripts/build_ucsd_hybrid_candidates.py
scripts/train_ucsd_hybrid_rankers.py
scripts/evaluate_ucsd_hybrid.py
scripts/validate_ucsd_hybrid.py
frontend/index.html
frontend/styles.css
frontend/app.js
```

## Feedback Loop

The custom frontend and API both write local feedback to:

```text
data/interactions/feedback_log.csv
```

Schema:

```text
session_id, user_id, place_id, rank_shown, model_version, shown,
clicked, saved, visited, dismissed, feedback_label, feedback_text, timestamp
```

This is not used for retraining yet. It is the contract for future first-party personalization.

## Limitations

- The main model comparison uses synthetic interactions, so that offline lift is not proof of real user behavior. The [Real-Data Evaluation](#real-data-evaluation) section is measured on real UCSD reviews instead, but those are historical review visits, not in-app itinerary behavior, and only cover a 451-place subset of the catalog.
- The deterministic reranker is LLM-contract-compatible, but does not call an LLM in v1.
- Travel time is approximated with haversine distance, not Maps routing.
- Opening hours and closed-place freshness are not yet enforced in serving.
- Live ranking has sparse user history, so it blends saved model scores with deterministic query/profile matching.

## Next Real-Data Path

1. Promote the UCSD hybrid ranker into the serving path if manual recommendation spot-checks look good.
2. Collect real save/dismiss/visited feedback from the local demo.
3. Add personal preferences and visited places.
4. Retrain rankers with real feedback once enough interactions exist.
5. Optionally add a real LLM reranker behind the existing contract.
6. Add map routing, hours filtering, and stronger neighborhood parsing.
