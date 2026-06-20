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

- Interactions are synthetic, so offline lift is not proof of real user behavior.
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

## Resume Bullets

- Built a multi-stage NYC place recommendation system combining collaborative filtering, content retrieval, sequential embeddings, two-tower retrieval, LightGBM LambdaRank, and deterministic LLM-style reranking.
- Engineered place, user-profile, query, context, and cross features including travel-time fit, novelty, touristiness, semantic similarity, and food/culture balance.
- Evaluated recommendation quality with Recall@10, NDCG@10, MRR@10, coverage, novelty, diversity, cold-start slices, and travel-constraint violations.
- Simulated an offline A/B test comparing popularity, LambdaRank, and reranked recommendations with save-rate lift, guardrail metrics, and statistical-test rehearsal.
- Shipped a local FastAPI service and custom HTML frontend with natural-language ranking, model comparison, explanations, and save/dismiss/visited feedback logging.
