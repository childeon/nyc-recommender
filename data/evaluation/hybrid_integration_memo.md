# UCSD Hybrid Integration Memo

## Decision
Promote UCSD hybrid scoring for a serving experiment.

## Ranking Comparison
- Hybrid LightGBM vs current LightGBM NDCG@10 delta: 0.0038
- Hybrid LightGBM vs current LightGBM Recall@10 delta: 0.0089
- Best UCSD-only real-user retrieval result: ucsd_ranker_cf_blend with NDCG@10 0.1908

## Interpretation
UCSD gives us real historical Google reviewer behavior on the matched catalog subset. That is useful for collaborative realism, especially item popularity and co-occurrence priors. The hybrid ranker should only be promoted if it matches or beats the synthetic-only ranker while preserving culture share, food share, coverage, and travel constraints.

## Caveat
The UCSD data is still historical review behavior, not in-app itinerary behavior. It improves recommender training realism, but it does not prove real product lift without future app feedback.
