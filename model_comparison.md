# Model Comparison Notes

This project now has the model spine described in the recommender guide. The catalog is still the high-quality Google Places catalog in `data/processed/places_features.csv`; Foursquare remains useful as a data-quality lesson, not product data.

## Retrieval Models

- **Popularity:** strong sanity-check control, but low coverage and tends to repeat obvious landmarks.
- **Content semantic:** local TF-IDF text retrieval over names, types, summaries, tags, and reviews. Good for cold-start places.
- **Item-item collaborative filtering:** user-item cosine similarity from implicit train interactions.
- **ALS matrix factorization:** classic latent-factor collaborative filtering over the implicit user-item matrix, implemented with a stable local SVD-style factorization for this small synthetic dataset. The `implicit` dependency is included so this can be swapped to native ALS later.
- **Sequential embeddings:** co-occurrence over each user's chronological sequence. This approximates “what tends to come next.”
- **Two-tower retrieval:** small PyTorch model with a session/query tower and a place tower, trained with sampled negatives.
- **UCSD behavior priors:** real Google Local review behavior matched back to the curated catalog. These add real popularity, positive-rate, and item co-occurrence signals without replacing the product catalog.

## Rankers

- **XGBoost ranker:** existing production-style ranker over heterogeneous retrieval, place, user, context, and cross features.
- **LightGBM LambdaRank:** guide-aligned ranking model added for comparison and resume clarity.
- **UCSD hybrid rankers:** experimental XGBoost and LightGBM rankers trained with the same synthetic session labels plus UCSD behavior features. The hybrid LightGBM slightly improves the current LightGBM baseline in `data/evaluation/hybrid_model_comparison.csv`.

## Reranker

The reranker is deterministic but uses the same contract a future LLM would use: query, constraints, intent, top candidates, returned ranked IDs, explanations, and rejected candidates. It never invents places because it only reranks catalog candidates.

## How To Read The Outputs

- `data/evaluation/full_model_comparison.csv` is the main model table.
- `data/evaluation/cold_start_metrics.csv` shows user and place segment behavior.
- `data/evaluation/experiment_memo.md` turns the offline A/B simulation into a product memo.
- `data/evaluation/ucsd_retrieval_metrics.csv` tests real UCSD users directly.
- `data/evaluation/hybrid_integration_memo.md` records whether UCSD should be promoted into serving.
