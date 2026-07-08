from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

# lightgbm's sklearn wrapper warns on every predict() call when fit and predict
# both use plain ndarrays - harmless here, but it floods stdout across 10k users.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

from evaluate_ranking import compute_metrics
from recommender_utils import load_data
from ranking_utils import (
    FULL_MODEL_COMPARISON_PATH,
    LIGHTGBM_RECOMMENDATIONS_PATH,
    RANKER_RECOMMENDATIONS_PATH,
    SESSIONS_PATH,
    metric_ndcg_at_k,
    metric_recall_at_k,
    minmax,
)
from ucsd_hybrid_utils import (
    HYBRID_CANDIDATES_PATH,
    HYBRID_LIGHTGBM_RECOMMENDATIONS_PATH,
    HYBRID_MEMO_PATH,
    HYBRID_MODEL_COMPARISON_PATH,
    HYBRID_XGB_RECOMMENDATIONS_PATH,
    POSITIVE_WEIGHT,
    UCSD_RETRIEVAL_METRICS_PATH,
    als_item_similarity,
    chronological_split,
    item_statistics,
    load_high_medium_matched_ucsd,
    user_item_matrix,
)


RANKER_ITEM_FEATURES = [
    "rating",
    "popularity_score",
    "quality_score",
    "novelty_score",
    "touristiness_score",
    "is_food",
    "is_culture",
    "is_outdoor",
    "is_performance",
]
RANKER_NEGATIVES_PER_POSITIVE = 12
RANKER_HARD_NEGATIVE_RATIO = 0.0
MAX_RANKER_TRAIN_USERS = 30000
RANKER_SEED = 2026
DEFAULT_LGB_PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31)
BLEND_ALPHA = 0.20


def catalog_feature_matrix(places: pd.DataFrame, item_stats: pd.DataFrame) -> np.ndarray:
    base = places[RANKER_ITEM_FEATURES].copy()
    base["rating"] = base["rating"].fillna(base["rating"].median()).astype(float)
    for col in RANKER_ITEM_FEATURES[1:]:
        base[col] = base[col].fillna(0).astype(float)
    stats = item_stats.set_index("place_id").reindex(places["place_id"].astype(str)).fillna(0)
    ucsd_cols = stats[["ucsd_review_count_score", "ucsd_positive_rate_score", "ucsd_quality_score", "ucsd_behavior_score"]]
    combined = pd.concat([base.reset_index(drop=True), ucsd_cols.reset_index(drop=True)], axis=1)
    return combined.to_numpy(dtype=np.float32)


def sample_negatives(
    rng: np.random.Generator,
    candidate_pool: np.ndarray,
    count: int,
    hard_ratio: float,
    temptation: np.ndarray,
) -> np.ndarray:
    """hard_ratio > 0 biases negatives toward high CF/ALS/popularity items. Tested this on a
    validation split expecting it to force more personalization signal into the model; it
    backfired (NDCG@10 0.11 -> 0.02 at hard_ratio=0.8) because those "hard" candidates are
    exactly the implicit-feedback false negatives - items the user probably would like but
    hasn't reviewed - so the model gets punished for scoring them highly. Default is 0.0."""
    if count <= 0 or candidate_pool.size == 0:
        return np.array([], dtype=int)
    hard_count = min(int(round(count * hard_ratio)), candidate_pool.size)
    hard_pool_size = min(candidate_pool.size, max(hard_count * 3, hard_count))
    hard_candidates = candidate_pool[np.argsort(-temptation[candidate_pool])[:hard_pool_size]]
    hard_pick = rng.choice(hard_candidates, size=min(hard_count, hard_candidates.size), replace=False) if hard_count else np.array([], dtype=int)
    remaining_pool = np.setdiff1d(candidate_pool, hard_pick, assume_unique=False)
    random_count = min(count - hard_pick.size, remaining_pool.size)
    random_pick = rng.choice(remaining_pool, size=random_count, replace=False) if random_count > 0 else np.array([], dtype=int)
    return np.concatenate([hard_pick, random_pick]).astype(int)


def train_ucsd_ranker(
    train: pd.DataFrame,
    train_matrix: sparse.csr_matrix,
    user_to_idx: dict[str, int],
    place_to_idx: dict[str, int],
    item_similarity: sparse.csr_matrix,
    als_similarity: sparse.csr_matrix,
    catalog_features: np.ndarray,
    negatives_per_positive: int = RANKER_NEGATIVES_PER_POSITIVE,
    hard_negative_ratio: float = RANKER_HARD_NEGATIVE_RATIO,
    max_train_users: int = MAX_RANKER_TRAIN_USERS,
    lgb_params: dict | None = None,
):
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise SystemExit(
            "lightgbm is required for the real UCSD ranker. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc

    rng = np.random.default_rng(RANKER_SEED)
    matched = train[train["place_id"].astype(str).isin(place_to_idx)]
    by_user = matched.groupby("user_id")

    users = [user_id for user_id in user_to_idx if user_id in by_user.groups]
    if len(users) > max_train_users:
        users = sorted(rng.choice(users, size=max_train_users, replace=False).tolist())

    all_idx = np.arange(catalog_features.shape[0])
    catalog_popularity = minmax(catalog_features[:, RANKER_ITEM_FEATURES.index("popularity_score")])
    x_rows: list[np.ndarray] = []
    groups: list[int] = []
    for user_id in users:
        user_rows = by_user.get_group(user_id)
        positive_ids = user_rows.loc[user_rows["implicit_weight"].astype(float) >= POSITIVE_WEIGHT, "place_id"].astype(str)
        positive_idx = {place_to_idx[pid] for pid in positive_ids if pid in place_to_idx}
        if not positive_idx:
            continue
        seen_idx = {place_to_idx[pid] for pid in user_rows["place_id"].astype(str) if pid in place_to_idx}
        negative_pool = np.setdiff1d(all_idx, np.fromiter(seen_idx, dtype=int), assume_unique=False)
        negative_count = min(len(negative_pool), len(positive_idx) * negatives_per_positive)

        user_vector = train_matrix[user_to_idx[user_id]]
        cf_scores = (user_vector @ item_similarity).toarray().ravel()
        als_scores = (user_vector @ als_similarity).toarray().ravel()
        temptation = 0.5 * minmax(cf_scores) + 0.3 * minmax(als_scores) + 0.2 * catalog_popularity
        negative_idx = sample_negatives(rng, negative_pool, negative_count, hard_negative_ratio, temptation)

        example_idx = list(positive_idx) + negative_idx.tolist()
        labels = [1] * len(positive_idx) + [0] * len(negative_idx)
        for idx, label in zip(example_idx, labels):
            x_rows.append(np.append(catalog_features[idx], [cf_scores[idx], als_scores[idx], label]))
        groups.append(len(example_idx))

    if not x_rows:
        return None

    matrix = np.vstack(x_rows)
    x_train, y_train = matrix[:, :-1], matrix[:, -1]
    params = {**DEFAULT_LGB_PARAMS, **(lgb_params or {})}
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=RANKER_SEED,
        verbose=-1,
        **params,
    )
    ranker.fit(x_train, y_train, group=groups)
    return ranker


HYBRID_CANDIDATE_SCORE_COLUMNS = {
    "candidate_blend_hybrid_ucsd": "candidate_score",
    "synthetic_candidate_blend": "synthetic_candidate_score",
    "ucsd_behavior_prior": "ucsd_behavior_score",
    "ucsd_cooccurrence_prior": "ucsd_cooccurrence_score",
}


def recommendations_from_hybrid_candidates(candidates: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    enriched = candidates.merge(
        places[
            [
                "place_id",
                "name",
                "normalized_place_type",
                "vibe_tags",
                "exploration_modes",
                "popularity_score",
                "novelty_score",
                "is_food",
                "is_culture",
            ]
        ],
        on="place_id",
        how="left",
    )
    rows = []
    for model_name, score_col in HYBRID_CANDIDATE_SCORE_COLUMNS.items():
        scored = enriched.sort_values(["session_id", score_col], ascending=[True, False])
        for session_id, group in scored.groupby("session_id"):
            top = group.drop_duplicates("place_id").head(10)
            for rank, (_, row) in enumerate(top.iterrows(), start=1):
                rows.append(
                    {
                        "session_id": session_id,
                        "user_id": row["user_id"],
                        "user_profile": row["user_profile"],
                        "model_name": model_name,
                        "rank": rank,
                        "place_id": row["place_id"],
                        "name": row["name"],
                        "score": row[score_col],
                        "normalized_place_type": row["normalized_place_type"],
                        "vibe_tags": row["vibe_tags"],
                        "exploration_modes": row["exploration_modes"],
                        "distance_km": row["distance_km"],
                        "travel_minutes": row["travel_minutes"],
                        "travel_within_limit": row["travel_within_limit"],
                    }
                )
    return pd.DataFrame(rows)


def top_k_from_scores(scores: np.ndarray, seen_idx: set[int], k: int = 10) -> list[int]:
    masked = np.nan_to_num(scores.astype(float), nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
    if seen_idx:
        masked[list(seen_idx)] = -np.inf
    return [int(idx) for idx in np.argsort(-masked)[:k] if np.isfinite(masked[idx])]


def ucsd_retrieval_benchmark(places: pd.DataFrame, max_users: int = 10000) -> pd.DataFrame:
    interactions = load_high_medium_matched_ucsd()
    eligible_users = interactions.groupby("user_id")["place_id"].nunique()
    interactions = interactions[interactions["user_id"].isin(eligible_users[eligible_users >= 2].index)].copy()
    train, test = chronological_split(interactions)
    relevant = test[test["implicit_weight"].astype(float) >= 3.0].copy()
    relevant_by_user = relevant.groupby("user_id")["place_id"].apply(lambda values: set(values.astype(str))).to_dict()
    seen_by_user = train.groupby("user_id")["place_id"].apply(lambda values: set(values.astype(str))).to_dict()

    place_ids = places["place_id"].astype(str).tolist()
    place_to_idx = {place_id: idx for idx, place_id in enumerate(place_ids)}
    train_matrix, user_to_idx, _ = user_item_matrix(places, train)
    item_user = normalize(train_matrix.T, norm="l2", axis=1)
    item_similarity = item_user @ item_user.T
    als_similarity = np.nan_to_num(als_item_similarity(places, train), nan=0.0, posinf=0.0, neginf=0.0)
    als_similarity_sparse = sparse.csr_matrix(als_similarity)
    popularity = np.zeros(len(place_ids), dtype=float)
    pop_group = train[train["implicit_weight"].astype(float) > 0].groupby("place_id")["implicit_weight"].sum()
    for place_id, score in pop_group.items():
        if str(place_id) in place_to_idx:
            popularity[place_to_idx[str(place_id)]] = float(score)

    catalog_features = catalog_feature_matrix(places, item_statistics(places, train))
    ranker = train_ucsd_ranker(
        train, train_matrix, user_to_idx, place_to_idx, item_similarity, als_similarity_sparse, catalog_features
    )

    rows = []
    models = ["ucsd_popularity", "ucsd_item_item_cf", "ucsd_als_item_affinity"]
    if ranker is not None:
        models.append("ucsd_lightgbm_ranker")
        models.append("ucsd_ranker_cf_blend")
    session_scores = {model: [] for model in models}
    eligible_eval_users = sorted(user_id for user_id in relevant_by_user if user_id in user_to_idx)
    if len(eligible_eval_users) > max_users:
        rng = np.random.default_rng(2026)
        eligible_eval_users = sorted(rng.choice(eligible_eval_users, size=max_users, replace=False).tolist())

    for user_id in eligible_eval_users:
        relevant_places = relevant_by_user[user_id]
        if not relevant_places or user_id not in user_to_idx:
            continue
        seen_idx = {place_to_idx[pid] for pid in seen_by_user.get(user_id, set()) if pid in place_to_idx}
        relevant_idx = {place_to_idx[pid] for pid in relevant_places if pid in place_to_idx}
        if not relevant_idx:
            continue
        user_vector = train_matrix[user_to_idx[user_id]]
        cf_scores = (user_vector @ item_similarity).toarray().ravel()
        als_scores = (user_vector @ als_similarity_sparse).toarray().ravel()
        model_scores = {
            "ucsd_popularity": popularity,
            "ucsd_item_item_cf": cf_scores,
            "ucsd_als_item_affinity": als_scores,
        }
        if ranker is not None:
            ranker_features = np.hstack([catalog_features, cf_scores[:, None], als_scores[:, None]])
            ranker_scores = ranker.predict(ranker_features)
            model_scores["ucsd_lightgbm_ranker"] = ranker_scores
            # the ranker alone underperforms raw CF (see scripts note above), but a light
            # blend on top of CF beats CF alone on validation - retrieve-then-rerank, not
            # rerank-from-scratch.
            model_scores["ucsd_ranker_cf_blend"] = BLEND_ALPHA * minmax(ranker_scores) + (1 - BLEND_ALPHA) * minmax(cf_scores)
        for model_name, scores in model_scores.items():
            rec_idx = top_k_from_scores(scores, seen_idx, 10)
            recommended = [place_ids[idx] for idx in rec_idx]
            relevant_ids = {place_ids[idx] for idx in relevant_idx}
            session_scores[model_name].append(
                {
                    "recall_at_10": metric_recall_at_k(recommended, relevant_ids, 10),
                    "ndcg_at_10": metric_ndcg_at_k(recommended, relevant_ids, 10),
                    "mrr_at_10": next((1 / rank for rank, pid in enumerate(recommended[:10], start=1) if pid in relevant_ids), 0.0),
                    "recommended": recommended,
                }
            )

    for model_name in models:
        model_scores = pd.DataFrame(session_scores[model_name])
        recommended_places = set()
        if not model_scores.empty:
            for recs in model_scores["recommended"]:
                recommended_places.update(recs)
        rows.append(
            {
                "model_name": model_name,
                "evaluated_users": len(model_scores),
                "recall_at_10": model_scores["recall_at_10"].mean() if not model_scores.empty else np.nan,
                "ndcg_at_10": model_scores["ndcg_at_10"].mean() if not model_scores.empty else np.nan,
                "mrr_at_10": model_scores["mrr_at_10"].mean() if not model_scores.empty else np.nan,
                "coverage": len(recommended_places) / len(place_ids),
                "ucsd_train_interactions": len(train),
                "ucsd_test_interactions": len(test),
            }
        )
    return pd.DataFrame(rows)


def write_memo(hybrid_metrics: pd.DataFrame, ucsd_metrics: pd.DataFrame) -> None:
    all_rows = hybrid_metrics[hybrid_metrics["segment"] == "all"].copy()
    baseline = all_rows[all_rows["model_name"] == "lightgbm_ranker"]
    hybrid = all_rows[all_rows["model_name"] == "lightgbm_ranker_hybrid_ucsd"]
    if not baseline.empty and not hybrid.empty:
        ndcg_delta = float(hybrid["ndcg_at_10"].iloc[0] - baseline["ndcg_at_10"].iloc[0])
        recall_delta = float(hybrid["recall_at_10"].iloc[0] - baseline["recall_at_10"].iloc[0])
    else:
        ndcg_delta = np.nan
        recall_delta = np.nan
    best_ucsd = ucsd_metrics.sort_values("ndcg_at_10", ascending=False).head(1)
    best_ucsd_text = (
        f"{best_ucsd['model_name'].iloc[0]} with NDCG@10 {best_ucsd['ndcg_at_10'].iloc[0]:.4f}"
        if not best_ucsd.empty
        else "not available"
    )
    promote = bool(np.isfinite(ndcg_delta) and np.isfinite(recall_delta) and ndcg_delta >= 0 and recall_delta >= 0)
    memo = f"""# UCSD Hybrid Integration Memo

## Decision
{"Promote UCSD hybrid scoring for a serving experiment." if promote else "Keep UCSD hybrid scoring experimental for now."}

## Ranking Comparison
- Hybrid LightGBM vs current LightGBM NDCG@10 delta: {ndcg_delta:.4f}
- Hybrid LightGBM vs current LightGBM Recall@10 delta: {recall_delta:.4f}
- Best UCSD-only real-user retrieval result: {best_ucsd_text}

## Interpretation
UCSD gives us real historical Google reviewer behavior on the matched catalog subset. That is useful for collaborative realism, especially item popularity and co-occurrence priors. The hybrid ranker should only be promoted if it matches or beats the synthetic-only ranker while preserving culture share, food share, coverage, and travel constraints.

## Caveat
The UCSD data is still historical review behavior, not in-app itinerary behavior. It improves recommender training realism, but it does not prove real product lift without future app feedback.
"""
    HYBRID_MEMO_PATH.parent.mkdir(parents=True, exist_ok=True)
    HYBRID_MEMO_PATH.write_text(memo)


def main() -> None:
    places, _ = load_data()
    sessions = pd.read_csv(SESSIONS_PATH)
    hybrid_candidates = pd.read_csv(HYBRID_CANDIDATES_PATH)
    hybrid_candidate_recs = recommendations_from_hybrid_candidates(hybrid_candidates[hybrid_candidates["split"] == "test"], places)
    hybrid_ranker_recs = [
        pd.read_csv(HYBRID_XGB_RECOMMENDATIONS_PATH),
        pd.read_csv(HYBRID_LIGHTGBM_RECOMMENDATIONS_PATH),
    ]
    current_recs = []
    for path in [RANKER_RECOMMENDATIONS_PATH, LIGHTGBM_RECOMMENDATIONS_PATH]:
        if path.exists():
            current_recs.append(pd.read_csv(path))
    all_recs = pd.concat([hybrid_candidate_recs, *hybrid_ranker_recs, *current_recs], ignore_index=True)

    metric_frames = [compute_metrics(all_recs, sessions, places, "all")]
    for profile, profile_sessions in sessions[sessions["split"] == "test"].groupby("user_profile"):
        ids = set(profile_sessions["session_id"])
        metric_frames.append(compute_metrics(all_recs[all_recs["session_id"].isin(ids)], profile_sessions, places, profile))
    hybrid_metrics = pd.concat(metric_frames, ignore_index=True).sort_values(["segment", "model_name"])

    ucsd_metrics = ucsd_retrieval_benchmark(places)
    if FULL_MODEL_COMPARISON_PATH.exists():
        current_metrics = pd.read_csv(FULL_MODEL_COMPARISON_PATH)
        current_metrics["metric_source"] = "current_pipeline"
    else:
        current_metrics = pd.DataFrame()
    hybrid_metrics["metric_source"] = "hybrid_ucsd_experiment"
    combined = pd.concat([current_metrics, hybrid_metrics], ignore_index=True, sort=False)

    HYBRID_MODEL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    hybrid_metrics.to_csv(HYBRID_MODEL_COMPARISON_PATH, index=False)
    ucsd_metrics.to_csv(UCSD_RETRIEVAL_METRICS_PATH, index=False)
    write_memo(hybrid_metrics, ucsd_metrics)

    print(f"Saved hybrid model comparison to {HYBRID_MODEL_COMPARISON_PATH}")
    print(f"Saved UCSD retrieval metrics to {UCSD_RETRIEVAL_METRICS_PATH}")
    print(f"Saved hybrid integration memo to {HYBRID_MEMO_PATH}")
    print("\nHybrid all-segment metrics:")
    print(hybrid_metrics[hybrid_metrics["segment"] == "all"].to_string(index=False))
    print("\nUCSD-only retrieval metrics:")
    print(ucsd_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
