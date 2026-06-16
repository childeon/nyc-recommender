from __future__ import annotations

import numpy as np
import pandas as pd

from recommender_utils import load_data
from ranking_utils import (
    CANDIDATES_PATH,
    EVALUATION_DIR,
    FULL_MODEL_COMPARISON_PATH,
    COLD_START_METRICS_PATH,
    LIGHTGBM_RECOMMENDATIONS_PATH,
    RANKER_RECOMMENDATIONS_PATH,
    RERANKED_RECOMMENDATIONS_PATH,
    RETRIEVAL_MODEL_RECOMMENDATIONS_PATH,
    TWO_TOWER_RECOMMENDATIONS_PATH,
    SESSIONS_PATH,
    metric_ndcg_at_k,
    metric_recall_at_k,
    mode_diversity,
)


METRICS_PATH = EVALUATION_DIR / "ranking_model_metrics.csv"
EXAMPLES_PATH = EVALUATION_DIR / "ranking_recommendation_examples.csv"


MODEL_SCORE_COLUMNS = {
    "candidate_blend": "candidate_score",
    "popularity": "popularity_score_candidate",
    "content_semantic": "semantic_score",
    "item_item_cf": "item_item_cf_score",
    "als_matrix_factorization": "als_score",
    "sequential_embeddings": "sequential_score",
    "two_tower": "two_tower_score",
    "profile_rules": "profile_rules_score",
}


def recommendations_from_candidates(candidates: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    rows = []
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
    for model_name, score_col in MODEL_SCORE_COLUMNS.items():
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


def compute_metrics(recommendations: pd.DataFrame, sessions: pd.DataFrame, places: pd.DataFrame, segment: str = "all") -> pd.DataFrame:
    positive_sessions = sessions[
        (sessions["split"] == "test") & (sessions["target_implicit_weight"].astype(float) >= 3.0)
    ].copy()
    relevant_by_session = positive_sessions.set_index("session_id")["target_place_id"].astype(str).apply(lambda pid: {pid}).to_dict()

    recs = recommendations.merge(
        places[["place_id", "popularity_score", "novelty_score", "is_food", "is_culture"]],
        on="place_id",
        how="left",
        suffixes=("", "_place"),
    )
    rows = []
    for model_name, model_recs in recs.groupby("model_name"):
        session_scores = []
        for session_id, session_recs in model_recs.sort_values("rank").groupby("session_id"):
            relevant = relevant_by_session.get(session_id, set())
            if not relevant:
                continue
            recommended = session_recs.sort_values("rank")["place_id"].astype(str).tolist()
            session_scores.append(
                {
                    "recall_at_10": metric_recall_at_k(recommended, relevant, 10),
                    "ndcg_at_10": metric_ndcg_at_k(recommended, relevant, 10),
                    "mrr_at_10": next((1 / idx for idx, pid in enumerate(recommended[:10], start=1) if pid in relevant), 0.0),
                }
            )
        score_df = pd.DataFrame(session_scores)
        rows.append(
            {
                "segment": segment,
                "model_name": model_name,
                "evaluated_sessions": len(score_df),
                "recall_at_10": score_df["recall_at_10"].mean() if not score_df.empty else np.nan,
                "ndcg_at_10": score_df["ndcg_at_10"].mean() if not score_df.empty else np.nan,
                "mrr_at_10": score_df["mrr_at_10"].mean() if not score_df.empty else np.nan,
                "coverage": model_recs["place_id"].nunique() / places["place_id"].nunique(),
                "diversity": mode_diversity(model_recs["exploration_modes"]) / max(mode_diversity(places["exploration_modes"]), 1),
                "novelty": model_recs["novelty_score"].mean(),
                "average_popularity": model_recs["popularity_score"].mean(),
                "food_share": model_recs["is_food"].astype(float).mean(),
                "culture_share": model_recs["is_culture"].astype(float).mean(),
                "mode_diversity": mode_diversity(model_recs["exploration_modes"]),
                "travel_violation_rate": 1 - model_recs["travel_within_limit"].astype(float).mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    places, _ = load_data()
    sessions = pd.read_csv(SESSIONS_PATH)
    candidates = pd.read_csv(CANDIDATES_PATH)
    candidate_recs = recommendations_from_candidates(candidates[candidates["split"] == "test"], places)
    ranker_recs = pd.read_csv(RANKER_RECOMMENDATIONS_PATH)
    extra_recs = [ranker_recs]
    for path in [LIGHTGBM_RECOMMENDATIONS_PATH, RERANKED_RECOMMENDATIONS_PATH]:
        if path.exists():
            extra_recs.append(pd.read_csv(path))
    all_recs = pd.concat([candidate_recs, *extra_recs], ignore_index=True)

    metric_frames = [compute_metrics(all_recs, sessions, places, "all")]
    for profile, profile_sessions in sessions[sessions["split"] == "test"].groupby("user_profile"):
        profile_ids = set(profile_sessions["session_id"])
        metric_frames.append(compute_metrics(all_recs[all_recs["session_id"].isin(profile_ids)], profile_sessions, places, profile))
    metrics = pd.concat(metric_frames, ignore_index=True).sort_values(["segment", "model_name"])

    train_counts = pd.read_csv(SESSIONS_PATH)
    train_counts = train_counts[train_counts["split"] == "train"].groupby("user_id").size()
    user_segments = {}
    for user_id, count in train_counts.items():
        if count < 5:
            user_segments[user_id] = "user_cold_start_lt5"
        elif count <= 20:
            user_segments[user_id] = "user_regular_5_20"
        else:
            user_segments[user_id] = "user_power_gt20"

    cold_frames = []
    sessions_with_segments = sessions.copy()
    sessions_with_segments["cold_segment"] = sessions_with_segments["user_id"].map(user_segments).fillna("user_cold_start_lt5")
    for segment, segment_sessions in sessions_with_segments[sessions_with_segments["split"] == "test"].groupby("cold_segment"):
        ids = set(segment_sessions["session_id"])
        cold_frames.append(compute_metrics(all_recs[all_recs["session_id"].isin(ids)], segment_sessions, places, segment))

    long_tail_cutoff = places["popularity_score"].quantile(0.30)
    long_tail_places = set(places[places["popularity_score"] <= long_tail_cutoff]["place_id"].astype(str))
    popular_places = set(places[places["popularity_score"] >= places["popularity_score"].quantile(0.70)]["place_id"].astype(str))
    for name, place_set in [("place_long_tail", long_tail_places), ("place_popular", popular_places)]:
        place_recs = all_recs[all_recs["place_id"].astype(str).isin(place_set)]
        cold_frames.append(compute_metrics(place_recs, sessions, places, name))
    cold_metrics = pd.concat(cold_frames, ignore_index=True).sort_values(["segment", "model_name"])

    sample_sessions = sessions[sessions["split"] == "test"][["user_profile", "session_id"]].drop_duplicates().groupby("user_profile").head(1)
    examples = all_recs.merge(sample_sessions, on=["user_profile", "session_id"], how="inner")
    examples = examples.sort_values(["user_profile", "model_name", "rank"])

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)
    metrics[metrics["segment"] == "all"].to_csv(FULL_MODEL_COMPARISON_PATH, index=False)
    cold_metrics.to_csv(COLD_START_METRICS_PATH, index=False)
    examples.to_csv(EXAMPLES_PATH, index=False)
    candidate_recs.to_csv(RETRIEVAL_MODEL_RECOMMENDATIONS_PATH, index=False)
    candidate_recs[candidate_recs["model_name"] == "two_tower"].to_csv(TWO_TOWER_RECOMMENDATIONS_PATH, index=False)
    print(f"Saved ranking metrics to {METRICS_PATH}")
    print(f"Saved full model comparison to {FULL_MODEL_COMPARISON_PATH}")
    print(f"Saved cold-start metrics to {COLD_START_METRICS_PATH}")
    print(f"Saved ranking examples to {EXAMPLES_PATH}")
    print(metrics[metrics["segment"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
