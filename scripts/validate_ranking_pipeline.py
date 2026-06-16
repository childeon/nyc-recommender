from __future__ import annotations

import pandas as pd

from recommender_utils import BASE_DIR, load_data
from ranking_utils import (
    CANDIDATES_PATH,
    COLD_START_METRICS_PATH,
    FULL_MODEL_COMPARISON_PATH,
    LIGHTGBM_RECOMMENDATIONS_PATH,
    RANKER_RECOMMENDATIONS_PATH,
    RANKING_DATASET_PATH,
    RERANKED_RECOMMENDATIONS_PATH,
    SESSIONS_PATH,
)


METRICS_PATH = BASE_DIR / "data" / "evaluation" / "ranking_model_metrics.csv"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    places, interactions = load_data()
    sessions = pd.read_csv(SESSIONS_PATH)
    candidates = pd.read_csv(CANDIDATES_PATH)
    ranking = pd.read_csv(RANKING_DATASET_PATH)
    recommendations = pd.read_csv(RANKER_RECOMMENDATIONS_PATH)
    lightgbm_recommendations = pd.read_csv(LIGHTGBM_RECOMMENDATIONS_PATH)
    reranked_recommendations = pd.read_csv(RERANKED_RECOMMENDATIONS_PATH)
    metrics = pd.read_csv(METRICS_PATH)
    full_metrics = pd.read_csv(FULL_MODEL_COMPARISON_PATH)
    cold_metrics = pd.read_csv(COLD_START_METRICS_PATH)

    valid_place_ids = set(places["place_id"].astype(str))
    valid_session_ids = set(sessions["session_id"].astype(str))
    interaction_sessions = set(interactions["session_id"].astype(str))

    require(set(sessions["session_id"].astype(str)) == interaction_sessions, "Sessions must line up with synthetic interactions")
    require(set(sessions["target_place_id"].astype(str)).issubset(valid_place_ids), "Session targets must be valid places")
    require(set(candidates["place_id"].astype(str)).issubset(valid_place_ids), "Candidates contain invalid place IDs")
    require(set(recommendations["place_id"].astype(str)).issubset(valid_place_ids), "Ranker recommendations contain invalid place IDs")
    require(set(lightgbm_recommendations["place_id"].astype(str)).issubset(valid_place_ids), "LightGBM recommendations contain invalid place IDs")
    require(set(reranked_recommendations["place_id"].astype(str)).issubset(valid_place_ids), "Reranked recommendations contain invalid place IDs")
    require(set(candidates["session_id"].astype(str)).issubset(valid_session_ids), "Candidates contain invalid sessions")
    require(set(recommendations["session_id"].astype(str)).issubset(valid_session_ids), "Recommendations contain invalid sessions")

    required_session_cols = [
        "session_id",
        "user_id",
        "query",
        "exploration_mode",
        "start_latitude",
        "start_longitude",
        "time_budget_minutes",
        "max_travel_minutes",
        "desired_tags",
        "avoid_tags",
    ]
    sessions[["desired_tags", "avoid_tags"]] = sessions[["desired_tags", "avoid_tags"]].fillna("")
    require(sessions[required_session_cols].notna().all().all(), "Synthetic sessions have null required fields")
    require(candidates.groupby("session_id").size().min() >= 10, "Every session needs at least 10 candidates")
    require(candidates.groupby("session_id")["is_target"].sum().min() >= 1, "Every session must include its target place")
    require(ranking["label"].between(0, 3).all(), "Ranking labels must be in the 0-3 range")

    rec_counts = recommendations.groupby("session_id").size()
    require((rec_counts == 10).all(), "Every test session must have exactly 10 ranker recommendations")
    require(
        recommendations.groupby("session_id")["place_id"].nunique().eq(10).all(),
        "Ranker recommendations must not duplicate places within a session",
    )
    for frame, name in [(lightgbm_recommendations, "LightGBM"), (reranked_recommendations, "Reranker")]:
        require(frame.groupby("session_id").size().eq(10).all(), f"{name} must return exactly 10 recommendations per session")
        require(frame.groupby("session_id")["place_id"].nunique().eq(10).all(), f"{name} must not duplicate places")

    for col in ["als_score", "sequential_score", "two_tower_score"]:
        require(col in candidates.columns, f"Candidates must include {col}")
        require(candidates[col].notna().all(), f"{col} contains null values")
        require((candidates[col].astype(float).replace([float("inf"), float("-inf")], pd.NA).notna()).all(), f"{col} contains infinities")

    all_metrics = metrics[metrics["segment"] == "all"].set_index("model_name")
    require("xgboost_ranker" in all_metrics.index, "Ranking metrics must include xgboost_ranker")
    require("lightgbm_ranker" in all_metrics.index, "Ranking metrics must include lightgbm_ranker")
    require("deterministic_llm_contract_reranker" in all_metrics.index, "Ranking metrics must include reranker")
    require("popularity" in all_metrics.index, "Ranking metrics must include popularity")
    require(
        all_metrics.loc["xgboost_ranker", "ndcg_at_10"] >= all_metrics.loc["popularity", "ndcg_at_10"],
        "Ranker should beat or tie popularity on ndcg_at_10",
    )
    require(
        all_metrics.loc["xgboost_ranker", "recall_at_10"] >= all_metrics.loc["popularity", "recall_at_10"],
        "Ranker should beat or tie popularity on recall_at_10",
    )
    require(
        all_metrics.loc["lightgbm_ranker", "ndcg_at_10"] >= all_metrics.loc["popularity", "ndcg_at_10"],
        "LightGBM should beat or tie popularity on ndcg_at_10",
    )
    require(
        all_metrics.loc["lightgbm_ranker", "recall_at_10"] >= all_metrics.loc["popularity", "recall_at_10"],
        "LightGBM should beat or tie popularity on recall_at_10",
    )
    require(not full_metrics.empty, "Full model comparison must not be empty")
    require(not cold_metrics.empty, "Cold-start metrics must not be empty")

    print("Ranking pipeline validation passed")
    print(f"sessions: {len(sessions)}")
    print(f"candidates: {len(candidates)}")
    print(f"ranking rows: {len(ranking)}")
    print(f"ranker recommendations: {len(recommendations)}")
    print(all_metrics.to_string())


if __name__ == "__main__":
    main()
