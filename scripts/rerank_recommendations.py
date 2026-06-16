from __future__ import annotations

import json

import numpy as np
import pandas as pd

from recommender_utils import load_data
from ranking_utils import (
    LIGHTGBM_RECOMMENDATIONS_PATH,
    RERANKED_RECOMMENDATIONS_PATH,
    SESSIONS_PATH,
    pipe_overlap,
)


def explanation(row: pd.Series) -> str:
    reasons = []
    if row["desired_tag_overlap"] > 0:
        reasons.append("matches the requested vibe")
    if row["exploration_mode_overlap"] > 0:
        reasons.append("fits the exploration mode")
    if bool(row["travel_within_limit"]):
        reasons.append("stays within the travel limit")
    if row["novelty_score"] >= 0.5:
        reasons.append("adds some discovery value")
    if not reasons:
        reasons.append("has a strong ranker score")
    return f"{row['name']} " + " and ".join(reasons) + "."


def main() -> None:
    places, _ = load_data()
    sessions = pd.read_csv(SESSIONS_PATH).fillna("")
    ranker = pd.read_csv(LIGHTGBM_RECOMMENDATIONS_PATH)
    enriched = ranker.merge(
        sessions[
            [
                "session_id",
                "query",
                "exploration_mode",
                "desired_tags",
                "avoid_tags",
                "max_travel_minutes",
                "time_budget_minutes",
            ]
        ],
        on="session_id",
        how="left",
    ).merge(
        places[["place_id", "popularity_score", "quality_score", "novelty_score", "touristiness_score", "is_food", "is_culture"]],
        on="place_id",
        how="left",
    )
    enriched["desired_tag_overlap"] = enriched.apply(lambda row: pipe_overlap(row["vibe_tags"], row["desired_tags"]), axis=1)
    enriched["avoid_tag_overlap"] = enriched.apply(lambda row: pipe_overlap(row["vibe_tags"], row["avoid_tags"]), axis=1)
    enriched["exploration_mode_overlap"] = enriched.apply(
        lambda row: int(str(row["exploration_mode"]) in str(row["exploration_modes"]).split("|")),
        axis=1,
    )
    enriched["constraint_penalty"] = (
        0.35 * enriched["avoid_tag_overlap"]
        + 0.20 * (~enriched["travel_within_limit"].astype(bool)).astype(float)
        + 0.10 * enriched["touristiness_score"].fillna(0).astype(float)
    )
    enriched["reranker_score"] = (
        enriched["score"].astype(float)
        + 0.30 * enriched["desired_tag_overlap"]
        + 0.25 * enriched["exploration_mode_overlap"]
        + 0.15 * enriched["novelty_score"].fillna(0).astype(float)
        - enriched["constraint_penalty"]
    )

    rows = []
    contracts = []
    for session_id, group in enriched.groupby("session_id"):
        top = group.sort_values("reranker_score", ascending=False).drop_duplicates("place_id").head(10)
        rejected = group.sort_values("reranker_score", ascending=True).head(2)
        contracts.append(
            {
                "session_id": session_id,
                "user_query": str(group["query"].iloc[0]),
                "ranked_place_ids": top["place_id"].astype(str).tolist(),
                "rejected": {str(row.place_id): "Lower fit after constraints and vibe matching." for row in rejected.itertuples()},
            }
        )
        for rank, (_, row) in enumerate(top.iterrows(), start=1):
            rows.append(
                {
                    "session_id": session_id,
                    "user_id": row["user_id"],
                    "user_profile": row["user_profile"],
                    "model_name": "deterministic_llm_contract_reranker",
                    "rank": rank,
                    "place_id": row["place_id"],
                    "name": row["name"],
                    "score": float(row["reranker_score"]),
                    "reranker_score": float(row["reranker_score"]),
                    "normalized_place_type": row["normalized_place_type"],
                    "vibe_tags": row["vibe_tags"],
                    "exploration_modes": row["exploration_modes"],
                    "distance_km": row["distance_km"],
                    "travel_minutes": row["travel_minutes"],
                    "travel_within_limit": row["travel_within_limit"],
                    "explanation": explanation(row),
                }
            )

    output = pd.DataFrame(rows)
    output.attrs["llm_contract_examples"] = json.dumps(contracts[:5], indent=2)
    RERANKED_RECOMMENDATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(RERANKED_RECOMMENDATIONS_PATH, index=False)
    print(f"Saved reranked recommendations to {RERANKED_RECOMMENDATIONS_PATH} ({len(output)} rows)")
    print(json.dumps(contracts[0], indent=2))


if __name__ == "__main__":
    main()
