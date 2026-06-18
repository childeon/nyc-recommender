from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recommender_utils import BASE_DIR, PLACES_PATH, INTERACTIONS_PATH as SYNTHETIC_INTERACTIONS_PATH


UCSD_DIR = BASE_DIR / "data" / "ucsd_google_local"
UCSD_INTERACTIONS_PATH = BASE_DIR / "data" / "interactions" / "ucsd_google_local_interactions.csv"
BEST_MATCHES_PATH = UCSD_DIR / "ucsd_catalog_best_matches.csv"
COMPARISON_PATH = UCSD_DIR / "ucsd_synthetic_comparison.csv"
DECISION_MEMO_PATH = UCSD_DIR / "ucsd_integration_decision.md"


def chronological_split(interactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = interactions.sort_values(["user_id", "timestamp"]).copy()
    ordered["_rank"] = ordered.groupby("user_id").cumcount()
    ordered["_count"] = ordered.groupby("user_id")["place_id"].transform("count")
    cutoff = (ordered["_count"] * 0.8).clip(lower=1).astype(int)
    train = ordered[ordered["_rank"] < cutoff].drop(columns=["_rank", "_count"])
    test = ordered[ordered["_rank"] >= cutoff].drop(columns=["_rank", "_count"])
    return train, test


def density_summary(name: str, interactions: pd.DataFrame, places: pd.DataFrame) -> dict[str, object]:
    if interactions.empty:
        return {
            "dataset": name,
            "interactions": 0,
            "users": 0,
            "places": 0,
            "users_with_2plus_places": 0,
            "users_with_5plus_interactions": 0,
            "places_with_5plus_interactions": 0,
            "positive_interactions": 0,
            "mean_interactions_per_user": 0.0,
            "mean_interactions_per_place": 0.0,
            "catalog_coverage": 0.0,
            "food_share": np.nan,
            "culture_share": np.nan,
        }
    place_counts = interactions.groupby("place_id").size()
    user_counts = interactions.groupby("user_id").size()
    user_place_counts = interactions.groupby("user_id")["place_id"].nunique()
    enriched = interactions.merge(places[["place_id", "is_food", "is_culture", "normalized_place_type"]], on="place_id", how="left")
    return {
        "dataset": name,
        "interactions": int(len(interactions)),
        "users": int(interactions["user_id"].nunique()),
        "places": int(interactions["place_id"].nunique()),
        "users_with_2plus_places": int((user_place_counts >= 2).sum()),
        "users_with_5plus_interactions": int((user_counts >= 5).sum()),
        "places_with_5plus_interactions": int((place_counts >= 5).sum()),
        "positive_interactions": int((interactions["implicit_weight"].astype(float) >= 3.0).sum()),
        "mean_interactions_per_user": float(user_counts.mean()),
        "mean_interactions_per_place": float(place_counts.mean()),
        "catalog_coverage": float(interactions["place_id"].nunique() / places["place_id"].nunique()),
        "food_share": float(enriched["is_food"].mean()),
        "culture_share": float(enriched["is_culture"].mean()),
    }


def popularity_recall_at_10(interactions: pd.DataFrame) -> dict[str, float]:
    eligible = interactions.groupby("user_id").filter(lambda group: len(group) >= 2).copy()
    if eligible.empty:
        return {"evaluated_users": 0, "popularity_recall_at_10": np.nan}
    train, test = chronological_split(eligible)
    positives = train[train["implicit_weight"].astype(float) >= 3.0]
    if positives.empty:
        positives = train[train["implicit_weight"].astype(float) > 0]
    popularity = positives.groupby("place_id")["implicit_weight"].sum().sort_values(ascending=False)
    if popularity.empty:
        return {"evaluated_users": 0, "popularity_recall_at_10": np.nan}
    top_global = popularity.index.astype(str).tolist()
    relevant = test[test["implicit_weight"].astype(float) >= 3.0]
    relevant_by_user = relevant.groupby("user_id")["place_id"].apply(lambda values: set(values.astype(str))).to_dict()
    seen_by_user = train.groupby("user_id")["place_id"].apply(lambda values: set(values.astype(str))).to_dict()
    scores = []
    for user_id, relevant_places in relevant_by_user.items():
        seen = seen_by_user.get(user_id, set())
        recs = [place_id for place_id in top_global if place_id not in seen][:10]
        if relevant_places:
            scores.append(len(set(recs) & relevant_places) / len(relevant_places))
    return {
        "evaluated_users": len(scores),
        "popularity_recall_at_10": float(np.mean(scores)) if scores else np.nan,
    }


def write_decision_memo(summary: pd.DataFrame, ucsd: pd.DataFrame, matches: pd.DataFrame) -> None:
    ucsd_row = summary[summary["dataset"] == "ucsd_google_local"].iloc[0]
    enough_for_cf = int(ucsd_row["users_with_2plus_places"]) >= 50 and int(ucsd_row["places_with_5plus_interactions"]) >= 50
    recommendation = (
        "Use UCSD as a real collaborative-filtering supplement in the next modeling pass."
        if enough_for_cf
        else "Keep UCSD as an audit/enrichment layer for now; overlap is too sparse for full training."
    )
    high_medium = matches[matches["match_confidence"].isin(["high", "medium"])]
    memo = f"""# UCSD Google Local Integration Decision

## Result
{recommendation}

## Overlap
- Matched catalog places, high/medium confidence: {high_medium['place_id'].nunique()}
- Retained UCSD interactions: {len(ucsd)}
- Unique UCSD users: {ucsd['user_id'].nunique() if not ucsd.empty else 0}
- Users with 2+ matched places: {int(ucsd_row['users_with_2plus_places'])}
- Places with 5+ interactions: {int(ucsd_row['places_with_5plus_interactions'])}

## Interpretation
UCSD Google Local is real historical Google review behavior, so it is valuable for collaborative filtering and sequential recommendation rehearsal. It should not replace the curated Google Places product catalog because the raw New York business universe contains many non-experience businesses and closed/noisy records.

## Next Step
Keep synthetic sessions as the ranking scaffold. Add UCSD as an optional real-interaction source for collaborative retrieval experiments once we decide to run a hybrid model pass.
"""
    DECISION_MEMO_PATH.write_text(memo)


def main() -> None:
    places = pd.read_csv(PLACES_PATH)
    synthetic = pd.read_csv(SYNTHETIC_INTERACTIONS_PATH)
    ucsd = pd.read_csv(UCSD_INTERACTIONS_PATH) if UCSD_INTERACTIONS_PATH.exists() else pd.DataFrame()
    matches = pd.read_csv(BEST_MATCHES_PATH) if BEST_MATCHES_PATH.exists() else pd.DataFrame()

    summary_rows = [
        density_summary("synthetic_only", synthetic, places),
        density_summary("ucsd_google_local", ucsd, places),
    ]
    if not ucsd.empty:
        hybrid = pd.concat(
            [
                synthetic.assign(dataset_source="synthetic"),
                ucsd.assign(user_profile="unknown", session_id="", rank_source="", split="", dataset_source="ucsd_google_local"),
            ],
            ignore_index=True,
            sort=False,
        )
    else:
        hybrid = synthetic.copy()
    summary_rows.append(density_summary("hybrid_synthetic_ucsd", hybrid, places))

    summary = pd.DataFrame(summary_rows)
    recall_rows = []
    for name, frame in [("synthetic_only", synthetic), ("ucsd_google_local", ucsd), ("hybrid_synthetic_ucsd", hybrid)]:
        metrics = popularity_recall_at_10(frame)
        metrics["dataset"] = name
        recall_rows.append(metrics)
    recall = pd.DataFrame(recall_rows)
    output = summary.merge(recall, on="dataset", how="left")

    UCSD_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(COMPARISON_PATH, index=False)
    write_decision_memo(output, ucsd, matches)
    print(f"Saved comparison to {COMPARISON_PATH}")
    print(f"Saved decision memo to {DECISION_MEMO_PATH}")
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
