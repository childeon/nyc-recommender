from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
PLACES_PATH = BASE_DIR / "data" / "processed" / "places_features.csv"
INTERACTIONS_PATH = BASE_DIR / "data" / "interactions" / "synthetic_interactions.csv"
RECOMMENDATIONS_PATH = BASE_DIR / "data" / "model_outputs" / "baseline_recommendations.csv"
METRICS_PATH = BASE_DIR / "data" / "evaluation" / "model_metrics.csv"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    places = pd.read_csv(PLACES_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)
    recommendations = pd.read_csv(RECOMMENDATIONS_PATH)
    metrics = pd.read_csv(METRICS_PATH)

    valid_place_ids = set(places["place_id"].astype(str))
    require(
        set(interactions["place_id"].astype(str)).issubset(valid_place_ids),
        "Synthetic interactions contain place_id values outside places_features.csv",
    )
    require(
        set(recommendations["place_id"].astype(str)).issubset(valid_place_ids),
        "Recommendations contain place_id values outside places_features.csv",
    )
    require(
        interactions[["user_id", "place_id", "timestamp", "implicit_weight"]].notna().all().all(),
        "Interactions have null required fields",
    )
    require(
        (interactions["implicit_weight"].isin([5.0, 4.0, 3.0, 1.0, -1.0])).all(),
        "Interactions contain unexpected implicit weights",
    )

    splits = interactions.groupby("user_id")["split"].agg(lambda s: set(s))
    require(splits.apply(lambda values: {"train", "test"}.issubset(values)).all(), "Every user must have train and test rows")

    rec_counts = recommendations.groupby(["model_name", "user_id"]).size()
    require((rec_counts == 10).all(), "Each model/user pair must have exactly 10 recommendations")

    require(
        set(metrics["model_name"]) == {"popularity", "content_tfidf", "item_item_cf"},
        "Metrics must include popularity, content_tfidf, and item_item_cf",
    )

    print("Validation passed")
    print(f"places: {len(places)}")
    print(f"interactions: {len(interactions)}")
    print(f"recommendations: {len(recommendations)}")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
