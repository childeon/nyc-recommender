from __future__ import annotations

import pandas as pd

from recommender_utils import BASE_DIR, PLACES_PATH


UCSD_DIR = BASE_DIR / "data" / "ucsd_google_local"
INTERACTIONS_PATH = BASE_DIR / "data" / "interactions" / "ucsd_google_local_interactions.csv"
BEST_MATCHES_PATH = UCSD_DIR / "ucsd_catalog_best_matches.csv"
OVERLAP_SUMMARY_PATH = UCSD_DIR / "ucsd_overlap_summary.csv"
REVIEW_SUMMARY_PATH = UCSD_DIR / "ucsd_review_summary.csv"
COMPARISON_PATH = UCSD_DIR / "ucsd_synthetic_comparison.csv"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    places = pd.read_csv(PLACES_PATH)
    matches = pd.read_csv(BEST_MATCHES_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)
    overlap = pd.read_csv(OVERLAP_SUMMARY_PATH)
    reviews = pd.read_csv(REVIEW_SUMMARY_PATH)
    comparison = pd.read_csv(COMPARISON_PATH)

    valid_place_ids = set(places["place_id"].astype(str))
    usable_matches = matches[matches["match_confidence"].isin(["high", "medium"])]
    valid_gmap_ids = set(usable_matches["gmap_id"].astype(str))

    require(set(matches["place_id"].astype(str)).issubset(valid_place_ids), "Matches contain invalid place_id values")
    require(set(interactions["place_id"].astype(str)).issubset(valid_place_ids), "UCSD interactions contain invalid place_id values")
    require(set(interactions["gmap_id"].astype(str)).issubset(valid_gmap_ids), "UCSD interactions contain unmatched gmap_id values")
    require(
        interactions[["user_id", "place_id", "gmap_id", "rating", "timestamp"]].notna().all().all(),
        "UCSD interactions contain null required fields",
    )
    require(
        interactions["implicit_weight"].astype(float).isin([4.0, 3.0, 1.0, -1.0]).all(),
        "UCSD interactions contain unexpected implicit weights",
    )
    require(
        interactions["event_type"].isin(["rated_5", "saved", "clicked", "dismissed"]).all(),
        "UCSD interactions contain unexpected event types",
    )

    required_metrics = {
        "metadata_rows",
        "matched_catalog_places_high_medium",
        "retained_review_rows",
        "unique_users",
        "users_with_2plus_matched_reviews",
        "places_with_5plus_reviews",
    }
    summary_metrics = set(overlap["metric"]) | set(reviews["metric"])
    require(required_metrics.issubset(summary_metrics), "UCSD summaries are missing required metrics")
    require(
        {"synthetic_only", "ucsd_google_local", "hybrid_synthetic_ucsd"}.issubset(set(comparison["dataset"])),
        "UCSD comparison is missing required dataset rows",
    )

    print("UCSD Google Local validation passed")
    print(f"best matches: {len(matches)}")
    print(f"usable high/medium matches: {len(usable_matches)}")
    print(f"interactions: {len(interactions)}")
    print(f"users: {interactions['user_id'].nunique()}")
    print(f"places: {interactions['place_id'].nunique()}")


if __name__ == "__main__":
    main()
