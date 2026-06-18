from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from recommender_utils import load_data
from ranking_utils import (
    SESSIONS_PATH,
    add_location_features,
    bool_value,
    label_from_event,
    minmax,
    pipe_overlap,
)
from train_ranker import make_ranker_recommendations, train_lightgbm_ranker, train_xgboost_ranker
from ucsd_hybrid_utils import (
    HYBRID_CANDIDATES_PATH,
    HYBRID_FEATURES_PATH,
    HYBRID_LIGHTGBM_MODEL_PATH,
    HYBRID_LIGHTGBM_RECOMMENDATIONS_PATH,
    HYBRID_RANKING_DATASET_PATH,
    HYBRID_XGB_MODEL_PATH,
    HYBRID_XGB_RECOMMENDATIONS_PATH,
)


HYBRID_FEATURES = [
    "rating",
    "rating_count_log",
    "popularity_score",
    "quality_score",
    "novelty_score",
    "touristiness_score",
    "is_food",
    "is_culture",
    "is_outdoor",
    "is_performance",
    "is_quiet_candidate",
    "is_iconic",
    "is_hidden_gem_candidate",
    "is_neighborhood_anchor",
    "candidate_score",
    "synthetic_candidate_score",
    "popularity_score_candidate",
    "semantic_score",
    "item_item_cf_score",
    "als_score",
    "sequential_score",
    "two_tower_score",
    "profile_rules_score",
    "ucsd_popularity_score",
    "ucsd_positive_rate_score",
    "ucsd_cooccurrence_score",
    "ucsd_behavior_score",
    "distance_km",
    "travel_minutes",
    "travel_within_limit",
    "tag_match",
    "mode_match",
    "desired_tag_overlap",
    "avoid_tag_overlap",
    "exploration_mode_overlap",
    "distance_fit",
]


def build_hybrid_ranking_dataset() -> pd.DataFrame:
    places, _ = load_data()
    places = add_location_features(places)
    sessions = pd.read_csv(SESSIONS_PATH)
    candidates = pd.read_csv(HYBRID_CANDIDATES_PATH)

    dataset = candidates.merge(places, on="place_id", how="left", suffixes=("", "_place")).merge(
        sessions[
            [
                "session_id",
                "query",
                "exploration_mode",
                "desired_tags",
                "avoid_tags",
                "target_event_type",
                "target_implicit_weight",
                "max_travel_minutes",
                "time_budget_minutes",
            ]
        ],
        on="session_id",
        how="left",
    )
    dataset["label"] = np.where(
        dataset["is_target"],
        dataset.apply(lambda row: label_from_event(row["target_event_type"], float(row["target_implicit_weight"])), axis=1),
        0,
    )
    dataset["rating"] = dataset["rating"].fillna(dataset["rating"].median()).astype(float)
    dataset["rating_count_log"] = np.log1p(dataset["rating_count"].fillna(0).astype(float))
    dataset["distance_fit"] = 1 - np.clip(dataset["travel_minutes"] / dataset["max_travel_minutes"].clip(lower=1), 0, 1)
    dataset["desired_tag_overlap"] = dataset.apply(lambda row: pipe_overlap(row["vibe_tags"], row["desired_tags"]), axis=1)
    dataset["avoid_tag_overlap"] = dataset.apply(lambda row: pipe_overlap(row["vibe_tags"], row["avoid_tags"]), axis=1)
    dataset["exploration_mode_overlap"] = dataset.apply(
        lambda row: int(str(row["exploration_mode"]) in str(row["exploration_modes"]).split("|")),
        axis=1,
    )

    for col in [
        "is_food",
        "is_culture",
        "is_outdoor",
        "is_performance",
        "is_quiet_candidate",
        "is_iconic",
        "is_hidden_gem_candidate",
        "is_neighborhood_anchor",
        "travel_within_limit",
    ]:
        dataset[col] = dataset[col].apply(bool_value)

    for col in [
        "rating_count_log",
        "distance_km",
        "travel_minutes",
        "desired_tag_overlap",
        "avoid_tag_overlap",
        "exploration_mode_overlap",
    ]:
        dataset[f"{col}_scaled"] = minmax(dataset[col].to_numpy(dtype=float))
    return dataset


def hybrid_feature_frame(dataset: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    features = dataset[HYBRID_FEATURES].copy()
    features["rating_count_log"] = dataset["rating_count_log_scaled"]
    features["distance_km"] = 1 - dataset["distance_km_scaled"]
    features["travel_minutes"] = 1 - dataset["travel_minutes_scaled"]
    features["desired_tag_overlap"] = dataset["desired_tag_overlap_scaled"]
    features["avoid_tag_overlap"] = dataset["avoid_tag_overlap_scaled"]
    features["exploration_mode_overlap"] = dataset["exploration_mode_overlap_scaled"]

    categorical = pd.get_dummies(
        dataset[["normalized_place_type", "borough", "user_profile"]],
        prefix=["type", "borough", "profile"],
        dtype=float,
    )
    features = pd.concat([features, categorical], axis=1).fillna(0.0)
    return features, features.columns.tolist()


def main() -> None:
    dataset = build_hybrid_ranking_dataset()
    features, feature_names = hybrid_feature_frame(dataset)
    metadata_cols = [
        "session_id",
        "user_id",
        "split",
        "user_profile",
        "place_id",
        "candidate_rank",
        "is_target",
        "label",
        "name",
        "normalized_place_type",
        "vibe_tags",
        "exploration_modes",
    ]
    export_dataset = pd.concat([dataset[metadata_cols].reset_index(drop=True), features.reset_index(drop=True)], axis=1)
    train_df = dataset[dataset["split"] == "train"].copy()

    xgb_ranker = train_xgboost_ranker(train_df, features, feature_names)
    lgb_ranker = train_lightgbm_ranker(train_df, features, feature_names)
    xgb_recs = make_ranker_recommendations(
        dataset, features, feature_names, xgb_ranker, "xgboost_ranker_hybrid_ucsd", "xgboost_ranker_score"
    )
    lgb_recs = make_ranker_recommendations(
        dataset, features, feature_names, lgb_ranker, "lightgbm_ranker_hybrid_ucsd", "lightgbm_ranker_score"
    )

    HYBRID_RANKING_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    HYBRID_XGB_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    export_dataset.to_csv(HYBRID_RANKING_DATASET_PATH, index=False)
    xgb_recs.to_csv(HYBRID_XGB_RECOMMENDATIONS_PATH, index=False)
    lgb_recs.to_csv(HYBRID_LIGHTGBM_RECOMMENDATIONS_PATH, index=False)
    joblib.dump({"model": xgb_ranker, "feature_names": feature_names}, HYBRID_XGB_MODEL_PATH)
    joblib.dump({"model": lgb_ranker, "feature_names": feature_names}, HYBRID_LIGHTGBM_MODEL_PATH)
    HYBRID_FEATURES_PATH.write_text("\n".join(feature_names) + "\n")

    print(f"Saved hybrid ranking dataset to {HYBRID_RANKING_DATASET_PATH} ({len(export_dataset)} rows)")
    print(f"Saved hybrid XGBoost recommendations to {HYBRID_XGB_RECOMMENDATIONS_PATH} ({len(xgb_recs)} rows)")
    print(f"Saved hybrid LightGBM recommendations to {HYBRID_LIGHTGBM_RECOMMENDATIONS_PATH} ({len(lgb_recs)} rows)")
    print("\nLabels by split:")
    print(dataset.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
