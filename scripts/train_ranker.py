from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from recommender_utils import load_data
from ranking_utils import (
    CANDIDATES_PATH,
    LIGHTGBM_RANKER_MODEL_PATH,
    LIGHTGBM_RECOMMENDATIONS_PATH,
    RANKER_FEATURES_PATH,
    RANKER_MODEL_PATH,
    RANKER_RECOMMENDATIONS_PATH,
    RANKING_DATASET_PATH,
    SESSIONS_PATH,
    add_location_features,
    bool_value,
    label_from_event,
    minmax,
    pipe_overlap,
)


TOP_N = 10


BASE_FEATURES = [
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
    "popularity_score_candidate",
    "semantic_score",
    "item_item_cf_score",
    "als_score",
    "sequential_score",
    "two_tower_score",
    "profile_rules_score",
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


def build_ranking_dataset() -> pd.DataFrame:
    places, _ = load_data()
    places = add_location_features(places)
    sessions = pd.read_csv(SESSIONS_PATH)
    candidates = pd.read_csv(CANDIDATES_PATH)

    dataset = candidates.merge(
        places,
        on="place_id",
        how="left",
        suffixes=("", "_place"),
    ).merge(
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
        dataset[f"{col}_scaled"] = minmax(dataset[col].to_numpy())

    return dataset


def feature_frame(dataset: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    features = dataset[BASE_FEATURES].copy()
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


def ordered_training_frame(train_df: pd.DataFrame, features: pd.DataFrame, feature_names: list[str]):
    train_order = train_df.sort_values(["session_id", "candidate_rank"]).index
    x_train = features.loc[train_order, feature_names]
    y_train = train_df.loc[train_order, "label"].astype(float)
    group = train_df.loc[train_order].groupby("session_id", sort=False).size().to_numpy()
    return x_train, y_train, group


def train_xgboost_ranker(train_df: pd.DataFrame, features: pd.DataFrame, feature_names: list[str]):
    try:
        from xgboost import XGBRanker
    except ImportError as exc:
        raise SystemExit(
            "xgboost is required for the ranking model. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc

    x_train, y_train, group = ordered_training_frame(train_df, features, feature_names)

    ranker = XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@10",
        n_estimators=140,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=2026,
        tree_method="hist",
    )
    ranker.fit(x_train, y_train, group=group, verbose=False)
    return ranker


def train_lightgbm_ranker(train_df: pd.DataFrame, features: pd.DataFrame, feature_names: list[str]):
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise SystemExit(
            "lightgbm is required for the LambdaRank comparison. Install dependencies with "
            "`python3 -m pip install -r requirements.txt`."
        ) from exc

    x_train, y_train, group = ordered_training_frame(train_df, features, feature_names)
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=120,
        learning_rate=0.06,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=2026,
        verbose=-1,
    )
    ranker.fit(x_train, y_train, group=group)
    return ranker


def make_ranker_recommendations(
    dataset: pd.DataFrame,
    features: pd.DataFrame,
    feature_names: list[str],
    ranker,
    model_name: str,
    score_col: str,
) -> pd.DataFrame:
    test_df = dataset[dataset["split"] == "test"].copy()
    test_df[score_col] = ranker.predict(features.loc[test_df.index, feature_names])
    rows = []
    for session_id, group in test_df.sort_values(score_col, ascending=False).groupby("session_id", sort=False):
        top = group.drop_duplicates("place_id").head(TOP_N)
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
                    "score": float(row[score_col]),
                    "normalized_place_type": row["normalized_place_type"],
                    "vibe_tags": row["vibe_tags"],
                    "exploration_modes": row["exploration_modes"],
                    "distance_km": row["distance_km"],
                    "travel_minutes": row["travel_minutes"],
                    "travel_within_limit": row["travel_within_limit"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    dataset = build_ranking_dataset()
    features, feature_names = feature_frame(dataset)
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
    export_dataset = pd.concat(
        [dataset[metadata_cols].reset_index(drop=True), features.reset_index(drop=True)],
        axis=1,
    )
    train_df = dataset[dataset["split"] == "train"].copy()
    xgb_ranker = train_xgboost_ranker(train_df, features, feature_names)
    lgb_ranker = train_lightgbm_ranker(train_df, features, feature_names)
    recommendations = make_ranker_recommendations(
        dataset, features, feature_names, xgb_ranker, "xgboost_ranker", "xgboost_ranker_score"
    )
    lightgbm_recommendations = make_ranker_recommendations(
        dataset, features, feature_names, lgb_ranker, "lightgbm_ranker", "lightgbm_ranker_score"
    )

    RANKING_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    RANKER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    export_dataset.to_csv(RANKING_DATASET_PATH, index=False)
    recommendations.to_csv(RANKER_RECOMMENDATIONS_PATH, index=False)
    lightgbm_recommendations.to_csv(LIGHTGBM_RECOMMENDATIONS_PATH, index=False)
    joblib.dump({"model": xgb_ranker, "feature_names": feature_names}, RANKER_MODEL_PATH)
    joblib.dump({"model": lgb_ranker, "feature_names": feature_names}, LIGHTGBM_RANKER_MODEL_PATH)
    RANKER_FEATURES_PATH.write_text("\n".join(feature_names) + "\n")

    print(f"Saved ranking dataset to {RANKING_DATASET_PATH} ({len(export_dataset)} rows)")
    print(f"Saved ranker model to {RANKER_MODEL_PATH}")
    print(f"Saved LightGBM ranker model to {LIGHTGBM_RANKER_MODEL_PATH}")
    print(f"Saved ranker recommendations to {RANKER_RECOMMENDATIONS_PATH} ({len(recommendations)} rows)")
    print(f"Saved LightGBM recommendations to {LIGHTGBM_RECOMMENDATIONS_PATH} ({len(lightgbm_recommendations)} rows)")
    print("\nLabels by split:")
    print(dataset.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
