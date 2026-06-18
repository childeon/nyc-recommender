from __future__ import annotations

import numpy as np
import pandas as pd

from recommender_utils import PLACES_PATH
from ucsd_hybrid_utils import (
    HYBRID_CANDIDATES_PATH,
    HYBRID_LIGHTGBM_RECOMMENDATIONS_PATH,
    HYBRID_MODEL_COMPARISON_PATH,
    HYBRID_RANKING_DATASET_PATH,
    HYBRID_XGB_RECOMMENDATIONS_PATH,
    UCSD_PRIORS_PATH,
    UCSD_RETRIEVAL_METRICS_PATH,
)


SCORE_COLUMNS = [
    "candidate_score",
    "synthetic_candidate_score",
    "ucsd_popularity_score",
    "ucsd_positive_rate_score",
    "ucsd_cooccurrence_score",
    "ucsd_behavior_score",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Validation failed: {message}")


def check_place_ids(frame: pd.DataFrame, valid_places: set[str], name: str) -> None:
    require("place_id" in frame.columns, f"{name} is missing place_id")
    bad = set(frame["place_id"].astype(str)) - valid_places
    require(not bad, f"{name} has invalid place_ids: {sorted(list(bad))[:5]}")


def check_scores(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    for col in columns:
        require(col in frame.columns, f"{name} is missing {col}")
        values = frame[col].astype(float).to_numpy()
        require(np.isfinite(values).all(), f"{name}.{col} contains null, NaN, or infinite values")


def main() -> None:
    places = pd.read_csv(PLACES_PATH)
    valid_places = set(places["place_id"].astype(str))

    priors = pd.read_csv(UCSD_PRIORS_PATH)
    check_place_ids(priors, valid_places, "UCSD priors")
    check_scores(priors, ["ucsd_popularity_score", "ucsd_positive_rate_score", "ucsd_behavior_score"], "UCSD priors")

    candidates = pd.read_csv(HYBRID_CANDIDATES_PATH)
    check_place_ids(candidates, valid_places, "hybrid candidates")
    check_scores(candidates, SCORE_COLUMNS, "hybrid candidates")
    require(candidates.groupby("session_id")["place_id"].nunique().ge(10).all(), "some sessions have fewer than 10 unique candidates")

    ranking_dataset = pd.read_csv(HYBRID_RANKING_DATASET_PATH)
    check_place_ids(ranking_dataset, valid_places, "hybrid ranking dataset")
    require({"session_id", "label", "split"}.issubset(ranking_dataset.columns), "hybrid ranking dataset missing required columns")

    for path, name in [
        (HYBRID_XGB_RECOMMENDATIONS_PATH, "hybrid XGBoost recommendations"),
        (HYBRID_LIGHTGBM_RECOMMENDATIONS_PATH, "hybrid LightGBM recommendations"),
    ]:
        recs = pd.read_csv(path)
        check_place_ids(recs, valid_places, name)
        require(recs.groupby("session_id")["place_id"].nunique().ge(10).all(), f"{name} has fewer than 10 unique recs")

    metrics = pd.read_csv(HYBRID_MODEL_COMPARISON_PATH)
    require({"model_name", "recall_at_10", "ndcg_at_10"}.issubset(metrics.columns), "hybrid metrics missing required columns")
    ucsd_metrics = pd.read_csv(UCSD_RETRIEVAL_METRICS_PATH)
    require({"model_name", "evaluated_users", "recall_at_10", "ndcg_at_10"}.issubset(ucsd_metrics.columns), "UCSD retrieval metrics missing required columns")

    print("UCSD hybrid validation passed.")
    print(f"Hybrid candidates: {len(candidates):,} rows")
    print(f"Hybrid ranking dataset: {len(ranking_dataset):,} rows")
    print(f"Hybrid metric rows: {len(metrics):,}")
    print(f"UCSD retrieval metric rows: {len(ucsd_metrics):,}")


if __name__ == "__main__":
    main()
