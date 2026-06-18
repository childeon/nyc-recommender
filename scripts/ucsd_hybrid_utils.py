from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from recommender_utils import BASE_DIR, PLACES_PATH, split_pipe
from ranking_utils import minmax


UCSD_INTERACTIONS_PATH = BASE_DIR / "data" / "interactions" / "ucsd_google_local_interactions.csv"
UCSD_BEST_MATCHES_PATH = BASE_DIR / "data" / "ucsd_google_local" / "ucsd_catalog_best_matches.csv"

HYBRID_CANDIDATES_PATH = BASE_DIR / "data" / "model_outputs" / "session_candidates_hybrid_ucsd.csv"
HYBRID_RANKING_DATASET_PATH = BASE_DIR / "data" / "model_training" / "ranking_dataset_hybrid_ucsd.csv"
HYBRID_XGB_RECOMMENDATIONS_PATH = BASE_DIR / "data" / "model_outputs" / "xgboost_ranker_hybrid_ucsd_recommendations.csv"
HYBRID_LIGHTGBM_RECOMMENDATIONS_PATH = BASE_DIR / "data" / "model_outputs" / "lightgbm_ranker_hybrid_ucsd_recommendations.csv"
HYBRID_XGB_MODEL_PATH = BASE_DIR / "data" / "model_outputs" / "xgboost_ranker_hybrid_ucsd.joblib"
HYBRID_LIGHTGBM_MODEL_PATH = BASE_DIR / "data" / "model_outputs" / "lightgbm_ranker_hybrid_ucsd.joblib"
HYBRID_FEATURES_PATH = BASE_DIR / "data" / "model_outputs" / "hybrid_ucsd_ranker_features.txt"

UCSD_PRIORS_PATH = BASE_DIR / "data" / "ucsd_google_local" / "ucsd_behavior_priors.csv"
UCSD_RETRIEVAL_METRICS_PATH = BASE_DIR / "data" / "evaluation" / "ucsd_retrieval_metrics.csv"
HYBRID_MODEL_COMPARISON_PATH = BASE_DIR / "data" / "evaluation" / "hybrid_model_comparison.csv"
HYBRID_MEMO_PATH = BASE_DIR / "data" / "evaluation" / "hybrid_integration_memo.md"

POSITIVE_WEIGHT = 3.0


@dataclass(frozen=True)
class UCSDBehaviorPriors:
    item_stats: pd.DataFrame
    profile_scores: dict[str, np.ndarray]
    cooc: sparse.csr_matrix
    als_item_similarity: np.ndarray
    place_to_idx: dict[str, int]
    idx_to_place: dict[int, str]


def load_high_medium_matched_ucsd() -> pd.DataFrame:
    interactions = pd.read_csv(UCSD_INTERACTIONS_PATH)
    matches = pd.read_csv(UCSD_BEST_MATCHES_PATH)
    keep_places = set(matches[matches["match_confidence"].isin(["high", "medium"])]["place_id"].astype(str))
    interactions = interactions[interactions["place_id"].astype(str).isin(keep_places)].copy()
    interactions = interactions.dropna(subset=["user_id", "place_id", "rating", "timestamp"])
    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["place_id"] = interactions["place_id"].astype(str)
    interactions["implicit_weight"] = interactions["implicit_weight"].astype(float)
    interactions["rating"] = interactions["rating"].astype(float)
    return interactions


def chronological_split(interactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = interactions.sort_values(["user_id", "timestamp"]).copy()
    ordered["_rank"] = ordered.groupby("user_id").cumcount()
    ordered["_count"] = ordered.groupby("user_id")["place_id"].transform("count")
    cutoff = (ordered["_count"] * 0.8).clip(lower=1).astype(int)
    train = ordered[ordered["_rank"] < cutoff].drop(columns=["_rank", "_count"])
    test = ordered[ordered["_rank"] >= cutoff].drop(columns=["_rank", "_count"])
    return train, test


def catalog_maps(places: pd.DataFrame) -> tuple[dict[str, int], dict[int, str]]:
    place_ids = places["place_id"].astype(str).tolist()
    place_to_idx = {place_id: idx for idx, place_id in enumerate(place_ids)}
    idx_to_place = {idx: place_id for place_id, idx in place_to_idx.items()}
    return place_to_idx, idx_to_place


def item_statistics(places: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    place_ids = places["place_id"].astype(str)
    grouped = train.groupby("place_id").agg(
        ucsd_review_count=("place_id", "size"),
        ucsd_mean_rating=("rating", "mean"),
        ucsd_mean_implicit_weight=("implicit_weight", "mean"),
        ucsd_positive_rate=("implicit_weight", lambda values: float((values.astype(float) >= POSITIVE_WEIGHT).mean())),
        ucsd_dismissal_rate=("implicit_weight", lambda values: float((values.astype(float) < 0).mean())),
        ucsd_unique_users=("user_id", "nunique"),
    )
    stats = pd.DataFrame({"place_id": place_ids}).merge(grouped, on="place_id", how="left").fillna(0)
    stats["ucsd_review_count_score"] = minmax(np.log1p(stats["ucsd_review_count"].to_numpy(dtype=float)))
    stats["ucsd_popularity_score"] = stats["ucsd_review_count_score"]
    stats["ucsd_positive_rate_score"] = stats["ucsd_positive_rate"].astype(float).clip(0, 1)
    stats["ucsd_quality_score"] = minmax(stats["ucsd_mean_implicit_weight"].to_numpy(dtype=float))
    stats["ucsd_behavior_score"] = np.nan_to_num(
        (
            0.45 * stats["ucsd_review_count_score"].to_numpy(dtype=float)
            + 0.35 * stats["ucsd_positive_rate_score"].to_numpy(dtype=float)
            + 0.20 * (1 - stats["ucsd_dismissal_rate"].astype(float).clip(0, 1).to_numpy())
        ),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    stats["ucsd_behavior_score"] = minmax(stats["ucsd_behavior_score"].to_numpy(dtype=float))
    return stats


def user_item_matrix(
    places: pd.DataFrame,
    train: pd.DataFrame,
) -> tuple[sparse.csr_matrix, dict[str, int], dict[str, int]]:
    place_to_idx, _ = catalog_maps(places)
    users = sorted(train["user_id"].astype(str).unique())
    user_to_idx = {user_id: idx for idx, user_id in enumerate(users)}
    positives = train[train["implicit_weight"].astype(float) > 0].copy()
    positives = positives[positives["place_id"].astype(str).isin(place_to_idx)]
    rows = positives["user_id"].astype(str).map(user_to_idx).to_numpy()
    cols = positives["place_id"].astype(str).map(place_to_idx).to_numpy()
    data = positives["implicit_weight"].astype(float).to_numpy()
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(user_to_idx), len(place_to_idx)))
    return matrix, user_to_idx, place_to_idx


def cooccurrence_matrix(places: pd.DataFrame, train: pd.DataFrame) -> sparse.csr_matrix:
    user_item, _, _ = user_item_matrix(places, train)
    if user_item.shape[0] == 0:
        return sparse.csr_matrix((len(places), len(places)))
    binary = user_item.copy()
    binary.data = np.ones_like(binary.data)
    cooc = (binary.T @ binary).astype(np.float32)
    cooc.setdiag(0)
    cooc.eliminate_zeros()
    return normalize(cooc, norm="l2", axis=1)


def als_item_similarity(places: pd.DataFrame, train: pd.DataFrame, factors: int = 24) -> np.ndarray:
    cooc = cooccurrence_matrix(places, train).toarray().astype(np.float64)
    if min(cooc.shape) <= 2 or not np.isfinite(cooc).all() or np.count_nonzero(cooc) == 0:
        return np.zeros((len(places), len(places)), dtype=np.float32)
    k = min(factors, min(cooc.shape) - 1)
    try:
        u, s, _ = np.linalg.svd(cooc, full_matrices=False)
    except Exception:
        return np.zeros((len(places), len(places)), dtype=np.float32)
    item_factors = u[:, :k] * np.sqrt(np.maximum(s[:k], 0))
    item_factors = normalize(item_factors, norm="l2", axis=1)
    item_factors = np.nan_to_num(item_factors, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        similarity = item_factors @ item_factors.T
    np.fill_diagonal(similarity, 0.0)
    return np.nan_to_num(similarity.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def profile_seed_indices(places: pd.DataFrame, profile_name: str, top_n: int = 40) -> list[int]:
    from simulate_interactions import PROFILES, profile_score

    profile = next((item for item in PROFILES if item.name == profile_name), None)
    if profile is None:
        return []
    scores = places.apply(lambda row: profile_score(row, profile), axis=1).to_numpy(dtype=float)
    return np.argsort(-scores)[:top_n].astype(int).tolist()


def cooc_profile_scores(places: pd.DataFrame, cooc: sparse.csr_matrix) -> dict[str, np.ndarray]:
    profiles = sorted(places.get("source_query_family", pd.Series(dtype=str)).dropna().unique().tolist())
    profiles = sorted(set(profiles) | {
        "arts_museum",
        "quiet_literary",
        "parks_waterfront",
        "performance_night",
        "food_plus_culture",
        "hidden_gems",
        "iconic_tourist",
        "neighborhood_explorer",
    })
    scores_by_profile: dict[str, np.ndarray] = {}
    dense_cooc = cooc.toarray()
    for profile in profiles:
        seeds = profile_seed_indices(places, profile)
        if seeds:
            scores = dense_cooc[seeds].mean(axis=0)
        else:
            scores = np.zeros(len(places), dtype=float)
        scores_by_profile[profile] = minmax(scores)
    return scores_by_profile


def build_ucsd_behavior_priors(places: pd.DataFrame | None = None, include_als: bool = True) -> UCSDBehaviorPriors:
    places = pd.read_csv(PLACES_PATH) if places is None else places.copy()
    places = places.dropna(subset=["place_id"]).reset_index(drop=True)
    interactions = load_high_medium_matched_ucsd()
    train, _ = chronological_split(interactions)
    stats = item_statistics(places, train)
    cooc = cooccurrence_matrix(places, train)
    als_similarity = als_item_similarity(places, train) if include_als else np.zeros((len(places), len(places)), dtype=np.float32)
    profile_scores = cooc_profile_scores(places, cooc)
    place_to_idx, idx_to_place = catalog_maps(places)
    return UCSDBehaviorPriors(
        item_stats=stats,
        profile_scores=profile_scores,
        cooc=cooc,
        als_item_similarity=als_similarity,
        place_to_idx=place_to_idx,
        idx_to_place=idx_to_place,
    )


def tags_match_score(places: pd.DataFrame, desired_tags: object) -> np.ndarray:
    desired = split_pipe(desired_tags)
    if not desired:
        return np.zeros(len(places), dtype=float)
    return places["vibe_tags"].apply(lambda value: len(split_pipe(value) & desired) / max(len(desired), 1)).to_numpy(dtype=float)


def write_ucsd_priors(priors: UCSDBehaviorPriors) -> None:
    UCSD_PRIORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    priors.item_stats.to_csv(UCSD_PRIORS_PATH, index=False)
