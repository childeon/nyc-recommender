from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from recommender_utils import BASE_DIR, load_data, split_pipe
from ranking_utils import (
    LIGHTGBM_RANKER_MODEL_PATH,
    RANKER_MODEL_PATH,
    add_location_features,
    build_retrieval_bundle,
    content_scores,
    haversine_km,
    minmax,
    parse_intent,
    pipe_contains_any,
    pipe_overlap,
    profile_scores,
)
from train_ranker import BASE_FEATURES


FEEDBACK_PATH = BASE_DIR / "data" / "interactions" / "feedback_log.csv"
SUPPORTED_MODEL_VERSIONS = {
    "popularity_v1",
    "content_v1",
    "xgboost_ranker_v1",
    "lightgbm_ranker_v1",
    "ranker_reranker_v1",
}

DEFAULT_LATITUDE = 40.7549
DEFAULT_LONGITUDE = -73.9840


@dataclass(frozen=True)
class RankParams:
    query: str
    user_profile: str = "neighborhood_explorer"
    latitude: float = DEFAULT_LATITUDE
    longitude: float = DEFAULT_LONGITUDE
    max_travel_minutes: int = 45
    top_k: int = 10
    model_version: str = "ranker_reranker_v1"
    exploration_mode: str | None = None
    time_budget_minutes: int = 120
    freshness: float = 0.15
    random_seed: int | None = None


def _load_model(path: Path) -> tuple[Any | None, list[str]]:
    if not path.exists():
        return None, []
    artifact = joblib.load(path)
    if isinstance(artifact, dict):
        return artifact.get("model"), list(artifact.get("feature_names", []))
    return artifact, []


class RecommendationService:
    def __init__(self) -> None:
        places, _ = load_data()
        self.places = add_location_features(places).reset_index(drop=True)
        self.place_ids = self.places["place_id"].astype(str).to_numpy()
        self.bundle = build_retrieval_bundle(self.places)
        self.profile_by_name = profile_scores(self.places)
        self.xgb_model, self.xgb_features = _load_model(RANKER_MODEL_PATH)
        self.lgb_model, self.lgb_features = _load_model(LIGHTGBM_RANKER_MODEL_PATH)

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "places": int(len(self.places)),
            "supported_model_versions": sorted(SUPPORTED_MODEL_VERSIONS),
            "xgboost_loaded": self.xgb_model is not None,
            "lightgbm_loaded": self.lgb_model is not None,
        }

    def rank(self, params: RankParams) -> dict[str, object]:
        model_version = params.model_version
        if model_version not in SUPPORTED_MODEL_VERSIONS:
            model_version = "ranker_reranker_v1"

        intent = parse_intent(params.query)
        if params.exploration_mode:
            intent["exploration_mode"] = params.exploration_mode
        candidates = self._candidate_frame(params, intent)
        features = self._feature_frame(candidates)

        if model_version == "popularity_v1":
            score_col = "popularity_score_candidate"
        elif model_version == "content_v1":
            score_col = "semantic_score"
        elif model_version == "xgboost_ranker_v1":
            raw_score = self._predict_ranker(
                self.xgb_model, self.xgb_features, features, candidates["candidate_score"].to_numpy()
            )
            candidates["xgboost_ranker_score"] = 0.35 * minmax(raw_score) + 0.65 * candidates["candidate_score"].to_numpy()
            score_col = "xgboost_ranker_score"
        elif model_version in {"lightgbm_ranker_v1", "ranker_reranker_v1"}:
            raw_score = self._predict_ranker(
                self.lgb_model, self.lgb_features, features, candidates["candidate_score"].to_numpy()
            )
            candidates["lightgbm_ranker_score"] = 0.35 * minmax(raw_score) + 0.65 * candidates["candidate_score"].to_numpy()
            score_col = "lightgbm_ranker_score"
        else:
            score_col = "candidate_score"

        if model_version == "ranker_reranker_v1":
            candidates["reranker_score"] = self._reranker_scores(candidates, score_col)
            score_col = "reranker_score"

        top_k = max(1, min(int(params.top_k), 25))
        ranked = self._select_ranked(candidates, score_col, top_k, params)
        recommendations = [
            self._recommendation_row(row, rank, model_version, score_col)
            for rank, (_, row) in enumerate(ranked.iterrows(), start=1)
        ]
        return {
            "model_version": model_version,
            "intent": intent,
            "recommendations": recommendations,
        }

    def _candidate_frame(self, params: RankParams, intent: dict[str, object]) -> pd.DataFrame:
        places = self.places.copy()
        mode = str(intent["exploration_mode"])
        desired_tags = [tag for tag in str(intent.get("desired_tags", "")).split("|") if tag]
        avoid_tags = [tag for tag in str(intent.get("avoid_tags", "")).split("|") if tag]
        query = " ".join([params.query, mode, " ".join(desired_tags)])

        distance_km = haversine_km(
            float(params.latitude),
            float(params.longitude),
            places["latitude"].to_numpy(),
            places["longitude"].to_numpy(),
        )
        travel_minutes = distance_km * 4.2 + 6
        travel_fit = 1 - np.clip(travel_minutes / max(float(params.max_travel_minutes), 1.0), 0, 1)
        semantic = content_scores(self.bundle, query)
        popularity = (
            0.50 * places["quality_score"].fillna(0).astype(float).to_numpy()
            + 0.35 * places["popularity_score"].fillna(0).astype(float).to_numpy()
            + 0.15 * places["novelty_score"].fillna(0).astype(float).to_numpy()
        )
        tag_match = places["vibe_tags"].apply(lambda tags: pipe_contains_any(tags, desired_tags)).to_numpy()
        mode_match = places["exploration_modes"].apply(lambda modes: int(mode in str(modes).split("|"))).to_numpy()
        profile = self.profile_by_name.get(params.user_profile, np.zeros(len(places)))
        profile_rules = profile + 0.40 * tag_match + 0.60 * mode_match + 0.25 * travel_fit
        candidate_score = (
            0.30 * minmax(popularity)
            + 0.25 * minmax(semantic)
            + 0.35 * minmax(profile_rules)
            + 0.10 * travel_fit
        )

        candidates = places.assign(
            session_id="live_session",
            user_id="local_user",
            split="live",
            user_profile=params.user_profile,
            candidate_rank=np.arange(1, len(places) + 1),
            candidate_score=candidate_score,
            popularity_score_candidate=minmax(popularity),
            semantic_score=minmax(semantic),
            item_item_cf_score=0.0,
            als_score=0.0,
            sequential_score=0.0,
            two_tower_score=0.0,
            profile_rules_score=minmax(profile_rules),
            distance_km=distance_km,
            travel_minutes=travel_minutes,
            travel_within_limit=travel_minutes <= float(params.max_travel_minutes),
            tag_match=tag_match,
            mode_match=mode_match,
            query=params.query,
            exploration_mode=mode,
            desired_tags="|".join(desired_tags),
            avoid_tags="|".join(avoid_tags),
            max_travel_minutes=float(params.max_travel_minutes),
            time_budget_minutes=float(params.time_budget_minutes),
        )
        candidates["rating"] = candidates["rating"].fillna(candidates["rating"].median()).astype(float)
        candidates["rating_count_log"] = np.log1p(candidates["rating_count"].fillna(0).astype(float))
        candidates["distance_fit"] = travel_fit
        candidates["desired_tag_overlap"] = candidates.apply(
            lambda row: pipe_overlap(row["vibe_tags"], row["desired_tags"]), axis=1
        )
        candidates["avoid_tag_overlap"] = candidates.apply(lambda row: pipe_overlap(row["vibe_tags"], row["avoid_tags"]), axis=1)
        candidates["exploration_mode_overlap"] = candidates.apply(
            lambda row: int(str(row["exploration_mode"]) in str(row["exploration_modes"]).split("|")), axis=1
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
            candidates[col] = candidates[col].astype(float)
        return candidates

    def _select_ranked(
        self,
        candidates: pd.DataFrame,
        score_col: str,
        top_k: int,
        params: RankParams,
    ) -> pd.DataFrame:
        stable = candidates.sort_values(score_col, ascending=False).drop_duplicates("place_id")
        freshness = float(np.clip(params.freshness, 0.0, 1.0))
        if freshness <= 0:
            return stable.head(top_k)

        seed = params.random_seed
        if seed is None:
            seed = np.random.SeedSequence().entropy
        rng = np.random.default_rng(int(seed) % (2**32 - 1))

        pool_size = min(len(stable), max(top_k * 5, 40))
        pool = stable.head(pool_size).copy()
        scores = minmax(pool[score_col].to_numpy(dtype=float))
        quality_floor = np.quantile(scores, max(0.0, 0.35 - 0.20 * freshness))
        pool = pool[scores >= quality_floor].copy()
        scores = minmax(pool[score_col].to_numpy(dtype=float))
        random_noise = rng.normal(0.0, 0.18 * freshness, len(pool))
        novelty_bonus = 0.08 * freshness * minmax(pool["novelty_score"].fillna(0).astype(float).to_numpy())
        distance_bonus = 0.06 * freshness * pool["travel_within_limit"].astype(float).to_numpy()
        pool["_fresh_score"] = (
            (1 - 0.45 * freshness) * scores
            + novelty_bonus
            + distance_bonus
            + random_noise
        )

        selected_rows = []
        used_types: set[str] = set()
        used_places: set[str] = set()
        for _, row in pool.sort_values("_fresh_score", ascending=False).iterrows():
            place_id = str(row["place_id"])
            if place_id in used_places:
                continue
            place_type = str(row.get("normalized_place_type", ""))
            if len(selected_rows) >= max(3, top_k // 2) and place_type in used_types and rng.random() < 0.25 * freshness:
                continue
            selected_rows.append(row)
            used_places.add(place_id)
            used_types.add(place_type)
            if len(selected_rows) >= top_k:
                break

        if len(selected_rows) < top_k:
            for _, row in stable.iterrows():
                if str(row["place_id"]) not in used_places:
                    selected_rows.append(row)
                    used_places.add(str(row["place_id"]))
                if len(selected_rows) >= top_k:
                    break
        return pd.DataFrame(selected_rows).drop(columns=["_fresh_score"], errors="ignore")

    def _feature_frame(self, candidates: pd.DataFrame) -> pd.DataFrame:
        features = candidates[BASE_FEATURES].copy()
        features["rating_count_log"] = minmax(candidates["rating_count_log"].to_numpy())
        features["distance_km"] = 1 - minmax(candidates["distance_km"].to_numpy())
        features["travel_minutes"] = 1 - minmax(candidates["travel_minutes"].to_numpy())
        features["desired_tag_overlap"] = minmax(candidates["desired_tag_overlap"].to_numpy())
        features["avoid_tag_overlap"] = minmax(candidates["avoid_tag_overlap"].to_numpy())
        features["exploration_mode_overlap"] = minmax(candidates["exploration_mode_overlap"].to_numpy())
        categorical = pd.get_dummies(
            candidates[["normalized_place_type", "borough", "user_profile"]],
            prefix=["type", "borough", "profile"],
            dtype=float,
        )
        return pd.concat([features, categorical], axis=1).fillna(0.0)

    def _predict_ranker(
        self,
        model: Any | None,
        feature_names: list[str],
        features: pd.DataFrame,
        fallback: np.ndarray,
    ) -> np.ndarray:
        if model is None or not feature_names:
            return np.asarray(fallback, dtype=float)
        model_frame = features.reindex(columns=feature_names, fill_value=0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scores = model.predict(model_frame)
        return np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

    def _reranker_scores(self, candidates: pd.DataFrame, ranker_score_col: str) -> np.ndarray:
        constraint_penalty = (
            0.35 * candidates["avoid_tag_overlap"].astype(float)
            + 0.20 * (~candidates["travel_within_limit"].astype(bool)).astype(float)
            + 0.10 * candidates["touristiness_score"].fillna(0).astype(float)
        )
        return (
            candidates[ranker_score_col].astype(float)
            + 0.30 * candidates["desired_tag_overlap"].astype(float)
            + 0.25 * candidates["exploration_mode_overlap"].astype(float)
            + 0.15 * candidates["novelty_score"].fillna(0).astype(float)
            - constraint_penalty
        ).to_numpy()

    def _recommendation_row(self, row: pd.Series, rank: int, model_version: str, score_col: str) -> dict[str, object]:
        return {
            "rank": rank,
            "place_id": str(row["place_id"]),
            "name": str(row["name"]),
            "score": round(float(row[score_col]), 4),
            "model_version": model_version,
            "normalized_place_type": row["normalized_place_type"],
            "vibe_tags": row["vibe_tags"],
            "exploration_modes": row["exploration_modes"],
            "distance_km": round(float(row["distance_km"]), 2),
            "travel_minutes": round(float(row["travel_minutes"]), 1),
            "travel_within_limit": bool(row["travel_within_limit"]),
            "explanation": explanation_for(row, model_version),
        }


def explanation_for(row: pd.Series, model_version: str) -> str:
    reasons: list[str] = []
    if row.get("desired_tag_overlap", 0) > 0:
        reasons.append("matches the requested vibe")
    if row.get("exploration_mode_overlap", 0) > 0:
        reasons.append("fits the exploration mode")
    if bool(row.get("travel_within_limit", False)):
        reasons.append("stays within the travel limit")
    if float(row.get("novelty_score", 0) or 0) >= 0.5:
        reasons.append("adds discovery value")
    if not reasons:
        if model_version == "content_v1":
            reasons.append("matches the query text")
        elif model_version == "popularity_v1":
            reasons.append("is a strong catalog baseline")
        else:
            reasons.append("has a strong ranker score")
    return f"{row['name']} " + " and ".join(reasons) + "."


def log_feedback(
    session_id: str,
    place_id: str,
    rank_shown: int | None,
    model_version: str,
    event_type: str,
    user_id: str | None = None,
    feedback_label: str | None = None,
    feedback_text: str | None = None,
) -> dict[str, object]:
    event_type = event_type.lower().strip()
    places, _ = load_data()
    if place_id not in set(places["place_id"].astype(str)):
        raise ValueError(f"Unknown place_id: {place_id}")
    if event_type not in {"shown", "clicked", "saved", "visited", "dismissed"}:
        raise ValueError(f"Unsupported feedback event_type: {event_type}")
    row = pd.DataFrame(
        [
            {
                "session_id": session_id,
                "user_id": user_id,
                "place_id": place_id,
                "rank_shown": rank_shown,
                "model_version": model_version,
                "shown": True,
                "clicked": event_type == "clicked",
                "saved": event_type == "saved",
                "visited": event_type == "visited",
                "dismissed": event_type == "dismissed",
                "feedback_label": feedback_label,
                "feedback_text": feedback_text,
                "timestamp": pd.Timestamp.utcnow().isoformat(),
            }
        ]
    )
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if FEEDBACK_PATH.exists():
        row.to_csv(FEEDBACK_PATH, mode="a", header=False, index=False)
    else:
        row.to_csv(FEEDBACK_PATH, index=False)
    return {"status": "logged", "path": str(FEEDBACK_PATH.relative_to(BASE_DIR))}


def known_profiles() -> list[str]:
    return [
        "arts_museum",
        "quiet_literary",
        "parks_waterfront",
        "performance_night",
        "food_plus_culture",
        "hidden_gems",
        "iconic_tourist",
        "neighborhood_explorer",
    ]


def known_modes() -> list[str]:
    modes: set[str] = set()
    places, _ = load_data()
    for value in places["exploration_modes"].dropna():
        modes.update(split_pipe(value))
    return sorted(modes)
