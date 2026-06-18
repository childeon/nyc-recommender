from __future__ import annotations

import numpy as np
import pandas as pd

from recommender_utils import load_data
from ranking_utils import (
    CANDIDATES_PATH,
    SESSIONS_PATH,
    add_location_features,
    build_retrieval_bundle,
    content_scores,
    haversine_km,
    minmax,
    pipe_contains_any,
    profile_scores,
)
from ucsd_hybrid_utils import (
    HYBRID_CANDIDATES_PATH,
    build_ucsd_behavior_priors,
    tags_match_score,
    write_ucsd_priors,
)


PER_UCSD_GENERATOR = 25
MAX_CANDIDATES_PER_SESSION = 110


BASE_SCORE_COLUMNS = [
    "popularity_score_candidate",
    "semantic_score",
    "item_item_cf_score",
    "als_score",
    "sequential_score",
    "two_tower_score",
    "profile_rules_score",
]


def top_indices(scores: np.ndarray, count: int) -> np.ndarray:
    return np.argsort(-np.nan_to_num(scores, nan=-np.inf, posinf=-np.inf, neginf=-np.inf))[:count]


def build_base_candidate_lookup(base_candidates: pd.DataFrame) -> dict[str, dict[str, dict[str, object]]]:
    lookup: dict[str, dict[str, dict[str, object]]] = {}
    for session_id, session_rows in base_candidates.groupby("session_id", sort=False):
        lookup[str(session_id)] = {
            str(row["place_id"]): row.to_dict()
            for _, row in session_rows.iterrows()
        }
    return lookup


def main() -> None:
    places, _ = load_data()
    places = add_location_features(places).reset_index(drop=True)
    sessions = pd.read_csv(SESSIONS_PATH)
    base_candidates = pd.read_csv(CANDIDATES_PATH)
    base_lookup = build_base_candidate_lookup(base_candidates)

    priors = build_ucsd_behavior_priors(places, include_als=False)
    write_ucsd_priors(priors)

    bundle = build_retrieval_bundle(places)
    profile_by_name = profile_scores(places)
    place_ids = places["place_id"].astype(str).to_numpy()
    place_to_idx = {place_id: idx for idx, place_id in enumerate(place_ids)}

    ucsd_stats = priors.item_stats.set_index("place_id").reindex(place_ids).fillna(0)
    ucsd_popularity = ucsd_stats["ucsd_popularity_score"].to_numpy(dtype=float)
    ucsd_positive = ucsd_stats["ucsd_positive_rate_score"].to_numpy(dtype=float)
    ucsd_behavior = ucsd_stats["ucsd_behavior_score"].to_numpy(dtype=float)

    catalog_popularity = (
        0.50 * places["quality_score"].fillna(0).astype(float).to_numpy()
        + 0.35 * places["popularity_score"].fillna(0).astype(float).to_numpy()
        + 0.15 * places["novelty_score"].fillna(0).astype(float).to_numpy()
    )
    catalog_popularity_scaled = minmax(catalog_popularity)

    rows = []
    for _, session in sessions.iterrows():
        session_id = str(session["session_id"])
        existing = base_lookup.get(session_id, {})
        query = " ".join([str(session["query"]), str(session["exploration_mode"]), str(session.get("desired_tags", ""))])
        semantic = minmax(content_scores(bundle, query))
        profile = minmax(profile_by_name.get(str(session["user_profile"]), np.zeros(len(places))))
        tag_match_score = tags_match_score(places, session.get("desired_tags", ""))
        mode_match = places["exploration_modes"].apply(
            lambda modes: int(str(session["exploration_mode"]) in str(modes).split("|"))
        ).to_numpy()
        profile_cooc = priors.profile_scores.get(str(session["user_profile"]), np.zeros(len(places)))
        ucsd_cooc = minmax(0.55 * profile_cooc + 0.30 * tag_match_score + 0.15 * mode_match)
        ucsd_blend = minmax(0.45 * ucsd_behavior + 0.30 * ucsd_cooc + 0.15 * ucsd_popularity + 0.10 * ucsd_positive)

        distance_km = haversine_km(
            float(session["start_latitude"]),
            float(session["start_longitude"]),
            places["latitude"].to_numpy(),
            places["longitude"].to_numpy(),
        )
        travel_minutes = distance_km * 4.2 + 6
        travel_fit = 1 - np.clip(travel_minutes / max(float(session["max_travel_minutes"]), 1), 0, 1)
        profile_rules = minmax(profile + 0.40 * tag_match_score + 0.60 * mode_match + 0.25 * travel_fit)
        base_fallback = minmax(0.45 * catalog_popularity + 0.25 * semantic + 0.30 * profile_rules)

        candidate_indices: set[int] = set()
        for place_id in existing:
            if place_id in place_to_idx:
                candidate_indices.add(place_to_idx[place_id])
        for idx in top_indices(ucsd_blend, PER_UCSD_GENERATOR):
            candidate_indices.add(int(idx))
        target_place_id = str(session["target_place_id"])
        if target_place_id in place_to_idx:
            candidate_indices.add(place_to_idx[target_place_id])

        ordered = []
        for idx in candidate_indices:
            place_id = str(place_ids[idx])
            old_score = float(existing.get(place_id, {}).get("candidate_score", base_fallback[idx]))
            hybrid_score = 0.75 * old_score + 0.25 * float(ucsd_blend[idx])
            ordered.append((idx, hybrid_score))
        ordered = sorted(ordered, key=lambda item: item[1], reverse=True)[:MAX_CANDIDATES_PER_SESSION]

        if target_place_id in place_to_idx and place_to_idx[target_place_id] not in {idx for idx, _ in ordered}:
            ordered[-1] = (place_to_idx[target_place_id], 0.75 * base_fallback[place_to_idx[target_place_id]] + 0.25 * ucsd_blend[place_to_idx[target_place_id]])
            ordered = sorted(dict(ordered).items(), key=lambda item: item[1], reverse=True)

        for candidate_rank, (idx, hybrid_score) in enumerate(ordered, start=1):
            place = places.iloc[idx]
            place_id = str(place["place_id"])
            base = existing.get(place_id, {})
            row = {
                "session_id": session["session_id"],
                "user_id": session["user_id"],
                "split": session["split"],
                "user_profile": session["user_profile"],
                "place_id": place_id,
                "candidate_rank": candidate_rank,
                "candidate_score": float(hybrid_score),
                "synthetic_candidate_score": float(base.get("candidate_score", base_fallback[idx])),
                "ucsd_popularity_score": float(ucsd_popularity[idx]),
                "ucsd_positive_rate_score": float(ucsd_positive[idx]),
                "ucsd_cooccurrence_score": float(ucsd_cooc[idx]),
                "ucsd_behavior_score": float(ucsd_behavior[idx]),
                "distance_km": float(base.get("distance_km", distance_km[idx])),
                "travel_minutes": float(base.get("travel_minutes", travel_minutes[idx])),
                "travel_within_limit": bool(base.get("travel_within_limit", travel_minutes[idx] <= float(session["max_travel_minutes"]))),
                "tag_match": int(base.get("tag_match", tag_match_score[idx] > 0)),
                "mode_match": int(base.get("mode_match", mode_match[idx])),
                "is_target": place_id == target_place_id,
            }
            for col in BASE_SCORE_COLUMNS:
                fallback = {
                    "popularity_score_candidate": catalog_popularity_scaled[idx],
                    "semantic_score": semantic[idx],
                    "profile_rules_score": profile_rules[idx],
                }.get(col, 0.0)
                row[col] = float(base.get(col, fallback))
            rows.append(row)

    candidates = pd.DataFrame(rows)
    score_cols = [
        "candidate_score",
        "synthetic_candidate_score",
        "ucsd_popularity_score",
        "ucsd_positive_rate_score",
        "ucsd_cooccurrence_score",
        "ucsd_behavior_score",
        *BASE_SCORE_COLUMNS,
    ]
    for col in score_cols:
        candidates[col] = np.nan_to_num(candidates[col].astype(float), nan=0.0, posinf=0.0, neginf=0.0)

    HYBRID_CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(HYBRID_CANDIDATES_PATH, index=False)
    print(f"Saved {len(candidates)} UCSD hybrid candidates to {HYBRID_CANDIDATES_PATH}")
    print(candidates.groupby("split")["session_id"].nunique().to_string())


if __name__ == "__main__":
    main()
