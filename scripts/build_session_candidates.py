from __future__ import annotations

import numpy as np
import pandas as pd

from recommender_utils import load_data, train_test
from ranking_utils import (
    CANDIDATES_PATH,
    PLACE_EMBEDDINGS_PATH,
    RETRIEVAL_DIR,
    SESSIONS_PATH,
    add_location_features,
    build_cf_scores,
    build_retrieval_bundle,
    build_als_scores,
    build_sequential_scores,
    content_scores,
    haversine_km,
    minmax,
    pipe_contains_any,
    profile_scores,
    two_tower_scores,
)


PER_GENERATOR = 30
MAX_CANDIDATES_PER_SESSION = 100


def top_indices(scores: np.ndarray, count: int) -> np.ndarray:
    finite_scores = np.nan_to_num(scores, nan=-np.inf)
    return np.argsort(-finite_scores)[:count]


def main() -> None:
    places, interactions = load_data()
    train, _ = train_test(interactions)
    sessions = pd.read_csv(SESSIONS_PATH)
    places = add_location_features(places).reset_index(drop=True)
    place_ids = places["place_id"].astype(str).to_numpy()
    place_to_idx = {place_id: idx for idx, place_id in enumerate(place_ids)}

    bundle = build_retrieval_bundle(places)
    RETRIEVAL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PLACE_EMBEDDINGS_PATH, bundle.embeddings)

    cf_by_user = build_cf_scores(places, train)
    als_by_user = build_als_scores(places, train)
    sequential_by_user = build_sequential_scores(places, train)
    two_tower_by_session = two_tower_scores(places, sessions, train, bundle)
    profile_by_name = profile_scores(places)
    popularity = (
        0.50 * places["quality_score"].fillna(0).astype(float).to_numpy()
        + 0.35 * places["popularity_score"].fillna(0).astype(float).to_numpy()
        + 0.15 * places["novelty_score"].fillna(0).astype(float).to_numpy()
    )

    rows = []
    for _, session in sessions.iterrows():
        query = " ".join(
            [
                str(session["query"]),
                str(session["exploration_mode"]),
                str(session.get("desired_tags", "")),
            ]
        )
        semantic = content_scores(bundle, query)
        cf = cf_by_user.get(str(session["user_id"]), np.zeros(len(places)))
        als = als_by_user.get(str(session["user_id"]), np.zeros(len(places)))
        sequential = sequential_by_user.get(str(session["user_id"]), np.zeros(len(places)))
        two_tower = two_tower_by_session.get(str(session["session_id"]), np.zeros(len(places)))
        profile = profile_by_name.get(str(session["user_profile"]), np.zeros(len(places)))
        distance_km = haversine_km(
            float(session["start_latitude"]),
            float(session["start_longitude"]),
            places["latitude"].to_numpy(),
            places["longitude"].to_numpy(),
        )
        travel_minutes = distance_km * 4.2 + 6
        travel_fit = 1 - np.clip(travel_minutes / max(float(session["max_travel_minutes"]), 1), 0, 1)
        tag_match = places["vibe_tags"].apply(lambda tags: pipe_contains_any(tags, str(session["desired_tags"]).split("|"))).to_numpy()
        mode_match = places["exploration_modes"].apply(lambda modes: int(str(session["exploration_mode"]) in str(modes).split("|"))).to_numpy()

        generator_scores = {
            "popularity": minmax(popularity),
            "semantic": minmax(semantic),
            "item_item_cf": minmax(cf),
            "als": minmax(als),
            "sequential": minmax(sequential),
            "two_tower": minmax(two_tower),
            "profile_rules": minmax(profile + 0.40 * tag_match + 0.60 * mode_match + 0.25 * travel_fit),
        }

        candidate_indices: dict[int, dict[str, float]] = {}
        for generator, scores in generator_scores.items():
            for idx in top_indices(scores, PER_GENERATOR):
                candidate_indices.setdefault(int(idx), {})[f"{generator}_score"] = float(scores[idx])

        target_place_id = str(session["target_place_id"])
        target_idx = None
        if target_place_id in place_to_idx:
            target_idx = place_to_idx[target_place_id]
            candidate_indices.setdefault(target_idx, {})["target_injected_score"] = 1.0

        blended = (
            0.25 * generator_scores["popularity"]
            + 0.22 * generator_scores["semantic"]
            + 0.12 * generator_scores["item_item_cf"]
            + 0.11 * generator_scores["als"]
            + 0.10 * generator_scores["sequential"]
            + 0.10 * generator_scores["two_tower"]
            + 0.20 * generator_scores["profile_rules"]
        )
        ordered = sorted(candidate_indices, key=lambda idx: blended[idx], reverse=True)[:MAX_CANDIDATES_PER_SESSION]
        if target_idx is not None and target_idx not in ordered:
            ordered[-1] = target_idx
            ordered = sorted(dict.fromkeys(ordered), key=lambda idx: blended[idx], reverse=True)

        for candidate_rank, idx in enumerate(ordered, start=1):
            place = places.iloc[idx]
            scores = candidate_indices[idx]
            rows.append(
                {
                    "session_id": session["session_id"],
                    "user_id": session["user_id"],
                    "split": session["split"],
                    "user_profile": session["user_profile"],
                    "place_id": place["place_id"],
                    "candidate_rank": candidate_rank,
                    "candidate_score": float(blended[idx]),
                    "popularity_score_candidate": scores.get("popularity_score", 0.0),
                    "semantic_score": scores.get("semantic_score", 0.0),
                    "item_item_cf_score": scores.get("item_item_cf_score", 0.0),
                    "als_score": scores.get("als_score", 0.0),
                    "sequential_score": scores.get("sequential_score", 0.0),
                    "two_tower_score": scores.get("two_tower_score", 0.0),
                    "profile_rules_score": scores.get("profile_rules_score", 0.0),
                    "distance_km": float(distance_km[idx]),
                    "travel_minutes": float(travel_minutes[idx]),
                    "travel_within_limit": bool(travel_minutes[idx] <= float(session["max_travel_minutes"])),
                    "tag_match": int(tag_match[idx]),
                    "mode_match": int(mode_match[idx]),
                    "is_target": str(place["place_id"]) == target_place_id,
                }
            )

    candidates = pd.DataFrame(rows)
    CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(CANDIDATES_PATH, index=False)
    print(f"Saved {len(candidates)} session candidates to {CANDIDATES_PATH}")
    print(candidates.groupby("split")["session_id"].nunique().to_string())
    print("\nCandidate rows by split:")
    print(candidates["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
