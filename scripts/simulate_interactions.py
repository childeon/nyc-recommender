from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
PLACES_PATH = BASE_DIR / "data" / "processed" / "places_features.csv"
OUTPUT_DIR = BASE_DIR / "data" / "interactions"
OUTPUT_PATH = OUTPUT_DIR / "synthetic_interactions.csv"

RANDOM_SEED = 42
NUM_USERS = 420
MIN_INTERACTIONS = 15
MAX_INTERACTIONS = 40

EVENT_WEIGHTS = {
    "visited": 5.0,
    "rated_5": 4.0,
    "saved": 3.0,
    "clicked": 1.0,
    "dismissed": -1.0,
}


@dataclass(frozen=True)
class TasteProfile:
    name: str
    type_weights: dict[str, float]
    tag_weights: dict[str, float]
    mode_weights: dict[str, float]
    popularity_bias: float = 0.0
    novelty_bias: float = 0.0
    touristiness_bias: float = 0.0
    food_tolerance: float = 0.0


PROFILES = [
    TasteProfile(
        name="arts_museum",
        type_weights={"museum": 2.0, "art_museum": 2.2, "gallery": 2.0, "historic_site": 0.8},
        tag_weights={"artsy": 2.2, "historic": 0.8, "quiet": 0.4, "touristy": -0.3},
        mode_weights={"arts_and_museums": 2.0, "history_and_architecture": 0.5},
        popularity_bias=0.2,
        novelty_bias=0.2,
    ),
    TasteProfile(
        name="quiet_literary",
        type_weights={"library": 2.3, "bookstore": 2.3, "garden": 1.4, "museum": 0.8, "cafe": 0.4},
        tag_weights={"literary": 2.4, "quiet": 1.8, "cafe_friendly": 0.5, "busy": -1.0},
        mode_weights={"quiet_solo_afternoon": 2.3, "low_effort_after_class": 0.7},
        novelty_bias=0.4,
        touristiness_bias=-0.4,
        food_tolerance=0.2,
    ),
    TasteProfile(
        name="parks_waterfront",
        type_weights={"park": 1.8, "waterfront": 2.2, "garden": 1.6, "bridge": 1.0, "viewpoint": 1.5},
        tag_weights={"outdoors": 1.8, "waterfront": 2.2, "scenic": 1.6, "family_friendly": 0.2},
        mode_weights={"waterfront_and_views": 2.2, "low_effort_after_class": 0.6},
        novelty_bias=0.2,
    ),
    TasteProfile(
        name="performance_night",
        type_weights={"music_venue": 2.3, "theater": 1.8, "cinema": 1.3, "comedy_club": 2.0, "bar": 0.8},
        tag_weights={"performance": 2.0, "music": 1.7, "film": 1.0, "comedy": 1.5, "date_friendly": 0.4},
        mode_weights={"performance_night": 2.4, "serendipity": 0.4},
        popularity_bias=0.2,
        food_tolerance=0.4,
    ),
    TasteProfile(
        name="food_plus_culture",
        type_weights={"market": 1.6, "food_hall": 1.8, "cafe": 1.2, "restaurant": 1.0, "museum": 0.5, "park": 0.4},
        tag_weights={"food_focused": 1.8, "market": 1.6, "cafe_friendly": 1.2, "neighborhood_anchor": 0.5},
        mode_weights={"food_plus_culture": 2.2, "neighborhood_intimacy": 0.6},
        popularity_bias=0.2,
        food_tolerance=1.6,
    ),
    TasteProfile(
        name="hidden_gems",
        type_weights={"arcade_or_interactive": 1.3, "gallery": 1.0, "historic_site": 0.8, "garden": 0.8},
        tag_weights={"hidden_gem": 2.4, "quirky": 2.0, "interactive": 1.4, "touristy": -0.8, "busy": -0.6},
        mode_weights={"hidden_gems": 2.4, "serendipity": 1.5},
        novelty_bias=1.0,
        touristiness_bias=-0.6,
    ),
    TasteProfile(
        name="iconic_tourist",
        type_weights={"landmark": 1.8, "viewpoint": 1.7, "museum": 1.0, "art_museum": 0.8, "bridge": 1.0},
        tag_weights={"iconic": 2.2, "touristy": 1.3, "scenic": 0.8, "historic": 0.8},
        mode_weights={"iconic_nyc": 2.5, "history_and_architecture": 0.7},
        popularity_bias=1.0,
        touristiness_bias=1.0,
    ),
    TasteProfile(
        name="neighborhood_explorer",
        type_weights={"market": 1.0, "park": 1.0, "library": 0.8, "cafe": 0.8, "neighborhood_area": 1.6},
        tag_weights={"neighborhood_anchor": 2.0, "historic": 0.6, "market": 0.7, "touristy": -0.4},
        mode_weights={"neighborhood_intimacy": 2.3, "low_effort_after_class": 0.6},
        novelty_bias=0.5,
        food_tolerance=0.5,
    ),
]


def split_pipe(value: object) -> set[str]:
    if pd.isna(value) or not str(value).strip():
        return set()
    return {item for item in str(value).split("|") if item}


def profile_score(place: pd.Series, profile: TasteProfile) -> float:
    tags = split_pipe(place.get("vibe_tags"))
    modes = split_pipe(place.get("exploration_modes"))
    place_type = str(place.get("normalized_place_type"))

    score = 0.0
    score += profile.type_weights.get(place_type, 0.0)
    score += sum(profile.tag_weights.get(tag, 0.0) for tag in tags)
    score += sum(profile.mode_weights.get(mode, 0.0) for mode in modes)

    score += profile.popularity_bias * float(place.get("popularity_score", 0.0))
    score += profile.novelty_bias * float(place.get("novelty_score", 0.0))
    score += profile.touristiness_bias * float(place.get("touristiness_score", 0.0))
    score += profile.food_tolerance * float(place.get("is_food", False))
    score += 0.35 * float(place.get("quality_score", 0.0))
    return score


def choose_event(score: float, rng: np.random.Generator) -> tuple[str, float, float | None]:
    # The event distribution uses score as affinity, but keeps a little noise so
    # the synthetic data has realistic misses and weak positives.
    p_strong = 1 / (1 + np.exp(-(score - 2.2)))
    p_positive = 1 / (1 + np.exp(-(score - 0.8)))

    roll = rng.random()
    if roll < 0.18 * (1 - p_positive):
        return "dismissed", EVENT_WEIGHTS["dismissed"], None
    if roll < 0.42 + 0.25 * p_strong:
        return "visited", EVENT_WEIGHTS["visited"], float(rng.choice([4.0, 4.5, 5.0], p=[0.25, 0.35, 0.40]))
    if roll < 0.66 + 0.18 * p_strong:
        return "rated_5", EVENT_WEIGHTS["rated_5"], 5.0
    if roll < 0.88:
        return "saved", EVENT_WEIGHTS["saved"], None
    return "clicked", EVENT_WEIGHTS["clicked"], None


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    places = pd.read_csv(PLACES_PATH)
    places = places.dropna(subset=["place_id"]).reset_index(drop=True)

    score_cache: dict[str, np.ndarray] = {}
    for profile in PROFILES:
        raw_scores = places.apply(lambda row: profile_score(row, profile), axis=1).to_numpy()
        raw_scores += rng.normal(0, 0.12, size=len(raw_scores))
        # Shift before exponentiating so every item remains sampleable.
        logits = np.clip(raw_scores - raw_scores.mean(), -8, 8)
        probs = np.exp(logits)
        score_cache[profile.name] = probs / probs.sum()
        places[f"score_{profile.name}"] = raw_scores

    rows = []
    start = pd.Timestamp("2025-01-01 10:00:00")

    for user_idx in range(NUM_USERS):
        profile = PROFILES[user_idx % len(PROFILES)]
        user_id = f"user_{user_idx + 1:04d}"
        n_interactions = int(rng.integers(MIN_INTERACTIONS, MAX_INTERACTIONS + 1))
        replace = n_interactions > len(places)
        chosen_idx = rng.choice(
            places.index.to_numpy(),
            size=n_interactions,
            replace=replace,
            p=score_cache[profile.name],
        )
        timestamps = start + pd.to_timedelta(
            np.sort(rng.integers(0, 180 * 24 * 60, size=n_interactions)),
            unit="m",
        )

        for interaction_idx, (place_idx, timestamp) in enumerate(zip(chosen_idx, timestamps), start=1):
            place = places.loc[place_idx]
            score = float(place[f"score_{profile.name}"])
            event_type, implicit_weight, rating = choose_event(score, rng)
            split = "test" if interaction_idx > max(1, int(n_interactions * 0.8)) else "train"
            rows.append(
                {
                    "user_id": user_id,
                    "session_id": f"{user_id}_session_{interaction_idx:03d}",
                    "place_id": place["place_id"],
                    "event_type": event_type,
                    "rating": rating,
                    "implicit_weight": implicit_weight,
                    "timestamp": timestamp.isoformat(),
                    "user_profile": profile.name,
                    "rank_source": "synthetic_profile_score",
                    "split": split,
                }
            )

    interactions = pd.DataFrame(rows).sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    interactions.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved {len(interactions)} interactions to {OUTPUT_PATH}")
    print("\nInteractions by profile:")
    print(interactions["user_profile"].value_counts().sort_index().to_string())
    print("\nEvent type counts:")
    print(interactions["event_type"].value_counts().to_string())
    print("\nSplit counts:")
    print(interactions["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
