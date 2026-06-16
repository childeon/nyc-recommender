from __future__ import annotations

import numpy as np
import pandas as pd

from recommender_utils import BASE_DIR, load_data
from ranking_utils import NYC_ANCHORS, PROFILE_INTENTS, SESSIONS_PATH


def main() -> None:
    rng = np.random.default_rng(2026)
    places, interactions = load_data()
    place_lookup = places.set_index("place_id")

    rows = []
    for _, interaction in interactions.sort_values(["user_id", "timestamp"]).iterrows():
        profile = str(interaction["user_profile"])
        intent = PROFILE_INTENTS[profile]
        target = place_lookup.loc[interaction["place_id"]]
        anchor_name, anchor_lat, anchor_lon = NYC_ANCHORS[int(rng.integers(0, len(NYC_ANCHORS)))]

        query = str(rng.choice(intent["queries"]))
        target_modes = [item for item in str(target.get("exploration_modes", "")).split("|") if item]
        exploration_mode = target_modes[0] if target_modes and rng.random() < 0.35 else intent["mode"]

        rows.append(
            {
                "session_id": interaction["session_id"],
                "user_id": interaction["user_id"],
                "timestamp": interaction["timestamp"],
                "query": query,
                "user_profile": profile,
                "exploration_mode": exploration_mode,
                "start_anchor": anchor_name,
                "start_latitude": round(float(anchor_lat + rng.normal(0, 0.01)), 6),
                "start_longitude": round(float(anchor_lon + rng.normal(0, 0.01)), 6),
                "time_budget_minutes": int(rng.choice([45, 60, 90, 120, 180], p=[0.12, 0.24, 0.30, 0.24, 0.10])),
                "max_travel_minutes": int(rng.choice([15, 20, 30, 45, 60], p=[0.12, 0.24, 0.34, 0.22, 0.08])),
                "desired_tags": "|".join(intent["desired_tags"]),
                "avoid_tags": "|".join(intent["avoid_tags"]),
                "target_place_id": interaction["place_id"],
                "target_event_type": interaction["event_type"],
                "target_implicit_weight": interaction["implicit_weight"],
                "split": interaction["split"],
            }
        )

    sessions = pd.DataFrame(rows)
    SESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    sessions.to_csv(SESSIONS_PATH, index=False)
    print(f"Saved {len(sessions)} synthetic sessions to {SESSIONS_PATH}")
    print(sessions["split"].value_counts().to_string())
    print("\nSessions by profile:")
    print(sessions["user_profile"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
