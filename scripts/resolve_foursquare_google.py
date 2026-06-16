from __future__ import annotations

import math
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
FOURSQUARE_PATH = (
    BASE_DIR / "data" / "foursquare_tsmc2014" / "filtered" / "nyc_venues_culture_core.csv"
)
GOOGLE_PATH = BASE_DIR / "nyc_places.csv"
OUTPUT_DIR = BASE_DIR / "data" / "entity_resolution"

MAX_DISTANCE_METERS = 150
TOP_N_CANDIDATES = 5


def normalize_text(value: object) -> str:
    return str(value).lower().replace("&", "and").replace("/", " ")


def google_group(row: pd.Series) -> str:
    text = normalize_text(f"{row.get('primary_type', '')} {row.get('types', '')}")

    if any(
        token in text
        for token in [
            "museum",
            "art_museum",
            "tourist_attraction",
            "historical",
            "landmark",
            "monument",
            "movie_theater",
            "performing_arts",
            "theater",
            "concert_hall",
            "live_music",
            "comedy",
            "library",
            "zoo",
            "amusement",
            "cultural",
            "event_venue",
        ]
    ):
        return "culture_attraction"

    if any(
        token in text
        for token in [
            "park",
            "garden",
            "nature",
            "preserve",
            "scenic",
            "hiking",
            "playground",
            "beach",
        ]
    ):
        return "public_space_outdoors"

    if any(
        token in text
        for token in [
            "book",
            "store",
            "mall",
            "market",
            "flea",
            "gift",
            "toy",
        ]
    ):
        return "local_discovery"

    if any(
        token in text
        for token in [
            "restaurant",
            "cafe",
            "coffee",
            "bar",
            "brewery",
            "bakery",
            "food",
        ]
    ):
        return "food_drink"

    return "unknown"


def category_score(foursquare_category: str, foursquare_group: str, google_row: pd.Series) -> float:
    google_text = normalize_text(f"{google_row.get('primary_type', '')} {google_row.get('types', '')}")
    fq_text = normalize_text(foursquare_category)
    g_group = google_row["google_experience_group"]

    if fq_text and fq_text in google_text:
        return 1.0

    direct_pairs = [
        ("movie theater", "movie"),
        ("theater", "theater"),
        ("performing arts", "performing"),
        ("music venue", "music"),
        ("concert hall", "concert"),
        ("comedy club", "comedy"),
        ("art gallery", "art"),
        ("art museum", "art"),
        ("history museum", "history"),
        ("science museum", "science"),
        ("museum", "museum"),
        ("library", "library"),
        ("bookstore", "book"),
        ("park", "park"),
        ("garden", "garden"),
        ("playground", "playground"),
        ("bridge", "bridge"),
        ("scenic lookout", "scenic"),
        ("historic site", "historical"),
        ("zoo", "zoo"),
        ("flea market", "market"),
        ("mall", "mall"),
    ]
    for fq_token, google_token in direct_pairs:
        if fq_token in fq_text and google_token in google_text:
            return 0.9

    if foursquare_group == g_group:
        return 0.7

    compatible_groups = {
        ("culture_attraction", "local_discovery"),
        ("local_discovery", "culture_attraction"),
        ("culture_attraction", "public_space_outdoors"),
        ("public_space_outdoors", "culture_attraction"),
    }
    if (foursquare_group, g_group) in compatible_groups:
        return 0.35

    if g_group == "unknown":
        return 0.2

    return 0.0


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius = 6_371_000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return earth_radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def confidence_label(distance_meters: float, cat_score: float, match_score: float) -> str:
    if distance_meters <= 50 and cat_score >= 0.9:
        return "high"
    if distance_meters <= 75 and cat_score >= 0.7:
        return "medium"
    if distance_meters <= 125 and cat_score >= 0.35 and match_score >= 0.4:
        return "low"
    return "review"


def main() -> None:
    foursquare = pd.read_csv(FOURSQUARE_PATH)
    google = pd.read_csv(GOOGLE_PATH)
    google = google.dropna(subset=["latitude", "longitude"]).copy()
    google["google_experience_group"] = google.apply(google_group, axis=1)

    matches: list[dict] = []

    for fsq in foursquare.itertuples(index=False):
        candidates = []
        for g in google.itertuples(index=False):
            distance = haversine_meters(
                fsq.latitude,
                fsq.longitude,
                g.latitude,
                g.longitude,
            )
            if distance > MAX_DISTANCE_METERS:
                continue

            g_row = google.loc[google["place_id"] == g.place_id].iloc[0]
            cat_score = category_score(
                fsq.venue_category_name,
                fsq.experience_group,
                g_row,
            )
            distance_score = max(0.0, 1.0 - distance / MAX_DISTANCE_METERS)
            match_score = 0.55 * distance_score + 0.45 * cat_score

            candidates.append(
                {
                    "venue_id": fsq.venue_id,
                    "venue_category_name": fsq.venue_category_name,
                    "foursquare_experience_group": fsq.experience_group,
                    "foursquare_latitude": fsq.latitude,
                    "foursquare_longitude": fsq.longitude,
                    "foursquare_checkin_count": fsq.checkin_count,
                    "foursquare_unique_users": fsq.unique_users,
                    "google_place_id": g.place_id,
                    "google_name": g.name,
                    "google_primary_type": g.primary_type,
                    "google_experience_group": g.google_experience_group,
                    "google_latitude": g.latitude,
                    "google_longitude": g.longitude,
                    "google_rating": g.rating,
                    "google_rating_count": g.rating_count,
                    "distance_meters": round(distance, 2),
                    "category_score": round(cat_score, 3),
                    "match_score": round(match_score, 3),
                    "confidence": confidence_label(distance, cat_score, match_score),
                }
            )

        candidates.sort(key=lambda row: row["match_score"], reverse=True)
        matches.extend(candidates[:TOP_N_CANDIDATES])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    candidates_df = pd.DataFrame(matches)
    candidate_path = OUTPUT_DIR / "foursquare_google_culture_core_candidate_matches.csv"
    candidates_df.to_csv(candidate_path, index=False)

    if candidates_df.empty:
        best = pd.DataFrame()
    else:
        best = candidates_df.sort_values(
            ["venue_id", "match_score", "distance_meters"],
            ascending=[True, False, True],
        ).drop_duplicates("venue_id")

    best_path = OUTPUT_DIR / "foursquare_google_culture_core_best_matches.csv"
    best.to_csv(best_path, index=False)

    matched_venue_ids = set(best["venue_id"]) if not best.empty else set()
    unmatched = foursquare[~foursquare["venue_id"].isin(matched_venue_ids)].copy()
    unmatched_path = OUTPUT_DIR / "foursquare_culture_core_unmatched.csv"
    unmatched.to_csv(unmatched_path, index=False)

    summary = pd.DataFrame(
        {
            "metric": [
                "foursquare_culture_core_venues",
                "google_catalog_places",
                "venues_with_candidate_match",
                "unmatched_venues",
                "high_confidence_best_matches",
                "medium_confidence_best_matches",
                "low_confidence_best_matches",
                "review_confidence_best_matches",
            ],
            "value": [
                len(foursquare),
                len(google),
                len(best),
                len(unmatched),
                int((best["confidence"] == "high").sum()) if not best.empty else 0,
                int((best["confidence"] == "medium").sum()) if not best.empty else 0,
                int((best["confidence"] == "low").sum()) if not best.empty else 0,
                int((best["confidence"] == "review").sum()) if not best.empty else 0,
            ],
        }
    )
    summary_path = OUTPUT_DIR / "entity_resolution_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    if not best.empty:
        print("\nTop high-confidence examples:")
        cols = [
            "venue_category_name",
            "google_name",
            "google_primary_type",
            "distance_meters",
            "category_score",
            "match_score",
            "confidence",
        ]
        print(best[best["confidence"] == "high"].head(20)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
