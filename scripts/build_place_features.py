from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "nyc_places.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
FEATURES_PATH = OUTPUT_DIR / "places_features.csv"
TAG_AUDIT_PATH = OUTPUT_DIR / "place_feature_tag_audit.csv"
MODE_AUDIT_PATH = OUTPUT_DIR / "place_feature_mode_audit.csv"


def clean(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def norm(value: object) -> str:
    return clean(value).lower()


def contains_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def split_tags(tags: list[str]) -> str:
    return "|".join(sorted(set(tags)))


def type_text(row: pd.Series) -> str:
    return f"{norm(row.get('primary_type'))} {norm(row.get('types'))}"


def full_text(row: pd.Series) -> str:
    fields = [
        "name",
        "primary_type",
        "types",
        "summary",
        "reviews_combined",
        "search_query",
    ]
    return " ".join(norm(row.get(field)) for field in fields)


def normalize_place_type(row: pd.Series) -> str:
    text = type_text(row)
    query = norm(row.get("search_query"))
    primary = norm(row.get("primary_type"))

    if "restaurant" in primary or primary in {"deli", "sandwich shop"}:
        return "restaurant"
    if contains_any(primary, ["bar", "brewery", "pub"]):
        return "bar"
    if contains_any(primary, ["cafe", "coffee"]):
        return "cafe"
    if "food court" in primary:
        return "food_hall"
    if "market" in primary:
        return "market"
    if primary in {"park", "city park", "state park", "playground"}:
        return "park"

    if contains_any(text, ["art_museum"]):
        return "art_museum"
    if contains_any(text, ["history_museum"]):
        return "historic_site"
    if contains_any(text, ["museum", "planetarium"]):
        return "museum"
    if contains_any(text, ["art_gallery"]):
        return "gallery"
    if contains_any(text, ["historical_landmark", "historical_place", "monument", "landmark"]):
        return "landmark"
    if contains_any(text, ["botanical_garden", "nature_preserve"]):
        return "zoo_or_botanical"
    if contains_any(text, ["zoo", "aquarium"]):
        return "zoo_or_botanical"
    if contains_any(text, ["garden"]):
        return "garden"
    if contains_any(text, ["park", "playground", "hiking_area"]):
        if contains_any(query, ["waterfront", "pier"]) or contains_any(text, ["marina"]):
            return "waterfront"
        return "park"
    if contains_any(text, ["bridge"]):
        return "bridge"
    if contains_any(text, ["observation_deck", "scenic_spot"]):
        return "viewpoint"
    if contains_any(text, ["library"]):
        return "library"
    if contains_any(text, ["book_store", "bookstore"]):
        return "bookstore"
    if contains_any(text, ["movie_theater"]):
        return "cinema"
    if contains_any(text, ["performing_arts_theater", "theater", "amphitheater"]):
        return "theater"
    if contains_any(text, ["live_music_venue", "concert_hall"]):
        return "music_venue"
    if contains_any(text, ["comedy_club"]):
        return "comedy_club"
    if contains_any(text, ["farmers_market", "flea_market", "market"]):
        return "market"
    if contains_any(text, ["food_court"]):
        return "food_hall"
    if contains_any(text, ["cafe", "coffee_shop", "coffee_roastery"]):
        return "cafe"
    if contains_any(text, ["bar", "brewery", "night_club", "pub"]):
        return "bar"
    if "restaurant" in text or contains_any(text, ["deli", "sandwich_shop", "meal_takeaway"]):
        return "restaurant"
    if contains_any(text, ["video_arcade", "amusement_park", "tourist_attraction"]):
        return "arcade_or_interactive"
    if contains_any(text, ["tour_agency"]):
        return "tour_or_experience"
    if contains_any(query, ["things to do in"]):
        return "neighborhood_area"
    return "other"


def source_query_family(search_query: object) -> str:
    query = norm(search_query)
    if "museum" in query:
        return "museum"
    if contains_any(query, ["park", "garden", "nature", "trail"]):
        return "parks_outdoors"
    if contains_any(query, ["waterfront", "pier"]):
        return "waterfront"
    if contains_any(query, ["landmark", "historic", "bridge", "architecture", "observation", "viewpoint"]):
        return "landmarks_history"
    if "restaurant" in query:
        return "restaurants"
    if contains_any(query, ["coffee", "cafe"]):
        return "coffee_cafes"
    if contains_any(query, ["music", "jazz"]):
        return "music"
    if "comedy" in query:
        return "comedy"
    if contains_any(query, ["theater", "cinema", "movie"]):
        return "cinema_theater"
    if "librar" in query:
        return "libraries"
    if contains_any(query, ["hidden", "unique", "quirky", "niche"]):
        return "hidden_gems"
    if "market" in query:
        return "markets"
    if "things to do" in query:
        return "neighborhood_exploration"
    return "other"


def derive_vibe_tags(row: pd.Series, normalized_type: str, query_family: str) -> list[str]:
    text = full_text(row)
    meta_text = " ".join(
        norm(row.get(field))
        for field in ["name", "primary_type", "types", "summary", "search_query"]
    )
    query = norm(row.get("search_query"))
    rating_count = float(row.get("rating_count") or 0)
    tags: list[str] = []

    if normalized_type in {"museum", "art_museum", "gallery"} or contains_any(meta_text, ["art_museum", "art gallery", "exhibit", "exhibition"]):
        tags.append("artsy")
    if normalized_type in {"historic_site", "landmark"} or contains_any(meta_text, ["historic", "history", "landmark", "monument", "oldest", "since "]):
        tags.append("historic")
    if normalized_type in {"library", "bookstore"} or contains_any(meta_text, ["bookstore", "book store", "library", "literary", "reading room"]):
        tags.append("literary")
    if normalized_type in {"theater", "cinema", "music_venue", "comedy_club"}:
        tags.append("performance")
    if normalized_type == "music_venue" or query_family == "music" or contains_any(meta_text, ["jazz", "concert", "live music"]):
        tags.append("music")
    if normalized_type == "cinema" or query_family == "cinema_theater" or contains_any(meta_text, ["film", "cinema", "movie", "documentary"]):
        tags.append("film")
    if normalized_type == "comedy_club" or query_family == "comedy" or "comedy" in meta_text:
        tags.append("comedy")
    if normalized_type in {"park", "garden", "waterfront", "bridge", "viewpoint", "zoo_or_botanical"}:
        tags.append("outdoors")
    if normalized_type == "waterfront" or contains_any(meta_text, ["waterfront", "river", "hudson", "east river", "pier", "harbor"]):
        tags.append("waterfront")
    if normalized_type in {"viewpoint", "bridge"} or contains_any(meta_text, ["view", "views", "scenic", "skyline", "overlook", "vista"]):
        tags.append("scenic")
    if contains_any(meta_text, ["architecture", "beaux arts", "building", "bridge", "cathedral", "monastery"]):
        tags.append("architecture")
    if normalized_type in {"market", "food_hall"}:
        tags.append("market")
    if normalized_type in {"restaurant", "bar", "cafe", "food_hall", "market"}:
        tags.append("food_focused")
    if normalized_type == "cafe" or query_family == "coffee_cafes":
        tags.append("cafe_friendly")
    if normalized_type == "arcade_or_interactive" or contains_any(meta_text, ["interactive", "immersive", "hands-on", "game", "carousel", "arcade"]):
        tags.append("interactive")
    if contains_any(query, ["quirky", "niche", "unique"]) or contains_any(meta_text, ["quirky", "niche", "weird", "eccentric", "unusual", "offbeat"]):
        tags.append("quirky")
    if contains_any(query, ["hidden gems", "unique things"]) or contains_any(meta_text, ["hidden gem", "lesser-known", "secret"]):
        tags.append("hidden_gem")
    if contains_any(query, ["iconic", "landmark"]) or rating_count >= 5000:
        tags.append("iconic")
    if contains_any(meta_text, ["quiet", "calm", "peaceful", "relaxed"]):
        tags.append("quiet")
    if contains_any(meta_text, ["crowd", "crowded", "busy", "line", "tourist", "tourists"]) or rating_count >= 10000:
        tags.append("busy")
    if contains_any(meta_text, ["tourist", "touristy", "must-see", "must visit", "iconic"]) or "tourist_attraction" in type_text(row):
        tags.append("touristy")
    if contains_any(meta_text, ["family", "kids", "children", "playground"]):
        tags.append("family_friendly")
    if contains_any(meta_text, ["date night", "date-night", "romantic", "cocktail", "wine bar", "intimate"]):
        tags.append("date_friendly")
    if contains_any(meta_text, ["solo", "self-guided", "wander", "browsing"]):
        tags.append("solo_friendly")
    if query_family == "neighborhood_exploration" or normalized_type in {"library", "market", "park"}:
        tags.append("neighborhood_anchor")

    return sorted(set(tags))


def derive_modes(row: pd.Series, normalized_type: str, tags: list[str], query_family: str) -> list[str]:
    tagset = set(tags)
    modes: list[str] = []

    if "iconic" in tagset or query_family == "landmarks_history":
        modes.append("iconic_nyc")
    if "hidden_gem" in tagset or "quirky" in tagset or query_family == "hidden_gems":
        modes.append("hidden_gems")
    if "neighborhood_anchor" in tagset or query_family == "neighborhood_exploration":
        modes.append("neighborhood_intimacy")
    if normalized_type in {"library", "bookstore", "garden"} or (
        "quiet" in tagset
        and normalized_type
        in {"museum", "art_museum", "gallery", "park", "waterfront", "viewpoint", "historic_site"}
    ):
        modes.append("quiet_solo_afternoon")
    if normalized_type in {"museum", "art_museum", "gallery"} or "artsy" in tagset:
        modes.append("arts_and_museums")
    if "historic" in tagset or "architecture" in tagset:
        modes.append("history_and_architecture")
    if "waterfront" in tagset or "scenic" in tagset:
        modes.append("waterfront_and_views")
    if normalized_type in {"music_venue", "comedy_club", "theater", "cinema"} or (
        normalized_type == "bar" and {"music", "comedy", "performance"} & tagset
    ):
        modes.append("performance_night")
    if "food_focused" in tagset or normalized_type in {"market", "food_hall", "cafe", "restaurant"}:
        modes.append("food_plus_culture")
    if normalized_type in {"park", "library", "cafe", "garden", "market", "cinema"}:
        modes.append("low_effort_after_class")
    if {"hidden_gem", "quirky", "interactive"} & tagset:
        modes.append("serendipity")

    return sorted(set(modes))


def minmax(series: pd.Series) -> pd.Series:
    series = series.astype(float)
    low = series.min()
    high = series.max()
    if high == low:
        return pd.Series([0.0] * len(series), index=series.index)
    return (series - low) / (high - low)


def make_audit(df: pd.DataFrame, column: str, output_path: Path) -> None:
    rows = []
    exploded = (
        df.assign(_value=df[column].fillna("").str.split("|"))
        .explode("_value")
        .query("_value != ''")
    )
    for value, group in exploded.groupby("_value"):
        examples = (
            group.sort_values(["rating_count", "rating"], ascending=[False, False])["name"]
            .head(8)
            .tolist()
        )
        rows.append(
            {
                column: value,
                "place_count": len(group),
                "examples": " | ".join(examples),
            }
        )
    pd.DataFrame(rows).sort_values("place_count", ascending=False).to_csv(output_path, index=False)


def main() -> None:
    df = pd.read_csv(INPUT_PATH)
    out = df.copy()

    out["normalized_place_type"] = out.apply(normalize_place_type, axis=1)
    out["source_query_family"] = out["search_query"].apply(source_query_family)

    vibe_tags = []
    modes = []
    for _, row in out.iterrows():
        tags = derive_vibe_tags(
            row,
            row["normalized_place_type"],
            row["source_query_family"],
        )
        vibe_tags.append(split_tags(tags))
        modes.append(split_tags(derive_modes(row, row["normalized_place_type"], tags, row["source_query_family"])))

    out["vibe_tags"] = vibe_tags
    out["exploration_modes"] = modes

    out["is_food"] = out["normalized_place_type"].isin(
        {"restaurant", "bar", "cafe", "food_hall", "market"}
    )
    out["is_culture"] = out["normalized_place_type"].isin(
        {
            "museum",
            "art_museum",
            "gallery",
            "historic_site",
            "landmark",
            "library",
            "bookstore",
            "theater",
            "cinema",
            "music_venue",
            "comedy_club",
            "arcade_or_interactive",
            "tour_or_experience",
        }
    )
    out["is_outdoor"] = out["normalized_place_type"].isin(
        {"park", "garden", "waterfront", "bridge", "viewpoint", "zoo_or_botanical"}
    )
    out["is_performance"] = out["normalized_place_type"].isin(
        {"theater", "cinema", "music_venue", "comedy_club"}
    )
    out["is_quiet_candidate"] = out["vibe_tags"].str.contains("quiet|literary", regex=True)
    out["is_iconic"] = out["vibe_tags"].str.contains("iconic", regex=False)
    out["is_hidden_gem_candidate"] = out["vibe_tags"].str.contains("hidden_gem|quirky", regex=True)
    out["is_neighborhood_anchor"] = out["vibe_tags"].str.contains("neighborhood_anchor", regex=False)

    rating_count = out["rating_count"].fillna(0).astype(float)
    rating = out["rating"].fillna(out["rating"].median()).astype(float)
    out["popularity_score"] = minmax(rating_count.apply(lambda x: math.log1p(max(x, 0))))
    out["quality_score"] = minmax(rating)
    out["novelty_score"] = (1 - out["popularity_score"]) * (0.65 + 0.35 * out["quality_score"])
    out["touristiness_score"] = (
        0.45 * out["popularity_score"]
        + 0.35 * out["vibe_tags"].str.contains("touristy|iconic", regex=True).astype(float)
        + 0.20 * type_text_series(out).str.contains("tourist_attraction").astype(float)
    ).clip(0, 1)

    text_fields = ["name", "primary_type", "types", "summary", "reviews_combined", "vibe_tags"]
    out["text_for_embedding"] = out[text_fields].fillna("").agg(". ".join, axis=1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(FEATURES_PATH, index=False)
    make_audit(out, "vibe_tags", TAG_AUDIT_PATH)
    make_audit(out, "exploration_modes", MODE_AUDIT_PATH)

    print(f"Saved {len(out)} places to {FEATURES_PATH}")
    print("\nNormalized place types:")
    print(out["normalized_place_type"].value_counts().to_string())
    print("\nTop vibe tags:")
    print(pd.read_csv(TAG_AUDIT_PATH).head(25).to_string(index=False))
    print("\nExploration modes:")
    print(pd.read_csv(MODE_AUDIT_PATH).to_string(index=False))


def type_text_series(df: pd.DataFrame) -> pd.Series:
    return (
        df["primary_type"].fillna("").astype(str).str.lower()
        + " "
        + df["types"].fillna("").astype(str).str.lower()
    )


if __name__ == "__main__":
    main()
