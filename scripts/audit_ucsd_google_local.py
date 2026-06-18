from __future__ import annotations

import csv
import gzip
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from recommender_utils import BASE_DIR, PLACES_PATH


META_PATH = BASE_DIR / "meta-New_York.json.gz"
REVIEW_PATH = BASE_DIR / "review-New_York.json.gz"
OUTPUT_DIR = BASE_DIR / "data" / "ucsd_google_local"
INTERACTIONS_PATH = BASE_DIR / "data" / "interactions" / "ucsd_google_local_interactions.csv"

METADATA_SAMPLE_PATH = OUTPUT_DIR / "metadata_sample.csv"
MATCH_CANDIDATES_PATH = OUTPUT_DIR / "ucsd_catalog_match_candidates.csv"
BEST_MATCHES_PATH = OUTPUT_DIR / "ucsd_catalog_best_matches.csv"
OVERLAP_SUMMARY_PATH = OUTPUT_DIR / "ucsd_overlap_summary.csv"
REVIEW_SUMMARY_PATH = OUTPUT_DIR / "ucsd_review_summary.csv"

CANDIDATE_COLUMNS = [
    "place_id",
    "catalog_name",
    "catalog_latitude",
    "catalog_longitude",
    "normalized_place_type",
    "gmap_id",
    "ucsd_name",
    "ucsd_address",
    "ucsd_latitude",
    "ucsd_longitude",
    "ucsd_categories",
    "ucsd_avg_rating",
    "ucsd_num_reviews",
    "ucsd_state",
    "ucsd_url",
    "distance_km",
    "name_similarity",
    "match_confidence",
]


def normalize_name(value: object) -> str:
    text = str(value or "").lower()
    text = text.replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    earth_radius_km = 6371.0
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    return earth_radius_km * 2 * np.arcsin(np.sqrt(a))


def is_closed(state: object) -> bool:
    return "permanently closed" in str(state or "").lower()


def match_confidence(exact: bool, similarity: float, distance_km: float) -> str | None:
    if exact and distance_km <= 0.250:
        return "high"
    if similarity >= 0.90 and distance_km <= 0.150:
        return "medium"
    if similarity >= 0.82 and distance_km <= 0.100:
        return "weak"
    return None


def confidence_rank(value: str) -> int:
    return {"high": 0, "medium": 1, "weak": 2}.get(value, 99)


def iter_json_gz(path: Path) -> Iterable[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def audit_metadata() -> tuple[pd.DataFrame, dict[str, object]]:
    places = pd.read_csv(PLACES_PATH).dropna(subset=["place_id", "name", "latitude", "longitude"]).reset_index(drop=True)
    places["name_normalized"] = places["name"].map(normalize_name)
    catalog_lat = places["latitude"].astype(float).to_numpy()
    catalog_lon = places["longitude"].astype(float).to_numpy()

    candidates: list[dict] = []
    sample_rows: list[dict] = []
    category_counts: Counter[str] = Counter()
    metadata_rows = 0
    skipped_closed = 0

    for obj in iter_json_gz(META_PATH):
        metadata_rows += 1
        if len(sample_rows) < 200:
            sample_rows.append(
                {
                    "gmap_id": obj.get("gmap_id"),
                    "name": obj.get("name"),
                    "address": obj.get("address"),
                    "latitude": obj.get("latitude"),
                    "longitude": obj.get("longitude"),
                    "category": "|".join(obj.get("category") or []),
                    "avg_rating": obj.get("avg_rating"),
                    "num_of_reviews": obj.get("num_of_reviews"),
                    "state": obj.get("state"),
                }
            )
        for category in obj.get("category") or []:
            category_counts[str(category)] += 1

        if is_closed(obj.get("state")):
            skipped_closed += 1
            continue
        if obj.get("latitude") is None or obj.get("longitude") is None:
            continue

        ucsd_name_norm = normalize_name(obj.get("name"))
        if not ucsd_name_norm:
            continue

        lat = float(obj["latitude"])
        lon = float(obj["longitude"])
        rough_mask = (np.abs(catalog_lat - lat) <= 0.004) & (np.abs(catalog_lon - lon) <= 0.005)
        candidate_indices = np.flatnonzero(rough_mask)
        if len(candidate_indices) == 0:
            continue

        distances = haversine_km(lat, lon, catalog_lat[candidate_indices], catalog_lon[candidate_indices])
        for local_idx, distance in zip(candidate_indices, distances):
            catalog_row = places.iloc[int(local_idx)]
            catalog_name_norm = catalog_row["name_normalized"]
            exact = catalog_name_norm == ucsd_name_norm
            if exact:
                similarity = 1.0
            else:
                similarity = SequenceMatcher(None, catalog_name_norm, ucsd_name_norm).ratio()
            confidence = match_confidence(exact, similarity, float(distance))
            if confidence is None:
                continue
            candidates.append(
                {
                    "place_id": catalog_row["place_id"],
                    "catalog_name": catalog_row["name"],
                    "catalog_latitude": catalog_row["latitude"],
                    "catalog_longitude": catalog_row["longitude"],
                    "normalized_place_type": catalog_row.get("normalized_place_type"),
                    "gmap_id": obj.get("gmap_id"),
                    "ucsd_name": obj.get("name"),
                    "ucsd_address": obj.get("address"),
                    "ucsd_latitude": lat,
                    "ucsd_longitude": lon,
                    "ucsd_categories": "|".join(obj.get("category") or []),
                    "ucsd_avg_rating": obj.get("avg_rating"),
                    "ucsd_num_reviews": obj.get("num_of_reviews"),
                    "ucsd_state": obj.get("state"),
                    "ucsd_url": obj.get("url"),
                    "distance_km": float(distance),
                    "name_similarity": float(similarity),
                    "match_confidence": confidence,
                }
            )

    sample = pd.DataFrame(sample_rows)
    candidate_df = pd.DataFrame(candidates, columns=CANDIDATE_COLUMNS)
    if candidate_df.empty:
        best = candidate_df.copy()
    else:
        candidate_df["_confidence_rank"] = candidate_df["match_confidence"].map(confidence_rank)
        best = (
            candidate_df.sort_values(
                ["place_id", "_confidence_rank", "name_similarity", "distance_km", "ucsd_num_reviews"],
                ascending=[True, True, False, True, False],
            )
            .drop_duplicates("place_id")
            .drop(columns=["_confidence_rank"])
        )
        candidate_df = candidate_df.drop(columns=["_confidence_rank"])

    summary = {
        "metadata_rows": metadata_rows,
        "closed_metadata_rows_skipped": skipped_closed,
        "catalog_places": int(places["place_id"].nunique()),
        "match_candidate_rows": int(len(candidate_df)),
        "matched_catalog_places_all_confidence": int(candidate_df["place_id"].nunique()) if not candidate_df.empty else 0,
        "matched_catalog_places_high_medium": int(best[best["match_confidence"].isin(["high", "medium"])]["place_id"].nunique())
        if not best.empty
        else 0,
        "high_confidence_matches": int((best["match_confidence"] == "high").sum()) if not best.empty else 0,
        "medium_confidence_matches": int((best["match_confidence"] == "medium").sum()) if not best.empty else 0,
        "weak_confidence_matches": int((best["match_confidence"] == "weak").sum()) if not best.empty else 0,
        "top_ucsd_categories": "; ".join(f"{category}: {count}" for category, count in category_counts.most_common(15)),
    }
    return sample, candidate_df, best, summary


def event_from_rating(rating: float) -> tuple[str, float]:
    if rating >= 5:
        return "rated_5", 4.0
    if rating == 4:
        return "saved", 3.0
    if rating == 3:
        return "clicked", 1.0
    return "dismissed", -1.0


def stream_reviews(best_matches: pd.DataFrame) -> dict[str, object]:
    usable = best_matches[best_matches["match_confidence"].isin(["high", "medium"])].copy()
    gmap_to_place = dict(zip(usable["gmap_id"].astype(str), usable["place_id"].astype(str)))
    review_rows = 0
    retained_rows = 0
    rating_counts: Counter[int] = Counter()
    user_counts: Counter[str] = Counter()
    place_counts: Counter[str] = Counter()

    INTERACTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INTERACTIONS_PATH.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "user_id",
                "place_id",
                "gmap_id",
                "event_type",
                "rating",
                "implicit_weight",
                "timestamp",
                "source",
                "review_text_present",
            ],
        )
        writer.writeheader()
        for obj in iter_json_gz(REVIEW_PATH):
            review_rows += 1
            gmap_id = str(obj.get("gmap_id"))
            if gmap_id not in gmap_to_place:
                continue
            user_id = obj.get("user_id")
            rating = obj.get("rating")
            timestamp_ms = obj.get("time")
            if user_id is None or rating is None or timestamp_ms is None:
                continue
            event_type, weight = event_from_rating(float(rating))
            timestamp = datetime.fromtimestamp(float(timestamp_ms) / 1000, tz=timezone.utc).isoformat()
            place_id = gmap_to_place[gmap_id]
            writer.writerow(
                {
                    "user_id": str(user_id),
                    "place_id": place_id,
                    "gmap_id": gmap_id,
                    "event_type": event_type,
                    "rating": float(rating),
                    "implicit_weight": weight,
                    "timestamp": timestamp,
                    "source": "ucsd_google_local_2021",
                    "review_text_present": bool(obj.get("text")),
                }
            )
            retained_rows += 1
            rating_counts[int(float(rating))] += 1
            user_counts[str(user_id)] += 1
            place_counts[place_id] += 1

    return {
        "review_rows_streamed": review_rows,
        "retained_review_rows": retained_rows,
        "matched_gmap_ids_used": len(gmap_to_place),
        "unique_users": len(user_counts),
        "unique_places_with_reviews": len(place_counts),
        "users_with_2plus_matched_reviews": sum(1 for count in user_counts.values() if count >= 2),
        "places_with_5plus_reviews": sum(1 for count in place_counts.values() if count >= 5),
        "rating_distribution": "; ".join(f"{rating}: {count}" for rating, count in sorted(rating_counts.items())),
    }


def write_summary(path: Path, values: dict[str, object]) -> None:
    rows = [{"metric": key, "value": value} for key, value in values.items()]
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    if not META_PATH.exists() or not REVIEW_PATH.exists():
        raise SystemExit("Expected meta-New_York.json.gz and review-New_York.json.gz in the project root.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sample, candidates, best, metadata_summary = audit_metadata()
    sample.to_csv(METADATA_SAMPLE_PATH, index=False)
    candidates.to_csv(MATCH_CANDIDATES_PATH, index=False)
    best.to_csv(BEST_MATCHES_PATH, index=False)

    review_summary = stream_reviews(best)
    write_summary(OVERLAP_SUMMARY_PATH, metadata_summary)
    write_summary(REVIEW_SUMMARY_PATH, review_summary)

    print(f"Saved metadata sample to {METADATA_SAMPLE_PATH}")
    print(f"Saved match candidates to {MATCH_CANDIDATES_PATH} ({len(candidates)} rows)")
    print(f"Saved best matches to {BEST_MATCHES_PATH} ({len(best)} rows)")
    print(f"Saved UCSD interactions to {INTERACTIONS_PATH}")
    print("\nMetadata summary:")
    print(pd.DataFrame([metadata_summary]).to_string(index=False))
    print("\nReview summary:")
    print(pd.DataFrame([review_summary]).to_string(index=False))


if __name__ == "__main__":
    main()
