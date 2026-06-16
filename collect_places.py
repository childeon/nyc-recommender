"""
NYC Places data collector using Google Places API (New).

This script builds the main place catalog from hand-written NYC discovery
queries. Foursquare remains a separate audit path in `scripts/`, not an active
collection mode for the product catalog.
"""

from __future__ import annotations

import argparse
import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GOOGLE_PLACES_API_KEY")

TEXT_SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
PLACE_DETAILS_URL = "https://places.googleapis.com/v1/places/{place_id}"

TEXT_SEARCH_FIELDS = ",".join([
    "places.id",
    "places.displayName",
    "places.formattedAddress",
    "places.rating",
    "places.userRatingCount",
    "places.priceLevel",
    "places.types",
    "places.location",
    "places.primaryTypeDisplayName",
])

DETAILS_FIELDS = ",".join([
    "id",
    "displayName",
    "editorialSummary",
    "rating",
    "userRatingCount",
    "priceLevel",
    "reviews",
    "reviews.rating",
    "reviews.text",
    "reviews.relativePublishTimeDescription",
    "reviews.authorAttribution",
    "regularOpeningHours",
    "websiteUri",
    "nationalPhoneNumber",
    "photos",
])

SEARCHES = [
    # Museum searches
    "museums in Manhattan NYC",
    "museums in Brooklyn NYC",
    "museums in Queens NYC",
    "quirky and niche museums NYC",
    "history museums NYC",
    "science museums NYC",

    # Landmark and skyline magnets
    "NYC landmarks and iconic attractions",
    "historic sites Manhattan NYC",
    "famous bridges and architecture NYC",
    "observation decks and viewpoints NYC",

    # Parks, waterfronts, and green escapes
    "best parks in Manhattan NYC",
    "best parks in Brooklyn NYC",
    "best parks in Queens NYC",
    "waterfront parks and piers NYC",
    "botanical gardens NYC",
    "community gardens NYC",
    "nature walks and trails NYC",

    # Food markets and roaming snacks
    "food halls and markets NYC",
    "farmers markets NYC",
    "flea markets NYC",

    # Neighborhood food anchors
    "best restaurants Morningside Heights NYC",
    "best restaurants Harlem NYC",
    "best restaurants Upper West Side NYC",
    "best restaurants Upper East Side NYC",
    "best restaurants Midtown Manhattan NYC",
    "best restaurants Chelsea NYC",
    "best restaurants West Village NYC",
    "best restaurants East Village NYC",
    "best restaurants Lower East Side NYC",
    "best restaurants SoHo NYC",
    "best restaurants Tribeca NYC",
    "best restaurants Financial District NYC",
    "best restaurants Williamsburg Brooklyn",
    "best restaurants DUMBO Brooklyn",
    "best restaurants Park Slope Brooklyn",
    "best restaurants Crown Heights Brooklyn",
    "best restaurants Bushwick Brooklyn",
    "best restaurants Astoria Queens",
    "best restaurants Long Island City Queens",
    "best restaurants Fordham Bronx NYC",

    # Cafes for lingering
    "best coffee shops upper Manhattan NYC",
    "best coffee shops Brooklyn NYC",
    "best coffee shops lower Manhattan NYC",

    # Nightlife and live performance
    "live music venues NYC",
    "jazz clubs NYC",
    "comedy clubs NYC",

    # Theater and cinema
    "theaters and performance venues NYC",
    "independent and arthouse cinemas NYC",

    # Libraries
    "public libraries NYC",

    # Odd little side quests
    "hidden gems and unique attractions NYC",
    "unique things to do NYC",

    # Neighborhood wandering prompts
    "things to do in Astoria Queens",
    "things to do in DUMBO Brooklyn",
    "things to do in Chinatown Manhattan",
    "things to do in Harlem NYC",
    "things to do in Washington Heights NYC",
    "things to do in Williamsburg Brooklyn",
    "things to do in the Bronx NYC",
]


def text_search(query: str, max_results: int = 20) -> list[dict]:
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": API_KEY,
        "X-Goog-FieldMask": TEXT_SEARCH_FIELDS,
    }
    body = {
        "textQuery": query,
        "maxResultCount": min(max_results, 20),
        "locationBias": {
            "circle": {
                "center": {"latitude": 40.7128, "longitude": -74.0060},
                "radius": 50000.0,
            }
        },
    }
    resp = requests.post(TEXT_SEARCH_URL, json=body, headers=headers)
    resp.raise_for_status()
    return resp.json().get("places", [])


def get_place_details(place_id: str) -> dict:
    url = PLACE_DETAILS_URL.format(place_id=place_id)
    headers = {
        "X-Goog-Api-Key": API_KEY,
        "X-Goog-FieldMask": DETAILS_FIELDS,
    }
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    return resp.json()


def parse_hours(details: dict):
    hours = details.get("regularOpeningHours", {}).get("weekdayDescriptions")
    if hours:
        return " | ".join(hours)
    return None


def parse_reviews(details: dict) -> dict:
    """Extract up to 5 reviews with per-review rating and text as separate columns."""
    raw = details.get("reviews", [])
    out = {}
    for i in range(1, 6):
        r = raw[i - 1] if i <= len(raw) else {}
        out[f"review_{i}_rating"] = r.get("rating")
        out[f"review_{i}_text"] = r.get("text", {}).get("text")
        out[f"review_{i}_age"] = r.get("relativePublishTimeDescription")
        out[f"review_{i}_author"] = r.get("authorAttribution", {}).get("displayName")
    out["review_count_returned"] = len(raw)
    # combined text field for easy NLP later
    out["reviews_combined"] = " | ".join(
        r.get("text", {}).get("text", "") for r in raw if r.get("text", {}).get("text")
    )
    return out


def parse_place(basic: dict, details: dict, search_query: str) -> dict:
    row = {
        "place_id": basic.get("id"),
        "name": basic.get("displayName", {}).get("text"),
        "address": basic.get("formattedAddress"),
        "latitude": basic.get("location", {}).get("latitude"),
        "longitude": basic.get("location", {}).get("longitude"),
        # rating from details is authoritative (text search rating can be stale)
        "rating": details.get("rating") or basic.get("rating"),
        "rating_count": details.get("userRatingCount") or basic.get("userRatingCount"),
        "price_level": basic.get("priceLevel"),
        "primary_type": basic.get("primaryTypeDisplayName", {}).get("text"),
        "types": ", ".join(basic.get("types", [])),
        "summary": details.get("editorialSummary", {}).get("text"),
        "website": details.get("websiteUri"),
        "phone": details.get("nationalPhoneNumber"),
        "hours": parse_hours(details),
        "photo_count": len(details.get("photos", [])),
        "search_query": search_query,
    }
    row.update(parse_reviews(details))
    return row


def collect(output_path: str = "nyc_places.csv"):
    seen_ids = set()
    rows = []

    for query in SEARCHES:
        print(f"\nSearching: {query}")
        try:
            places = text_search(query)
        except requests.HTTPError as e:
            print(f"  Error on search: {e}")
            continue

        new_in_query = 0
        for p in places:
            pid = p.get("id")
            if not pid or pid in seen_ids:
                continue
            seen_ids.add(pid)

            try:
                details = get_place_details(pid)
                row = parse_place(p, details, query)
                rows.append(row)
                new_in_query += 1
                print(f"  + {row['name']} ({row['primary_type']})")
            except requests.HTTPError as e:
                print(f"  Error fetching details for {pid}: {e}")

            time.sleep(0.1)

        print(f"  → {new_in_query} new places (total so far: {len(rows)})")
        time.sleep(0.3)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"\nDone. Saved {len(df)} places to {output_path}")
    return df


def parse_args():
    parser = argparse.ArgumentParser(description="Collect Google Places data for NYC discovery.")
    parser.add_argument("--output", default="nyc_places.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = collect(output_path=args.output)
    sample_cols = ["name", "rating", "rating_count", "primary_type", "address"]

    print("\nSample:")
    print(df[sample_cols].head(20).to_string())
