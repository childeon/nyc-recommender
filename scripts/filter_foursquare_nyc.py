from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "data" / "foursquare_tsmc2014" / "nyc_checkins.csv"
OUTPUT_DIR = BASE_DIR / "data" / "foursquare_tsmc2014" / "filtered"


# These groups are intentionally hand-picked instead of learned from the data.
# The raw Foursquare categories include a lot of daily-life check-ins: home,
# office, subway, school, bank, pharmacy, and so on. Those are useful for some
# mobility research, but they are not the places this project wants to recommend.
CATEGORY_GROUPS: dict[str, set[str]] = {
    "culture_attraction": {
        "Aquarium",
        "Art Gallery",
        "Art Museum",
        "Arts & Entertainment",
        "Bridge",
        "Castle",
        "Cemetery",
        "Church",
        "Comedy Club",
        "Concert Hall",
        "Convention Center",
        "Fair",
        "Historic Site",
        "History Museum",
        "Library",
        "Movie Theater",
        "Museum",
        "Music Venue",
        "Performing Arts Venue",
        "Planetarium",
        "Public Art",
        "Science Museum",
        "Sculpture Garden",
        "Shrine",
        "Spiritual Center",
        "Synagogue",
        "Temple",
        "Theater",
        "Zoo",
    },
    "public_space_outdoors": {
        "Beach",
        "Campground",
        "Garden",
        "Harbor / Marina",
        "Neighborhood",
        "Other Great Outdoors",
        "Outdoors & Recreation",
        "Park",
        "Playground",
        "Plaza",
        "River",
        "Scenic Lookout",
    },
    "food_drink": {
        "Afghan Restaurant",
        "African Restaurant",
        "American Restaurant",
        "Arepa Restaurant",
        "Argentinian Restaurant",
        "Asian Restaurant",
        "Australian Restaurant",
        "BBQ Joint",
        "Bagel Shop",
        "Bakery",
        "Bar",
        "Beer Garden",
        "Brazilian Restaurant",
        "Breakfast Spot",
        "Brewery",
        "Burger Joint",
        "Burrito Place",
        "Café",
        "Cajun / Creole Restaurant",
        "Candy Store",
        "Caribbean Restaurant",
        "Chinese Restaurant",
        "Coffee Shop",
        "Cuban Restaurant",
        "Cupcake Shop",
        "Deli / Bodega",
        "Dessert Shop",
        "Dim Sum Restaurant",
        "Diner",
        "Distillery",
        "Donut Shop",
        "Dumpling Restaurant",
        "Eastern European Restaurant",
        "Ethiopian Restaurant",
        "Falafel Restaurant",
        "Fast Food Restaurant",
        "Filipino Restaurant",
        "Fish & Chips Shop",
        "Food",
        "Food & Drink Shop",
        "Food Truck",
        "French Restaurant",
        "Fried Chicken Joint",
        "Gastropub",
        "German Restaurant",
        "Gluten-free Restaurant",
        "Greek Restaurant",
        "Hot Dog Joint",
        "Ice Cream Shop",
        "Indian Restaurant",
        "Italian Restaurant",
        "Japanese Restaurant",
        "Korean Restaurant",
        "Latin American Restaurant",
        "Mac & Cheese Joint",
        "Malaysian Restaurant",
        "Market",
        "Mediterranean Restaurant",
        "Mexican Restaurant",
        "Middle Eastern Restaurant",
        "Molecular Gastronomy Restaurant",
        "Moroccan Restaurant",
        "Peruvian Restaurant",
        "Pizza Place",
        "Portuguese Restaurant",
        "Ramen /  Noodle House",
        "Restaurant",
        "Salad Place",
        "Sandwich Place",
        "Scandinavian Restaurant",
        "Seafood Restaurant",
        "Snack Place",
        "Soup Place",
        "South American Restaurant",
        "Southern / Soul Food Restaurant",
        "Spanish Restaurant",
        "Steakhouse",
        "Sushi Restaurant",
        "Swiss Restaurant",
        "Taco Place",
        "Tapas Restaurant",
        "Tea Room",
        "Thai Restaurant",
        "Turkish Restaurant",
        "Vegetarian / Vegan Restaurant",
        "Vietnamese Restaurant",
        "Wings Joint",
        "Winery",
    },
    "local_discovery": {
        "Antique Shop",
        "Arcade",
        "Arts & Crafts Store",
        "Bike Rental / Bike Share",
        "Bike Shop",
        "Board Shop",
        "Bookstore",
        "Bowling Alley",
        "Camera Store",
        "Casino",
        "Design Studio",
        "Event Space",
        "Flea Market",
        "Flower Shop",
        "Garden Center",
        "General Entertainment",
        "Gift Shop",
        "Hobby Shop",
        "Internet Cafe",
        "Mall",
        "Music School",
        "Music Store",
        "Nightlife Spot",
        "Other Nightlife",
        "Pool",
        "Pool Hall",
        "Racetrack",
        "Record Shop",
        "Ski Area",
        "Stadium",
        "Thrift / Vintage Store",
        "Toy / Game Store",
        "Video Game Store",
        "Video Store",
    },
}


def main() -> None:
    df = pd.read_csv(INPUT_PATH)

    # Flatten the group map so each category can be looked up in one pass.
    category_to_group = {
        category: group
        for group, categories in CATEGORY_GROUPS.items()
        for category in categories
    }

    # Broad experience set: culture, public spaces, local discovery, and food.
    # Food stays in this file because a good NYC outing often includes a snack
    # stop, but we label it separately so it can be balanced later.
    filtered = df[df["venue_category_name"].isin(category_to_group)].copy()
    filtered["experience_group"] = filtered["venue_category_name"].map(category_to_group)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(OUTPUT_DIR / "nyc_checkins_experience_filtered.csv", index=False)

    def make_venue_table(checkins: pd.DataFrame) -> pd.DataFrame:
        # Some old Foursquare venues show up with more than one category. For a
        # catalog row, the most common category is usually the least surprising.
        category_rows = (
            checkins.groupby(
                [
                    "venue_id",
                    "venue_category_id",
                    "venue_category_name",
                    "experience_group",
                ],
                as_index=False,
            )
            .size()
            .sort_values(["venue_id", "size"], ascending=[True, False])
            .drop_duplicates("venue_id")
            .drop(columns="size")
        )

        venue_stats = (
            checkins.groupby("venue_id", as_index=False)
            .agg(
                latitude=("latitude", "median"),
                longitude=("longitude", "median"),
                checkin_count=("venue_id", "size"),
                unique_users=("user_id", "nunique"),
                first_utc_time=("utc_time", "min"),
                last_utc_time=("utc_time", "max"),
            )
        )

        return category_rows.merge(venue_stats, on="venue_id", how="left")

    # The check-in table is interaction data. This venue table is the compact
    # catalog-like view we can use for matching to Google Places later.
    venues = make_venue_table(filtered)
    venues.to_csv(OUTPUT_DIR / "nyc_venues_experience_filtered.csv", index=False)

    # Culture-core is the cleaner default candidate pool for this project.
    # It removes food/drink without deleting it from the broader experience file.
    culture_core = filtered[filtered["experience_group"] != "food_drink"].copy()
    culture_core.to_csv(OUTPUT_DIR / "nyc_checkins_culture_core.csv", index=False)

    culture_core_venues = make_venue_table(culture_core)
    culture_core_venues.to_csv(OUTPUT_DIR / "nyc_venues_culture_core.csv", index=False)

    # Keep the dropped categories visible. This makes the filtering policy easy
    # to audit and revise when a category turns out to be more useful than it
    # looked on the first pass.
    dropped = df[~df["venue_category_name"].isin(category_to_group)]
    summary = pd.DataFrame(
        {
            "metric": [
                "raw_checkins",
                "filtered_checkins",
                "culture_core_checkins",
                "dropped_checkins",
                "raw_venues",
                "filtered_venues",
                "culture_core_venues",
                "dropped_venues",
                "raw_categories",
                "filtered_categories",
                "culture_core_categories",
                "dropped_categories",
            ],
            "value": [
                len(df),
                len(filtered),
                len(culture_core),
                len(dropped),
                df["venue_id"].nunique(),
                filtered["venue_id"].nunique(),
                culture_core["venue_id"].nunique(),
                dropped["venue_id"].nunique(),
                df["venue_category_name"].nunique(),
                filtered["venue_category_name"].nunique(),
                culture_core["venue_category_name"].nunique(),
                dropped["venue_category_name"].nunique(),
            ],
        }
    )
    summary.to_csv(OUTPUT_DIR / "filter_summary.csv", index=False)

    filtered["venue_category_name"].value_counts().rename_axis("venue_category_name").reset_index(
        name="checkin_count"
    ).to_csv(OUTPUT_DIR / "kept_category_counts.csv", index=False)

    dropped["venue_category_name"].value_counts().rename_axis("venue_category_name").reset_index(
        name="checkin_count"
    ).to_csv(OUTPUT_DIR / "dropped_category_counts.csv", index=False)

    filtered.groupby("experience_group").agg(
        checkins=("venue_id", "size"),
        venues=("venue_id", "nunique"),
        users=("user_id", "nunique"),
    ).sort_values("checkins", ascending=False).to_csv(OUTPUT_DIR / "experience_group_counts.csv")

    print(summary.to_string(index=False))
    print("\nTop kept categories:")
    print(filtered["venue_category_name"].value_counts().head(25).to_string())
    print("\nTop dropped categories:")
    print(dropped["venue_category_name"].value_counts().head(25).to_string())


if __name__ == "__main__":
    main()
