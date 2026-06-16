from __future__ import annotations

from pathlib import Path

from recommender_utils import (
    MODEL_OUTPUT_DIR,
    load_data,
    make_recommendations,
    write_recommendation_examples,
)


RECOMMENDATIONS_PATH = MODEL_OUTPUT_DIR / "baseline_recommendations.csv"
EXAMPLES_PATH = MODEL_OUTPUT_DIR / "recommendation_examples.csv"


def main() -> None:
    places, interactions = load_data()
    recommendations = make_recommendations(places, interactions, k=10)

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    recommendations.to_csv(RECOMMENDATIONS_PATH, index=False)
    write_recommendation_examples(recommendations, interactions, EXAMPLES_PATH)

    print(f"Saved {len(recommendations)} recommendations to {RECOMMENDATIONS_PATH}")
    print(f"Saved examples to {EXAMPLES_PATH}")
    print("\nRecommendations by model:")
    print(recommendations["model_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
