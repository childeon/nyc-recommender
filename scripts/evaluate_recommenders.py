from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recommender_utils import (
    BASE_DIR,
    MODEL_OUTPUT_DIR,
    POSITIVE_THRESHOLD,
    load_data,
    train_test,
)


RECOMMENDATIONS_PATH = MODEL_OUTPUT_DIR / "baseline_recommendations.csv"
EVALUATION_DIR = BASE_DIR / "data" / "evaluation"
METRICS_PATH = EVALUATION_DIR / "model_metrics.csv"
EXAMPLES_PATH = EVALUATION_DIR / "recommendation_examples.csv"


def recall_at_k(recommended: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return np.nan
    return len(set(recommended[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return np.nan
    dcg = 0.0
    for idx, place_id in enumerate(recommended[:k], start=1):
        if place_id in relevant:
            dcg += 1 / np.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    ideal = sum(1 / np.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else np.nan


def mode_diversity(values: pd.Series) -> float:
    modes = set()
    for value in values.dropna():
        modes.update(item for item in str(value).split("|") if item)
    return float(len(modes))


def main() -> None:
    places, interactions = load_data()
    train, test = train_test(interactions)
    recommendations = pd.read_csv(RECOMMENDATIONS_PATH)
    recs = recommendations.merge(
        places[
            [
                "place_id",
                "popularity_score",
                "novelty_score",
                "is_food",
                "is_culture",
            ]
        ],
        on="place_id",
        how="left",
    )

    positive_test = test[test["implicit_weight"] >= POSITIVE_THRESHOLD]
    relevant_by_user = (
        positive_test.groupby("user_id")["place_id"].apply(lambda s: set(s.astype(str))).to_dict()
    )

    rows = []
    for model_name, model_recs in recs.groupby("model_name"):
        user_scores = []
        recommended_places = set(model_recs["place_id"].astype(str))

        for user_id, user_recs in model_recs.sort_values("rank").groupby("user_id"):
            relevant = relevant_by_user.get(user_id, set())
            if not relevant:
                continue
            recommended = user_recs.sort_values("rank")["place_id"].astype(str).tolist()
            user_scores.append(
                {
                    "recall_at_10": recall_at_k(recommended, relevant, 10),
                    "ndcg_at_10": ndcg_at_k(recommended, relevant, 10),
                }
            )

        user_scores_df = pd.DataFrame(user_scores)
        rows.append(
            {
                "model_name": model_name,
                "evaluated_users": len(user_scores_df),
                "recall_at_10": user_scores_df["recall_at_10"].mean() if not user_scores_df.empty else np.nan,
                "ndcg_at_10": user_scores_df["ndcg_at_10"].mean() if not user_scores_df.empty else np.nan,
                "coverage": len(recommended_places) / places["place_id"].nunique(),
                "novelty": model_recs["novelty_score"].mean(),
                "average_popularity": model_recs["popularity_score"].mean(),
                "food_share": model_recs["is_food"].mean(),
                "culture_share": model_recs["is_culture"].mean(),
                "mode_diversity": mode_diversity(model_recs["exploration_modes"]),
            }
        )

    metrics = pd.DataFrame(rows).sort_values("model_name")
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)

    examples = recommendations.merge(
        interactions[["user_id", "user_profile"]].drop_duplicates(),
        on="user_id",
        how="left",
    )
    sample_users = examples[["user_profile", "user_id"]].drop_duplicates().groupby("user_profile").head(1)
    examples = examples.merge(sample_users, on=["user_profile", "user_id"], how="inner")
    examples.sort_values(["user_profile", "model_name", "rank"]).to_csv(EXAMPLES_PATH, index=False)

    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved examples to {EXAMPLES_PATH}")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
