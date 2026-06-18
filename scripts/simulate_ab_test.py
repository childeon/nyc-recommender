from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

from recommender_utils import BASE_DIR, load_data
from ranking_utils import (
    CANDIDATES_PATH,
    EVALUATION_DIR,
    LIGHTGBM_RECOMMENDATIONS_PATH,
    RANKER_RECOMMENDATIONS_PATH,
    RERANKED_RECOMMENDATIONS_PATH,
    SESSIONS_PATH,
    EXPERIMENT_MEMO_PATH,
)


OUTPUT_PATH = EVALUATION_DIR / "ab_simulation_results.csv"
SUMMARY_PATH = EVALUATION_DIR / "ab_simulation_summary.csv"


def top_recommendations(candidates: pd.DataFrame, score_col: str, model_name: str) -> pd.DataFrame:
    rows = []
    scored = candidates.sort_values(["session_id", score_col], ascending=[True, False])
    for session_id, group in scored.groupby("session_id"):
        top = group.drop_duplicates("place_id").head(10)
        for rank, (_, row) in enumerate(top.iterrows(), start=1):
            rows.append(
                {
                    "session_id": session_id,
                    "model_name": model_name,
                    "rank": rank,
                    "place_id": row["place_id"],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(2026)
    places, _ = load_data()
    sessions = pd.read_csv(SESSIONS_PATH)
    candidates = pd.read_csv(CANDIDATES_PATH)
    test_candidates = candidates[candidates["split"] == "test"].copy()

    recs = pd.concat(
        [
            top_recommendations(test_candidates, "popularity_score_candidate", "control_popularity"),
            top_recommendations(test_candidates, "candidate_score", "candidate_blend"),
            pd.read_csv(RANKER_RECOMMENDATIONS_PATH)[["session_id", "model_name", "rank", "place_id"]],
            pd.read_csv(LIGHTGBM_RECOMMENDATIONS_PATH)[["session_id", "model_name", "rank", "place_id"]],
            pd.read_csv(RERANKED_RECOMMENDATIONS_PATH)[["session_id", "model_name", "rank", "place_id"]],
        ],
        ignore_index=True,
    )

    session_targets = sessions[sessions["split"] == "test"][
        ["session_id", "user_profile", "target_place_id", "target_implicit_weight"]
    ]
    recs = recs.merge(session_targets, on="session_id", how="left")
    recs = recs.merge(
        places[["place_id", "quality_score", "novelty_score", "is_food", "is_culture"]],
        on="place_id",
        how="left",
    )
    recs["target_hit"] = recs["place_id"].astype(str) == recs["target_place_id"].astype(str)
    recs["position_bonus"] = 1 / np.log2(recs["rank"] + 1)
    recs["base_save_prob"] = (
        0.025
        + 0.12 * recs["target_hit"].astype(float)
        + 0.035 * recs["quality_score"].fillna(0).astype(float)
        + 0.015 * recs["novelty_score"].fillna(0).astype(float)
        + 0.030 * recs["position_bonus"]
    ).clip(0.01, 0.35)
    recs["simulated_saved"] = rng.random(len(recs)) < recs["base_save_prob"]
    recs["simulated_clicked"] = rng.random(len(recs)) < (recs["base_save_prob"] * 1.8).clip(0.03, 0.60)

    summary = (
        recs.groupby("model_name")
        .agg(
            impressions=("place_id", "count"),
            click_rate=("simulated_clicked", "mean"),
            save_rate=("simulated_saved", "mean"),
            target_hit_rate=("target_hit", "mean"),
            culture_share=("is_culture", "mean"),
            food_share=("is_food", "mean"),
        )
        .reset_index()
    )
    control_save = float(summary.loc[summary["model_name"] == "control_popularity", "save_rate"].iloc[0])
    summary["save_lift_vs_control"] = summary["save_rate"] / control_save - 1

    control = summary.loc[summary["model_name"] == "control_popularity"].iloc[0]
    treatment_name = "deterministic_llm_contract_reranker"
    treatment = summary.loc[summary["model_name"] == treatment_name].iloc[0]
    control_saves = int(recs.loc[recs["model_name"] == "control_popularity", "simulated_saved"].sum())
    treatment_saves = int(recs.loc[recs["model_name"] == treatment_name, "simulated_saved"].sum())
    control_n = int(control["impressions"])
    treatment_n = int(treatment["impressions"])
    z_stat, p_value = proportions_ztest([treatment_saves, control_saves], [treatment_n, control_n])
    effect_size = proportion_effectsize(float(treatment["save_rate"]), float(control["save_rate"]))
    required_n = NormalIndPower().solve_power(effect_size=effect_size, alpha=0.05, power=0.8, ratio=1.0)

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    recs.to_csv(OUTPUT_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)
    best = summary.sort_values("save_rate", ascending=False).iloc[0]
    memo = f"""# Offline A/B Simulation Memo

## Hypothesis
Personalized rankers and reranking should improve save behavior over a popularity-only control while keeping food/culture balance reasonable.

## Primary Metric
`save_rate@10`

## Result
Best treatment: `{best['model_name']}` with save rate `{best['save_rate']:.3f}` and lift `{best['save_lift_vs_control']:.1%}` versus control.

## Statistical Rehearsal
Treatment compared to control: `{treatment_name}`.

- Control saves: `{control_saves}` / `{control_n}` impressions
- Treatment saves: `{treatment_saves}` / `{treatment_n}` impressions
- Two-proportion z-test: z = `{z_stat:.3f}`, p = `{p_value:.4f}`
- Approximate sample size for 80% power: `{required_n:.0f}` impressions per arm

## Guardrails
Tracked click rate, culture share, food share, and target hit rate. This is synthetic behavior, so the result is a product-analytics rehearsal rather than proof of real user lift.

## Recommendation
Ship the ranker/reranker flow into the local demo, then collect real save/dismiss/visited feedback.
"""
    EXPERIMENT_MEMO_PATH.write_text(memo)
    print(f"Saved A/B simulation rows to {OUTPUT_PATH}")
    print(f"Saved A/B simulation summary to {SUMMARY_PATH}")
    print(f"Saved experiment memo to {EXPERIMENT_MEMO_PATH}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
