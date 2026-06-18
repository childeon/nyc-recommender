# Offline A/B Simulation Memo

## Hypothesis
Personalized rankers and reranking should improve save behavior over a popularity-only control while keeping food/culture balance reasonable.

## Primary Metric
`save_rate@10`

## Result
Best treatment: `deterministic_llm_contract_reranker` with save rate `0.085` and lift `20.5%` versus control.

## Statistical Rehearsal
Treatment compared to control: `deterministic_llm_contract_reranker`.

- Control saves: `1723` / `24490` impressions
- Treatment saves: `2076` / `24490` impressions
- Two-proportion z-test: z = `5.963`, p = `0.0000`
- Approximate sample size for 80% power: `5395` impressions per arm

## Guardrails
Tracked click rate, culture share, food share, and target hit rate. This is synthetic behavior, so the result is a product-analytics rehearsal rather than proof of real user lift.

## Recommendation
Ship the ranker/reranker flow into the local demo, then collect real save/dismiss/visited feedback.
