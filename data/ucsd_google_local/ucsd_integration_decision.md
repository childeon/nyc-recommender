# UCSD Google Local Integration Decision

## Result
Use UCSD as a real collaborative-filtering supplement in the next modeling pass.

## Overlap
- Matched catalog places, high/medium confidence: 451
- Retained UCSD interactions: 604890
- Unique UCSD users: 388249
- Users with 2+ matched places: 99621
- Places with 5+ interactions: 444

## Interpretation
UCSD Google Local is real historical Google review behavior, so it is valuable for collaborative filtering and sequential recommendation rehearsal. It should not replace the curated Google Places product catalog because the raw New York business universe contains many non-experience businesses and closed/noisy records.

## Next Step
Keep synthetic sessions as the ranking scaffold. Add UCSD as an optional real-interaction source for collaborative retrieval experiments once we decide to run a hybrid model pass.
