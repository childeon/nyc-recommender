from __future__ import annotations

from pathlib import Path
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parent))

from recommendation_service import RankParams, RecommendationService, log_feedback


app = FastAPI(title="NYC Culture Recommender", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
SERVICE = RecommendationService()
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


class RankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    user_profile: str = "neighborhood_explorer"
    latitude: float = 40.7549
    longitude: float = -73.9840
    max_travel_minutes: int = 45
    time_budget_minutes: int = 120
    top_k: int = 10
    model_version: str = "ranker_reranker_v1"
    exploration_mode: str | None = None
    freshness: float = Field(0.15, ge=0.0, le=1.0)
    random_seed: int | None = None


class FeedbackRequest(BaseModel):
    session_id: str
    place_id: str
    rank_shown: int | None = None
    model_version: str = "ranker_reranker_v1"
    event_type: str
    user_id: str | None = None
    feedback_label: str | None = None
    feedback_text: str | None = None


@app.get("/health")
def health() -> dict[str, object]:
    return SERVICE.health()


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def frontend() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.api_route("/styles.css", methods=["GET", "HEAD"], include_in_schema=False)
def frontend_styles() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "styles.css")


@app.api_route("/app.js", methods=["GET", "HEAD"], include_in_schema=False)
def frontend_script() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "app.js")


@app.get("/metadata")
def metadata() -> dict[str, object]:
    from recommendation_service import known_modes, known_profiles
    return {"profiles": known_profiles(), "modes": known_modes()}


@app.get("/metrics")
def metrics() -> list[dict]:
    import pandas as pd
    from ranking_utils import FULL_MODEL_COMPARISON_PATH
    if not FULL_MODEL_COMPARISON_PATH.exists():
        return []
    cols = ["model_name", "recall_at_10", "ndcg_at_10", "mrr_at_10", "coverage", "novelty"]
    df = pd.read_csv(FULL_MODEL_COMPARISON_PATH)
    available = [c for c in cols if c in df.columns]
    return df[available].sort_values("ndcg_at_10", ascending=False).to_dict(orient="records")


@app.post("/rank")
def rank(request: RankRequest) -> dict[str, object]:
    result = SERVICE.rank(
        RankParams(
            query=request.query,
            user_profile=request.user_profile,
            latitude=request.latitude,
            longitude=request.longitude,
            max_travel_minutes=request.max_travel_minutes,
            time_budget_minutes=request.time_budget_minutes,
            top_k=request.top_k,
            model_version=request.model_version,
            exploration_mode=request.exploration_mode,
            freshness=request.freshness,
            random_seed=request.random_seed,
        )
    )
    result["model_used"] = result["model_version"]
    return result


@app.post("/feedback")
def feedback(request: FeedbackRequest) -> dict[str, object]:
    return log_feedback(
        session_id=request.session_id,
        place_id=request.place_id,
        rank_shown=request.rank_shown,
        model_version=request.model_version,
        event_type=request.event_type,
        user_id=request.user_id,
        feedback_label=request.feedback_label,
        feedback_text=request.feedback_text,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
