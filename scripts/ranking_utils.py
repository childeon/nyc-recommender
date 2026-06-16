from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recommender_utils import BASE_DIR, POSITIVE_THRESHOLD, split_pipe
from simulate_interactions import PROFILES, profile_score


INTERACTIONS_DIR = BASE_DIR / "data" / "interactions"
MODEL_OUTPUT_DIR = BASE_DIR / "data" / "model_outputs"
MODEL_TRAINING_DIR = BASE_DIR / "data" / "model_training"
EVALUATION_DIR = BASE_DIR / "data" / "evaluation"
RETRIEVAL_DIR = BASE_DIR / "data" / "retrieval"

SESSIONS_PATH = INTERACTIONS_DIR / "synthetic_sessions.csv"
CANDIDATES_PATH = MODEL_OUTPUT_DIR / "session_candidates.csv"
RANKING_DATASET_PATH = MODEL_TRAINING_DIR / "ranking_dataset.csv"
RANKER_RECOMMENDATIONS_PATH = MODEL_OUTPUT_DIR / "ranker_recommendations.csv"
RANKER_MODEL_PATH = MODEL_OUTPUT_DIR / "xgboost_ranker.joblib"
LIGHTGBM_RANKER_MODEL_PATH = MODEL_OUTPUT_DIR / "lightgbm_ranker.joblib"
RANKER_FEATURES_PATH = MODEL_OUTPUT_DIR / "ranker_features.txt"
PLACE_EMBEDDINGS_PATH = RETRIEVAL_DIR / "place_embeddings.npy"
RETRIEVAL_MODEL_RECOMMENDATIONS_PATH = MODEL_OUTPUT_DIR / "retrieval_model_recommendations.csv"
TWO_TOWER_RECOMMENDATIONS_PATH = MODEL_OUTPUT_DIR / "two_tower_recommendations.csv"
LIGHTGBM_RECOMMENDATIONS_PATH = MODEL_OUTPUT_DIR / "lightgbm_ranker_recommendations.csv"
RERANKED_RECOMMENDATIONS_PATH = MODEL_OUTPUT_DIR / "reranked_recommendations.csv"
FULL_MODEL_COMPARISON_PATH = EVALUATION_DIR / "full_model_comparison.csv"
COLD_START_METRICS_PATH = EVALUATION_DIR / "cold_start_metrics.csv"
EXPERIMENT_MEMO_PATH = EVALUATION_DIR / "experiment_memo.md"

RANDOM_SEED = 2026


PROFILE_INTENTS = {
    "arts_museum": {
        "queries": [
            "art museums and cultural galleries",
            "museum afternoon with strong exhibits",
            "classic art and culture in NYC",
        ],
        "desired_tags": ["artsy", "historic", "quiet"],
        "avoid_tags": ["food_focused"],
        "mode": "arts_and_museums",
    },
    "quiet_literary": {
        "queries": [
            "quiet literary places, libraries, gardens, and museums",
            "calm bookstore or museum afternoon",
            "peaceful cultural places for reading and wandering",
        ],
        "desired_tags": ["literary", "quiet", "cafe_friendly"],
        "avoid_tags": ["busy", "nightlife"],
        "mode": "quiet_solo_afternoon",
    },
    "parks_waterfront": {
        "queries": [
            "parks waterfront views and scenic walks",
            "outdoor waterfront afternoon",
            "green spaces with views",
        ],
        "desired_tags": ["outdoors", "waterfront", "scenic"],
        "avoid_tags": ["food_focused"],
        "mode": "waterfront_and_views",
    },
    "performance_night": {
        "queries": [
            "theater music comedy and performance night",
            "live show or cinema night",
            "evening performance venues in NYC",
        ],
        "desired_tags": ["performance", "music", "comedy", "film"],
        "avoid_tags": ["quiet"],
        "mode": "performance_night",
    },
    "food_plus_culture": {
        "queries": [
            "food market plus nearby culture",
            "cafes markets and cultural stops",
            "food hall with museums or neighborhood wandering",
        ],
        "desired_tags": ["food_focused", "market", "cafe_friendly", "neighborhood_anchor"],
        "avoid_tags": [],
        "mode": "food_plus_culture",
    },
    "hidden_gems": {
        "queries": [
            "hidden gems quirky interactive places",
            "less obvious culture spots",
            "unusual places away from tourist crowds",
        ],
        "desired_tags": ["hidden_gem", "quirky", "interactive"],
        "avoid_tags": ["touristy", "busy"],
        "mode": "hidden_gems",
    },
    "iconic_tourist": {
        "queries": [
            "iconic NYC landmarks museums and views",
            "must see New York attractions",
            "classic tourist day with skyline views",
        ],
        "desired_tags": ["iconic", "touristy", "scenic", "historic"],
        "avoid_tags": [],
        "mode": "iconic_nyc",
    },
    "neighborhood_explorer": {
        "queries": [
            "neighborhood anchors markets parks and local culture",
            "local neighborhood places to wander",
            "less obvious area exploration",
        ],
        "desired_tags": ["neighborhood_anchor", "market", "historic"],
        "avoid_tags": ["touristy"],
        "mode": "neighborhood_intimacy",
    },
}

NYC_ANCHORS = [
    ("midtown", 40.7549, -73.9840),
    ("upper_west_side", 40.7870, -73.9754),
    ("downtown_brooklyn", 40.6928, -73.9903),
    ("williamsburg", 40.7140, -73.9613),
    ("long_island_city", 40.7447, -73.9485),
    ("flushing", 40.7590, -73.8303),
    ("south_bronx", 40.8163, -73.9170),
    ("st_george", 40.6437, -74.0736),
]


@dataclass(frozen=True)
class RetrievalBundle:
    vectorizer: TfidfVectorizer
    svd: object | None
    tfidf: sparse.csr_matrix
    embeddings: np.ndarray


def bool_value(value: object) -> float:
    if isinstance(value, str):
        return 1.0 if value.lower() == "true" else 0.0
    return float(bool(value))


def pipe_overlap(left: object, right: object) -> int:
    return len(split_pipe(left) & split_pipe(right))


def pipe_contains_any(value: object, choices: list[str]) -> int:
    return int(bool(split_pipe(value) & set(choices)))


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


def borough_from_lat_lon(lat: float, lon: float) -> str:
    if lon < -74.03:
        return "staten_island"
    if lat > 40.79 and lon > -73.94:
        return "bronx"
    if lon > -73.93:
        return "queens"
    if lat < 40.74 and lon < -73.93:
        return "brooklyn"
    return "manhattan"


def add_location_features(places: pd.DataFrame) -> pd.DataFrame:
    places = places.copy()
    places["borough"] = [
        borough_from_lat_lon(float(lat), float(lon))
        for lat, lon in zip(places["latitude"], places["longitude"])
    ]
    places["is_indoor"] = ~places["is_outdoor"].astype(bool)
    return places


def build_retrieval_bundle(places: pd.DataFrame, n_components: int = 512) -> RetrievalBundle:
    text = places["text_for_embedding"].fillna("").astype(str)
    vectorizer = TfidfVectorizer(max_features=n_components, min_df=2, ngram_range=(1, 2), stop_words="english")
    tfidf = normalize(vectorizer.fit_transform(text), norm="l2", axis=1)
    embeddings = tfidf.toarray().astype(np.float32)
    return RetrievalBundle(vectorizer=vectorizer, svd=None, tfidf=tfidf, embeddings=embeddings)


def query_embedding(bundle: RetrievalBundle, query: str) -> np.ndarray:
    tfidf = bundle.vectorizer.transform([query])
    return normalize(tfidf, norm="l2", axis=1).toarray().astype(np.float32)


def content_scores(bundle: RetrievalBundle, query: str) -> np.ndarray:
    query_vec = query_embedding(bundle, query).ravel()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scores = query_vec @ bundle.embeddings.T
    return np.nan_to_num(np.asarray(scores, dtype=np.float32).ravel(), nan=0.0, posinf=0.0, neginf=0.0)


def build_cf_scores(places: pd.DataFrame, train: pd.DataFrame) -> dict[str, np.ndarray]:
    place_ids = places["place_id"].astype(str).tolist()
    place_to_idx = {place_id: idx for idx, place_id in enumerate(place_ids)}
    users = sorted(train["user_id"].astype(str).unique())
    user_to_idx = {user_id: idx for idx, user_id in enumerate(users)}

    positives = train[train["implicit_weight"] > 0].copy()
    positives = positives[positives["place_id"].astype(str).isin(place_to_idx)]

    rows = positives["user_id"].astype(str).map(user_to_idx).to_numpy()
    cols = positives["place_id"].astype(str).map(place_to_idx).to_numpy()
    data = positives["implicit_weight"].astype(float).to_numpy()
    user_item = sparse.csr_matrix((data, (rows, cols)), shape=(len(users), len(place_ids)))
    item_user = normalize(user_item.T, norm="l2", axis=1)
    item_similarity = item_user @ item_user.T

    scores_by_user: dict[str, np.ndarray] = {}
    for user_id, user_idx in user_to_idx.items():
        scores = (user_item[user_idx] @ item_similarity).toarray().ravel()
        scores_by_user[user_id] = scores
    return scores_by_user


def build_user_item_matrix(
    places: pd.DataFrame,
    train: pd.DataFrame,
) -> tuple[sparse.csr_matrix, dict[str, int], dict[int, str], dict[str, int], dict[int, str]]:
    place_ids = places["place_id"].astype(str).tolist()
    user_ids = sorted(train["user_id"].astype(str).unique())
    place_to_idx = {place_id: idx for idx, place_id in enumerate(place_ids)}
    idx_to_place = {idx: place_id for place_id, idx in place_to_idx.items()}
    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
    idx_to_user = {idx: user_id for user_id, idx in user_to_idx.items()}

    positives = train[train["implicit_weight"] > 0].copy()
    positives = positives[positives["place_id"].astype(str).isin(place_to_idx)]
    rows = positives["user_id"].astype(str).map(user_to_idx).to_numpy()
    cols = positives["place_id"].astype(str).map(place_to_idx).to_numpy()
    data = positives["implicit_weight"].astype(float).to_numpy()
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(place_ids)))
    return matrix, place_to_idx, idx_to_place, user_to_idx, idx_to_user


def build_als_scores(places: pd.DataFrame, train: pd.DataFrame) -> dict[str, np.ndarray]:
    user_item, _, _, user_to_idx, _ = build_user_item_matrix(places, train)
    if user_item.shape[0] == 0 or user_item.shape[1] == 0:
        return {}
    components = min(32, max(2, min(user_item.shape) - 1))
    dense = user_item.toarray().astype(np.float64)
    u, s, vt = np.linalg.svd(dense, full_matrices=False)
    user_factors = u[:, :components] * s[:components]
    item_factors = vt[:components, :].T
    scores_by_user: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for user_id, idx in user_to_idx.items():
            scores = np.asarray(user_factors[idx] @ item_factors.T, dtype=np.float32).ravel()
            scores_by_user[user_id] = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return scores_by_user


def build_sequential_scores(places: pd.DataFrame, train: pd.DataFrame, window: int = 3) -> dict[str, np.ndarray]:
    place_ids = places["place_id"].astype(str).tolist()
    place_to_idx = {place_id: idx for idx, place_id in enumerate(place_ids)}
    cooc = np.zeros((len(place_ids), len(place_ids)), dtype=np.float32)
    ordered = train.sort_values(["user_id", "timestamp"])
    for _, user_events in ordered.groupby("user_id"):
        sequence = [place_to_idx[p] for p in user_events["place_id"].astype(str) if p in place_to_idx]
        for pos, src in enumerate(sequence):
            for dst in sequence[pos + 1 : pos + 1 + window]:
                cooc[src, dst] += 1.0
                cooc[dst, src] += 0.5
    cooc = normalize(cooc + 1e-6, norm="l2", axis=1)

    scores_by_user: dict[str, np.ndarray] = {}
    for user_id, user_events in ordered.groupby("user_id"):
        recent = [place_to_idx[p] for p in user_events["place_id"].astype(str).tail(5) if p in place_to_idx]
        if recent:
            weights = np.linspace(0.5, 1.0, len(recent))
            scores = np.average(cooc[recent], axis=0, weights=weights)
        else:
            scores = np.zeros(len(place_ids), dtype=np.float32)
        scores_by_user[str(user_id)] = np.asarray(scores).ravel()
    return scores_by_user


def two_tower_scores(
    places: pd.DataFrame,
    sessions: pd.DataFrame,
    train: pd.DataFrame,
    bundle: RetrievalBundle,
) -> dict[str, np.ndarray]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        return {}

    rng = np.random.default_rng(RANDOM_SEED)
    place_ids = places["place_id"].astype(str).tolist()
    place_to_idx = {place_id: idx for idx, place_id in enumerate(place_ids)}
    train_sessions = sessions[sessions["split"] == "train"].copy()
    train_sessions = train_sessions[train_sessions["target_place_id"].astype(str).isin(place_to_idx)]

    place_numeric = places[
        ["popularity_score", "quality_score", "novelty_score", "touristiness_score", "is_food", "is_culture", "is_outdoor"]
    ].copy()
    for col in place_numeric.columns:
        place_numeric[col] = place_numeric[col].astype(float)
    place_features = np.hstack([bundle.embeddings.astype(np.float32), place_numeric.to_numpy(dtype=np.float32)])

    profile_dummies = pd.get_dummies(sessions["user_profile"], dtype=float)
    mode_dummies = pd.get_dummies(sessions["exploration_mode"], dtype=float)
    session_base = pd.concat(
        [
            profile_dummies,
            mode_dummies,
            sessions[["time_budget_minutes", "max_travel_minutes"]].astype(float).reset_index(drop=True) / 180.0,
        ],
        axis=1,
    ).fillna(0.0)
    session_base.index = sessions["session_id"].astype(str)
    query_vectors = np.vstack([query_embedding(bundle, str(query)).ravel() for query in sessions["query"].astype(str)])
    session_features = np.hstack([query_vectors.astype(np.float32), session_base.to_numpy(dtype=np.float32)])
    session_feature_by_id = dict(zip(sessions["session_id"].astype(str), session_features))

    positives = []
    negatives = []
    for _, session in train_sessions.iterrows():
        sid = str(session["session_id"])
        pos_idx = place_to_idx[str(session["target_place_id"])]
        positives.append((sid, pos_idx, 1.0))
        for neg_idx in rng.choice(len(places), size=3, replace=False):
            if int(neg_idx) != pos_idx:
                negatives.append((sid, int(neg_idx), 0.0))
    examples = positives + negatives
    if not examples:
        return {}

    x_session = torch.tensor(np.vstack([session_feature_by_id[sid] for sid, _, _ in examples]), dtype=torch.float32)
    x_place = torch.tensor(np.vstack([place_features[idx] for _, idx, _ in examples]), dtype=torch.float32)
    y = torch.tensor([label for _, _, label in examples], dtype=torch.float32)

    class TwoTower(nn.Module):
        def __init__(self, session_dim: int, place_dim: int):
            super().__init__()
            self.session_tower = nn.Sequential(nn.Linear(session_dim, 64), nn.ReLU(), nn.Linear(64, 32))
            self.place_tower = nn.Sequential(nn.Linear(place_dim, 64), nn.ReLU(), nn.Linear(64, 32))

        def forward(self, session_x, place_x):
            session_vec = F.normalize(self.session_tower(session_x), dim=1)
            place_vec = F.normalize(self.place_tower(place_x), dim=1)
            return (session_vec * place_vec).sum(dim=1)

        def encode_places(self, place_x):
            return F.normalize(self.place_tower(place_x), dim=1)

        def encode_sessions(self, session_x):
            return F.normalize(self.session_tower(session_x), dim=1)

    torch.manual_seed(RANDOM_SEED)
    model = TwoTower(x_session.shape[1], x_place.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(18):
        optimizer.zero_grad()
        logits = model(x_session, x_place) * 6.0
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        place_tensor = torch.tensor(place_features, dtype=torch.float32)
        encoded_places = model.encode_places(place_tensor)
        scores_by_session = {}
        for session_id, session_vec in session_feature_by_id.items():
            encoded_session = model.encode_sessions(torch.tensor(session_vec[None, :], dtype=torch.float32))
            scores_by_session[session_id] = (encoded_session @ encoded_places.T).numpy().ravel()
    return scores_by_session


def profile_scores(places: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        profile.name: places.apply(lambda row: profile_score(row, profile), axis=1).to_numpy(dtype=float)
        for profile in PROFILES
    }


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    lo = values[finite].min()
    hi = values[finite].max()
    if hi <= lo:
        return np.zeros_like(values)
    scaled = (values - lo) / (hi - lo)
    return np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0)


def label_from_event(event_type: object, implicit_weight: float) -> int:
    if str(event_type) in {"visited", "rated_5"}:
        return 3
    if str(event_type) == "saved":
        return 2
    if implicit_weight >= POSITIVE_THRESHOLD:
        return 2
    if str(event_type) == "clicked":
        return 1
    return 0


def metric_recall_at_k(recommended: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return np.nan
    return len(set(recommended[:k]) & relevant) / len(relevant)


def metric_ndcg_at_k(recommended: list[str], relevant: set[str], k: int = 10) -> float:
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


def parse_intent(query: str) -> dict[str, object]:
    text = query.lower()
    desired_tags: set[str] = set()
    avoid_tags: set[str] = set()
    mode: str | None = None
    if any(term in text for term in ["quiet", "read", "library", "bookstore", "calm"]):
        desired_tags.update(["quiet", "literary"])
        avoid_tags.add("busy")
        mode = "quiet_solo_afternoon"
    if any(term in text for term in ["museum", "art", "gallery", "culture"]):
        desired_tags.add("artsy")
        mode = mode or "arts_and_museums"
    if any(term in text for term in ["park", "waterfront", "view", "scenic", "walk"]):
        desired_tags.update(["outdoors", "scenic"])
        if "waterfront" in text or "view" in text or "scenic" in text:
            desired_tags.add("waterfront")
            mode = mode or "waterfront_and_views"
    if any(term in text for term in ["theater", "music", "comedy", "cinema", "show", "night"]):
        desired_tags.update(["performance", "music", "comedy", "film"])
        mode = "performance_night"
    if any(term in text for term in ["food", "market", "cafe", "coffee"]):
        desired_tags.update(["food_focused", "market", "cafe_friendly"])
        mode = mode or "food_plus_culture"
    if any(term in text for term in ["hidden", "quirky", "unusual", "less obvious"]):
        desired_tags.update(["hidden_gem", "quirky"])
        avoid_tags.update(["touristy", "busy"])
        mode = "hidden_gems"
    if any(term in text for term in ["iconic", "must see", "classic", "landmark"]):
        desired_tags.update(["iconic", "touristy", "historic"])
        mode = "iconic_nyc"
    return {
        "exploration_mode": mode or "serendipity",
        "desired_tags": "|".join(sorted(desired_tags)),
        "avoid_tags": "|".join(sorted(avoid_tags)),
    }
