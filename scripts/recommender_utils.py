from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


BASE_DIR = Path(__file__).resolve().parents[1]
PLACES_PATH = BASE_DIR / "data" / "processed" / "places_features.csv"
INTERACTIONS_PATH = BASE_DIR / "data" / "interactions" / "synthetic_interactions.csv"
MODEL_OUTPUT_DIR = BASE_DIR / "data" / "model_outputs"

POSITIVE_THRESHOLD = 3.0


def split_pipe(value: object) -> set[str]:
    if pd.isna(value) or not str(value).strip():
        return set()
    return {item for item in str(value).split("|") if item}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    places = pd.read_csv(PLACES_PATH).dropna(subset=["place_id"]).reset_index(drop=True)
    interactions = pd.read_csv(INTERACTIONS_PATH).dropna(subset=["user_id", "place_id"])
    return places, interactions


def train_test(interactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "split" in interactions.columns:
        return (
            interactions[interactions["split"] == "train"].copy(),
            interactions[interactions["split"] == "test"].copy(),
        )

    ordered = interactions.sort_values(["user_id", "timestamp"]).copy()
    ordered["_rank"] = ordered.groupby("user_id").cumcount()
    ordered["_count"] = ordered.groupby("user_id")["place_id"].transform("count")
    cutoff = (ordered["_count"] * 0.8).clip(lower=1).astype(int)
    train = ordered[ordered["_rank"] < cutoff].drop(columns=["_rank", "_count"])
    test = ordered[ordered["_rank"] >= cutoff].drop(columns=["_rank", "_count"])
    return train, test


def positive_interactions(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["implicit_weight"] >= POSITIVE_THRESHOLD].copy()


def popularity_scores(places: pd.DataFrame) -> np.ndarray:
    rating = places["rating"].fillna(places["rating"].median()).astype(float)
    quality = places["quality_score"].fillna(0).astype(float)
    popularity = places["popularity_score"].fillna(0).astype(float)
    novelty = places["novelty_score"].fillna(0).astype(float)
    score = 0.50 * quality + 0.35 * popularity + 0.15 * novelty
    score = np.where(rating >= 4.0, score, score * 0.65)
    return score


def build_tfidf(places: pd.DataFrame):
    text = places["text_for_embedding"].fillna("").astype(str)
    vectorizer = TfidfVectorizer(max_features=5000, min_df=2, ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(text)
    return vectorizer, matrix


def id_maps(places: pd.DataFrame, interactions: pd.DataFrame):
    place_ids = places["place_id"].astype(str).tolist()
    user_ids = sorted(interactions["user_id"].astype(str).unique())
    return (
        {pid: idx for idx, pid in enumerate(place_ids)},
        {idx: pid for idx, pid in enumerate(place_ids)},
        {uid: idx for idx, uid in enumerate(user_ids)},
        {idx: uid for idx, uid in enumerate(user_ids)},
    )


def build_user_item(
    places: pd.DataFrame,
    train: pd.DataFrame,
) -> tuple[sparse.csr_matrix, dict[str, int], dict[int, str], dict[str, int], dict[int, str]]:
    place_to_idx, idx_to_place, user_to_idx, idx_to_user = id_maps(places, train)
    positives = train[train["implicit_weight"] > 0].copy()
    positives = positives[positives["place_id"].astype(str).isin(place_to_idx)]

    rows = positives["user_id"].astype(str).map(user_to_idx).to_numpy()
    cols = positives["place_id"].astype(str).map(place_to_idx).to_numpy()
    data = positives["implicit_weight"].astype(float).to_numpy()
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(user_to_idx), len(place_to_idx)))
    return matrix, place_to_idx, idx_to_place, user_to_idx, idx_to_user


def seen_places_by_user(train: pd.DataFrame) -> dict[str, set[str]]:
    return train.groupby("user_id")["place_id"].apply(lambda s: set(s.astype(str))).to_dict()


def recommend_top_k(
    scores: np.ndarray,
    places: pd.DataFrame,
    user_id: str,
    model_name: str,
    seen: set[str],
    k: int = 10,
) -> list[dict]:
    rows = []
    place_ids = places["place_id"].astype(str).to_numpy()
    masked_scores = scores.copy()
    if seen:
        seen_mask = np.isin(place_ids, list(seen))
        masked_scores[seen_mask] = -np.inf

    top_idx = np.argsort(-masked_scores)[:k]
    for rank, idx in enumerate(top_idx, start=1):
        if not np.isfinite(masked_scores[idx]):
            continue
        place = places.iloc[idx]
        rows.append(
            {
                "user_id": user_id,
                "model_name": model_name,
                "rank": rank,
                "place_id": place["place_id"],
                "name": place["name"],
                "score": float(masked_scores[idx]),
                "normalized_place_type": place.get("normalized_place_type"),
                "vibe_tags": place.get("vibe_tags"),
                "exploration_modes": place.get("exploration_modes"),
            }
        )
    return rows


def make_recommendations(places: pd.DataFrame, interactions: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    train, _ = train_test(interactions)
    users = sorted(interactions["user_id"].astype(str).unique())
    seen_by_user = seen_places_by_user(train)
    rows: list[dict] = []

    pop_scores = popularity_scores(places)

    _, tfidf = build_tfidf(places)
    user_item, place_to_idx, _, user_to_idx, _ = build_user_item(places, train)
    item_user = normalize(user_item.T, norm="l2", axis=1)
    item_similarity = item_user @ item_user.T

    positive_train = positive_interactions(train)
    positive_train = positive_train[positive_train["place_id"].astype(str).isin(place_to_idx)]

    for user_id in users:
        seen = seen_by_user.get(user_id, set())
        rows.extend(recommend_top_k(pop_scores, places, user_id, "popularity", seen, k))

        user_pos = positive_train[positive_train["user_id"].astype(str) == user_id]
        if not user_pos.empty:
            item_indices = user_pos["place_id"].astype(str).map(place_to_idx).to_numpy()
            weights = user_pos["implicit_weight"].astype(float).to_numpy()
            profile_vector = sparse.csr_matrix(tfidf[item_indices].multiply(weights[:, None]).sum(axis=0))
            content_scores = np.asarray(cosine_similarity(profile_vector, tfidf)).ravel()
        else:
            content_scores = pop_scores.copy()
        rows.extend(recommend_top_k(content_scores, places, user_id, "content_tfidf", seen, k))

        if user_id in user_to_idx:
            user_vector = user_item[user_to_idx[user_id]]
            cf_scores = (user_vector @ item_similarity).toarray().ravel()
            if cf_scores.max(initial=0) <= 0:
                cf_scores = pop_scores.copy()
        else:
            cf_scores = pop_scores.copy()
        rows.extend(recommend_top_k(cf_scores, places, user_id, "item_item_cf", seen, k))

    return pd.DataFrame(rows)


def write_recommendation_examples(recommendations: pd.DataFrame, interactions: pd.DataFrame, output_path: Path) -> None:
    profiles = interactions[["user_id", "user_profile"]].drop_duplicates()
    sample_users = profiles.groupby("user_profile").head(1)
    examples = recommendations.merge(sample_users, on="user_id", how="inner")
    examples = examples.sort_values(["user_profile", "model_name", "rank"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    examples.to_csv(output_path, index=False)
