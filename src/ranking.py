"""Transparent query-product features and query-level ranking metrics."""
import re
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = {"a", "an", "the", "for", "with", "and", "of", "to", "in", "on", "by", "from"}


def tokens(text):
    return [t for t in TOKEN.findall(str(text).lower()) if t not in STOPWORDS]


def lexical_score(query, title):
    q = set(tokens(query))
    t = set(tokens(title))
    return len(q & t) / max(1, len(q))


def pair_features(query, title, description=""):
    q = set(tokens(query))
    title_tokens = set(tokens(title))
    desc_tokens = set(tokens(description))
    overlap = q & title_tokens
    features = {
        "title_query_coverage": len(overlap) / max(1, len(q)),
        "title_precision": len(overlap) / max(1, len(title_tokens)),
        "title_jaccard": len(overlap) / max(1, len(q | title_tokens)),
        "description_query_coverage": len(q & desc_tokens) / max(1, len(q)),
        "exact_query_phrase": float(str(query).strip().lower() in str(title).lower()) if str(query).strip() else 0.0,
        "title_word_count": len(title_tokens),
        "query_word_count": len(q),
    }
    # Token presence features let the model learn which product/query terms are predictive.
    for token in q:
        features[f"query:{token}"] = 1.0
    for token in title_tokens:
        features[f"title:{token}"] = 1.0
    for token in overlap:
        features[f"shared:{token}"] = 1.0
    return features


def frame_features(frame):
    return [pair_features(q, t, d) for q, t, d in zip(frame["query"], frame.product_title, frame.product_description)]


def make_model():
    return make_pipeline(
        DictVectorizer(),
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    )


class TfidfSimilarityRanker:
    """Learn a relevance score from query/title/description similarity signals."""

    def __init__(self):
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=40000,
            sublinear_tf=True, strip_accents="unicode",
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2,
            max_features=40000, sublinear_tf=True,
        )
        self.scaler = StandardScaler()
        self.classifier = LogisticRegression(max_iter=3000, C=0.1, random_state=42)

    @staticmethod
    def _corpus(frame):
        return [
            f"{q} {title} {description}"
            for q, title, description in zip(frame["query"], frame.product_title, frame.product_description)
        ]

    def _features(self, frame):
        queries = frame["query"].fillna("").astype(str)
        titles = frame.product_title.fillna("").astype(str)
        descriptions = frame.product_description.fillna("").astype(str)
        query_word = self.word_vectorizer.transform(queries)
        title_word = self.word_vectorizer.transform(titles)
        description_word = self.word_vectorizer.transform(descriptions)
        query_char = self.char_vectorizer.transform(queries)
        title_char = self.char_vectorizer.transform(titles)

        query_tokens = [set(TOKEN.findall(value.lower())) for value in queries]
        title_tokens = [set(TOKEN.findall(value.lower())) for value in titles]
        description_tokens = [set(TOKEN.findall(value.lower())) for value in descriptions]
        overlap_features = []
        for query, title, description, raw_query, raw_title in zip(
            query_tokens, title_tokens, description_tokens, queries, titles
        ):
            shared = query & title
            overlap_features.append([
                len(shared) / max(1, len(query)),
                len(shared) / max(1, len(title)),
                len(shared) / max(1, len(query | title)),
                len(query & description) / max(1, len(query)),
                float(bool(raw_query.strip()) and raw_query.strip().lower() in raw_title.lower()),
            ])

        similarities = np.column_stack([
            np.asarray(query_word.multiply(title_word).sum(axis=1)).ravel(),
            np.asarray(query_word.multiply(description_word).sum(axis=1)).ravel(),
            np.asarray(query_char.multiply(title_char).sum(axis=1)).ravel(),
        ])
        return np.column_stack([np.asarray(overlap_features), similarities])

    def fit(self, frame, labels):
        corpus = self._corpus(frame)
        self.word_vectorizer.fit(corpus)
        self.char_vectorizer.fit(corpus)
        matrix = self._features(frame)
        self.scaler.fit(matrix)
        self.classifier.fit(self.scaler.transform(matrix), labels)
        return self

    def predict_score(self, frame):
        matrix = self._features(frame)
        return self.classifier.predict_proba(self.scaler.transform(matrix))[:, 1]


def ndcg_at_k(gains, k=10):
    gains = np.asarray(gains, dtype=float)[:k]
    if not len(gains):
        return 0.0
    discounts = 1 / np.log2(np.arange(2, len(gains) + 2))
    dcg = np.sum((2**gains - 1) * discounts)
    ideal = np.sort(np.asarray(gains, dtype=float))[::-1]
    idcg = np.sum((2**ideal - 1) * discounts[:len(ideal)])
    return float(dcg / idcg) if idcg else 0.0


def mrr(gains, k=10):
    for rank, gain in enumerate(gains[:k], start=1):
        if gain >= 2:  # grades 3-4 are the project's high-relevance threshold
            return 1 / rank
    return 0.0


def evaluate(frame, score_column, k=10):
    per_query = []
    for _, group in frame.groupby("query", sort=False):
        ranked = group.sort_values(score_column, ascending=False, kind="stable")
        gains = ranked.gain.tolist()
        per_query.append((ndcg_at_k(gains, k), mrr(gains, k)))
    values = np.asarray(per_query)
    return {f"NDCG@{k}": float(values[:, 0].mean()), f"MRR@{k}": float(values[:, 1].mean()), "queries": int(len(values))}
