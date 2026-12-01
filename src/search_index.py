"""TF-IDF ranking of perfumes by their listed notes and main accords.

Shared by the Streamlit app and the FastAPI service.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ACCORD_COLS = [f"mainaccord{i}" for i in range(1, 6)]


class SearchIndex:
    def __init__(self, df):
        def notes(col):
            return df[col].fillna("").astype(str).str.lower()

        accords = df[ACCORD_COLS].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        # Accords are repeated so they weigh about as much as the three note layers.
        corpus = notes("Top") + " " + notes("Middle") + " " + notes("Base") + " " + accords + " " + accords
        self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[a-z][a-z]+\b", ngram_range=(1, 2),
                                          sublinear_tf=True, min_df=2)
        self.matrix = self.vectorizer.fit_transform(corpus)  # rows are L2-normalized

    def scores(self, query):
        """Cosine similarity of `query` to every perfume, in catalogue row order."""
        q = self.vectorizer.transform([str(query).lower()])
        return np.asarray((self.matrix @ q.T).todense()).ravel()

    def top(self, query, k=20, mask=None):
        """Row positions and scores of the k best matches with score > 0, optionally within `mask`."""
        s = self.scores(query)
        if mask is not None:
            s = np.where(np.asarray(mask), s, 0.0)
        k = min(k, int((s > 0).sum()))
        if k == 0:
            return np.array([], dtype=int), np.array([])
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx], kind="stable")]
        return idx, s[idx]


def build_search_index(df: pd.DataFrame) -> SearchIndex:
    return SearchIndex(df)
