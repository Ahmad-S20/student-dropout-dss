"""
K-Nearest Neighbours written from scratch with NumPy only.

The whole idea in 3 lines:
  1. "fit" = just memorise the training points and their labels.
  2. For a new point, measure its distance to EVERY training point.
  3. Take the K closest ones and let them vote; the vote share is the score.
"""
import numpy as np


class KNNScratch:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    # --- 1. fit: memorise ----------------------------------------------------
    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y).astype(int)
        self.classes_ = np.unique(self.y_train)
        return self

    # --- 2. distances ----------------------------------------------------------
    def _distances(self, X):
        """Euclidean distance between every row of X and every training row.

        Uses (a - b)^2 = a^2 + b^2 - 2ab so it is one matrix multiplication
        instead of a slow Python double loop. Result shape: (n_new, n_train).
        """
        X = np.asarray(X, dtype=float)
        a2 = np.sum(X ** 2, axis=1)[:, None]
        b2 = np.sum(self.X_train ** 2, axis=1)[None, :]
        d2 = a2 + b2 - 2 * X @ self.X_train.T
        return np.sqrt(np.maximum(d2, 0))  # tiny negatives from rounding -> 0

    def kneighbors(self, X):
        """Indices and distances of the K nearest training points for each row."""
        d = self._distances(X)
        # stable sort -> if two points are at the same distance, the earlier one wins
        idx = np.argsort(d, axis=1, kind="stable")[:, : self.n_neighbors]
        return np.take_along_axis(d, idx, axis=1), idx

    # --- 3. vote ---------------------------------------------------------------
    def predict_proba(self, X):
        """Share of the K neighbours in each class, e.g. 12 of 15 dropouts -> 0.8."""
        _, idx = self.kneighbors(X)
        neighbor_labels = self.y_train[idx]                      # (n_new, K)
        return np.stack([(neighbor_labels == c).mean(axis=1) for c in self.classes_], axis=1)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]          # majority vote

    def explain(self, x, feature_names=None):
        """Print the neighbours of ONE point: useful to trace a prediction by hand."""
        dist, idx = self.kneighbors(np.asarray(x, dtype=float).reshape(1, -1))
        print(f"K = {self.n_neighbors} nearest neighbours:")
        for rank, (i, d) in enumerate(zip(idx[0], dist[0]), start=1):
            print(f"  #{rank:2d}  train row {i:5d}  distance {d:7.3f}  label {self.y_train[i]}")
        p = self.predict_proba(np.asarray(x).reshape(1, -1))[0]
        print(f"Votes -> {dict(zip(self.classes_.tolist(), np.round(p, 3).tolist()))}"
              f"  => predicted class {self.classes_[np.argmax(p)]}")
