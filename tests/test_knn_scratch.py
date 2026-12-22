"""Tests for the NumPy KNN implemented from scratch."""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from src.knn_scratch import KNNScratch

TOY_X = np.array([[1, 1], [2, 1], [4, 4], [5, 4], [5, 5]])
TOY_Y = np.array([0, 0, 1, 1, 1])


def test_toy_example_matches_hand_calculation():
    knn = KNNScratch(n_neighbors=3).fit(TOY_X, TOY_Y)
    dist, idx = knn.kneighbors(np.array([[2, 2]]))
    assert list(idx[0]) == [1, 0, 2]                          # (2,1), (1,1), (4,4)
    assert np.allclose(dist[0], [1.0, np.sqrt(2), np.sqrt(8)])
    assert np.allclose(knn.predict_proba([[2, 2]])[0], [2 / 3, 1 / 3])
    assert knn.predict([[2, 2]])[0] == 0


def test_k1_memorises_training_data():
    knn = KNNScratch(n_neighbors=1).fit(TOY_X, TOY_Y)
    assert list(knn.predict(TOY_X)) == list(TOY_Y)


def test_probabilities_sum_to_one():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 4)), rng.integers(0, 2, 60)
    p = KNNScratch(n_neighbors=7).fit(X, y).predict_proba(rng.normal(size=(15, 4)))
    assert np.allclose(p.sum(axis=1), 1)


def test_matches_scikit_learn_exactly():
    rng = np.random.default_rng(42)
    X_train, y_train = rng.normal(size=(300, 6)), rng.integers(0, 2, 300)
    X_new = rng.normal(size=(80, 6))
    for k in (1, 5, 15):
        ours = KNNScratch(n_neighbors=k).fit(X_train, y_train)
        lib = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(X_train, y_train)
        assert (ours.predict(X_new) == lib.predict(X_new)).all()
        assert np.allclose(ours.predict_proba(X_new), lib.predict_proba(X_new))
