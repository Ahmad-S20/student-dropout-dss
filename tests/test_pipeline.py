"""Tests for the preprocessing pipeline and the cost function."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import COST_FN, COST_FP
from src.data import column_groups
from src.models import make_pipeline, make_preprocessor
from src.utils import total_cost


@pytest.fixture(scope="module")
def fitted(split):
    X_train, X_test, y_train, _ = split
    pipe = make_pipeline(X_train, LogisticRegression(max_iter=3000)).fit(X_train, y_train)
    return pipe, X_test


def test_scaler_is_fitted_on_training_data_only(split, prepared):
    X_train, _, _, _ = split
    X_all, _ = prepared
    num, _ = column_groups(X_train)
    prep = make_preprocessor(X_train).fit(X_train)
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    assert np.allclose(scaler.mean_, X_train[num].mean().values)       # training statistics
    assert not np.allclose(scaler.mean_, X_all[num].mean().values)    # not the full data


def test_scaling_can_be_switched_off(split):
    X_train = split[0]
    num, _ = column_groups(X_train)
    A = make_preprocessor(X_train, scale=False).fit_transform(X_train)
    assert np.allclose(A[:, : len(num)], X_train[num].values)          # raw values kept


def test_pipeline_survives_missing_values(fitted):
    pipe, X_test = fitted
    Xm = X_test.head(50).astype(float).copy()
    Xm.iloc[::3, ::2] = np.nan
    p = pipe.predict_proba(Xm)[:, 1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_pipeline_survives_unknown_category(fitted):
    pipe, X_test = fitted
    Xu = X_test.head(5).copy()
    Xu["Course"] = 99999                                                 # never seen in training
    p = pipe.predict_proba(Xu)[:, 1]
    assert np.isfinite(p).all()


def test_total_cost_formula():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 0, 1, 0, 0])                                # 2 FN, 1 FP
    assert total_cost(y_true, y_pred) == 2 * COST_FN + 1 * COST_FP


def test_perfect_predictions_cost_nothing():
    y = np.array([0, 1, 1, 0])
    assert total_cost(y, y) == 0
