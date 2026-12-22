"""Tests for the data rules: target definition, leakage removal and the fixed split."""
from src.config import CATEGORICAL, TEST_SIZE
from src.data import get_split, column_groups


def test_enrolled_students_are_removed(raw, prepared):
    X, y = prepared
    assert len(X) == (raw["Target"] != "Enrolled").sum()
    assert len(X) == len(y)


def test_target_is_binary_dropout(raw, prepared):
    _, y = prepared
    assert set(y.unique()) == {0, 1}
    assert y.sum() == (raw["Target"] == "Dropout").sum()


def test_no_second_semester_columns_left(prepared):
    X, _ = prepared
    assert not [c for c in X.columns if "2nd sem" in c]


def test_target_not_in_features(prepared):
    X, _ = prepared
    assert "Target" not in X.columns


def test_split_sizes_and_no_overlap(prepared, split):
    X, _ = prepared
    X_train, X_test, _, _ = split
    assert len(X_train) + len(X_test) == len(X)
    assert abs(len(X_test) / len(X) - TEST_SIZE) < 0.01
    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_is_stratified(split):
    _, _, y_train, y_test = split
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_split_is_reproducible(split):
    X_train_again = get_split()[0]
    assert list(X_train_again.index) == list(split[0].index)


def test_column_groups_cover_every_feature(prepared):
    X, _ = prepared
    num, cat = column_groups(X)
    assert set(num) | set(cat) == set(X.columns)
    assert not set(num) & set(cat)
    assert set(cat) == set(CATEGORICAL) & set(X.columns)
